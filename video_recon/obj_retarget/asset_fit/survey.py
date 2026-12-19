"""Where each video shows the object clearly: frame sets for calibration, contact frames for the
interaction review, and a timeline of the whole video. Numbers only; the agent decides from the boards.

A static set is a visibility sample whose object mask barely changes, touches no image border
and has no person pixels next to it. Mask stability alone does not establish a physical rest;
static_groups checks motion independently before the scene fit shares poses. Rests often
show the same sides in every video, though: an object is
put down the way it is carried. While it moves or is held it turns and shows the others, so
the survey also offers single sharp frames outside the rests (kind "frame", use false until the
agent keeps them): whole in the image, its mask close to its neighbours' (little motion blur)
and nearly as sharp as the video's rests. Hands may touch them; the pose and the measurements
leave out what a person hides. Contact frames have person pixels next to a visible object.
The timeline board shows every few frames of the video with the object and the person outlined,
for the agent to see what happens in it before choosing.

A frame is offered only where it can be posed: the pose search places the object at the depth the
map gives on its reliable pixels, so a frame with fewer than min_depth_px of them is never a set's
representative or a moving frame (its row says depth_px). Durations (min_static_frames, moving_gap)
are reference frames of 1/30 s, converted to the video's frame rate and the observations' stride
where they are loaded (at_clock, timing.py).
"""
from pathlib import Path

import cv2
import numpy as np

from .. import board_layout as rv
from .task import load, template, write
from .timing import clock, rows as observation_rows, source_frames

SETTINGS = dict(min_area_px=300, person_margin_px=6, static_iou=.93, min_static_frames=5, set_frames=7,
                contacts_per_source=3, contact_min_px=30, sources_per_board=4, panels_per_row=6,
                moving_iou=.8, moving_sharpness=.6, moving_gap=8, moving_per_source=6, timeline_panels=24,
                edge_band=.1, edge_area_share=.03, min_depth_px=8)
SURVEY_KEYS = ('rgb', 'masks', 'people', 'frame_ids', 'depth', 'reliable', 'fps')
# edge_band, edge_area_share: the image edge cuts the object off when, next to an edge the mask touches, the band of
# edge_band of the mask's extent across that edge holds at least edge_area_share of the mask: a body reaching the edge
# (straight or slanted) puts a slice of itself there, a cord or a strap running out of the image a sliver


def cut_by_edge(mask, box, band=.1, share=.03):
    """Whether the image's edge cuts the object off (its outline there is the edge, not the object): next to an edge the
    mask touches (its outer two pixels), the band of `band` of the mask's own extent across that edge holds at least
    `share` of the mask's area. A body reaching the edge, straight or slanted, puts a slice of itself in that band; a
    thin part running out of the image (a lamp's cord, a bag's strap) only a sliver."""
    h, w = mask.shape
    area = float(mask.sum())
    if not area:
        return False
    width, height = box[2] - box[0], box[3] - box[1]
    across = dict(top=max(int(np.ceil(band * height)), 2), bottom=max(int(np.ceil(band * height)), 2),
                  left=max(int(np.ceil(band * width)), 2), right=max(int(np.ceil(band * width)), 2))
    edges = dict(top=(mask[:2].any(), lambda k: mask[:k]), bottom=(mask[-2:].any(), lambda k: mask[h - k:]),
                 left=(mask[:, :2].any(), lambda k: mask[:, :k]), right=(mask[:, -2:].any(), lambda k: mask[:, w - k:]))
    return any(touches and strip(across[name]).sum() >= share * area for name, (touches, strip) in edges.items())


def load_survey(path):
    """What a survey reads of a video's observations: images, masks, people and frame ids; the depth map with its
    reliable pixels and the frame rate where the file has them (each member read by a thread of its own:
    threaded_io.load, the same arrays)."""
    from ..threaded_io import load
    return load(path, SURVEY_KEYS)


def at_clock(settings, obs):
    """The settings at this video's clock: min_static_frames in observation rows (two at least: one row is no run),
    moving_gap in source frames, with the fps and stride they were converted at."""
    fps, stride = clock(obs)
    return dict(settings, fps=fps, stride=stride,
                min_static_frames=observation_rows(settings['min_static_frames'], fps, stride, least=2),
                moving_gap=source_frames(settings['moving_gap'], fps))


def posable(row, settings):
    """Whether the pose search can place this frame: enough reliable depth on the object (unknown where the
    observations carry no depth: nothing is refused)."""
    return row.get('depth_px') is None or row['depth_px'] >= settings.get('min_depth_px', 8)


def frame_stats(obs, settings):
    masks, people, rgb = obs['masks'] > 0, obs['people'] > 0, obs['rgb']
    depth, reliable = (obs.get(k) if isinstance(obs, dict) else None for k in ('depth', 'reliable'))
    h, w = masks.shape[1:]
    kernel = np.ones((2 * settings['person_margin_px'] + 1,) * 2, np.uint8)
    rows, previous = [], None
    for i, m in enumerate(masks):
        area = int(m.sum())
        row = dict(index=i, frame=int(obs['frame_ids'][i]), area=area, usable=False, iou_prev=0.)
        if area >= settings['min_area_px']:
            ys, xs = np.nonzero(m)
            box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            near = cv2.dilate(m.astype(np.uint8), kernel) > 0
            person = int((people[i] & near).sum())
            gray = cv2.cvtColor(rgb[i][box[1]:box[3], box[0]:box[2]], cv2.COLOR_RGB2GRAY)
            values, vectors = np.linalg.eigh(np.cov(np.stack([xs, ys]).astype(float)))
            row.update(box=box, person_px=person, border=bool(cut_by_edge(m, box, settings['edge_band'], settings['edge_area_share'])),
                       sharpness=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                       angle_deg=float(np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1])) % 180),
                       elongation=float(np.sqrt(values[1] / max(values[0], 1e-9))))
            if depth is not None and reliable is not None:
                row['depth_px'] = int((m & (reliable[i] > 0) & np.isfinite(depth[i]) & (depth[i] > 0)).sum())
            row['usable'] = not row['border'] and person == 0
            if previous is not None and previous.any():
                row['iou_prev'] = float((m & previous).sum() / max((m | previous).sum(), 1))
        rows.append(row)
        previous = m
    for i, row in enumerate(rows):  # how much the mask moves: its overlap with the neighbouring frames
        near = ([row['iou_prev']] if i > 0 else []) + ([rows[i + 1]['iou_prev']] if i + 1 < len(rows) else [])
        row['motion_iou'] = min(near or [0.])
    return rows


def static_sets(rows, masks, source, settings, supported=()):
    """Runs of frames whose mask stays within static_iou of the run's first frame: usable frames (whole in the image,
    no person next to the object), and frames a person touches while the object stands on a surface (`supported`:
    [first, last] frame ranges where the timeline has it resting, or touched while it touches a surface, never held
    up): its outline is measured where the person does not hide it. This proposes measurement samples, not physical
    static intervals: a supported sliding object can also have stable neighbouring masks. static_groups verifies
    the physical hypothesis before scene fitting or static export."""
    on = {f for a, b in (supported or ()) for f in range(int(a), int(b) + 1)}
    fits = lambda r: r['usable'] or (r['area'] >= settings['min_area_px'] and not r.get('border', True) and r['frame'] in on)
    sets, run = [], []

    def close():
        clear = [r for r in run if posable(r, settings)]     # its representative is posed: it needs depth on the object
        if len(run) >= settings['min_static_frames'] and clear:
            pick = [run[int(k)] for k in np.linspace(0, len(run) - 1, min(settings['set_frames'], len(run)))]
            best = max(clear, key=lambda r: r['sharpness'])
            sets.append(dict(id=f"{source}_s{len(sets) + 1}", source=source, kind='static',
                             run=[run[0]['frame'], run[-1]['frame']], frames=sorted({r['frame'] for r in pick} | {best['frame']}),
                             representative=best['frame'], area=best['area'], angle_deg=round(best['angle_deg'], 1),
                             elongation=round(best['elongation'], 2), sharpness=round(best['sharpness'], 1),
                             use=True, role='fit', touched=any(r.get('person_px', 0) > 0 for r in run)))

    def same(r):
        a, b = masks[r['index']] > 0, masks[run[0]['index']] > 0
        return (a & b).sum() / max((a | b).sum(), 1) >= settings['static_iou']
    for r in rows:
        if fits(r) and run and same(r):
            run.append(r)
            continue
        close()
        run = [r] if fits(r) else []
    close()
    return sets


def moving_frames(rows, sets, source, settings):
    """Sharp single frames outside the static runs (kind "frame", use false): whole in the image, mask overlap with
    both neighbours at least moving_iou, sharpness at least moving_sharpness of the video's rests (of its sharpest
    quarter without rests); sharpest first, moving_gap frames apart, at most moving_per_source."""
    still = {f for s in sets for f in range(s['run'][0], s['run'][1] + 1)}
    seen = [r for r in rows if 'sharpness' in r]
    if not seen:
        return []
    reference = np.median([s['sharpness'] for s in sets]) if sets else np.percentile([r['sharpness'] for r in seen], 75)
    ok = [r for r in seen if r['area'] >= settings['min_area_px'] and not r['border'] and r['frame'] not in still
          and r['motion_iou'] >= settings['moving_iou'] and r['sharpness'] >= settings['moving_sharpness'] * reference
          and posable(r, settings)]
    chosen = []
    for r in sorted(ok, key=lambda r: -r['sharpness']):
        if len(chosen) < settings['moving_per_source'] and all(abs(r['frame'] - c['frame']) >= settings['moving_gap'] for c in chosen):
            chosen.append(r)
    return [dict(id=f"{source}_m{k + 1}", source=source, kind='frame', run=[r['frame'], r['frame']], frames=[r['frame']],
                 representative=r['frame'], area=r['area'], angle_deg=round(r['angle_deg'], 1),
                 elongation=round(r['elongation'], 2), sharpness=round(r['sharpness'], 1), person_px=r['person_px'],
                 motion_iou=round(r['motion_iou'], 3), use=False, role='fit')
            for k, r in enumerate(sorted(chosen, key=lambda r: r['frame']))]


def timeline(obs, rows, sets, path, title, settings):
    """Every few frames of the whole video (at most timeline_panels): object outline green, person red."""
    still = {f for s in sets for f in range(s['run'][0], s['run'][1] + 1)}
    step = max(1, int(np.ceil(len(rows) / settings['timeline_panels'])))
    panels = []
    for r in rows[::step]:
        image = obs['rgb'][r['index']][:, :, ::-1].copy()
        person = obs['people'][r['index']] > 0
        image[person] = (.6 * image[person] + .4 * np.array([60, 60, 230])).astype(np.uint8)
        contours, _ = cv2.findContours(obs['masks'][r['index']].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(image, contours, -1, (60, 220, 60), 2)
        h, w = image.shape[:2]
        flags = ['rest'] * (r['frame'] in still) + ['edge'] * bool(r.get('border')) + ['no object'] * (r['area'] < settings['min_area_px'])
        panels.append((cv2.resize(image, (rv.PANEL, round(rv.PANEL * h / w)), interpolation=cv2.INTER_AREA),
                       f"f{r['frame']} " + ' '.join(flags)))
    return rv.grid(panels, path, title, settings['panels_per_row'])


def contact_frames(rows, source, settings):
    found = [r for r in rows if r['area'] >= settings['min_area_px'] and not r.get('border', True)
             and r.get('person_px', 0) >= settings['contact_min_px']]
    if not found:
        return []
    pick = [found[int(k)] for k in np.linspace(0, len(found) - 1, min(settings['contacts_per_source'], len(found)))]
    return [dict(source=source, frame=r['frame'], index=r['index'], person_px=r['person_px']) for r in pick]


def crop(image, box, margin=.25):
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin) + 8
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return rv.source_crop(image, (cx - side / 2, cy - side / 2, side))


def panel(obs, row, label, people=False):
    image = obs['rgb'][row['index']][:, :, ::-1].copy()
    contours, _ = cv2.findContours(obs['masks'][row['index']].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(image, contours, -1, (60, 220, 60), 1)
    if people:
        tint = obs['people'][row['index']] > 0
        image[tint] = (.6 * image[tint] + .4 * np.array([60, 60, 230])).astype(np.uint8)
    return crop(image, row['box']), label


def survey(out, settings=None):
    out = Path(out)
    task = load(out)
    settings = dict(SETTINGS, **(task.get('survey') or {}), **(settings or {}))
    report, board_rows, timelines = dict(settings=settings, sources={}), [], []  # one list of panel rows per source
    base = settings
    for s in task['sources']:
        obs = load_survey(s['observations'])
        settings = at_clock(base, obs)
        rows = frame_stats(obs, settings)
        sets, contacts = static_sets(rows, obs['masks'], s['id'], settings, s.get('supported')), contact_frames(rows, s['id'], settings)
        moving = moving_frames(rows, sets, s['id'], settings)
        report['sources'][s['id']] = dict(frames=len(rows), usable=sum(r['usable'] for r in rows), sets=sets, moving=moving,
                                          contacts=contacts, fps=settings['fps'], stride=settings['stride'],
                                          without_depth=[r['frame'] for r in rows if 'box' in r and not posable(r, settings)])
        by_frame = {r['frame']: r for r in rows}
        # every set the selection template lists has a panel, so every choice is made on an image
        line = [panel(obs, by_frame[x['representative']],
                      f"{s['id']} {x['id'].split('_')[-1]} f{x['run'][0]}-{x['run'][1]} ang{x['angle_deg']:.0f}") for x in sets]
        line += [panel(obs, by_frame[x['representative']], f"{s['id']} {x['id'].split('_')[-1]} f{x['representative']} moving",
                       people=True) for x in moving]
        line += [panel(obs, by_frame[c['frame']], f"{s['id']} contact f{c['frame']}", people=True) for c in contacts]
        timelines.append(timeline(obs, rows, sets, out / 'survey' / f"timeline_{s['id']}.jpg",
                                  f"{s['id']}: every few frames (green = object, red = person, rest = a static set)", settings))
        n = settings['panels_per_row']
        board_rows.append([line[i:i + n] for i in range(0, len(line), n)]
                    or [[(np.full((rv.PANEL, rv.PANEL, 3), 40, np.uint8), f"{s['id']}: nothing usable")]])
        print(s['id'], 'usable', report['sources'][s['id']]['usable'], 'static sets', len(sets), 'moving', len(moving),
              'contacts', len(contacts))
    boards = []
    k = settings['sources_per_board']
    for b in range(0, len(board_rows), k):
        boards.append(rv.board(sum(board_rows[b:b + k], []), out / 'survey' / f'survey_{b // k + 1:02d}.jpg',
                               title='static sets (green = object mask), moving frames and contact frames (red = person)'))
    report['boards'] = boards + timelines
    record = write(out / 'survey' / 'survey.json', report)
    sets = [x for src in report['sources'].values() for x in src['sets'] + src['moving']]
    write(out / 'survey' / 'selection.template.json', template(
        record, schema='asset-fit-selection/v1', sets=sets, timeline={s['id']: [] for s in task['sources']},
        contacts=[c for src in report['sources'].values() for c in src['contacts']],
        notes='timeline: per video, what happens in it, from its timeline board: [{"frames": [a, b], "what": ...}] '
              '(at rest on what, held, one end on a surface, turning to show which side, blurred, cut by the image). '
              'Sets: keep use=true where the object is sharp and whole in the image; a hand may cover a little of it. '
              'Choose them so every direction to measure is seen side-on in several videos: rests often show the '
              'same sides, so keep moving frames (kind "frame") that show the others, and add frames of your own '
              'from the timeline the same way ({"id", "source", "kind": "frame", "frames": [f], "representative": f, '
              '"use": true, "role": "fit", "why"}). role "fit" sets are measured, role "holdout" sets are only posed '
              'and checked. Contacts show where hands touch the object, for naming the interaction parts in the plan.'))
    return dict(survey=record, boards=report['boards'], sets=len(sets),
                next='open every board (the timelines too), save a filled copy of selection.template.json, then run poses')
