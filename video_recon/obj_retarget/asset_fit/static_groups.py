"""Physical still intervals, independent of the survey's visibility samples.

P1 rest/contact on a surface proposes an interval; it is not a motion measurement.
Forward/backward material tracks are compared with the static camera/depth transfer,
relative to nearby scene tracks. Long baselines detect slow supported motion. Missing
tracks mean unknown, never a new cross-sample stillness constraint. Unknown
survey rests keep their previous independent support/pose behavior. No object
pose or fitted mesh enters this check.
"""
from pathlib import Path

import cv2
import numpy as np

from ..object_refinement.storage import sha
from .task import read, write
from .timing import clock, rows as observation_rows, source_frames

SETTINGS = dict(step=4, corners=300, min_tracks=6, fb_px=1., noise_px=.5,
                motion_sigma=3., margin_px=3, max_gap=8)
# step, max_gap: reference frames of 1/30 s (timing.py). step becomes observation rows and max_gap source frames at the
# video's frame rate and the observations' stride; a link between neighbouring samples is never longer than max_gap
# (sparser observations would otherwise leave every group unknown).


def proposals(source, frame_ids):
    """P1 proposes hypotheses across contact/visibility boundaries on the same support."""
    if source.get('timeline'):
        value = read(source['timeline'])
        if isinstance(value, list):
            value = [r for r in value if r.get('point') == 'timeline'][-1]
        segments = value.get('content', value)['segments']
    else:
        segments = [dict(frames=r, object='contact', surfaces=[]) for r in source.get('supported') or []]
    runs = []
    for s in sorted(segments, key=lambda s: s['frames'][0]):
        if s.get('motion') == 'moving' or (s.get('object') not in ('rest', 'contact') and s.get('motion') != 'static'):
            continue
        a, b = map(int, s['frames'])
        a, b = max(a, int(min(frame_ids))), min(b, int(max(frame_ids)))
        if a > b:
            continue
        support = sorted(s.get('surfaces') or [])
        if runs and a <= runs[-1]['frames'][1] + 1 and support == runs[-1]['surfaces']:
            runs[-1]['frames'][1] = max(b, runs[-1]['frames'][1])
        else:
            runs.append(dict(frames=[a, b], surfaces=support))
    return runs


def edit_runs(runs, edits):
    """Generic join/split, with immutable evidence; motion vetoes are rechecked afterwards."""
    runs = [dict(r, frames=list(r['frames'])) for r in runs]
    for edit in edits:
        if not edit.get('why') or not edit.get('evidence'):
            raise ValueError('join/split needs why and evidence [{path, sha256}]')
        for e in edit['evidence']:
            if sha(e['path']) != e['sha256']:
                raise ValueError('group edit evidence changed: ' + e['path'])
        if edit['op'] == 'split':
            cut = int(edit['at'])
            hit = next((r for r in runs if r['frames'][0] < cut <= r['frames'][1]), None)
            if hit is None:
                raise ValueError('split must fall inside an interval')
            runs.remove(hit)
            runs += [dict(hit, frames=[hit['frames'][0], cut - 1], edit=edit),
                     dict(hit, frames=[cut, hit['frames'][1]], edit=edit)]
        elif edit['op'] == 'review':
            hit = next((r for r in runs if r['frames'] == list(edit['frames'])), None)
            if hit is None or not edit.get('verified_static'):
                raise ValueError('review names one complete interval, verified_static true, and its evidence')
            hit['edit'] = edit
        elif edit['op'] == 'join':
            a, b = map(int, edit['frames'])
            hit = [r for r in runs if a <= r['frames'][0] and r['frames'][1] <= b]
            if len(hit) < 2 or min(r['frames'][0] for r in hit) != a or max(r['frames'][1] for r in hit) != b:
                raise ValueError('join must cover at least two complete intervals')
            runs = [r for r in runs if r not in hit] + [dict(frames=[a, b], surfaces=hit[0]['surfaces'], edit=edit)]
        else:
            raise ValueError('group edit op is join, split or review')
    return sorted(runs, key=lambda r: r['frames'])


def tracks(gray_a, gray_b, mask_a, mask_b, options):
    p = cv2.goodFeaturesToTrack(gray_a, options['corners'], .01, 3, mask=mask_a.astype(np.uint8))
    if p is None:
        return np.empty((0, 2)), np.empty((0, 2))
    q, ok, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, p, None, winSize=(21, 21), maxLevel=3)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(gray_b, gray_a, q, None, winSize=(21, 21), maxLevel=3)
    p, q, back = p[:, 0], q[:, 0], back[:, 0]
    h, w = mask_b.shape
    finite = np.isfinite(q).all(1) & np.isfinite(back).all(1)
    xy = np.rint(np.nan_to_num(q)).astype(int)
    inside = finite & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    keep = ok[:, 0].astype(bool) & valid[:, 0].astype(bool) & inside
    keep &= np.linalg.norm(p - back, axis=1) <= options['fb_px']
    keep[inside] &= mask_b[xy[inside, 1], xy[inside, 0]]
    return p[keep], q[keep]


def static_transfer(obs, i, j, p, q, object_points=True):
    if not len(p):
        return p, q, np.empty((0, 2))
    xy = np.rint(p).astype(int)
    depth = obs['depth'][i, xy[:, 1], xy[:, 0]]
    good = np.isfinite(depth) & (depth > 0)
    if object_points:  # reliable is an object-interior measurement mask, not a scene confidence map
        good &= obs['reliable'][i, xy[:, 1], xy[:, 0]] > 0
    p, q, depth = p[good], q[good], depth[good]
    rays = np.c_[p, np.ones(len(p))] @ np.linalg.inv(obs['K'][i]).T
    camera = rays * depth[:, None]
    A = np.linalg.inv(obs['c2w'][j]) @ obs['c2w'][i]
    target = camera @ A[:3, :3].T + A[:3, 3]
    uv = target @ obs['K'][j].T
    good = target[:, 2] > 0
    return p[good], q[good], (uv[:, :2] / np.maximum(uv[:, 2:], 1e-9))[good]


def pair(obs, i, j, gray, options):
    kernel = np.ones((2 * options['margin_px'] + 1,) * 2, np.uint8)
    visible, background = [], []
    for k in (i, j):
        m, person = obs['masks'][k] > 0, obs['people'][k] > 0
        away = cv2.dilate(person.astype(np.uint8), kernel) == 0
        visible.append((cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & away)
        # Nearby scene points are an independent support-relative reference, including parallax via depth.
        ring = cv2.dilate(m.astype(np.uint8), np.ones((81, 81), np.uint8)) > 0
        background.append(ring & away & (cv2.dilate(m.astype(np.uint8), kernel) == 0))
    p, q = tracks(gray[i], gray[j], *visible, options)
    p, q, predicted = static_transfer(obs, i, j, p, q)
    bp, bq = tracks(gray[i], gray[j], *background, options)
    bp, bq, expected_bg = static_transfer(obs, i, j, bp, bq, object_points=False)
    row = dict(frames=[int(obs['frame_ids'][i]), int(obs['frame_ids'][j])], tracks=len(p), scene_tracks=len(bp), status='unknown')
    if min(len(p), len(bp)) < options['min_tracks']:
        return dict(row, reason='not enough visible material or scene tracks')
    bg = bq - expected_bg
    correction = np.median(bg, axis=0)
    noise = max(options['noise_px'], float(1.4826 * np.median(np.linalg.norm(bg - correction, axis=1))))
    residual = q - predicted - correction
    error = np.linalg.norm(residual, axis=1)
    median, limit = float(np.median(error)), options['motion_sigma'] * noise
    # A noisy camera/scene reference cannot certify stillness by inflating the motion tolerance.
    status = 'unknown' if noise > 2 * options['noise_px'] else 'moving' if median > limit else 'static'
    return dict(row, status=status, median_px=median, p90_px=float(np.percentile(error, 90)), threshold_px=limit,
                scene_noise_px=noise, scene_correction_px=correction.tolist(),
                points=p.tolist(), observed=q.tolist(), predicted=(predicted + correction).tolist())


def assess(source, obs, runs, settings=None):
    options = dict(SETTINGS, **(settings or {}))
    fps, stride = clock(obs)
    step = observation_rows(options['step'], fps, stride)
    options = dict(options, step=step, max_gap=max(source_frames(options['max_gap'], fps), step * stride))
    gray = {i: cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for i, rgb in enumerate(obs['rgb'])}
    rows = []
    for number, run in enumerate(runs):
        ids = [i for i, f in enumerate(obs['frame_ids']) if run['frames'][0] <= f <= run['frames'][1]]
        sampled = ids[::options['step']]
        if ids and ids[-1] not in sampled:
            sampled.append(ids[-1])
        # Adjacent coverage plus fixed-anchor and dyadic long baselines: no accumulation of small IoU changes.
        pairs = {(sampled[k], sampled[k + 1]) for k in range(len(sampled) - 1)}
        pairs |= {(sampled[0], i) for i in sampled[1:]} if sampled else set()
        for lag in (2, 4, 8, 16):
            pairs |= {(sampled[k], sampled[k + lag]) for k in range(0, len(sampled) - lag, lag)}
        checks = [pair(obs, i, j, gray, options) for i, j in sorted(pairs)]
        known = [c for c in checks if c['status'] != 'unknown']
        moving = [c for c in checks if c['status'] == 'moving']
        # Preserve a verified prefix when contact starts moving before P1's next boundary.
        # Long-baseline motion from the beginning vetoes the whole hypothesis (e.g. a slow push).
        if moving and (boundary := min(c['frames'][0] for c in moving)) > run['frames'][0]:
            prefix = assess(source, obs, [dict(run, frames=[run['frames'][0], boundary - 1])], settings)
            rows += [dict(g, id=f"{source['id']}_g{number + 1}_prefix") for g in prefix]
            run = dict(run, proposed_frames=run['frames'], frames=[boundary, run['frames'][1]])
            checks = [c for c in checks if boundary <= c['frames'][0]]
            known = [c for c in checks if c['status'] != 'unknown']
            moving = [c for c in checks if c['status'] == 'moving']
        links = [(int(obs['frame_ids'][i]), int(obs['frame_ids'][j])) for i, j in zip(sampled[:-1], sampled[1:])]
        links = [(a, b) for a, b in links if run['frames'][0] <= a <= b <= run['frames'][1]]
        uncovered = [[a, b] for a, b in links if not any(c['status'] == 'static' and c['frames'][0] <= a and c['frames'][1] >= b
                                                       and c['frames'][1] - c['frames'][0] <= options['max_gap'] for c in checks)]
        status = 'moving' if moving else 'static' if known and not uncovered else 'unknown'
        if status == 'unknown' and run.get('edit', {}).get('verified_static'):
            status = 'reviewed_static'   # explicit image review can bridge a gap, never overrule measured motion
        rows.append(dict(run, id=f"{source['id']}_g{number + 1}", source=source['id'], status=status, checks=checks,
                         contradicted=[c['frames'] for c in moving], uncovered=uncovered,
                         coverage=len(known) / max(len(checks), 1)))
    return rows


def build(task, settings=None, edits=None):
    rows = []
    for source in task['sources']:
        with np.load(source['observations'], allow_pickle=False) as z:
            required = ('rgb', 'masks', 'people', 'frame_ids', 'K', 'c2w', 'depth', 'reliable')
            missing = [k for k in required if k not in z.files]
            if missing:
                rows.append(dict(id=source['id'] + '_unknown', source=source['id'], status='unknown',
                                 frames=[0, 0], reason='observations missing: ' + ', '.join(missing)))
                continue
            obs = {k: z[k] for k in required}
            if 'fps' in z.files:
                obs['fps'] = z['fps']
        runs = edit_runs(proposals(source, obs['frame_ids']), (edits or {}).get(source['id'], []))
        rows += assess(source, obs, runs, settings)
    return dict(schema='asset-static-groups/v1', settings=dict(SETTINGS, **(settings or {})), groups=rows,
                inputs={s['id']: dict(observations=dict(path=s['observations'], sha256=sha(s['observations'])),
                                     timeline=dict(path=s['timeline'], sha256=sha(s['timeline'])) if s.get('timeline') else None,
                                     supported=s.get('supported')) for s in task['sources']}, edits=edits or {})


def attach(sets, record):
    result = []
    for original in sets:
        s = dict(original)
        hit = [g for g in record['groups'] if g['source'] == s['source'] and
               all(g['frames'][0] <= f <= g['frames'][1] for f in s['frames'])]
        # A split can cut a visibility sample: its representative is the only fitted frame in correct().
        group = hit[0] if len(hit) == 1 else None
        s.pop('pose_group', None)
        if group:
            s.update(physical_status=group['status'], physical_interval=group['frames'])
            if group['status'] in ('static', 'reviewed_static'):
                s['pose_group'] = group['id']
            elif group['status'] == 'moving' and s['kind'] == 'static':
                a, b = s.get('run', group['frames'])
                checks = group.get('checks')
                if checks is not None and not any(c['status'] == 'moving' and a <= c['frames'][0] <= c['frames'][1] <= b
                                                  for c in checks):
                    # Rejecting a whole interval does not prove motion in every subinterval.
                    # Preserve a rest whose own visibility run has no measured motion.
                    s.update(physical_status='unknown', physical_reason='motion veto lies outside this measurement run')
                else:
                    s.update(kind='frame', sample_kind='static')  # measured motion within this sample: no static export
        elif s['kind'] == 'static':
            s['physical_status'] = 'unknown'  # absence of motion evidence preserves the survey's rest and support
        result.append(s)
    return result


def independent_frames(task, sets, fits):
    """A nonstatic visibility sample cannot retain a hidden multi-frame pose tie.

    The survey/poses path can carry several frames per sample, unlike correct's
    representative-only samples. Expand those frames into independent slots, using
    the old hypothesis only to initialize each frame through its own camera.
    """
    fits = {v: dict(f, poses=dict(f['poses']), alternatives=dict(f.get('alternatives', {}))) for v, f in fits.items()}
    result = []
    for source in task['sources']:
        mine = [s for s in sets if s['source'] == source['id']]
        expand = [s for s in mine if s['kind'] != 'static' and not s.get('pose_group') and len(s['frames']) > 1]
        if expand:
            with np.load(source['observations'], allow_pickle=False) as z:
                cameras, lookup = z['c2w'], {int(f): i for i, f in enumerate(z['frame_ids'])}
        for s in mine:
            if s not in expand:
                result.append(s)
                continue
            fit, rep = fits[source['id']], lookup[s['representative']]
            for f in sorted(set(s['frames'])):
                key = f"{s['id']}__frame_{f}"
                if key in fit['poses']:
                    raise ValueError('expanded frame id already exists: ' + key)
                transfer = np.linalg.inv(cameras[lookup[f]]) @ cameras[rep]
                fit['poses'][key] = transfer @ np.asarray(fit['poses'][s['id']])
                fit['alternatives'][key] = [dict(a, pose=(transfer @ np.asarray(a['pose'])).tolist())
                                            for a in fit['alternatives'].get(s['id'], [])]
                result.append(dict(s, id=key, source_set=s['id'], kind='frame', frames=[f], representative=f, run=[f, f]))
    return result, fits


def run(fit_dir, out, settings=None, edits=None):
    from .task import load
    out = Path(out)
    if out.exists():
        raise ValueError(f'{out} exists; use a new folder')
    record = build(load(fit_dir), settings, read(edits) if edits else None)
    boards = motion_boards(load(fit_dir), record, out)
    return dict(record=write(out / 'groups.json', dict(record, boards=boards)), boards=boards,
                groups=[{k: g[k] for k in ('id', 'frames', 'status')} for g in record['groups']])


def motion_boards(task, record, out):
    from .. import board_layout as rv
    paths = []
    for source in task['sources']:
        groups = [g for g in record['groups'] if g['source'] == source['id'] and g.get('checks')]
        if not groups:
            continue
        with np.load(source['observations'], allow_pickle=False) as z:
            rgb, ids = z['rgb'], z['frame_ids']
        lookup = {int(f): i for i, f in enumerate(ids)}
        for g in groups:
            checks = g['checks']
            worst = max(checks, key=lambda c: c.get('median_px', -1))
            panels = []
            for c in (checks[0], checks[-1], worst):
                f = c['frames'][1]
                im = rgb[lookup[f]][:, :, ::-1].copy()
                for actual, expected in zip(c.get('observed', []), c.get('predicted', [])):
                    cv2.arrowedLine(im, tuple(np.rint(expected).astype(int)), tuple(np.rint(actual).astype(int)), (20, 20, 240), 1)
                    cv2.circle(im, tuple(np.rint(actual).astype(int)), 2, (40, 220, 40), -1)
                panels.append((im, f"{c['frames']} {c['status']} median {c.get('median_px', float('nan')):.2f}px n={c['tracks']}"))
            paths.append(rv.grid(panels, Path(out) / f"{g['id']}_motion.jpg", f"{g['id']} {g['frames']}: {g['status']}; camera compensated material tracks", 3))
    return paths
