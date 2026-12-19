"""Local repair of a finished humanfit run (docs/HUMANFIT.md "Local repair").

An agent names a window of frames, the body parts that may move there, and what was wrong with what the fit followed
there:
- free_hand: a free hand still held by its schedule's target (the end of a hand track, its easing out, a track's free
  frames off the image). Its targets are dropped on the window's free frames; a frame where the hand holds or touches
  keeps its target: contact is changed in the semantics or the hand lines, never here.
- ignore: detections that are wrong there (occluded, swapped, on the object): left out on the window's frames.
- follow alone: the moved parts kept near the person fitted alone (the body-only pass) where it matches the image and
  this fit does not.
- bridge: the moved parts start from their pose carried across the window from its two ends (time: the frames on
  either side that are seen), for frames whose evidence is missing or wrong.
The fit then runs again with only those parts free on those frames (and a margin on either side, where they ease into
the frames kept); every other number of the motion stays as it was. The new run is audited again and compared with the
one it repairs: local.json (per window: image errors, contact, the findings gone, kept and new, a verdict) and
boards/local_NN.jpg. The verdict is a hint; the agent looks at the board and decides which run to record.
"""
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix
from scipy.spatial.transform import Rotation, Slerp

from .body import Body, HANDS, ROTVEC_BASE
from .clip import Clip, read
from .keypoints import COCO

# the body joints (SMPL-X, 1..21) of each part an edit may move; root: the body's turn and position
GROUPS = dict(left_arm=(13, 16, 18, 20), right_arm=(14, 17, 19, 21), left_leg=(1, 4, 7, 10), right_leg=(2, 5, 8, 11),
              spine=(3, 6, 9), head=(12, 15), root=())
# where follow measures each part's joints from (SMPL-X): an arm and the head from the chest (spine3), a leg, the spine
# and the whole body from the pelvis
ANCHORS = dict(left_arm=9, right_arm=9, left_leg=0, right_leg=0, spine=0, head=9, root=0)
# the image keypoints that show each part, for the comparison
SHOWN = dict(left_arm=('left_shoulder', 'left_elbow', 'left_wrist'), right_arm=('right_shoulder', 'right_elbow', 'right_wrist'),
             left_leg=('left_hip', 'left_knee', 'left_ankle'), right_leg=('right_hip', 'right_knee', 'right_ankle'),
             spine=('left_shoulder', 'right_shoulder', 'left_hip', 'right_hip'),
             head=('nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear'), root=COCO)
SETTINGS = dict(margin=4,            # frames on either side of a window that move too, easing into the frames kept
                iterations=300, follow_cm=2., follow_weight=4.,
                score=.3,            # detections at least this confident count in the comparison (fit keypoint_score)
                improved_px=1.,      # the moved parts' median image error must drop this much to count as improved
                worse_mm=1., worse_cm=.5, worse_oppose=.01)
EDIT_KEYS = {'frames', 'move', 'why', 'free_hand', 'ignore', 'follow', 'bridge'}
# contact fields of the audit rows: (field, larger is worse)
CONTACT = (('tips', False), ('stay_mm', True), ('penetration_mm', True), ('swallow_mm', True), ('crossing', True), ('grip_cm', True),
           ('track_surface_mm', True), ('track_attach_mm', True), ('track_oppose', True))
REGRESSION_TIERS = ('contact', 'hand', 'body')     # a new or heavier finding of these: the result looks worse
HEAVIER = 1.2                                      # a kept finding whose worst grew by this factor counts as heavier


def validate(edits, n):
    """Edits as an agent writes them -> checked copies; raises ValueError naming what is wrong."""
    if not isinstance(edits, list) or not edits:
        raise ValueError('edits: a non-empty list of {"frames": [a, b], "move": [...], "why": ..., and what changes}')
    out = []
    for i, e in enumerate(edits):
        name = f'edit {i}'
        if not isinstance(e, dict) or set(e) - EDIT_KEYS:
            raise ValueError(f'{name}: unknown fields {sorted(set(e) - EDIT_KEYS) if isinstance(e, dict) else e}; allowed {sorted(EDIT_KEYS)}')
        frames = e.get('frames')
        if (not isinstance(frames, (list, tuple)) or len(frames) != 2 or not all(isinstance(x, int) for x in frames)
                or not 0 <= frames[0] <= frames[1] < n):
            raise ValueError(f'{name}: frames must be [first, last] within 0..{n - 1}')
        move = e.get('move')
        if not isinstance(move, list) or not move or any(m not in GROUPS for m in move):
            raise ValueError(f'{name}: move names the parts that may move, of {sorted(GROUPS)}')
        if not isinstance(e.get('why'), str) or not e['why'].strip():
            raise ValueError(f'{name}: why: what the boards show (frames, what is wrong and with what)')
        if e.get('free_hand') not in (None, *HANDS):
            raise ValueError(f'{name}: free_hand is "left" or "right"')
        if e.get('free_hand') and f"{e['free_hand']}_arm" not in move:
            raise ValueError(f"{name}: free_hand {e['free_hand']} needs {e['free_hand']}_arm in move")
        ignore = e.get('ignore', [])
        if not isinstance(ignore, list) or any(k not in COCO for k in ignore):
            raise ValueError(f'{name}: ignore lists image keypoints, of {list(COCO)}')
        if e.get('follow') not in (None, 'alone'):
            raise ValueError(f'{name}: follow is "alone" (the person fitted alone)')
        if not isinstance(e.get('bridge', False), bool):
            raise ValueError(f'{name}: bridge is true or false')
        if not (e.get('free_hand') or ignore or e.get('follow') or e.get('bridge')):
            raise ValueError(f'{name}: say what changes: free_hand, ignore, follow or bridge (the same fit again changes nothing)')
        out.append(dict(e, frames=[int(frames[0]), int(frames[1])], ignore=list(ignore), bridge=bool(e.get('bridge', False))))
    return out


def rebuild(out, device='cuda', log=print):
    """The fit pass's inputs of a finished run (OUT, a copy of it), as pipeline.run had them."""
    from .handtrack import load_tracks
    from .handtrack_schedule import coverage
    from .objects import Geometry
    from .pipeline import load_schedule, recorded_camera, weak_keys
    summary = read(out / 'summary.json')
    o, sources = summary['options'], summary['clip']['sources']
    if summary.get('straps'):
        raise ValueError('local repair does not rebuild strap holds: run humanfit again with the change instead')
    clip = Clip.from_session(sources['session'], sources['object_motion'], out, o.get('depth'), sources.get('parts', False),
                             o.get('contact_mesh'), o.get('recover', False), o.get('complete_legs', False),
                             camera=recorded_camera(summary))
    tracks = load_tracks(o.get('hand_tracks'), n=clip.n, object_mesh=clip.sources['mesh'], object_scale=clip.object_scale)
    covered = coverage(tracks, clip.n)
    for shape_src in (out / 'motion.npz', Path(o['body_only']) if o.get('body_only') else None):
        if shape_src is not None and shape_src.is_file():
            with np.load(shape_src, allow_pickle=False) as zs:
                if 'shape' in zs.files:
                    clip.betas = zs['shape'][0].copy()
                    break
    body = Body(clip, device)
    geometry = Geometry(*(getattr(clip, 'contact', None) or (clip.object_vertices, clip.object_faces)))
    from .pipeline import body_grid
    laid = (summary.get('grid') or {}).get('scale_s') or body.scale * float((summary.get('scale') or {}).get('size', 1.))
    grid, _ = body_grid(geometry, o, laid, device, log)                 # as the run laid it out
    saved = read(out / 'grips.json')
    array = lambda x: None if x is None else np.asarray(x)
    grips = [dict(g, rotation=np.asarray(g['rotation']), position=np.asarray(g['position']), fingers=np.asarray(g['fingers']))
             for g in saved['grips']]
    shown = [dict(k, **{f: array(k[f]) for f in ('rows', 'rotation', 'keypoints', 'joints', 'image_keypoints')})
             for k in read(out / 'keys.json')['keys']]
    checked = saved.get('checked_keys', [])
    keys = [k for k in shown if k['name'] not in {c['name'] for c in checked if c['decision'] == 'set aside'}]
    dense, _ = weak_keys(clip, out, shown, o['dense'], log)
    alone = None
    if o.get('body_only'):
        with np.load(o['body_only'], allow_pickle=False) as z:
            alone = dict(joints=z['joints_camera'], valid=z['human_valid'] if 'human_valid' in z.files else np.ones(len(z['joints_camera']), bool))
    _, targets = load_schedule(out / 'schedule.npz')
    tracked = summary.get('track') or []
    seen = lambda k: covered[k['side']][k['frame']] or any(t['side'] == k['side'] and t['span'][0] <= k['frame'] <= t['span'][1] for t in tracked)
    with np.load(out / 'fit.npz', allow_pickle=False) as z:
        final = {k: z[k] for k in z.files}
    return SimpleNamespace(summary=summary, o=o, clip=clip, body=body, geometry=geometry, grid=grid, grips=grips, keys=keys,
                           shown=shown, checked=checked, alone=alone, targets=targets, size=saved['size'], final=final,
                           fit_keys=[k for k in keys + dense if not seen(k)])


def free_frames(clip, targets, side, frames):
    """Of these frames, those where the hand is free: the semantics free (or a HandTrack's non-holding free buffer) and
    no contact of its track active."""
    frames = np.asarray(frames)
    state = np.asarray(clip.hands[side])[frames]
    active = np.asarray(targets[side].get('contact_active', np.zeros((clip.n, 0), bool)))
    touching = active[frames].any(1) if active.ndim == 2 and active.shape[1] else np.zeros(len(frames), bool)
    cov = np.asarray(targets[side].get('coverage', np.zeros(clip.n, bool)), bool)[frames]
    has_track = 'holding' in targets[side]
    non_holding = ~np.asarray(targets[side].get('holding', np.ones(clip.n, bool)), bool)[frames]
    track_free = (cov | (has_track & (state == 'approach'))) & non_holding
    return ((state == 'free') | track_free) & ~touching & np.asarray(clip.valid)[frames]


def held_frames(clip, targets, edits):
    """Per hand, the frames it keeps its schedule's target on: a target there that no free_hand edit releases (it holds
    or touches the object, or an edit left it)."""
    released = {side: np.zeros(clip.n, bool) for side in HANDS}
    for e in edits:
        if e.get('free_hand'):
            frames = np.arange(e['frames'][0], e['frames'][1] + 1)
            released[e['free_hand']][frames[free_frames(clip, targets, e['free_hand'], frames)]] = True
    return {side: (np.asarray(targets[side]['weight'], float) > 0) & ~released[side] for side in HANDS}


def bridged(rotvec, joints, a, b, valid):
    """rotvec (n, 53, 3) with these joints' turns over a..b carried from the nearest valid frames outside the window
    (spherical interpolation between them; one end only: that end's turn)."""
    out = np.array(rotvec, copy=True)
    n = len(rotvec)
    before = next((f for f in range(a - 1, -1, -1) if valid[f]), None)
    after = next((f for f in range(b + 1, n) if valid[f]), None)
    if before is None and after is None:
        return out
    for j in joints:
        if before is None or after is None:
            out[a:b + 1, j] = rotvec[before if after is None else after, j]
            continue
        turns = Rotation.from_rotvec(np.stack([rotvec[before, j], rotvec[after, j]]))
        t = (np.arange(a, b + 1) - before) / (after - before)
        out[a:b + 1, j] = Slerp([0., 1.], turns)(t).as_rotvec()
    return out


def errors(clip, joints, names, score, unmeasured=None):
    """(n, k) image distance (observation px) of these keypoints from the body's joints; NaN where unseen, and where
    `unmeasured` ((n, 17): keypoints the object hides, keypoints an edit ignores) says the reading is no measurement."""
    from .audit import keypoints_uv
    ids = [COCO.index(k) for k in names]
    e = np.linalg.norm(keypoints_uv(clip, joints)[:, ids] - clip.keypoints[:, ids], axis=-1)
    seen = clip.keypoint_scores[:, ids] >= score
    if unmeasured is not None:
        seen &= ~np.asarray(unmeasured, bool)[:, ids]
    return np.where(seen, e, np.nan)


def unmeasured(clip, edit):
    """(n, 17) the readings that are no measurement for an edit: the keypoints the object hides (audit.hidden) and those
    the edit ignores over its frames. The comparison does not score the fit against what the agent called wrong."""
    from .audit import hidden
    out = hidden(clip).copy()
    a, b = edit['frames']
    for name in edit.get('ignore') or []:
        out[a:b + 1, COCO.index(name)] = True
    return out


def window_stats(values, a, b):
    part = values[a:b + 1]
    seen = np.isfinite(part)
    if not seen.any():
        return None
    per_frame = np.nanmax(np.where(seen, part, -np.inf), axis=1)
    per_frame = per_frame[np.isfinite(per_frame)]
    return dict(median_px=round(float(np.median(per_frame)), 2), max_px=round(float(per_frame.max()), 2),
                peak_frame=int(a + np.nanargmax(np.where(seen.any(1), np.nanmax(np.where(seen, part, -np.inf), axis=1), -np.inf))))


def keypoint_stats(before, after, alone, names, a, b):
    """Per keypoint, its median and worst image distance over a..b, before, after and for the person alone."""
    out = {}
    for i, name in enumerate(names):
        row = {}
        for label, values in (('before', before), ('after', after), ('alone', alone)):
            if values is None:
                continue
            part = values[a:b + 1, i]
            seen = part[np.isfinite(part)]
            row[label] = round(float(np.median(seen)), 2) if len(seen) else None
            if label != 'alone':
                row[label + '_max'] = round(float(seen.max()), 2) if len(seen) else None
        out[name] = row
    return out


def overlaps(f, a, b):
    return f['interval'][0] <= b and f['interval'][1] >= a


def compare_findings(before, after, a, b):
    """Findings touching frames a..b: gone (none of its check and hand overlaps it now), kept (heavier: its worst now
    HEAVIER times what it was, or more), and new."""
    from .audit import expand
    before, after = expand(before), expand(after)        # one per stretch: a merged finding's hull covers quiet frames
    key = lambda f: (f['check'], f.get('side'))
    old = [f for f in before if overlaps(f, a, b)]
    now = [f for f in after if overlaps(f, a, b)]
    gone, kept = [], []
    for f in old:
        same = [g for g in now if key(g) == key(f) and overlaps(g, *f['interval'])]
        row = dict(id=f['id'], worst=f.get('worst'), tier=f.get('tier'), now=[dict(id=g['id'], worst=g.get('worst'), peak=peak(g))
                                                                            for g in same])
        worst = [abs(float(g['worst'])) for g in same if g.get('worst') is not None]
        if worst and f.get('worst') is not None and max(worst) > HEAVIER * abs(float(f['worst'])) + 1e-9:
            row['heavier'] = True
        (kept if same else gone).append(row)
    new = [dict(id=g['id'], worst=g.get('worst'), tier=g.get('tier'), peak=peak(g))
           for g in now if not any(key(f) == key(g) and overlaps(f, *g['interval']) for f in old)]
    return dict(gone=gone, kept=kept, new=new)


def peak(finding):
    a, b = finding['interval']
    return int(finding.get('peak_frame', (a + b) // 2))


def compare_contact(rows_before, rows_after, a, b, settings=SETTINGS):
    """Per hand, the contact rows over a..b before and after, frame by frame: worse names a field that got worse
    beyond the settings on any frame (a frame's own value, not the window's extreme: one frame 2 -> 9 mm is worse even
    where another frame was 12 mm before and after), or a frame that measured before and does not now."""
    out, worse = {}, []
    for side in HANDS:
        for field, larger_worse in CONTACT:
            name = f'{side}_{field}'
            if name not in rows_before or name not in rows_after:
                continue
            x, y = np.asarray(rows_before[name][a:b + 1], float), np.asarray(rows_after[name][a:b + 1], float)
            if not (np.isfinite(x).any() or np.isfinite(y).any()):
                continue
            pick = np.nanmax if larger_worse else np.nanmin
            u = float(pick(x)) if np.isfinite(x).any() else None
            v = float(pick(y)) if np.isfinite(y).any() else None
            tolerance = settings['worse_cm'] if field.endswith('_cm') else 0. if field in ('tips', 'crossing') else \
                settings['worse_oppose'] if field == 'track_oppose' else settings['worse_mm']
            both = np.isfinite(x) & np.isfinite(y)
            step = (y - x) if larger_worse else (x - y)
            frames = [int(a + i) for i in np.flatnonzero(both & (np.nan_to_num(step, nan=0.) > tolerance))]
            if field == 'tips':                      # a frame whose fingertips counted before and count none now
                frames += [int(a + i) for i in np.flatnonzero(np.isfinite(x) & ~np.isfinite(y) & (np.nan_to_num(x) > 0))]
            out[name] = dict(before=None if u is None else round(u, 2), after=None if v is None else round(v, 2))
            if frames:
                out[name]['worse_frames'] = sorted(set(frames))
                worse.append(name)
    return out, worse


def verdict(parts, findings, worse, settings=SETTINGS):
    """What the edit did, dimension by dimension, and one word for it. Contact comes first: contact worse on some frame,
    or a new or heavier contact finding, is regressed whatever else got better. Otherwise each of hand, body (the body
    in the object, a jump, a limb off its range or the image) and image (the moved parts' measured keypoints) is
    better (a finding gone or lighter, keypoints closer), worse (new or heavier, further) or neither: mixed where one is
    better and another worse (one clip's edit took a collision from two stretches to three frames and added a hip's
    keypoint flag: avoidance better, image disputed, the collision left), improved, regressed, or unchanged."""
    tier = lambda f: f.get('tier') if f.get('tier') in REGRESSION_TIERS else None
    worse_by = {t: [] for t in REGRESSION_TIERS}
    better_by = {t: [] for t in REGRESSION_TIERS}
    for f in findings['new']:
        if tier(f):
            worse_by[tier(f)].append(f['id'])
    for f in findings['kept']:
        if not tier(f):
            continue
        if f.get('heavier'):
            worse_by[tier(f)].append(f['id'])
        elif f.get('worst') is not None and all(g.get('worst') is not None and abs(float(g['worst'])) * HEAVIER < abs(float(f['worst']))
                                                for g in f['now']):
            better_by[tier(f)].append(f['id'])                             # lighter: its worst now under 1/HEAVIER of before
    gone_else = []
    for f in findings['gone']:
        (better_by[tier(f)] if tier(f) else gone_else).append(f['id'])  # any finding gone counts (an arm off its image too)
    change = {name: row['before'] - row['after'] for s in parts.values() for name, row in (s.get('per_keypoint') or {}).items()
              if row.get('before') is not None and row.get('after') is not None}
    closer = sorted(k for k, d in change.items() if d >= settings['improved_px'])
    further = sorted(k for k, d in change.items() if -d >= settings['improved_px'])
    dims = dict(contact=dict(worse=list(worse) + worse_by['contact'], better=better_by['contact']),
                hand=dict(worse=worse_by['hand'], better=better_by['hand']),
                body=dict(worse=worse_by['body'], better=better_by['body']),
                image=dict(worse=further, better=closer), other=dict(better=gone_else))
    dims = {k: e for k, d in dims.items() if (e := {side: v for side, v in d.items() if v})}
    if dims.get('contact', {}).get('worse'):
        return 'regressed', dims
    got_worse = any(d.get('worse') for d in dims.values())
    got_better = any(d.get('better') for d in dims.values())
    return ('mixed' if got_worse and got_better else 'regressed' if got_worse else 'improved' if got_better else 'unchanged'), dims


def board(old_scene, new_scene, clip, edit, frames, uv, path):
    """Rows: the window's frames; cells: before over the source, after over the source (detections green, the person
    alone yellow, before blue, after red, for the moved parts' keypoints), and after from the side."""
    import cv2
    from .boards import PANEL, fit_to, label
    ids = sorted({COCO.index(k) for m in edit['move'] for k in SHOWN[m]})
    k = clip.frame_size[0] / clip.size[0]                      # observation pixels -> frame pixels
    lines = []
    for f in frames:
        marks = [(clip.keypoints[f][ids], (0, 200, 0))]
        if uv.get('alone') is not None:
            marks.append((uv['alone'][f][ids], (0, 220, 255)))
        before = marks + [(uv['before'][f][ids], (230, 120, 40))]
        after = marks + [(uv['after'][f][ids], (40, 40, 230))]
        seen = np.concatenate([p for p, _ in before + after[-1:]]) * k
        lo, hi = seen.min(0), seen.max(0)
        centre, half = (lo + hi) / 2, max(float((hi - lo).max()) * .75, 80. * k)     # the moved parts, zoomed
        box = (int(centre[0] - half), int(centre[1] - half), int(centre[0] + half), int(centre[1] + half))
        cells = [label(fit_to(old_scene.source(f, box=box, points=before), PANEL, PANEL), f'f{f} before'),
                 label(fit_to(new_scene.source(f, box=box, points=after), PANEL, PANEL), f'f{f} after'),
                 label(fit_to(new_scene.source(f), PANEL, PANEL), 'after, whole'),
                 label(new_scene.side(f), 'after, side')]
        lines.append(np.concatenate(cells, 1))
    width = max(x.shape[1] for x in lines)
    lines = [np.pad(x, ((0, 0), (0, width - x.shape[1]), (0, 0)), constant_values=245) for x in lines]
    head = np.full((44, width, 3), 245, np.uint8)
    text = (f"frames {edit['frames'][0]}-{edit['frames'][1]} move {','.join(edit['move'])}: green source, yellow the person "
            f"alone, blue before, red after")
    cv2.putText(head, text[:150], (8, 28), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 1, cv2.LINE_AA)
    image = np.concatenate([head] + lines, 0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return str(path)


def repair(run, out, edits, settings=None, device='cuda', log=print):
    """Copy RUN to OUT, refit the body there on the edits' windows, audit it again and compare (OUT/local.json)."""
    from .audit import keypoints_uv
    from .export import motion as export_motion
    from .fit import Problem
    from .pipeline import review, write
    from . import boards
    settings = dict(SETTINGS, **(settings or {}))
    run, out = Path(run).resolve(), Path(out).resolve()
    if not (run / 'summary.json').is_file() or not (run / 'fit.npz').is_file():
        raise ValueError(f'Not a finished humanfit run: {run}')
    if out.exists():
        raise ValueError(f'{out} exists: a repair writes a new run')
    shutil.copytree(run, out, ignore=shutil.ignore_patterns('boards', 'audit.json', 'rows.npz', 'local.json'))
    r = rebuild(out, device, log)
    clip, body = r.clip, r.body
    n = clip.n
    edits = validate(edits, n)
    if any(e.get('follow') for e in edits) and r.alone is None:
        raise ValueError('follow alone needs the run to have the body-only pass (options body_only)')
    fit_options = dict(r.o.get('fit') or {})
    fit_options.update(place_iterations=0, iterations=settings['iterations'], follow_cm=settings['follow_cm'])
    fit_options['weights'] = dict(fit_options.get('weights') or {}, follow=settings['follow_weight'])
    final = r.final
    rotvec = np.array(final['rotvec'], dtype=float, copy=True)
    pose_mask, root_mask = np.zeros((n, 21, 1), np.float32), np.zeros((n, 1), np.float32)
    follow = np.zeros((n, 22), np.float32)
    anchor = np.arange(22)
    # the frames each hand keeps its schedule's target on (it holds or touches, or no edit released it): there the arm
    # is held by the hand on the object, and only the fit's own evidence moves it (follow and bridge leave it alone)
    held = held_frames(clip, r.targets, edits)
    report = []
    for e in edits:
        a, b = e['frames']
        lo, hi = max(0, a - settings['margin']), min(n - 1, b + settings['margin'])
        moving = np.zeros(n, bool); moving[lo:hi + 1] = True; moving &= np.asarray(clip.valid, bool)
        joints = sorted({j for m in e['move'] for j in GROUPS[m]})
        for j in joints:
            pose_mask[moving, j - 1] = 1.
        if 'root' in e['move']:
            root_mask[moving] = 1.
        entry = dict(edit=e, moving=[lo, hi])
        if e['bridge']:
            valid = np.asarray(clip.valid, bool)
            for side in HANDS:                                   # a held arm is not carried: its hand stays on the object
                arm = [j for j in joints if j in GROUPS[f'{side}_arm']]
                kept = [f for f in range(a, b + 1) if held[side][f]]
                if arm and kept:
                    entry.setdefault('bridge_skipped', {})[side] = kept
            free_of = lambda j: next((side for side in HANDS if j in GROUPS[f'{side}_arm']), None)
            for j in joints:
                side = free_of(j)
                bridged_rows = bridged(rotvec, [j], a, b, valid)
                frames = [f for f in range(a, b + 1) if side is None or not held[side][f]]
                rotvec[frames, j] = bridged_rows[frames, j]
        report.append(entry)
    fingers = {s: rotvec[:, ROTVEC_BASE[s]:ROTVEC_BASE[s] + 15] for s in HANDS}
    problem = Problem(clip, body, r.grid, fingers, 'fit', start=dict(rotvec=rotvec, translation=final['translation'], size=float(final['size'])),
                      grips=r.targets, options=fit_options, keys=r.fit_keys, ropes=[], reference=r.alone)
    T = problem.T
    for entry in report:
        e = entry['edit']
        a, b = e['frames']
        frames = np.arange(a, b + 1)
        if e.get('free_hand'):
            side = e['free_hand']
            free = free_frames(clip, r.targets, side, frames)
            weight = problem.goal_weight[side]
            released = frames[free & (weight[frames].cpu().numpy() > 0)]
            weight[torch.as_tensor(released, device=problem.device, dtype=torch.long)] = 0.
            entry['released'] = released.tolist()                    # free frames whose target the fit followed
            entry['kept_holding'] = frames[~free].tolist()           # holding or touching: their targets stay
        if e['ignore']:
            ids = torch.as_tensor([COCO.index(k) for k in e['ignore']], device=problem.device)
            problem.keypoint_weight[torch.as_tensor(frames, device=problem.device)[:, None], ids[None]] = 0.
        if e.get('follow'):
            for m in e['move']:
                for j in (GROUPS[m] or range(1, 22)):
                    follow[frames, j] = 1.
                    anchor[j] = ANCHORS[m]
            for side in HANDS:                                   # never against a hand on the object: not its arm
                kept = frames[held[side][frames]]
                if len(kept) and any(m in ('root', 'spine', f'{side}_arm') for m in e['move']):
                    follow[np.ix_(kept, list(GROUPS[f'{side}_arm']))] = 0.
                    entry.setdefault('follow_skipped', {})[side] = kept.tolist()
    if follow.any():
        problem.follow = T(follow * np.asarray(r.alone['valid'], np.float32)[:, None])
        problem.follow_anchor = torch.as_tensor(anchor, dtype=torch.long, device=problem.device)
    from .fit import held_excess                      # what the arm alone leaves past the wrist's range is the grip's (solve)
    with torch.no_grad():
        root, rows_now, _ = problem.state()
        problem.allowance = {s: held_excess(body, root, rows_now, s, problem.goal_rotation[s]) for s in HANDS}
    for entry in report:                                 # the targets the fit follows now, for the audit and the schedule
        if entry.get('released'):
            weight = np.array(r.targets[entry['edit']['free_hand']]['weight'], dtype=float, copy=True)
            weight[entry['released']] = 0.
            r.targets[entry['edit']['free_hand']]['weight'] = weight
    masks = dict(pose=T(pose_mask), root=T(root_mask))
    if problem.knot_frames is not None:                  # the unknowns sit at the reference frames (units.knots): theirs
        masks = {k: m[torch.as_tensor(problem.knot_frames, device=m.device)] for k, m in masks.items()}
    problem.d_pose.register_hook(lambda g: g * masks['pose'])
    problem.d_root.register_hook(lambda g: g * masks['root'])
    problem.d_translation.register_hook(lambda g: g * masks['root'])
    for d in problem.d_fingers.values():
        d.register_hook(lambda g: torch.zeros_like(g))
    solved = problem.solve(log=log)
    result = problem.result()
    # the motion: the input's, with only the moved joints (and the root where it moved) taken from the new fit
    moved = pose_mask[..., 0] > 0
    new = np.array(final['rotvec'], dtype=float, copy=True)
    body_rows = new[:, 1:22]
    body_rows[moved] = result['rotvec'][:, 1:22][moved]
    new[:, 1:22] = body_rows
    translation = np.array(final['translation'], dtype=float, copy=True)
    rooted = root_mask[:, 0] > 0
    new[rooted, 0] = result['rotvec'][rooted, 0]
    translation[rooted] = result['translation'][rooted]
    with torch.no_grad():
        rv = torch.as_tensor(new, dtype=torch.float32, device=problem.device)
        vertices, joints = body(axis_angle_to_matrix(rv[:, 0]), rv, torch.as_tensor(translation, dtype=torch.float32, device=problem.device),
                                problem.ids, float(final['size']))
    composed = dict(rotvec=new, translation=translation, size=float(final['size']), joints=joints.cpu().numpy(), vertices=vertices.cpu().numpy())
    kept = ~(moved.any(1) | rooted)
    shift = float(np.abs(composed['joints'][kept] - final['joints'][kept]).max()) if kept.any() else 0.
    from .pipeline import load_schedule, save_schedule
    rows_saved, _ = load_schedule(out / 'schedule.npz')
    save_schedule(out / 'schedule.npz', rows_saved, r.targets)          # released targets: what the audit and a replay see
    np.savez_compressed(out / 'fit.npz', **{k: v for k, v in composed.items() if k != 'vertices'})
    export_motion(out / 'motion.npz', clip, body, composed)
    with np.load(run / 'motion.npz', allow_pickle=False) as z:
        old_motion = dict(z)
    summary = r.summary
    summary.update(review(out, clip, body, r.geometry, r.grips, r.keys, r.targets, r.size, device, r.o.get('body_only'), r.checked, r.shown))
    # the comparison
    before_audit, after_audit = read(run / 'audit.json'), read(out / 'audit.json')
    with np.load(run / 'rows.npz', allow_pickle=False) as z:
        rows_before = dict(z)
    with np.load(out / 'rows.npz', allow_pickle=False) as z:
        rows_after = dict(z)
    uv = dict(before=keypoints_uv(clip, old_motion['joints_camera']), after=keypoints_uv(clip, composed['joints']),
              alone=keypoints_uv(clip, r.alone['joints']) if r.alone is not None else None)
    with np.load(out / 'motion.npz', allow_pickle=False) as z:
        new_scene = boards.Scene(clip, body, dict(z))
    old_scene = boards.Scene(clip, body, old_motion)
    for i, entry in enumerate(report):
        e = entry['edit']
        a, b = e['frames']
        parts = {}
        skip = unmeasured(clip, e)
        for m in e['move']:
            names = SHOWN[m]
            was, now = (errors(clip, old_motion['joints_camera'], names, settings['score'], skip),
                        errors(clip, composed['joints'], names, settings['score'], skip))
            alone = errors(clip, r.alone['joints'], names, settings['score'], skip) if r.alone is not None else None
            parts[m] = dict(per_keypoint=keypoint_stats(was, now, alone, names, a, b),
                            before=window_stats(was, a, b), after=window_stats(now, a, b),
                            alone=window_stats(alone, a, b) if alone is not None else None)
        if e.get('ignore'):                  # how far the fit now sits from the readings the edit called wrong: shown, not scored
            ids = [COCO.index(k) for k in e['ignore']]
            off = lambda J: np.linalg.norm(keypoints_uv(clip, J)[a:b + 1, ids] - clip.keypoints[a:b + 1, ids], axis=-1)
            entry['ignored'] = {k: dict(before_px=round(float(np.median(off(old_motion['joints_camera'])[:, i])), 1),
                                        after_px=round(float(np.median(off(composed['joints'])[:, i])), 1))
                                for i, k in enumerate(e['ignore'])}
        lo, hi = entry['moving']                         # everything that moved: the window and its margins
        findings = compare_findings(before_audit['findings'], after_audit['findings'], lo, hi)
        contact, worse = compare_contact(rows_before, rows_after, lo, hi, settings)
        entry.update(parts=parts, findings=findings, contact=contact)
        entry['verdict'], entry['because'] = verdict(parts, findings, worse, settings)
        peaks = [p['before']['peak_frame'] for p in parts.values() if p['before']]
        bad = [f['peak'] for f in findings['new']] + [g['peak'] for k in findings['kept'] if k.get('heavier') for g in k['now']]
        bad = [f for f in bad if lo <= f <= hi] + [contact[name]['worse_frames'][0] for name in worse]
        shown = sorted({a, b, *(peaks[:1]), *bad[:3]})
        entry['board'] = board(old_scene, new_scene, clip, e, shown, uv, out / 'boards' / f'local_{i:02d}.jpg')
    record = dict(source=str(run), settings=settings, solve=solved, kept_frames_max_shift_m=round(shift, 6), edits=report,
                  findings_before=len(before_audit['findings']), findings_after=len(after_audit['findings']),
                  next='Open every boards/local_NN.jpg and the audit boards of the frames it moved; record this run only '
                       'where the board shows the moved parts on the image and the contact unchanged (the verdict is a hint)')
    write(out / 'local.json', record)
    summary['local'] = dict(source=str(run), local=str(out / 'local.json'), verdicts=[x['verdict'] for x in report])
    write(out / 'summary.json', summary)
    log(f"local repair: {[x['verdict'] for x in report]}; findings {record['findings_before']} -> {record['findings_after']}")
    return record
