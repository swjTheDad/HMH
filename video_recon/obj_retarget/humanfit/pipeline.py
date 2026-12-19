"""run: hand keys (strong and dense) -> scale -> grips -> track -> fit -> audit -> boards; every result under OUT.
body_only: the person alone (no object) -> its held points, for the object stage.

OUT/summary.json         what an agent reads first: numbers, keys, grips, audit findings, boards
OUT/motion.npz           the SMPL-X motion (rotvec, camera_root_translation, global_scale, betas,
                         expression, joints_camera, vertices_camera, frame_ids, fps)
OUT/keys.json            the hand keys used (AnyHand at keyframes, contact estimates)
OUT/grips.json           the grips (object frame): one per grasp (its keys' best, hold_groups), one per
                         touch key around it, or one for an interval without keys; each with its stops
                         (the frames it holds still) and the skin it holds the object with
OUT/schedule.npz         per frame and hand: finger rows and the grip target (object frame), holding
                         frames tracked between the grips (track.py), and where a grasp's skin stays
OUT/dense/               AnyHand or HaMeR on every source frame's hand (dense.py), cached
OUT/scale.npz, fit.npz   the two passes
OUT/anchors.npz          each holding hand's fingertip anchors on the object, per frame (anchors.py)
OUT/audit.json, OUT/boards/*.jpg
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix

from .body import Body, HANDS, ROTVEC_BASE, WRISTS
from .clip import Clip, GRASP, NEAR, runs
from .fit import Problem, grounded_at_size, options_with, size_search
from .grasp import CONTACT_SAMPLES, Grip
from .dense import DEFAULTS as DENSE, agreement, clean, dense_keys, predict, read_twice
from .hands import from_session as hand_keys
from .objects import Geometry
from .track import Track

DEFAULTS = dict(grid_step_mm=2.5, grid_margin_mm=100., grid_cells=64e6,   # the body's distance grid, in the person's mm
                grid_step=None, grid_margin=None,   # the same in scene units: only when given (a run recorded with them)
                scale={}, fit={}, grip={}, track={}, dense={}, contacts=None, keys=True, depth=None,
                perception=(), fast_dynamics_mode=False, body_only=None, skip_keys=(), parts=None, straps={}, key_hands=None, hand_tracks=None,
                contact_mesh=None,   # what hands touch: a collision proxy of the object's mesh (same frame and units), e.g. its
                                     # convex decomposition; the regions keep the mesh's names
                size_search=True,    # the body-only pass searches the body's size (fit.size_search); run starts from its
                conform=False,       # holding grips seated on the object and closed onto it from the base (conform.py)
                recover=True,        # also fit the frames Human3R did not read where the person is seen (clip.recoverable)
                complete_legs=True,  # no floor the person stands on: the legs nothing shows start standing (clip.standing)
                separation=True,    # exact-mesh, contact-preserving local separation after fitting (separation.py): bones
                                    # through the object or flesh past tolerance, kept only where every contact holds
                camera=None,        # 'at_rest' or 'moving' where the agent decides it; None: by the camera's estimated path
                                    # (units.camera; summary.json clip.camera says which and the drift measured): at rest,
                                    # what stays still or moves smoothly is measured in the camera; moving, in the world
                uncovered_holds='report')   # with hand tracks: frames the semantics say a hand holds that no track covers
                                    # are reported (hold_undeclared: the agent adds a line), not fitted by the old grip
                                    # search; 'grips' lets that search take them, and the summary says it did
# keys: False = the hands from the geometry alone; track: False = grips interpolated between keys, not tracked;
# dense: False = no per-frame hand keys; otherwise dense.py options plus model and runtime; depth: observations
# with another depth map (MoGe scaled onto the scene, such as a scene_depth output) instead of the object session's;
# body_only: the body-only pass's motion.npz, for the audit's check of how far holding pulls the body off the image;
# skip_keys: hand keys (by name) left out, such as one whose AnyHand reading does not match its reference; parts: the
# asset's non-rigid parts (asset_parts.py parts.json; by default the asset's parts/parts.json, False for none); straps:
# strap.HOLD options for hands that hold a strap; key_hands: a keys workbench (keys.py) where an agent looked at each key's
# hand and edited it: those hands are the grips of their keys, and keys marked conflicts are left out


def body_grid(geometry, o, scale_s, device, log=print):
    """The distance grid of the fit's object terms and what it is (objects.Geometry.person_grid): `grid_step_mm` a cell
    and `grid_margin_mm` round the object, in the person's millimetres (scale_s: scene units per metre of the person),
    at most `grid_cells` cells. `grid_step`/`grid_margin` (scene units) are used instead only where the options give
    them: a run recorded before the grid was laid out in the person's units is rebuilt as it was."""
    if o.get('grid_step') is not None:
        margin = o['grid_margin'] if o.get('grid_margin') is not None else o.get('grid_margin_mm', 100.) / 1000 * scale_s
        grid = geometry.body_grid(margin, o['grid_step'], device)
        shape = [int(k) for k in grid.values.shape[2:]]
        info = dict(step_mm=round(o['grid_step'] / scale_s * 1000, 3), margin_mm=round(margin / scale_s * 1000, 1), shape=shape,
                    cells=int(np.prod(shape)), coarsened=False, declared='scene units (grid_step)')
    else:
        grid, info = geometry.person_grid(scale_s, device, o.get('grid_step_mm', 2.5), o.get('grid_margin_mm', 100.),
                                          o.get('grid_cells', 64e6))
    info['scale_s'] = float(scale_s)
    log(f"body grid: {info['step_mm']} mm a cell (person), {info['shape']} = {info['cells'] / 1e6:.1f}M cells"
        + (' (coarsened to fit grid_cells)' if info['coarsened'] else ''))
    return grid, info


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))


def between(times, values, frames):
    """Values (k, ...) at times (k,) -> frames: linear between times, the nearest one beyond them."""
    values = np.asarray(values, float)
    flat = values.reshape(len(values), -1)
    return np.stack([np.interp(frames, times, flat[:, i]) for i in range(flat.shape[1])], -1).reshape(len(frames), *values.shape[1:])


def turning(times, rotations, frames):
    """Rotations (k, 3, 3) at times -> frames: slerp between times, the nearest one beyond them."""
    from scipy.spatial.transform import Rotation, Slerp
    if len(times) == 1:
        return np.repeat(np.asarray(rotations)[:1], len(frames), 0)
    return Slerp(times, Rotation.from_matrix(rotations))(np.clip(frames, times[0], times[-1])).as_matrix()


APERTURE = .35          # on approach and release the fingers open to this share of the grip's flexion
TRACKED_FOLLOW = .6     # the fit's weight on a tracked hand's approach and release (holding frames: 1)
KEY_REACH = 3           # frames on either side of a free hand key whose fingers lean toward it on approach/release
SETTLE = 3              # free frames next to an interval's window whose fingers move between it and the free hand's
# (both, and handtrack_schedule.EDGE, in reference frames of 1/30 s: units.frames gives the clip's)
FINGER_SPEED = 360.     # deg/s a finger joint may turn off the object (approach, release, free): a three-frame release
                        # snapped two clips' left thumbs 28 deg in a frame; past it the hand opens (closes) over more frames
# (a release opens the hand to leave the object; a free hand after it can be more curled than the grip, and the
# fingers snapped 30 degrees there in one frame)


def limited(rows, kept, step_deg, components, rows_of):
    """Finger rows (n, 15, 3) whose joints turn at most step_deg a frame outside the kept frames (on the object, at a key):
    forward from each frame before (a hand opening after it lets go), then backward (one closing before it takes hold).
    Between kept frames too far apart for that, a joint takes the even ramp between them (the change spread over the
    frames between, not left as a jump at one end)."""
    c = components(rows); n = len(c)
    step = np.full(c.shape, np.deg2rad(step_deg))
    ends = np.flatnonzero(kept)
    for a, b in zip(ends[:-1], ends[1:]):
        step[a + 1:b] = np.maximum(step[a + 1:b], np.abs(c[b] - c[a]) / (b - a))
    for order in (range(1, n), range(n - 2, -1, -1)):
        for f in order:
            g = f - 1 if order.step == 1 else f + 1
            if not kept[f]:
                c[f] = c[g] + np.clip(c[f] - c[g], -step[f], step[f])
    return rows_of(c)


def crossfade(windows, rows, position, rotation, weight):
    """Where two windows share frames (a near run between two holding intervals: the hand lets go of one place and
    takes hold of the next with no free frame between, both the earlier window's release and the later one's
    approach), each window keeps its own result and the shared frames go evenly from the earlier one's to the later
    one's: continuous with each hold, as either window alone is. The later window's approach replaced the earlier
    one's release: one clip's right wrist turned 78 degrees in the frame after its grasp; split between them, the
    two ends of the run met 40 degrees apart (neither reaches the free hand at its far end).
    windows: [(first frame, rows, position, rotation, weight)] of one hand, each its window's own result."""
    from scipy.spatial.transform import Rotation, Slerp
    from .handtrack_schedule import blend_rows
    windows = sorted(windows, key=lambda w: w[0])
    for (p0, *p), (q0, *q) in zip(windows[:-1], windows[1:]):
        shared = np.arange(q0, min(p0 + len(p[0]), q0 + len(q[0])))
        for k, f in enumerate(shared):
            u = (k + 1) / (len(shared) + 1)
            c = u * u * (3 - 2 * u)
            i, j = f - p0, f - q0
            rows[f] = blend_rows(p[0][i], q[0][j], c)
            position[f] = (1 - c) * p[1][i] + c * q[1][j]
            rotation[f] = Slerp([0., 1.], Rotation.from_matrix(np.stack([p[2][i], q[2][j]])))(c).as_matrix()
            weight[f] = (1 - c) * p[3][i] + c * q[3][j]


def schedule(clip, body, grips, keys, follow, refine=None, hand_tracks=(), start=None):
    if hand_tracks:
        from .handtrack_schedule import uncovered_clip, coverage, overlay
        legacy = uncovered_clip(clip, hand_tracks)
        covered = coverage(hand_tracks, clip.n)
        free_keys = [k for k in keys if not covered[k['side']][k['frame']]]
        fingers, targets = _grip_schedule(legacy, body, grips, free_keys, follow, refine, start)
        return overlay(clip, fingers, targets, hand_tracks, follow, refine, start)
    return _grip_schedule(clip, body, grips, keys, follow, refine, start)


def _grip_schedule(clip, body, grips, keys, follow, refine=None, start=None):
    """Per frame and hand: finger rows, grip target (object frame) and its weight.

    Holding frames follow their interval's grips: each grip holds still from its first to its last key
    and changes into the next between them; an interval without keys has one grip. Approach and release
    frames next to an interval are the hand at the grip of that end, its fingers opening from the free
    hand to an aperture wider than the grip (APERTURE of its flexion) and closing onto it (the reverse on
    release). Touch frames at the interval's ends (on the object, not grasping) do the closing instead: the
    hand comes with the aperture, then closes into the grip while it touches (needing one digit on the
    object at first, the grip's at the grasp). refine(side, frames, grips, rows, position, rotation, phase), when given, replaces all of
    that for the interval with its approach and release (track.py), and the fit follows it there
    (TRACKED_FOLLOW); without it the fit follows approach/release frames at follow times their progress.
    Free hands take the hand keys that do not hold, linear between them; a relaxed hand without any.
    Two windows that share frames (a release straight into the next approach) go evenly from one to the other there
    (crossfade). Free frames next to a window settle into the free hand: the fingers over SETTLE frames, and with the
    scale pass (start) the wrist target over EDGE frames, from the window's edge onto the start's own motion
    (handtrack_schedule.eased): the fit left a window's end for the image in one frame (a right wrist, 27 degrees).
    A grip with a 'strap' holds a strap (strap.py): its window is not tracked, and its frames are flagged in the
    targets ('strap'): the fit holds the hand to the strap's length there, not to a place on the object.
    A grip that holds still (fit_grips 'still': a grasp's) keeps its skin where it touches the object over its frames:
    there the targets carry its contact skin ('stay_ids', hand vertices), where that touches the object ('stay_points',
    object frame) and 'stay' (1 there), which the track and the fit keep within stay_mm."""
    n, frames = clip.n, np.arange(clip.n)
    fingers, targets = {}, {}
    smooth = lambda u: u * u * (3 - 2 * u)
    from . import units
    from .handtrack_schedule import EDGE as EDGE_REFERENCE
    key_reach, settle, edge_frames = (units.frames(k, clip) for k in (KEY_REACH, SETTLE, EDGE_REFERENCE))   # this clip's frames
    for side in HANDS:
        hand = body.hands[side]
        components = lambda rows: hand.components(torch.as_tensor(np.asarray(rows), dtype=torch.float32, device=body.device)).cpu().numpy()
        turning_rows = lambda c: hand.rotations(torch.as_tensor(c, dtype=torch.float32, device=body.device)).cpu().numpy()
        relaxed = hand.relaxed().cpu().numpy()
        free_keys = [k for k in keys if k['side'] == side and not clip.holding(side)[k['frame']]]
        if free_keys:
            free = between([k['frame'] for k in free_keys], [k['rows'] for k in free_keys], frames)
        else:
            free = np.repeat(relaxed[None], n, 0)
        rows = free.copy()
        position, rotation, weight = np.zeros((n, 3)), np.repeat(np.eye(3)[None], n, 0), np.zeros(n)
        strapped = np.zeros(n, bool)
        digits = np.full(n, np.nan)
        stay, stay_ids, stay_points = np.zeros(n), np.zeros((n, CONTACT_SAMPLES), int), np.zeros((n, CONTACT_SAMPLES, 3))
        windows = []
        mine = [g for g in grips if g['side'] == side]
        holds = sorted({tuple(g['holding']) for g in mine})
        near = runs(np.isin(clip.hands[side], NEAR) & clip.valid)
        results = []
        for a, b in holds:
            group = sorted((g for g in mine if tuple(g['holding']) == (a, b)), key=lambda g: g['span'][0])
            span = np.arange(a, b + 1)
            states = clip.hands[side][a:b + 1]
            grasping = np.flatnonzero(np.isin(states, GRASP))
            lead, trail = (int(grasping[0]), int(len(states) - 1 - grasping[-1])) if len(grasping) else (0, 0)
            # each grip holds still from its first to its last key ('stops'); it changes into the next between them. A key
            # on touch frames (the hand on the object, not grasping it) is the hand there: the grasp's grip holds to the
            # grasp's edge and changes into the key's on the touch frames (the touch frames took the last
            # grasping frame's hand, the reviewed touch key with them, and the track then anchored that)
            touching = lambda g: len(grasping) > 0 and (g['span'][1] < a + lead or g['span'][0] > b - trail)
            for i, g in enumerate(group):
                stops = set(g['span'])
                if not touching(g) and i + 1 < len(group) and touching(group[i + 1]) and group[i + 1]['span'][0] > b - trail:
                    stops.add(b - trail)
                if not touching(g) and i > 0 and touching(group[i - 1]) and group[i - 1]['span'][1] < a + lead:
                    stops.add(a + lead)
                g['stops'] = sorted(stops)
            times = [float(t) for g in group for t in g['stops']]
            held = [g for g in group for _ in g['stops']]
            rows[span] = between(times, [g['fingers'] for g in held], span)
            position[span] = between(times, [g['position'] for g in held], span)
            rotation[span] = turning(times, np.stack([g['rotation'] for g in held]), span)
            # touch frames at either end of the interval (the hand on the object, not yet or no longer grasping it): the
            # fingers close from the aperture into the grip by the first grasping frame (open after the last), and the
            # digits it needs touching grow from one to the grip's
            # approach and release next to the interval: at the grip of that end, the fingers opening from the free hand
            # to the aperture, and closing onto the grip unless touch frames do (the reverse on release)
            before = next(((x, y) for x, y in near if y == a - 1), None)
            after = next(((x, y) for x, y in near if x == b + 1), None)
            lo, hi = before[0] if before else a, after[1] if after else b
            window = np.arange(lo, hi + 1)
            approach, release, closing = np.zeros(len(window)), np.zeros(len(window)), np.zeros(len(window))
            if before:
                approach[:a - lo] = (np.arange(lo, a) - lo + 1) / (a - lo + 1)
            if after:
                release[b + 1 - lo:] = (hi - np.arange(b + 1, hi + 1) + 1) / (hi - b + 1)
            for edge, end, progress, touch in ((a + lead, a, approach, np.arange(a, a + lead)),
                                               (b - trail, b, release, np.arange(b - trail + 1, b + 1))):
                grip = components(rows[edge]); open_hand = grip.copy(); open_hand[:, 0] *= APERTURE
                keyed = any(touching(g) and touch[0] <= g['span'][0] <= touch[-1] for g in group) if len(touch) else False
                for k, f in enumerate(touch):
                    u = (k + 1) / (len(touch) + 1) if edge == a + lead else (len(touch) - k) / (len(touch) + 1)
                    closing[f - lo] = u
                    if not keyed:                              # with a key there, the grips above change into it
                        position[f], rotation[f] = position[edge], rotation[edge]
                        rows[f] = turning_rows((1 - smooth(u)) * open_hand + smooth(u) * grip)
                reached = components(rows[end]) if keyed else open_hand    # the hand at the interval's end
                for i in np.flatnonzero(progress > 0):
                    f, u = window[i], progress[i]
                    position[f], rotation[f] = position[end], rotation[end]
                    if len(touch):                             # it reaches the object with the aperture (or the touch key)
                        c = (1 - smooth(u)) * components(free[f]) + smooth(u) * reached
                    else:
                        c = ((1 - smooth(u / .5)) * components(free[f]) + smooth(u / .5) * open_hand if u < .5 else
                             (1 - smooth((u - .5) / .5)) * open_hand + smooth((u - .5) / .5) * grip)
                    for key in free_keys:                      # a key seen there wins over the aperture
                        w = max(0., 1 - abs(f - key['frame']) / (key_reach + 1))
                        c = (1 - w) * c + w * components(key['rows'])
                    rows[f] = turning_rows(c)
                    # a tracked window is followed evenly to its end, which the track turns to the free hand (track.py
                    # approach); eased off toward the end, the fit left the track's path round the pole and closed the
                    # hand on it (the pole 11 mm into the flesh, fingers through it)
                    weight[f] = TRACKED_FOLLOW if refine is not None else follow * u
            hold = (window >= a) & (window <= b)
            covered = np.zeros(len(window), bool)
            for g in group:
                covered |= (window >= g['stops'][0]) & (window <= g['stops'][-1])
            first, last = min(g['stops'][0] for g in group), max(g['stops'][-1] for g in group)
            regrip = hold & ~covered & (window > first) & (window < last)
            for f in span:                                     # digits needed: the nearest grip's (both, in a regrip)
                gaps = [0 if g['stops'][0] <= f <= g['stops'][-1] else min(abs(f - g['stops'][0]), abs(f - g['stops'][-1])) for g in group]
                digits[f] = min(g.get('min_digits', 3) for g, gap in zip(group, gaps) if gap == min(gaps) or regrip[f - lo])
                if closing[f - lo] > 0:
                    digits[f] = 1 + np.floor((digits[f] - 1) * closing[f - lo])
            for g in group:                                    # a grasp holds still: its skin stays where it touches
                if g.get('still') and len(g.get('contact_ids', ())):
                    still = np.arange(max(g['still'][0], a), min(g['still'][1], b) + 1)
                    stay[still] = 1.
                    stay_ids[still] = np.resize(np.asarray(g['contact_ids'], int), CONTACT_SAMPLES)
                    stay_points[still] = np.resize(np.asarray(g['contact_points'], float), (CONTACT_SAMPLES, 3))
            if group[0].get('strap'):                          # a strap conforms to the hand: no place on the object
                strapped[window] = True
            elif refine is not None:
                phase = dict(hold=hold, approach=approach, release=release, regrip=regrip, digits=digits[window], closing=closing,
                             stay=stay[window], stay_ids=stay_ids[window], stay_points=stay_points[window])
                rows[window], position[window], rotation[window] = refine(side, window, group, rows[window], position[window],
                                                                          rotation[window], phase)
            weight[span] = 1.
            windows.append((lo, hi))
            results.append((lo, rows[window].copy(), position[window].copy(), rotation[window].copy(), weight[window].copy()))
        crossfade(results, rows, position, rotation, weight)
        inside = np.zeros(n, bool)
        for lo, hi in windows:
            inside[lo:hi + 1] = True
        for lo, hi in windows:                                 # the free frames next to it settle into the free hand
            for k in range(1, settle + 1):
                w = 1 - k / (settle + 1)
                for f, edge in ((lo - k, lo), (hi + k, hi)):
                    if 0 <= f < n and not inside[f]:
                        rows[f] = w * rows[edge] + (1 - w) * free[f]
        if start is not None and 'wrists' in start:            # and the wrist eases into the free hand
            from .handtrack_schedule import eased
            g = dict(position=position, rotation=rotation, weight=weight)
            for lo, hi in windows:
                for edge, step in ((lo, -1), (hi, 1)):
                    if strapped[edge]:
                        continue
                    for k in range(1, edge_frames + 1):
                        f = edge + step * k
                        if not 0 <= f < n or inside[f] or not clip.valid[f] or clip.hands[side][f] != 'free':
                            break
                        u = 1 - k / (edge_frames + 1)
                        position[f], rotation[f] = eased(clip, g, start, side, f, edge, u * u * (3 - 2 * u))
                        weight[f] = max(weight[f], weight[edge] * u)
        kept = clip.holding(side).copy()                       # on the object, and seen at a key: as they are
        kept[[k['frame'] for k in keys if k['side'] == side]] = True
        fingers[side] = limited(rows, kept, FINGER_SPEED / units.fps_of(clip), components, turning_rows)
        targets[side] = dict(position=position, rotation=rotation, weight=weight, digits=digits, strap=strapped,
                             stay=stay, stay_ids=stay_ids, stay_points=stay_points)
    return fingers, targets


def grasps(clip, side, interval):
    """The runs (first, last) of frames in which a holding interval's hand grasps the object holding still: its
    grasping frames apart from those the semantics mark 'slide' (the hand moving along the object as it holds it); the
    whole interval for one the hand only touches (a push)."""
    a, b = interval
    states = clip.hands[side][a:b + 1]
    if not np.isin(states, GRASP).any():
        return [(a, b)]
    return [(a + x, a + y) for x, y in runs(np.isin(states, GRASP) & (states != 'slide'))]


def hold_groups(clip, side, interval, keys, tolerance_deg, anchors, slide_tol):
    """The keys of one holding interval and hand in groups, a grip each, with the frames over which each holds still
    on the object (None: it does not). A grasp holds still (grasps): the keys of one are one group, as the hand does
    not move on the object while it grasps it, and their differences come from the reconstruction (a key placed off
    along the line of sight, the object's pose there): one clip's two grasp keys sat 12 cm apart on the box, 99% of it
    along the camera ray, while the hand never left the box's top; grouped by their differences they made a regrip the
    hand slid through. Keys on the frames between grasps (marked slide), before the first or after the last (touch
    frames: the fingers closing into the grasp, opening out of it) are grouped as they agree (regrips), and the hand is
    carried between the grips there."""
    out, cursor = [], interval[0]
    by_frame = sorted(keys, key=lambda k: k['frame'])
    for lo, hi in grasps(clip, side, interval):
        out += [(g, None) for g in regrips(clip, [k for k in by_frame if cursor <= k['frame'] < lo], tolerance_deg, anchors, slide_tol)]
        held = [k for k in by_frame if lo <= k['frame'] <= hi]
        if held:
            out.append((held, (lo, hi)))
        cursor = hi + 1
    return out + [(g, None) for g in regrips(clip, [k for k in by_frame if k['frame'] >= cursor], tolerance_deg, anchors, slide_tol)]


def regrips(clip, keys, tolerance_deg, anchors=None, slide=np.inf):
    """Consecutive keys of one holding interval and hand, grouped into grips: a key joins the current group when its
    turn on the object is within tolerance_deg of the group's mean turn and its palm lands within `slide` (scene units)
    of the group's first key's (anchors: key name -> where its palm lands on the object). A hand that holds does not
    turn or move on the object, and the keys' own errors are about this large; else the key starts a new group (a
    regrip, or the hand slid along the object: one clip's right hand moved 40 cm along the box between two keys)."""
    from scipy.spatial.transform import Rotation
    groups, turns = [], []
    for k in sorted(keys, key=lambda k: k['frame']):
        on_object = Rotation.from_matrix(clip.object_pose[k['frame']][:3, :3].T @ k['rotation'])
        moved = anchors is not None and groups and np.linalg.norm(anchors[k['name']] - anchors[groups[-1][0]['name']]) > slide
        if groups and not moved and np.degrees((Rotation.concatenate(turns[-1]).mean().inv() * on_object).magnitude()) <= tolerance_deg:
            groups[-1].append(k); turns[-1].append(on_object)
        else:
            groups.append([k]); turns.append([on_object])
    return groups


def fit_grips(clip, body, geometry, keys, size, start_joints, options, log=print, skip=()):
    """Per holding interval and hand: a grip per group of its keys (hold_groups: one per grasp, the others as they
    agree), or one grip for the interval. Each grip covers the frames from halfway to the previous group to halfway to
    the next and holds still over its own keys' frames ('span'); a grasp's grip, or the only one of an interval that
    does not slide, holds still on the object over the grasp's frames ('still': its skin stays where it touches the
    object, schedule). Keys the hand cannot hold the object as they read are checked against the grip without them
    (KEY_CHECK): set aside (and the interval fitted again without them) or kept and shown. skip: intervals (side,
    start, end) held another way (a strap, strap.py). Returns (grips, checked): checked lists those keys with the two
    grips and the decision."""
    grips, checked = [], []
    for side in HANDS:
        for interval in clip.segments(side):
            here = dict(options or {})
            if not np.isin(clip.hands[side][interval[0]:interval[1] + 1], GRASP).any():   # touch only (a push, a tap):
                here['min_digits'] = 1                                                   # on the object, not grasping it
            if (side, *interval) in skip:
                continue
            aside = []
            while True:
                inside = [k for k in keys if k['side'] == side and interval[0] <= k['frame'] <= interval[1]
                          and k['name'] not in {a['name'] for a in aside}]
                found, seen = interval_grips(clip, body, geometry, side, interval, inside, size, start_joints, here, log)
                new = [c for c in seen if c['decision'] == 'set aside']
                aside += new
                if not new:
                    break
            grips += found
            checked += aside + [c for c in seen if c['decision'] == 'kept']
    return grips, checked


def interval_grips(clip, body, geometry, side, interval, inside, size, start_joints, here, log=print):
    """The grips of one holding interval and hand from its keys `inside`, and the keys checked (KEY_CHECK)."""
    from .grasp import DEFAULTS as GRIP, key_anchor
    hand, key_deg = body.hands[side], dict(GRIP, **here)['key_deg']
    grip_of = lambda part, group: Grip(clip, body, geometry, side, part, body.scale * size, start_joints, group, here).run(log=log)

    def check(grip, group, part):
        if decided(grip):                                              # its hold's grip was decided on the bench
            return []
        faults = unsound(grip, group, hand) if group else {}
        if not faults:
            return []
        alone = grip_of(part, [])
        still, worse = unsound(alone, [], hand), alone['metrics']['wrist_px'] - grip['metrics']['wrist_px']
        decision = decide(faults, still, worse)
        log(f"grip {side} {part} keys {','.join(k['name'] for k in group)}: {'; '.join(faults.values())}; without them "
            f"{'; '.join(still.values()) or 'sound'}, wrist {worse:+.1f} px: {decision or 'no better'}")
        if decision is None:
            return []
        turn = np.degrees(np.arccos(np.clip((np.trace(np.asarray(grip['rotation']).T @ np.asarray(alone['rotation'])) - 1) / 2, -1, 1)))
        shown = lambda g: dict(rotation=g['rotation'], position=g['position'], fingers=g['fingers'], metrics=g['metrics'])
        return [dict(name=k['name'], side=side, frame=int(k['frame']), part=list(part), why=list(faults.values()), decision=decision,
                     turn_deg=round(float(turn), 1), keyed=shown(grip), alone=shown(alone)) for k in group]

    phases = decided_phases(here.get('key_hands'), side, interval)
    if side in getattr(clip, 'handtrack_coverage', {}) and clip.handtrack_coverage[side].any():
        a, b = interval
        phases = [(max(a, lo), min(b, hi)) for lo, hi in phases if lo <= b and hi >= a]
    if phases:                     # an agent's phases (holds.py): each holds still over its frames, the hand carried between
        cuts = [interval[0]] + [(x[1] + y[0]) // 2 + 1 for x, y in zip(phases, phases[1:])] + [interval[1] + 1]
        grips = []
        for (lo, hi), part in zip(phases, zip(cuts[:-1], [c - 1 for c in cuts[1:]])):
            grip = grip_of(part, [])
            grip.update(still=[lo, hi], holding=list(interval), span=[lo, hi])
            log(f"grip {side} {part} phase f{lo}-{hi}: {grip['metrics']}")
            grips.append(grip)
        return grips, []
    anchors = {k['name']: key_anchor(clip, geometry, k, start_joints) for k in inside}
    grouped = hold_groups(clip, side, interval, inside, key_deg, anchors, dict(GRIP, **here)['slide_cm'] / 100 * body.scale * size)
    groups = [g for g, _ in grouped]
    held = grasps(clip, side, interval)                               # without keys: one grip, still unless it slides
    stills = [w for _, w in grouped] or [(held[0][0], held[-1][1]) if len(held) == 1 else None]
    spans = [(g[0]['frame'], g[-1]['frame']) for g in groups]
    cuts = [interval[0]] + [(spans[i][1] + spans[i + 1][0]) // 2 + 1 for i in range(len(spans) - 1)] + [interval[1] + 1]
    parts = [(cuts[i], cuts[i + 1] - 1) for i in range(len(groups))] if groups else [tuple(interval)]
    grips, checked = [], []
    for part, group, span, still in zip(parts, groups or [[]], spans or [None], stills):
        grip = grip_of(part, group)
        if still:                                                      # its skin stays where it touches (schedule)
            grip['still'] = [int(still[0]), int(still[1])]
        missed = misses(grip, group, hand, key_deg) if not (still or decided(grip)) else []   # a grasp is one grip
        if missed:                                     # one grip may not serve these keys: try each its own
            keys_cut = [k['frame'] for k in group]
            inner = [part[0]] + [(x + y) // 2 + 1 for x, y in zip(keys_cut, keys_cut[1:])] + [part[1] + 1]
            singles = []
            for j, k in enumerate(group):
                single = grip_of((inner[j], inner[j + 1] - 1), [k])
                single.update(holding=list(interval), span=[k['frame'], k['frame']])
                singles.append(single)
            shared = dict(zip((k['name'] for k in group), service(grip, group, hand)))
            gains = [(k['name'], shared[k['name']][0] - own[0], shared[k['name']][1] - own[1])
                     for k, single in zip(group, singles) if k['name'] in {m['name'] for m in missed}
                     for own in service(single, [k], hand)]
            worth = [g for g in gains if g[2] >= SPLIT_GAIN['digit_deg'] or g[1] >= SPLIT_GAIN['turn_deg']]
            log(f"grip {side} {part}: one grip misses {[k['name'] for k in missed]}; a key's own grip gains "
                f"{[(n, round(t), round(d)) for n, t, d in gains]} (turn, digit deg): {'a grip per key' if worth else 'kept together'}")
            if worth:
                for j, (k, single) in enumerate(zip(group, singles)):
                    log(f"grip {side} {(inner[j], inner[j + 1] - 1)} keys {k['name']}: {single['metrics']}")
                    checked += check(single, [k], (inner[j], inner[j + 1] - 1))
                grips.extend(singles)
                continue
        checked += check(grip, group, part)
        middle = (interval[0] + interval[1]) / 2
        grip.update(holding=list(interval), span=list(span) if span else [middle, middle])
        log(f"grip {side} {part}{' keys ' + ','.join(k['name'] for k in group) if group else ''}: {grip['metrics']}")
        grips.append(grip)
    return grips, checked


def decided(grip):
    """Whether a grip comes from its hold's decision on the keys bench (holds.py): not checked or split again."""
    return str(grip['metrics'].get('start') or '').startswith('hold ')


def bench_holds(bench, side):
    """The frames [(first, last), ...] of this hand's holds whose grip was chosen on the keys bench (holds.py holds.json:
    a hold with a choice, the agent's or the bench's default the agent passed on with key_hands): declared contacts."""
    if not bench or not (Path(bench) / 'holds.json').is_file():
        return []
    return [tuple(h['frames']) for h in json.loads((Path(bench) / 'holds.json').read_text())['holds']
            if h['side'] == side and h.get('choice')]


def decided_phases(bench, side, interval):
    """The phases an agent decided for this hand's holds within a holding interval on the keys bench (holds.py
    choose: a hold whose hand turns or shifts on the object while its contact stays): [(first, last), ...] in order."""
    if not bench or not (Path(bench) / 'holds.json').is_file():
        return []
    a, b = interval
    rows = json.loads((Path(bench) / 'holds.json').read_text())['holds']
    return sorted(tuple(p['frames']) for h in rows if h['side'] == side and h.get('phases') and h['frames'][0] <= b and h['frames'][1] >= a
                  for p in h['phases'])


KEY_CHECK = dict(odd_deg=120., odd_key_deg=40., digit_deg=60., wrist_px=5., contact_mm=10.)
# A key the hand cannot hold the object as it reads, checked against the same part held without it. The faults are
# four. Its grip may have a finger curled unlike both neighbours beyond what the key shows (the audit's odd finger).
# It may touch the surface with too few digits: a keyed grip holds with the digits its evidence brings to the surface
# (grasp.py), so for it this is a hand touching nothing. The digits the agent saw touching may stay contact_mm off the
# surface. Or a digit may stay digit_deg off the key's curl. When the grip without the key has none of these and puts
# the wrist at most wrist_px further from its keypoint, the key is set aside for any of the first three. A hand is not
# left in a shape the audit rejects, or off the object, for a reading that the object contradicts. AnyHand reads a
# fist round a pole with the knuckles on the middle joints (whose grip ran the pole along
# the fingers), and the original WiLoR reads such fists the same. For a curl alone it is kept and shown:
# AnyHand's curls are noisy, and a right key the fit stops following can let the arm twist off the image (2.1 -> 3.0 px). The audit shows both kinds with the two grips, for the agent to judge.


def decide(faults, alone, worse_px):
    """What becomes of keys whose grip has `faults` (unsound), given the grip without them (its faults, how many
    pixels further its wrist is from its keypoint): None (no better without them: the audit reports them as usual),
    'set aside' (the hand would be left odd, holding with too few digits or off the object where the agent saw it
    touch) or 'kept' (a curl it does not take)."""
    if not faults or alone or worse_px > KEY_CHECK['wrist_px']:
        return None
    return 'set aside' if {'odd', 'digits', 'contact'} & set(faults) else 'kept'


def grip_odd(grip, hand):
    """A grip's odd finger in degrees: the audit's measure of a finger curled unlike both neighbours."""
    from .audit import hand_shape
    from .hands import openpose_of_skin
    with torch.no_grad():
        _, joints = hand.skin(torch.as_tensor(np.asarray(grip['fingers']), dtype=torch.float32, device=hand.device)[None])
    return hand_shape(joints[0].cpu().numpy()[openpose_of_skin()])[1]


def unsound(grip, group, hand):
    """Why a grip does not hold the object as its keys read the hand ({} when it does): {'odd', 'digits', 'contact',
    'curl'}."""
    from .audit import hand_shape
    faults = {}
    odd = grip_odd(grip, hand)
    shown = max((hand_shape(np.asarray(k['joints']))[1] for k in group), default=0.)
    if odd > KEY_CHECK['odd_deg'] and odd - shown > KEY_CHECK['odd_key_deg']:
        faults['odd'] = f'a finger curled unlike its neighbours ({odd:.0f} deg)'
    if grip['metrics']['digits'] < max(grip['min_digits'], 1):
        faults['digits'] = f"{grip['metrics']['digits']} digits on the surface (needs {max(grip['min_digits'], 1)})"
    if grip['metrics'].get('contact_gap_mm', 0.) > KEY_CHECK['contact_mm']:
        faults['contact'] = f"the digits seen touching stay {grip['metrics']['contact_gap_mm']:.0f} mm off the surface"
    gap = max((g for _, g in service(grip, group, hand)), default=0.) if group else 0.
    if gap > KEY_CHECK['digit_deg']:
        faults['curl'] = f"a digit {gap:.0f} deg off the key's curl"
    return faults


def service(grip, group, hand):
    """How a grip serves each of its keys: (turn from the key, the largest gap of a digit's curl, the sum of its
    flexion), in degrees."""
    from .body import DIGITS, digit_joint
    as_tensor = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=hand.device)
    curl = lambda rows: hand.components(as_tensor(rows))[[[digit_joint(d, k) for k in range(3)] for d in DIGITS], 0].sum(-1)
    mine = curl(grip['fingers'])
    return [(float(turn), float(torch.rad2deg((curl(k['rows']) - mine).abs().max())))
            for k, turn in zip(group, grip['metrics']['key_turn_deg'])]


def misses(grip, group, hand, turn_deg, digit_deg=60.):
    """Keys of a group that its one grip does not serve: turned beyond turn_deg from it, or a digit whose curl (the sum of
    its flexion) differs by more than digit_deg."""
    if len(group) < 2:
        return []
    return [k for k, (turn, gap) in zip(group, service(grip, group, hand)) if turn > turn_deg or gap > digit_deg]


SPLIT_GAIN = dict(digit_deg=30., turn_deg=10.)
# A group is split into a grip per key only where a key's own grip serves it this much better than the shared one (its
# worst digit, or its turn): AnyHand's finger curls are noisy, and a split that gains little only adds regrips (one
# right hand lost its contacts in two needless regrips when one digit crossed the 60 degree line by 2).


HELD = dict(gap_cm=3., sigma_cm=6.)
# The held point of a hand: the middle of its palmar surfaces (palm and finger pads), which sits inside a grasp. The
# object's surface passes within about gap_cm of it; sigma_cm is the body-only pass's uncertainty there (mostly along
# the camera ray: an arm can swing in depth with the same image).


def weak_keys(clip, out, keys, options, log=print):
    """Per-frame hand readings, cleaned, and how they agree with the strong keys."""
    if options is False:
        return [], None
    options = dict(options or {})
    model = options.pop('model', 'anyhand')
    runtime = options.pop('runtime', None)
    reuse = options.pop('reuse', None)
    raw = dense_keys(clip, predict(clip, out, runtime=runtime, options=options, log=log, model=model, reuse=reuse,
                                   shared=getattr(clip, 'shared', None)))
    dense = clean(raw, options)
    rows = agreement(raw, keys)
    o = dict(DENSE, **options)
    twice = read_twice(raw, o['same_hand'], o['same_box'])                 # one hand read as both: left out, said here
    report = dict(model=model, keys=len(dense), dropped=len(raw) - len(dense), read_twice=twice, agreement=rows,
                  median=dict(turn_deg=float(np.median([r['turn_deg'] for r in rows])), keypoint_px=float(np.median([r['keypoint_px'] for r in rows])))
                  if rows else None)
    log(f"dense: {len(dense)} keys ({len(raw) - len(dense)} dropped, {len(twice)} frames one hand read as both); "
        f"against the strong keys: {report['median']}")
    return dense, report


def body_only(out, session, depth=None, options=None, device='cuda', log=print):
    """The person alone (no object): one size, the image, the floor, the depth map and the hand keys. Its holding
    hands are independent evidence of where the object is held (hands.npz, for the object stage)."""
    o = dict(DEFAULTS, held=HELD, **(options or {}))
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    clip = Clip.from_session(session, None, out, depth, recover=o['recover'], complete_legs=o['complete_legs'], camera=o['camera'])
    if o['perception']:
        from ..adapters.perception import apply
        apply(clip, o['perception'])
    body = Body(clip, device)
    keys = [k for k in hand_keys(session, clip, o['contacts']) if k['name'] not in o['skip_keys']] if o['keys'] else []
    dense, dense_report = weak_keys(clip, out, keys, o['dense'], log)
    frames = np.arange(clip.n)
    fingers = {}
    for side in HANDS:                        # fingers from the keys of that hand, linear between them
        mine = [k for k in keys if k['side'] == side]
        fingers[side] = (between([k['frame'] for k in mine], [k['rows'] for k in mine], frames) if mine
                         else np.repeat(body.hands[side].relaxed().cpu().numpy()[None], clip.n, 0))
    def at(size, extra=None):
        t_start = grounded_at_size(clip, body, clip.rotvec, clip.root_translation, size)
        return Problem(clip, body, None, fingers, 'body', start=dict(rotvec=clip.rotvec, translation=t_start, size=size),
                       options=dict(o['scale'], **(extra or {})), keys=keys + dense)
    size, searched = size_search(at, log=log) if o['size_search'] else (1., None)
    problem = at(size, {'fit_shape': o['scale'].get('fit_shape', True)})
    report = dict(clip=clip.summary(), options=o, dense=dense_report, size_search=searched, terms=problem.solve(log=log))
    result = problem.result()
    if 'betas' in result:
        clip.betas = result['betas']
        body = Body(clip, device)
    np.savez_compressed(out / 'body.npz', **{k: v for k, v in result.items() if k != 'vertices'})
    from .export import motion
    motion(out / 'motion.npz', clip, body, result)
    s = body.scale * result['size']
    held = {}
    for side in HANDS:
        hand = body.hands[side]
        palmar = hand.vertices[np.concatenate([ids.cpu().numpy() for ids in hand.region_ids])]
        point = result['vertices'][:, palmar].mean(1)                              # camera
        world = np.einsum('nij,nj->ni', clip.c2w[:, :3, :3], point) + clip.c2w[:, :3, 3]
        held.update({f'{side}_point_camera': point, f'{side}_point_world': world, f'{side}_holding': clip.holding(side),
                     f'{side}_support': clip.keypoint_scores[:, 9 if side == 'left' else 10]})
    np.savez_compressed(out / 'hands.npz', frames=frames, scale=s, gap=o['held']['gap_cm'] / 100 * s,
                        sigma=o['held']['sigma_cm'] / 100 * s, **held)
    # the same, as the object stage's held points (a solve request's held_points): every frame a hand grasps or lies on
    # the object, weighted by how well the wrist is seen. Not a touch: its palm can be a finger's length off the surface,
    # and the held term would pull the object to it
    points = [(f, held[f'{side}_point_world'][f], held[f'{side}_support'][f]) for side in HANDS
              for f in np.flatnonzero(clip.grasping(side) & (held[f'{side}_support'] >= .3))]
    np.savez_compressed(out / 'held_points.npz', frame=np.array([q[0] for q in points], int), point_world=np.array([q[1] for q in points]),
                        gap=np.full(len(points), o['held']['gap_cm'] / 100 * s), sigma=np.full(len(points), o['held']['sigma_cm'] / 100 * s),
                        weight=np.array([q[2] for q in points]))
    from . import boards
    with np.load(out / 'motion.npz', allow_pickle=False) as z:
        scene = boards.Scene(clip, body, dict(z))
    from .audit import silhouettes, keypoint_px
    mask = silhouettes(result['vertices'], body.faces, clip.K, clip.size, device)
    rows = dict(keypoint_px=keypoint_px(clip, result['joints']), iou=(mask & clip.people).sum((1, 2)) / np.maximum((mask | clip.people).sum((1, 2)), 1))
    report.update(size=result['size'], keypoint_px=round(float(np.nanmedian(rows['keypoint_px'])), 3), iou=round(float(np.median(rows['iou'])), 3),
                  hands=str(out / 'hands.npz'), held_points=str(out / 'held_points.npz'), boards=[boards.overview(scene, rows, out / 'overview.jpg')],
                  seconds=round(time.time() - started, 1))
    write(out / 'summary.json', report)
    return report


def agent_conflicts(folder):
    """Keys an agent marked on the keys workbench (keys.py) as conflicts: the image and the object disagree beyond an edit."""
    if not folder:
        return []
    states = [json.loads(p.read_text()) for p in Path(folder).glob('*/state.json')]
    return [s['key'] for s in states if (s.get('decision') or {}).get('op') == 'conflict']


def body_only_dense(motion):
    """The dense hand reader options of the person-alone pass whose motion this is (its summary.json), with that pass's
    folder to reuse its readings from: the whole-body fit then reads the same hands with the same model, once."""
    summary = Path(motion).parent / 'summary.json'
    if not summary.is_file():
        return DEFAULTS['dense']
    dense = (json.loads(summary.read_text()).get('options') or {}).get('dense', DEFAULTS['dense'])
    return False if dense is False else dict(dense or {}, reuse=str(Path(motion).parent))


def run(out, session, object_motion, options=None, device='cuda', log=print, *, on_fit=None):
    o = dict(DEFAULTS, **(options or {}))
    if o['fast_dynamics_mode']:
        o['fit']=dict(o['fit'], stop_at_skin_resolution=True)
    if o['body_only'] and 'dense' not in (options or {}):          # unless asked otherwise: the person-alone pass's readings
        o['dense'] = body_only_dense(o['body_only'])
    if o['key_hands']:                                                       # the hands an agent left on the keys workbench
        o['grip'] = dict(o['grip'], key_hands=str(Path(o['key_hands']).resolve()))
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    clip = Clip.from_session(session, object_motion, out, o['depth'], o['parts'], o['contact_mesh'], recover=o['recover'],
                             complete_legs=o['complete_legs'], camera=o['camera'])
    if o['perception']:
        from ..adapters.perception import apply
        apply(clip, o['perception'])
    step = getattr(clip, 'asset_grid_step_mm', None)
    if step and 'grid_step_mm' not in (options or {}) and o.get('grid_step') is None and step < o['grid_step_mm']:
        o['grid_step_mm'] = float(step)        # the asset's openings were checked at this step: a coarser grid blurs them
        log(f'body grid: {step} mm a cell, as the asset\'s openings were carved for (handoff asset.body_grid_step_mm)')
    from .handtrack import load_tracks, regions_for
    from .handtrack_schedule import uncovered_clip, coverage
    hand_tracks = load_tracks(o['hand_tracks'], n=clip.n, object_mesh=clip.sources['mesh'], object_scale=clip.object_scale,
                              object_motion=object_motion, body_only=o['body_only'])
    plan_receipt = next((p for tr in hand_tracks if (p := Path(tr.path).parent / 'handseq_plan.json').is_file()), None)
    if plan_receipt and not o['body_only']:
        raise ValueError('Use the same body_only motion that was used to build the handseq bench')
    from .handtrack import disposition
    if o['track'] is False and any(disposition(tr.meta)[0] == 'refine' for tr in hand_tracks):
        raise ValueError('an initial-guess HandTrack (nothing judged it) requires Track; remove track:false or supply a finished track')
    if o['uncovered_holds'] not in ('report', 'grips'):
        raise ValueError('uncovered_holds is "report" or "grips"')
    legacy_clip = uncovered_clip(clip, hand_tracks) if hand_tracks else clip
    covered = coverage(hand_tracks, clip.n)
    # the hands were written as sequences: a held stretch no line covers has a declared contact only where the agent
    # decided its hold on the keys bench (key_hands, holds.py). Elsewhere the old grip search does not take it over
    # silently: the fit holds the hand to nothing there and the audit reports it (hold_undeclared) for the agent's line
    undeclared, on_bench = {s: [] for s in HANDS}, {s: [] for s in HANDS}
    for s in HANDS if hand_tracks else ():
        benched = bench_holds(o['key_hands'], s)
        for a, b in runs(clip.holding(s) & ~covered[s]):
            if any(x <= b and y >= a for x, y in benched):
                on_bench[s].append([a, b])
            else:
                undeclared[s].append([a, b])
                if o['uncovered_holds'] == 'report':
                    legacy_clip.hands[s][a:b + 1] = 'free'
    if o['body_only']:
        with np.load(o['body_only'], allow_pickle=False) as fitted:
            if 'shape' in fitted:
                clip.betas = fitted['shape'][0].copy()
    body = Body(clip, device)
    geometry = Geometry(*(getattr(clip, 'contact', None) or (clip.object_vertices, clip.object_faces)))
    keys = [k for k in hand_keys(session, clip, o['contacts']) if k['name'] not in list(o['skip_keys']) + agent_conflicts(o['key_hands'])] if o['keys'] else []
    for k in keys:                                       # a reading bent past what a finger does starts no grip (body.within)
        k['rows'] = body.hands[k['side']].within(torch.as_tensor(k['rows'], dtype=torch.float32, device=body.device)).cpu().numpy().astype(float)
    write(out / 'keys.json', dict(contacts=o['contacts'], keys=keys))
    dense, dense_report = weak_keys(clip, out, keys, o['dense'], log)
    from .audit import source_hand_pixels
    np.savez_compressed(out / 'source_hand_pixels.npz', **source_hand_pixels(dense, clip.n))
    report = dict(clip=clip.summary(), options=o, keys=[dict(name=k['name'], confidence=k['confidence'], contact=k['contact'],
                                                             free=k['free'], holding=bool(clip.holding(k['side'])[k['frame']])) for k in keys],
                  dense=dense_report)
    from ..video_task.contract import bound
    report['object_binding'] = bound(object_motion)
    if plan_receipt:
        from ..workflow.io import read
        report['handseq_plan'] = bound(plan_receipt)
        report['handseq_object'] = read(plan_receipt)['object']
    # the person fitted alone: the posture the holding hands may not drag the body far from (fit.py posture), the strap holds
    apart = alone = None
    alone_rotvec, alone_trans = clip.rotvec, clip.root_translation
    size = 1.
    if o['body_only']:
        with np.load(o['body_only'], allow_pickle=False) as z:
            apart = z['joints_camera']
            alone = dict(joints=apart, valid=z['human_valid'] if 'human_valid' in z.files else np.ones(len(apart), bool))
            size = float(z['global_scale']) / clip.scale                    # the size it found (fit.size_search)
            tr_key = 'camera_root_translation' if 'camera_root_translation' in z.files else ('translation' if 'translation' in z.files else None)
            if 'rotvec' in z.files and tr_key is not None:
                rv_b, tr_b = np.asarray(z['rotvec'], float), np.asarray(z[tr_key], float)
                if rv_b.shape == clip.rotvec.shape and tr_b.shape == clip.root_translation.shape:
                    alone_rotvec, alone_trans = rv_b, tr_b
    if hand_tracks:
        fixed_scale = body.scale * size if o['body_only'] else hand_tracks[0].meta['scale_s']
        contact_regions = regions_for(clip, fixed_scale)
        from .handtrack import ContactPlan
        for tr in hand_tracks:
            tr.validate(scale_s=fixed_scale, regions=contact_regions)
            ContactPlan(body.hands[tr.side], contact_regions, tr.meta['contacts'], tr.meta.get('anchors'))
        size = fixed_scale / body.scale
    # 1. scale: one body size, holding hands drawn to the object; from the person alone's size and body pose
    # (without that pass, the search is here)
    relaxed = {s: np.repeat(body.hands[s].relaxed().cpu().numpy()[None], clip.n, 0) for s in HANDS}
    grid, report['grid'] = body_grid(geometry, o, body.scale * size, device, log)     # in the person's millimetres

    def at(start, extra=None):
        t_init = (grounded_at_size(clip, body, alone_rotvec, alone_trans, start)
                  if not hand_tracks and not o['body_only'] else alone_trans)
        return Problem(clip, body, grid, relaxed, 'scale', start=dict(rotvec=alone_rotvec, translation=t_init, size=start),
                       options=dict(o['scale'], **(extra or {})), reference=alone)
    if not hand_tracks and not o['body_only'] and o['size_search']:
        size, report['size_search'] = size_search(at, log=log)
    problem = at(size)
    if hand_tracks:
        problem.log_size.requires_grad_(False)  # the track uses the already established person scale
    report['scale'] = problem.solve(log=log)
    first = problem.result()
    np.savez_compressed(out / 'scale.npz', **{k: v for k, v in first.items() if k != 'vertices'})
    size = first['size']
    if hand_tracks:
        for tr in hand_tracks:
            tr.validate(scale_s=body.scale * size, regions=contact_regions)
        report['hand_tracks'] = []
        for tr in hand_tracks:                       # what the fit does with each (handtrack.disposition), said up front
            action, found = disposition(tr.meta)
            report['hand_tracks'].append(dict(path=tr.path, side=tr.side, solved=tr.meta['solved'], covered=int(tr.arrays['valid'].sum()),
                                              motion_binding=bound(tr.path), metadata_binding=bound(Path(tr.path).with_suffix('.json')),
                                              action=action, **({k: found[k] for k in ('verdict', 'coverage')} if found else {}),
                                              **(dict(failed_frames=len(found['failed_frames'])) if found else {})))
            if action != 'final':
                log(f"hand track {tr.side} {tr.path}: {action}" + (f" ({found['verdict']}, {len(found['failed_frames'])} failing frames, "
                    f"coverage {found['coverage']})" if found else ' (an initial guess: Track solves it)'))
        report['undeclared_holds'] = dict(mode=o['uncovered_holds'], frames=undeclared, decided_on_the_bench=on_bench)
        if any(undeclared.values()):
            log(f"held frames no hand track covers: {report['undeclared_holds']['frames']} "
                + ('(reported, no grip: add lines)' if o['uncovered_holds'] == 'report' else '(the old grip search fits them)'))
    # 2. grips; a hand that carries by a strap hooks it, and the strap runs through the hook (strap.py): no grip
    from . import strap as straps
    held = straps.holds(legacy_clip, apart if o['body_only'] else first['joints'], geometry, body, keys, body.scale * size, o['straps'], log)
    report['straps'] = [dict(side=k[0], interval=[k[1], k[2]], strap=h['strap'].name, length_cm=round(h['strap'].length / (body.scale * size) * 100, 1))
                        for k, h in held.items()]
    grips, checked = fit_grips(legacy_clip, body, geometry, keys, size, first['joints'], o['grip'], log, skip=set(held))
    if o['conform']:                                     # the hands hold: seated on the object, closed onto it (conform.py)
        from .conform import conform_grips
        grips, report['conform'] = conform_grips(clip, body, geometry, grips, size, o['conform'] if isinstance(o['conform'], dict) else None,
                                                 log, first['joints'])
    for (side, a, b), h in held.items():
        grips.append(dict(side=side, interval=[a, b], holding=[a, b], span=[(a + b) / 2] * 2, frames=[], min_digits=3, keys=[],
                          key_frames=[], rotation=np.eye(3), position=np.zeros(3), fingers=h['rows'], strap=h['strap'].name,
                          metrics=dict(strap=h['strap'].name)))
    report['checked_keys'] = [dict(name=c['name'], decision=c['decision'], why=c['why'], turn_deg=c['turn_deg']) for c in checked]
    shown = keys
    aside = {c['name'] for c in checked if c['decision'] == 'set aside'}
    keys = [k for k in keys if k['name'] not in aside]                        # the track and the fit follow them nowhere
    # 3. grips tracked between keys, then the whole person with the holding hands on them, free hands on their keys
    follow = options_with(o['fit'])['follow_weight']
    tracked = []
    with torch.no_grad():                                   # the scale pass's wrists (camera), where approach and release start
        rotvec = torch.as_tensor(first['rotvec'], dtype=torch.float32, device=body.device)
        root = axis_angle_to_matrix(rotvec[:, 0])
        wrists = {side: body.rotation(root, rotvec, WRISTS[side]).cpu().numpy().astype(float) for side in HANDS}
    start_pose = dict(joints=first['joints'], wrists=wrists)

    def refine(side, window, group, rows, position, rotation, phase):
        r, t, R, result = Track(clip, body, geometry, side, window, group, rows, position, rotation, body.scale * size,
                                start_pose, phase, o['track'], dense, keys).run(log)
        tracked.append(result)
        return r, t, R
    fingers, targets = schedule(clip, body, grips, keys, follow, None if o['track'] is False else refine, hand_tracks, start_pose)
    save_schedule(out / 'schedule.npz', fingers, targets)
    write(out / 'grips.json', dict(size=size, grips=grips, checked_keys=checked))     # with the stops the schedule gave them
    report['track'] = tracked
    start = dict(rotvec=first['rotvec'], translation=first['translation'], size=size)
    # a key inside a tracked window was the track's evidence, weighed there against the object: the fit follows the
    # track there instead of pulling the hand to the key again (else 11 mm into a pole)
    seen = lambda k: covered[k['side']][k['frame']] or any(t['side'] == k['side'] and t['span'][0] <= k['frame'] <= t['span'][1] for t in tracked)
    problem = Problem(clip, body, grid, fingers, 'fit', start=start, grips=targets, options=o['fit'],
                      keys=[k for k in keys + dense if not seen(k)], ropes=straps.ropes(held, clip, body.scale * size), reference=alone)
    report['fit'] = problem.solve(log=log)
    final = problem.result()
    if problem.held_pose is not None:
        from ..object_refinement.polish import publish
        from ..object_refinement.storage import arrays_key
        from .clip import object_session
        with np.load(object_motion, allow_pickle=False) as archive:
            parent = dict(archive)
        proposed = problem.held_pose.candidate(parent['poses_camera'])
        spans = problem.held_pose.spans
        affected = [f for a, b in spans for f in range(a, b+1)]
        answer = dict(operation='joint_unsupported_grasp', spans=spans, poses=arrays_key(proposed))
        diagnostic = out / 'joint_fit_diagnostics.npz'
        np.savez_compressed(diagnostic, frame_ids=np.arange(clip.n), joints_camera=final['joints'],
                            rotvec=final['rotvec'], proposed_poses_camera=proposed, global_scale=body.scale * final['size'])
        candidate = publish(object_session(object_motion), parent, proposed, str(object_motion), [answer], affected,
                            lock_outside=True)
        result = dict(object_proposal=candidate, spans=spans, fit=report['fit'],
                      joint_fit_diagnostics=str(diagnostic),
                      next='Review and audit the candidate in the object stage. If adopted, rebuild handseq on the '
                           'registered object trajectory before fitting and auditing the person.')
        write(out / 'object_proposal.json', result)
        return result
    if o['separation']:
        from .separation import repair
        repair_options = dict(audit_contacts=bool(hand_tracks), skin_wrist=bool(hand_tracks))
        if isinstance(o['separation'], dict):
            repair_options.update(o['separation'])
        final, proposals = repair(clip, body, geometry, final, targets, repair_options, log)
        write(out / 'separation.json', proposals)
        report['separation'] = dict(proposals=len(proposals), accepted=sum(bool(p['accepted']) for p in proposals),
                                    path=str(out / 'separation.json'))
    np.savez_compressed(out / 'fit.npz', **{k: v for k, v in final.items() if k != 'vertices'})
    from .export import motion
    motion(out / 'motion.npz', clip, body, final)
    if held:                                  # each strap through the fitted hands, for the audit, boards and delivery
        clip.strap_lines, clip.strap_gaps = straps.lines(clip, body, dict(rotvec=final['rotvec'], joints_camera=final['joints']),
                                                         held, body.scale * size)
        report['parts_motion'] = straps.save(out / 'parts_motion.npz', clip, clip.strap_lines, clip.strap_gaps)
    report['grips'] = [dict(side=g['side'], interval=g['interval'], keys=g['keys'], **g['metrics']) for g in grips]
    if on_fit is not None:
        saved_fit = out / 'fit_checkpoint.json'
        write(saved_fit, report)
        on_fit(out, saved_fit)
    # 4. audit and boards
    report.update(review(out, clip, body, geometry, grips, keys, targets, size, device, o['body_only'], checked, shown))
    report['seconds'] = round(time.time() - started, 1)
    report = verdict_first(report)
    write(out / 'summary.json', report)
    return report


def parts_motion(path):
    """Each strap's centreline per frame, and each hand's gap from the strap it holds, from a run's parts_motion.npz."""
    if not Path(path).is_file():
        return {}, {}
    with np.load(path, allow_pickle=False) as z:
        return ({str(name): z[f'{name}_line'].astype(float) for name in z['straps']},
                {side: z[f'{side}_strap_cm'] for side in HANDS if f'{side}_strap_cm' in z.files})


TARGETS = ('position', 'rotation', 'weight', 'digits', 'strap', 'stay', 'stay_ids', 'stay_points',
           'holding', 'coverage', 'solved', 'confidence_position', 'confidence_rotation',
           'sigma_position_mm', 'sigma_rotation_deg', 'sigma_rows_deg', 'contacts_json', 'contact_active')


def save_schedule(path, fingers, targets):
    np.savez_compressed(path, **{f'{s}_rows': fingers[s] for s in HANDS},
                        **{f'{s}_{k}': targets[s][k] for s in HANDS for k in TARGETS if k in targets[s]})


def load_schedule(path):
    with np.load(path, allow_pickle=False) as z:
        return ({s: z[f'{s}_rows'] for s in HANDS},
                {s: {k: z[f'{s}_{k}'] for k in TARGETS if f'{s}_{k}' in z.files} for s in HANDS})


def review(out, clip, body, geometry, grips, keys, targets, size, device='cuda', body_only=None, checked=(), shown=None):
    """Audit and boards of a finished fit. checked: the keys fit_grips checked against the grip without them (set
    aside or kept), shown on their own board with both grips; shown: all the keys, those set aside among them."""
    from . import anchors, audit, boards
    with np.load(out / 'motion.npz', allow_pickle=False) as z:
        motion = dict(z)
    alone = None
    if body_only:
        with np.load(body_only, allow_pickle=False) as z:
            alone = z['joints_camera']
    pixels = out / 'source_hand_pixels.npz'
    source_hands = None
    if pixels.is_file():
        with np.load(pixels, allow_pickle=False) as evidence:
            source_hands = dict(evidence)
    rows = audit.evaluate(clip, body, geometry, motion, targets, keys, size, clip.depth, device, alone, source_hands)
    held = anchors.grip_anchors(clip, body, geometry, grips, targets, size)    # the contact the robot hand takes
    if any(np.any(targets[s].get('coverage', False)) for s in HANDS):
        from .handtrack_audit import evaluate as track_audit, adapt_tips
        patch_rows, patch_anchors = track_audit(clip, body, motion, targets, body.scale * size)
        rows.update(patch_rows)
        adapt_tips(held, patch_anchors, clip, motion, body.scale * size)
    rows.update(anchors.rows(clip, motion, held, targets, body.scale * size))
    from .hand_feasibility import body_assessment
    feasibility = body_assessment(clip, body, geometry, motion, targets, grips, rows, body.scale * size)
    write(out / 'feasibility.json', feasibility)
    from .handseq.mesh_review import recheck
    mesh_review = recheck(clip, motion, targets, feasibility)
    write(out / 'final_mesh_review.json', mesh_review)
    anchors.save(out / 'anchors.npz', held, clip.object_scale, body)
    from .handtrack_audit import findings as track_findings
    found = audit.findings(rows, clip.valid) + audit.grip_conflicts(grips) + track_findings(clip, targets, mesh_review)
    result = audit.summary(rows, found)
    found = result['findings']                                       # in tier order: the boards are numbered so
    np.savez_compressed(out / 'rows.npz', **{k: np.asarray(v) for k, v in rows.items()})
    (out / 'boards').mkdir(exist_ok=True)
    scene = boards.Scene(clip, body, motion)
    images = [boards.overview(scene, rows, out / 'boards' / 'overview.jpg'),
              boards.hands(scene, grips, keys, rows, out / 'boards' / 'hands.jpg'),
              boards.timeline(rows, found, out / 'boards' / 'timeline.jpg')]
    for old in (out / 'boards').glob('finding_*.jpg'):                  # a re-audit groups its findings anew
        old.unlink()
    marks = {}
    if alone is not None:                       # source keypoints green, the person alone yellow, this fit red
        uv, uv_alone = audit.keypoints_uv(clip, motion['joints_camera']), audit.keypoints_uv(clip, alone)
        marks['pulled'] = lambda f: [(clip.keypoints[f], (0, 200, 0)), (uv_alone[f], (0, 220, 255)), (uv[f], (40, 40, 230))]
    kept = lambda f, side: ("hand; its grip's fingertips magenta",          # where the grip has them, against the hand
                            [(clip.to_camera(f, held[side]['tips'][f][held[side]['weights'][f] > 0]), (255, 0, 255))])
    own = {(g['side'], a['frame']): np.asarray(a['tips'], float) for g in grips for a in (g.get('metrics') or {}).get('key_agree') or []}
    placed = lambda f, side: ("hand; the key's own fingertips magenta",      # where the key put the hand, against the held grip
                              [(clip.to_camera(f, own[(side, f)]), (255, 0, 255))] if (side, f) in own else [])
    images += boards.finding_boards(scene, found, out / 'boards', marks=marks,
                                    hand_marks=dict(contact=kept, grip_conflict=placed), source_hands=source_hands)
    if checked:
        named = {k['name']: k for k in (shown or keys)}
        images.append(boards.key_check(scene, checked, named, body.scale * size, out / 'boards' / 'key_check.jpg'))
        routes = {'set aside': "the hand cannot hold the object as this AnyHand key reads it ({why}) and holds it soundly "
                               "without it, so the fit does not use it. On the board (key_check.jpg): the reading, the grip that "
                               "follows it, the grip without it. A misread (a fist read with its knuckles on the middle joints) "
                               "stays out: keep this as a limitation, or reject the reading in anyhand. A right reading means the "
                               "object's pose there is off: the object stage",
                  'kept': "the hand does not take this AnyHand key's curl on the object ({why}); without the key the grip is "
                          "sound but turned {turn} deg, so the fit keeps following the key. On the board (key_check.jpg): the "
                          "reading, the grip that follows it, the grip without it. If following it runs the object along the "
                          "fingers or the reading is off (knuckles on the middle joints), reject the reading in anyhand and run "
                          "again; else keep this as a limitation"}
        found += [dict(id=f"key_{'set_aside' if c['decision'] == 'set aside' else 'conflict'}:{c['side']}:{c['frame']}",
                       check='key_set_aside' if c['decision'] == 'set aside' else 'key_conflict', side=c['side'],
                       interval=[c['frame'], c['frame']], worst=c['turn_deg'], board=images[-1],
                       tier=audit.tier('key_set_aside'), route=routes[c['decision']].format(why='; '.join(c['why']), turn=c['turn_deg']))
                  for c in checked]
        result = audit.summary(rows, found)
    write(out / 'audit.json', result)
    return dict(audit=dict(status=result['status'], findings=[f['id'] for f in found]), boards=images,
                feasibility=dict(path=str(out / 'feasibility.json'), verdict=feasibility['verdict'], solved=feasibility['solved'],
                                 coverage=feasibility['coverage'], failed_frames=feasibility['failed_frames']),
                final_mesh_review=dict(path=str(out / 'final_mesh_review.json'), verdict=mesh_review['verdict'],
                                       hands={s: row['verdict'] for s, row in mesh_review['hands'].items()}),
                review=review_stamp(out))


REVIEW_FILES = ('feasibility.json', 'final_mesh_review.json', 'anchors.npz', 'rows.npz', 'audit.json')


def review_code():
    """One digest of the code a review's outputs follow from: review() and what restores its inputs (code_closure)."""
    from ..code_closure import identity
    return identity('obj_retarget.humanfit.pipeline:review', 'obj_retarget.humanfit.pipeline:_restore_run')


def review_stamp(out):
    """What the review of the run in `out` was made of besides the run's saved inputs and its handoff.json: the code and
    the motion audited (summary.json review; reuse_review)."""
    import hashlib
    pixels = Path(out) / 'source_hand_pixels.npz'
    return dict(code=review_code(), motion=hashlib.sha256((Path(out) / 'motion.npz').read_bytes()).hexdigest(),
                source_hands=hashlib.sha256(pixels.read_bytes()).hexdigest() if pixels.is_file() else None)


def reuse_review(source, out, summary):
    """The source run's review as the review of `out`, a copy of it whose motion did not change, when it is the review
    `out` would get: made (summary review) of the same motion by the same code, from the same session handoff (both
    handoff.json written by Clip.from_session), with every output still there. Copies the audit, rows, anchors,
    feasibility and the boards summary.json lists, and moves the board paths they name to `out`. None when any of that
    is not known (a run reviewed before stamps, other code, another handoff): review it again."""
    import hashlib
    import shutil
    stamp = summary.get('review') or {}
    boards = [Path(p) for p in summary.get('boards', [])]
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    for folder in (source, out):
        pixels = folder / 'source_hand_pixels.npz'
        if (sha(pixels) if pixels.is_file() else None) != stamp.get('source_hands'):
            return None
    if (not summary.get('audit') or not summary.get('feasibility') or not summary.get('final_mesh_review')
            or stamp.get('code') != review_code()
            or not all((source / name).is_file() for name in REVIEW_FILES + ('handoff.json',))
            or any(p.parent != source / 'boards' or not p.is_file() for p in boards)
            or stamp.get('motion') != sha(out / 'motion.npz') or sha(source / 'handoff.json') != sha(out / 'handoff.json')):
        return None
    (out / 'boards').mkdir(exist_ok=True)
    for name in REVIEW_FILES[:-1]:
        shutil.copyfile(source / name, out / name)
    for p in boards:
        shutil.copyfile(p, out / 'boards' / p.name)
    moved = lambda p: str(out / 'boards' / Path(p).name)
    audit = json.loads((source / 'audit.json').read_text())
    for f in audit.get('findings', []):
        if f.get('board'):
            f['board'] = moved(f['board'])
    write(out / 'audit.json', audit)
    return dict(audit=summary['audit'], boards=[moved(p) for p in boards], review=dict(stamp, reused_from=str(source)),
                feasibility=dict(summary['feasibility'], path=str(out / 'feasibility.json')),
                final_mesh_review=dict(summary['final_mesh_review'], path=str(out / 'final_mesh_review.json')))


def verdict_first(summary):
    """The summary with the hands' three-tier verdict as its first entry: what an agent reads first."""
    return dict(feasibility=summary['feasibility'], **{k: v for k, v in summary.items() if k != 'feasibility'}) \
        if 'feasibility' in summary else summary


def reaudit(out, device='cuda'):
    """Audit and boards again from a finished run (after a code or tolerance change)."""
    out = Path(out)
    summary, clip, body, geometry, saved, grips, keys, targets, checked, shown = _restore_run(out, device)
    summary.update(review(out, clip, body, geometry, grips, keys, targets, saved['size'], device,
                          summary.get('options', {}).get('body_only'), checked, shown))
    summary = verdict_first(summary)
    write(out / 'summary.json', summary)
    return summary


def recorded_camera(summary):
    """How a finished run took its camera, for auditing or repairing it as it was fitted: as its summary says
    (clip.camera); a run from before the camera's path was looked at took it at rest."""
    return 'moving' if ((summary.get('clip') or {}).get('camera') or {}).get('motion') == 'moving' else 'at_rest'


def _restore_run(out, device):
    """Read a saved body's fixed inputs; all derived files belong to ``out``."""
    summary = json.loads((out / 'summary.json').read_text())
    sources = summary['clip']['sources']
    clip = Clip.from_session(sources['session'], sources['object_motion'], out, summary.get('options', {}).get('depth'),
                             sources.get('parts', False), summary.get('options', {}).get('contact_mesh'),
                             summary.get('options', {}).get('recover', False),      # a run before recovery: none
                             summary.get('options', {}).get('complete_legs', False), camera=recorded_camera(summary))
    with np.load(out / 'motion.npz', allow_pickle=False) as motion:
        clip.betas = motion['shape'][0].copy()
    body = Body(clip, device)
    geometry = Geometry(*(getattr(clip, 'contact', None) or (clip.object_vertices, clip.object_faces)))
    clip.strap_lines, clip.strap_gaps = parts_motion(out / 'parts_motion.npz')
    saved = json.loads((out / 'grips.json').read_text())
    array = lambda x: None if x is None else np.asarray(x)
    grips = [dict(g, rotation=np.asarray(g['rotation']), position=np.asarray(g['position']), fingers=np.asarray(g['fingers']))
             for g in saved['grips']]
    shown = [dict(k, **{f: array(k[f]) for f in ('rows', 'rotation', 'keypoints', 'joints', 'image_keypoints')})
             for k in json.loads((out / 'keys.json').read_text())['keys']]
    checked = saved.get('checked_keys', [])
    keys = [k for k in shown if k['name'] not in {c['name'] for c in checked if c['decision'] == 'set aside'}]
    if (out / 'schedule.npz').is_file():
        _, targets = load_schedule(out / 'schedule.npz')
    else:                                                     # runs from before the schedule was saved
        _, targets = schedule(clip, body, grips, keys, options_with(summary['options']['fit'])['follow_weight'])
    return summary, clip, body, geometry, saved, grips, keys, targets, checked, shown


REPAIR_FILES = ('summary.json', 'motion.npz', 'fit.npz', 'keys.json', 'grips.json', 'schedule.npz',
                'keypoints.npz', 'parts_motion.npz', 'source_hand_pixels.npz')


def repair_input_files(source):
    """Saved inputs consumed by a fixed-grip repair, also bound by video_task's operation cache."""
    source = Path(source).resolve()
    if not (source / 'summary.json').is_file():
        raise ValueError('Not a humanfit run: ' + str(source))
    return [source / name for name in REPAIR_FILES if (source / name).is_file()]


def repair_run(source, out, options=None, device='cuda', log=print):
    """Repair fixed-grip hard failures into a new run and perform every audit.

    Contacts, schedule, object, scene and input observations remain unchanged.
    A rejected proposal is retained in separation.json; the original motion is
    its fallback. Existing output files are never overwritten by this command.
    """
    import hashlib
    import shutil
    import sys
    from .separation import repair
    source, out = Path(source).resolve(), Path(out).resolve()
    if out == source or (out.exists() and any(out.iterdir())):
        raise ValueError('repair needs a new, empty output directory')
    said = log

    def log(message):            # each proposal's line with its time, out as it is made (an operation's log is buffered)
        said(f"{time.strftime('%H:%M:%S')} {message}")
        sys.stdout.flush()
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for path in repair_input_files(source):
        shutil.copyfile(path, out / path.name)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    summary, clip, body, geometry, saved, grips, keys, targets, checked, shown = _restore_run(out, device)
    with np.load(out / 'motion.npz', allow_pickle=False) as z:
        motion = dict(z)
    final = dict(rotvec=motion['rotvec'], translation=motion['camera_root_translation'],
                 size=float(motion['global_scale']) / body.scale, vertices=motion['vertices_camera'], joints=motion['joints_camera'])
    o = dict(dict(audit_contacts=True, wrist=True), **(options or {}))
    result, proposals = repair(clip, body, geometry, final, targets, o, log)
    changed = not np.array_equal(result['rotvec'], final['rotvec'])
    if changed:
        motion.update(rotvec=result['rotvec'], vertices_camera=result['vertices'], joints_camera=result['joints'])
        for side, base in ROTVEC_BASE.items():
            motion[side + '_hand_pose'] = result['rotvec'][:, base:base + 15].reshape(clip.n, 45)
        np.savez_compressed(out / 'motion.npz', **motion)
        with np.load(out / 'fit.npz', allow_pickle=False) as z:
            fit = dict(z)
        fit.update({k: v for k, v in result.items() if k in fit})
        np.savez_compressed(out / 'fit.npz', **fit)
    write(out / 'separation.json', proposals)
    summary['repair'] = dict(source=str(source), inputs=hashes, options=o, changed=changed,
                             proposals=len(proposals), accepted=sum(bool(p['accepted']) for p in proposals))
    # nothing taken: the motion, schedule, keys and grips are the source's, so is its review when it is known to be
    reused = None if changed else reuse_review(source, out, summary)
    summary['repair']['review'] = 'the source run\'s (nothing changed)' if reused else 'audited again'
    summary.update(reused or review(out, clip, body, geometry, grips, keys, targets, saved['size'], device,
                                    summary.get('options', {}).get('body_only'), checked, shown))
    summary = verdict_first(summary)
    write(out / 'summary.json', summary)
    return summary
