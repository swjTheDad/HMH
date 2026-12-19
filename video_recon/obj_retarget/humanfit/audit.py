"""Checks of a fitted person from general angles, frame by frame, and the findings they raise.

Per frame (rows): body keypoint error, silhouette IoU against the person mask and the share of the body's outline
outside the person and the object (spill: a body bigger than the person keeps its joints on the keypoints and its IoU
by leaning, so its outline spills round the head, shoulders and back where IoU barely moves), each holding
hand's wrist distance and turn from its grip, the hand's deepest point inside the object,
the digits touching the object (shown), its anchored fingertips kept where its grip has them
(anchors.py, added by the review: the contact the robot hand takes, which the contact finding
judges), a grasp's contact skin from where it touches the object (its grip's, the schedule's
'stay': a grasp holds still on the object), the
wrist's reach from the shoulder, depth against the
observed depth (like with like, on the surfaces the camera sees: the hand against the part of
the object it holds, and that part against the torso, beyond the depth map's own bias for
hands in this clip), foot heights, body points inside the object and the largest joint
acceleration. Each hand's shape: its largest finger bend and an odd
finger (one straight between curled neighbours or the reverse). At the hand keys: the hand's
turn, curl and keypoints against the key's. Whether the contacts hold the object (stability.py):
each holding hand's grasp quality and whether all contacts together can carry the object's weight.
Near the object (holding, approach, release): how deep the object enters the hand's flesh (its
capsules: a thin part or an end the skin's samples miss) and which fingers cross the object
(their bones from the wrist to the tip go in and out of it, or end inside). The whole body:
whether its centre of mass is over the feet on the floor (balance.py), knees and elbows
past their hinge, and wrists past their range. The silhouette IoU counts only what the camera sees: body pixels behind a
surface the depth map shows in front of them are left out.

A finding is a stretch of frames past a tolerance, with its numbers and what to look at.
Each number is a cue for the boards, not an acceptance.
"""
import numpy as np
import torch

from . import units
from .feet import plan, views
from .keypoints import SMPLX_OF_COCO
from .body import DIGITS, FINGER_ORDER, HANDS, WRISTS, SHOULDERS, ELBOWS, ROTVEC_BASE

FINGER_ORDER_INDEX = {d: FINGER_ORDER.index(d) for d in DIGITS}
from .clip import runs
from .keypoints import COCO
from .hands import curls, openpose_of_body, tolerance_px

NEIGHBOURS = {'index': ('middle',), 'middle': ('index', 'ring'), 'ring': ('middle', 'pinky'), 'pinky': ('ring',)}

TOLERANCES = dict(
    keypoint_px=12., iou=.5, spill=.15, grip_cm=3., grip_deg=20., penetration_mm=5., deep_mm=10., min_digits=3, reach=1.0,
    local_depth_cm=15., held_depth_cm=15., depth_frames=9, foot_cm=3., slide_cm=3., object_cm=1., acceleration_cm=6., contact_mm=4.,
    bend_deg=115., odd_deg=120., odd_key_deg=40., key_deg=45., key_finger_deg=45., key_error=3., support=.2,
    swallow_mm=5., tip_inside_mm=5., occlusion=.15, balance_cm=10., step_cm=20., balance_frames=5, limit_deg=10.,
    min_frames=3, join=3, score=.3, pulled_px=2., pulled_frames=5, strap_cm=2., stay_mm=10., conflict_cm=5., conflict_deg=30.,
    joint_score=.7, joint_px=6., joint_body_fraction=.04, joint_frames=3, limb_factor=1.5,
    finger_limit_deg=10., thumb_limit_deg=20., wrist_speed_deg_s=600., finger_speed_deg_s=600., speed_frames=2,
    wrist_range_deg=15., opposition_energy=1e-4)
# Time (units.py): the *_frames counts and join are durations in reference frames of 1/30 s, and acceleration_cm is
# centimetres per reference frame squared (6: 54 m/s^2); findings() converts the counts to the clip's frame rate (the
# rows carry it, `fps`) and evaluate() normalises the acceleration row, so one table reads every frame rate. Speeds are
# per second already; lengths are the person's.
TIME = dict(depth_frames='frames', balance_frames='frames', min_frames='frames', join='frames', pulled_frames='frames',
            joint_frames='frames', speed_frames='frames')


def at_clip_rate(tol, rows):
    """The tolerances with their durations in the frames of the clip the rows were measured on."""
    return units.at_rate(tol, float(np.asarray(rows['fps'])) if 'fps' in rows else units.REFERENCE_FPS, TIME)
# wrist_range_deg: past body.WRIST_LIMITS (the fit holds wrists within them as it holds hinges, giving way where the grip
# cannot be reached otherwise: a hold whose keys turned 88 deg apart)
# Local pulled: >= .7 detector score, additional error > max(6 px at 360 image height,
# 4% of the observed person's median mask height), for 3 consecutive valid frames of THE SAME joint.
# This exceeds small detector/fit noise without letting the other 16 joints hide it. The mask gives
# a fixed clip scale; missing masks fall back to image height. Pixels are observation pixels.
# Finger limits use HandAnatomy's approximate rotvec axes, NOT clinical ROM: 10 deg slack,
# doubled for the thumb's approximate axes. Every frame/axis is retained, including isolated violations.
# Speed is an engineering review trigger, not a physiological maximum: 600 deg/s is a 90 deg
# turn in .15 s, for >=2 consecutive edges. One edge over that speed AND over 30 deg (wrist)
# or 20 deg (finger) is also shown: an isolated discontinuity must not disappear in a median.
# penetration_mm, swallow_mm, tip_inside_mm: how far the hand may go into the object (or the object into its flesh, or a
# fingertip in) and still touch it: a hand's skin gives some millimetres on a firm grip, and the robot hand that takes the
# motion settles its own contact (human2robot's hand_repair, the palm's not required). Up to deep_mm a finding is soft
# contact, shown and kept; beyond it, or a finger whose bones go through the object, it is fixed.
# bend_deg: a finger joint bent past what a hand does (measured between bones); odd_deg: a finger this much less (or
# more) curled than both neighbours, beyond what the keys show there (their odd finger, linear between keys as the
# fingers are; within odd_key_deg: a finger along the object). key_*: a fitted hand this far from its key (AnyHand
# estimate) in turn, in the curl of its worst digit, or in keypoint error (in the key's own tolerances).
# local_depth_cm: the visible hand and the visible part of the object it holds disagree with the depth map by different
# amounts, beyond the clip's own median of that (the depth map reads a hand on a thin handle some 5-13 cm off it in every
# clip; against 10 cm without it, 20 windows of 5 clips were that and nothing else, 2 remain). held_depth_cm: that part of the object against the
# torso, beyond what free hands show in this clip (monocular depth flattens a person: hands in front of the torso read
# too far); only lasting gaps (depth_frames) count. pulled_px: the body misses the image keypoints by this much more
# (observation pixels, median over the keypoints) than the person fitted alone (the body-only pass) for pulled_frames:
# holding the object drags it off the image (last frames: 4-6 px, the shoulder 20, against 1-2 alone).
# stay_mm: a grasp's contact skin (the 90th percentile of its points) this far from where its grip touches the object; the
# track and the fit keep it within 5 mm (their stay_mm), so beyond twice that they could not. conflict_cm, conflict_deg:
# a grasp key's own hand this far from the grip held through the grasp (grasp.Grip.from_keys), the grip search's own
# bounds for one grip (slide_cm, key_deg).


def inside_hand(clip, body, geometry, J, side, frames, s, samples=20, device='cuda'):
    """Per frame (where `frames`): how deep the object enters the hand's flesh (mm, body units) and how many fingers
    cross the object (bones from the wrist to the tip going in and out of it, or a tip more than tip_inside_mm in)."""
    from .body import FINGER_BASE
    from .hands import TIP_BASE
    hand = body.hands[side]
    ids = [WRISTS[side]] + list(range(FINGER_BASE[side], FINGER_BASE[side] + 15)) + [TIP_BASE[side] + i for i in range(5)]
    depth, crossing = np.full(clip.n, np.nan), np.full(clip.n, np.nan)
    for f in np.flatnonzero(frames):
        P = clip.object_pose[f]
        joints = (J[f][ids] - P[:3, 3]) @ P[:3, :3]                                     # object frame
        depth[f], crossing[f] = inside_one(hand, joints, clip.surface_at(f, geometry), s, samples)  # straps as held then
    return depth, crossing


def inside_one(hand, joints, geometry, s, samples=20, *, details=False):
    """One frame of inside_hand, for any hand whose 21 joints (wrist, 15 finger joints, 5 tips; object frame) are known:
    (how deep the object enters the hand's flesh, mm; how many fingers cross the object). The sequence hands measure
    their own tracks with it, so their health and this audit read one ruler. With details=True, also return the sampled
    flesh point, whether nearby surface samples exist, and crossing flags/points in DIGITS order; the two scalar
    measurements are unchanged."""
    t = np.linspace(0, 1, samples, endpoint=False)
    chains = [[0] + [1 + 3 * FINGER_ORDER_INDEX[d] + k for k in range(3)] + [16 + i] for i, d in enumerate(DIGITS)]
    surface = geometry.surface()
    near = surface[np.linalg.norm(surface - joints[0], axis=1) < .25 * s]
    depth = np.nan                                                                   # no object near the hand: not measured
    point = np.full(3, np.nan)
    if len(near):
        inside = hand.inside(torch.as_tensor(near[None], dtype=torch.float32, device=hand.device),
                             torch.as_tensor(joints[None], dtype=torch.float32, device=hand.device), s)
        depth = float(inside.max()) / s * 1000
        if details:
            point = near[int(inside.reshape(-1).argmax())].copy()
    count = 0
    crossed, deepest = [], []
    for chain in chains:
        a, b = joints[chain[:-1]], joints[chain[1:]]
        line = (a[:, None] + t[None, :, None] * (b - a)[:, None]).reshape(-1, 3)
        line = np.concatenate([line, joints[chain[-1]][None]])
        d = geometry.distance(line) / s * 1000
        side_of = np.sign(d)[np.abs(d) > 1.]                                         # skin on the surface (1 mm) is neither
        changes = np.count_nonzero(np.diff(side_of) != 0)
        crossing = changes >= 2 or d[-1] < -TOLERANCES['tip_inside_mm']
        count += int(crossing)
        if details:
            crossed.append(bool(crossing))
            deepest.append(line[int(np.argmin(d))].copy())
    if details:
        return depth, count, dict(flesh_applicable=bool(len(near)), flesh_point=point,
                                  crossing_digits=np.asarray(crossed, bool), crossing_points=np.asarray(deepest))
    return depth, count


def silhouettes(vertices, faces, K, size, device='cuda', batch=16, depth=False):
    """Masks (n, H, W) of the meshes in the camera; with depth, also their camera z per pixel (inf off the mesh)."""
    from pytorch3d.renderer import MeshRasterizer
    from .render import raster_settings
    from pytorch3d.structures import Meshes
    from pytorch3d.utils import cameras_from_opencv_projection
    width, height = size
    out, zs = [], []
    f = torch.as_tensor(faces, device=device)
    for a in range(0, len(vertices), batch):
        v = torch.as_tensor(vertices[a:a + batch], dtype=torch.float32, device=device)
        k = torch.as_tensor(K[a:a + batch], dtype=torch.float32, device=device)
        n = len(v)
        cameras = cameras_from_opencv_projection(torch.eye(3, device=device).expand(n, 3, 3), torch.zeros(n, 3, device=device), k,
                                                 torch.tensor([[height, width]], device=device).expand(n, 2))
        frags = MeshRasterizer(cameras=cameras, raster_settings=raster_settings((height, width), len(f), n, device)
                               ).forward(Meshes(verts=list(v), faces=[f] * n))
        hit = frags.pix_to_face[..., 0] >= 0
        out.append(hit.cpu().numpy())
        if depth:
            zs.append(torch.where(hit, frags.zbuf[..., 0], torch.full_like(frags.zbuf[..., 0], np.inf)).cpu().numpy())
    return (np.concatenate(out), np.concatenate(zs)) if depth else np.concatenate(out)


def visible_depth(clip, body, V, depth, s, holding, device='cuda', batch=8, reach=1.5, least=6):
    """Model minus observed depth (cm) on what the camera sees, per frame and hand: the hand, the object within
    `reach` hand sizes of it in the image, and the torso. Returns per side: local = hand - object near it and
    held = object near it - torso while the hand holds, free = hand - torso while it does not."""
    from pytorch3d.renderer import MeshRasterizer
    from .render import raster_settings
    from pytorch3d.structures import Meshes
    from pytorch3d.utils import cameras_from_opencv_projection
    from .body import FINGER_BASE
    weights = body.model.lbs_weights.detach().cpu().numpy()
    faces, n_faces = body.faces, len(body.faces)
    hand = {side: (weights[:, [WRISTS[side]] + list(range(FINGER_BASE[side], FINGER_BASE[side] + 15))].sum(1) > .5)[faces[:, 0]]
            for side in HANDS}
    torso = (weights[:, [3, 6, 9]].sum(1) > .8)[faces[:, 0]]
    W, H = clip.size
    out = {side: {k: np.full(len(V), np.nan) for k in ('local', 'held', 'free')} for side in HANDS}
    all_faces = torch.as_tensor(np.concatenate([faces, clip.object_faces + V.shape[1]]), device=device)
    yy, xx = np.mgrid[:H, :W]
    for a in range(0, len(V), batch):
        frames = list(range(a, min(a + batch, len(V))))
        verts = [torch.as_tensor(np.concatenate([V[f], clip.to_camera(f, clip.object_vertices)]), dtype=torch.float32, device=device)
                 for f in frames]
        k = torch.as_tensor(clip.K[frames], dtype=torch.float32, device=device); m = len(frames)
        cameras = cameras_from_opencv_projection(torch.eye(3, device=device).expand(m, 3, 3), torch.zeros(m, 3, device=device), k,
                                                 torch.tensor([[H, W]], device=device).expand(m, 2))
        # named: the pixels are sorted by the part their face belongs to (hand, object, torso), so the face's identity
        # must be the one the naive pass names
        frags = MeshRasterizer(cameras=cameras, raster_settings=raster_settings((H, W), len(all_faces), m, device, named=True)
                               ).forward(Meshes(verts=verts, faces=[all_faces] * m))
        ids = frags.pix_to_face[..., 0].cpu().numpy() - (np.arange(m) * len(all_faces))[:, None, None]
        zbuf = frags.zbuf[..., 0].cpu().numpy()
        for i, f in enumerate(frames):
            fid, observed = ids[i], depth[f]
            seen = (fid >= 0) & (observed > 0)
            body_face = np.where(seen & (fid < n_faces), fid, 0)
            on_body, on_object = seen & (fid < n_faces) & clip.people[f], seen & (fid >= n_faces) & clip.object_mask[f]
            gap = lambda mask: float(np.median(zbuf[i][mask] - observed[mask]) / s * 100) if mask.sum() >= least else np.nan
            chest = gap(on_body & torso[body_face])
            for side in HANDS:
                mask = on_body & hand[side][body_face]
                if mask.sum() < least:
                    continue
                if holding[side][f]:
                    ys, xs = np.nonzero(mask)
                    radius = reach * max(np.ptp(xs), np.ptp(ys), 1)
                    near = on_object & ((yy - ys.mean()) ** 2 + (xx - xs.mean()) ** 2 < radius ** 2)
                    out[side]['local'][f] = gap(mask) - gap(near)
                    out[side]['held'][f] = gap(near) - chest
                else:
                    out[side]['free'][f] = gap(mask) - chest
    return out


def hand_shape(joints):
    """(largest bend of a finger joint, odd finger) in degrees, from one hand's joints in OpenPose order."""
    c = curls(joints)
    bend = max(c[d].max() for d in NEIGHBOURS)
    total = {d: c[d].sum() for d in NEIGHBOURS}
    odd = max(min(abs(total[d] - total[e]) for e in NEIGHBOURS[d]) for d in NEIGHBOURS)
    return float(bend), float(odd)


def keypoints_uv(clip, joints):
    """The body's COCO keypoints in the image (observation pixels, (n, 17, 2)) from its joints in the camera."""
    uv = joints[:, SMPLX_OF_COCO] @ clip.K.transpose(0, 2, 1)
    return uv[..., :2] / uv[..., 2:]


def hidden(clip):
    """(n, 17) keypoints the object hides (fit.hidden_keypoints with the fit's settings): guesses, not measurements."""
    from .fit import DEFAULTS, hidden_keypoints
    if getattr(clip, 'object_mask', None) is None or getattr(clip, 'people', None) is None:
        return np.zeros(clip.keypoints.shape[:2], bool)
    return hidden_keypoints(clip, DEFAULTS['hidden_ring'], DEFAULTS['hidden_person'], TOLERANCES['score'])


def clip_offset(rows, side, joint, score=.7):
    """A joint's usual distance from its keypoint over the clip (observation px): the person fitted alone, on frames where
    the keypoint is seen with a good score and not hidden, median; None without them."""
    alone, seen = rows.get(f'{side}_{joint}_alone_px'), rows.get(f'{side}_{joint}_score')
    if alone is None or seen is None:
        return None
    ok = np.isfinite(alone) & (np.asarray(seen) >= score)
    if f'{side}_{joint}_hidden' in rows:
        ok &= ~np.asarray(rows[f'{side}_{joint}_hidden'], bool)
    return round(float(np.median(np.asarray(alone)[ok])), 1) if ok.sum() >= 5 else None


def keypoint_px(clip, joints, hide=None):
    """Per frame, the median distance of the seen image keypoints from the body's (observation pixels). The knees and
    ankles of frames whose legs were completed standing are guesses of hidden limbs (clip.standing), and keypoints the
    object hides (`hide`, (n, 17)) are guesses too: not counted."""
    error = np.linalg.norm(keypoints_uv(clip, joints) - clip.keypoints, axis=-1)
    seen = clip.keypoint_scores >= TOLERANCES['score']
    if hide is not None:
        seen = seen & ~hide
    completed = getattr(clip, 'legs_completed', None)
    if completed is not None and np.any(completed):
        seen[np.ix_(np.flatnonzero(completed), [13, 14, 15, 16])] = False
    return np.array([np.median(e[m]) if m.any() else np.nan for e, m in zip(error, seen)])


ARM_JOINTS, LEG_JOINTS = ('shoulder', 'elbow', 'wrist'), ('hip', 'knee', 'ankle')


def joint_errors(clip, joints, alone=None, hide=None):
    """Individual shoulder/elbow/wrist and hip/knee/ankle errors, including the body-only control and confidence. The
    knees and ankles of frames whose legs were completed standing are guesses of hidden limbs, and a keypoint the object
    hides (`hide`) is a guess: not seen (its error NaN, `{joint}_hidden` 1)."""
    error = np.linalg.norm(keypoints_uv(clip, joints) - clip.keypoints, axis=-1)
    control = None if alone is None else np.linalg.norm(keypoints_uv(clip, alone) - clip.keypoints, axis=-1)
    heights = [np.ptp(np.flatnonzero(mask.any(1))) + 1 for mask in clip.people if mask.any()]
    height = float(np.median(heights)) if heights else clip.size[1]
    threshold = max(TOLERANCES['joint_px'] * clip.size[1] / 360., TOLERANCES['joint_body_fraction'] * height)
    out = dict(pulled_joint_threshold_px=np.full(clip.n, threshold))
    completed = np.asarray(getattr(clip, 'legs_completed', None) if getattr(clip, 'legs_completed', None) is not None
                           else np.zeros(clip.n, bool), bool)
    for side in HANDS:
        for joint in ARM_JOINTS + LEG_JOINTS:
            name = f'{side}_{joint}'; j = COCO.index(name)
            seen = clip.keypoint_scores[:, j] >= TOLERANCES['score']
            if joint in ('knee', 'ankle'):
                seen = seen & ~completed
            if hide is not None:
                out[f'{name}_hidden'] = hide[:, j].astype(float)
                seen = seen & ~hide[:, j]
            out[f'{name}_px'] = np.where(seen, error[:, j], np.nan)
            out[f'{name}_score'] = clip.keypoint_scores[:, j]
            if control is not None:
                out[f'{name}_alone_px'] = np.where(seen, control[:, j], np.nan)
                out[f'{name}_pulled_px'] = np.where(seen, error[:, j] - control[:, j], np.nan)
    return out


def source_seconds(clip, motion):
    """Strict source PTS; never replace missing timing by an assumed frame rate."""
    if 'source_pts' in motion and 'source_time_base' in motion:
        pts, base = motion['source_pts'], motion['source_time_base']
    else:
        from ..video_task.delivery import timeline
        timing = timeline(clip.video)
        pts, base = timing['pts'], timing['time_base']
        ids = np.asarray(motion.get('frame_ids', np.arange(clip.n)), int)
        pts = np.asarray(pts)[ids]
    seconds = np.asarray(pts, float) * float(base[0]) / float(base[1])
    if seconds.shape != (clip.n,) or not np.isfinite(seconds).all() or np.any(np.diff(seconds) <= 0):
        raise ValueError('Human audit needs one strictly increasing source PTS per motion frame')
    return seconds


def angular_steps(rotations, seconds, valid):
    """SO(3) angle and speed at destination frame f for edge f-1 -> f; invalid edges are NaN."""
    relative = np.swapaxes(rotations[:-1], -1, -2) @ rotations[1:]
    angle = np.degrees(np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
    step = np.full((len(seconds),) + angle.shape[1:], np.nan)
    step[1:] = angle
    step[1:][~(np.asarray(valid[:-1]) & np.asarray(valid[1:]))] = np.nan
    dt = np.diff(seconds).reshape((-1,) + (1,) * (angle.ndim - 1))
    speed = step.copy(); speed[1:] /= dt
    return step, speed


def finger_limits(rotvec, axes, limits):
    """All 15 x 3 anatomical components and excess over body.HandAnatomy.limits, in degrees."""
    components = np.einsum('njc,jac->nja', rotvec, axes)
    excess = np.maximum(np.maximum(limits[..., 0] - components, components - limits[..., 1]), 0)
    return np.degrees(components), np.degrees(excess)


def hand_motion_rows(clip, hand, side, rotvec, wrist_rotation, seconds):
    from scipy.spatial.transform import Rotation
    base = ROTVEC_BASE[side]
    fingers = rotvec[:, base:base + 15]
    angles, excess = finger_limits(fingers, hand.axes.cpu().numpy(), hand.limits.cpu().numpy())
    matrices = Rotation.from_rotvec(fingers.reshape(-1, 3)).as_matrix().reshape(clip.n, 15, 3, 3)
    step, speed = angular_steps(matrices, seconds, clip.valid)
    wrist_step, wrist_speed = angular_steps(clip.c2w[:, :3, :3] @ wrist_rotation, seconds, clip.valid)
    local_step, local_speed = angular_steps(Rotation.from_rotvec(rotvec[:, WRISTS[side]]).as_matrix(), seconds, clip.valid)
    states = np.asarray(clip.hands[side])
    near = np.isin(states, ('approach', 'touch', 'release', 'transition'))
    transition = np.zeros(clip.n, bool)
    transition[1:] = near[:-1] | near[1:] | (states[:-1] != states[1:])
    # Include settling just outside semantic windows; elapsed time, not an assumed frame rate.
    edges = seconds[np.flatnonzero(transition)]
    if len(edges):
        at = np.searchsorted(edges, seconds)
        nearest = np.minimum(np.abs(seconds - edges[np.clip(at, 0, len(edges) - 1)]),
                             np.abs(seconds - edges[np.clip(at - 1, 0, len(edges) - 1)]))
        transition |= nearest <= .1
    return {f'{side}_{k}': v for k, v in dict(finger_components_deg=angles, finger_limit_deg=excess,
            finger_step_deg=step, finger_speed_deg_s=speed, wrist_step_deg=wrist_step,
            wrist_speed_deg_s=wrist_speed, wrist_local_step_deg=local_step,
            wrist_local_speed_deg_s=local_speed, transition=transition).items()}


def motion_rows(clip, J, s):
    """What the body does over time, in a frame fixed in the world (units.steady: a camera that moves does not move the
    person) and per reference frame of 1/30 s (units.py), so one tolerance reads every clip: per side `planted` (feet.plan
    on the ankle keypoints with the camera's own motion taken out), `slide_cm` (how far a planted foot is from its run's
    mean place, the person's cm) and `acceleration_cm` (the largest joint acceleration, the person's cm per reference
    frame squared). J: (n, J, 3) joints in each frame's camera; s: scene units per metre of the person."""
    n = len(J)
    steady = units.steady_of(clip)
    feet = plan(clip.feet, clip.keypoints, clip.keypoint_scores, clip.people, clip.valid, floor=clip.floor_point is not None,
                fps=units.fps_of(clip), view=views(clip, J) if steady is not None else None)
    rows = dict(slide_cm=np.zeros(n))
    for side, ids in (('left', (62, 60, 61)), ('right', (65, 63, 64))):
        place = units.fixed(J[:, list(ids)], steady).mean(1)             # where the foot is in the world
        rows[f'{side}_planted'] = feet[side]['planted']
        for a, b in feet[side]['runs']:
            p = place[a:b + 1]
            rows['slide_cm'][a:b + 1] = np.maximum(rows['slide_cm'][a:b + 1], np.linalg.norm(p - p.mean(0), axis=1) / s * 100)
    acc = np.zeros(n)
    moving = units.fixed(J[:, :22], steady)
    if n > 2:
        acc[1:-1] = (np.linalg.norm(moving[2:] - 2 * moving[1:-1] + moving[:-2], axis=-1) / s * 100).max(1)
    rows['acceleration_cm'] = units.per_reference(acc, clip, 2)
    return rows


def source_hand_pixels(keys, n):
    """Compact source-only evidence for a final fit and any subsequent repair of the same motion."""
    arrays = {}
    for side in HANDS:
        uv = np.full((n, 21, 2), np.nan, np.float32)
        tol = np.full(n, np.nan, np.float32)
        for key in keys:
            if key.get('dense') and key['side'] == side:
                f = key['frame']
                uv[f], tol[f] = key['keypoints'], tolerance_px(key)
        arrays[side], arrays[side + '_tol'] = uv, tol
    return arrays


def source_digit_errors(clip, side, camera_joints, pixels):
    """Distal joint and tip displacement relative to the wrist, in source-hand tolerances.

    Only score a linked wrist and two person-supported distal points. A disagreement with the reader
    is a cue for the visual reviewer, who can distinguish a bad reading from a bad reconstruction.
    """
    source, tol = pixels[side], pixels[side + '_tol']
    own, other = (9, 10) if side == 'left' else (10, 9)
    errors = np.full((len(source), len(DIGITS)), np.nan)
    for f in np.flatnonzero(np.isfinite(tol) & (tol > 0) & clip.valid):
        uv = source[f]
        observed = clip.keypoints[f, [own, other]]
        scores = clip.keypoint_scores[f, [own, other]]
        dist = np.linalg.norm(observed - uv[0], axis=1)
        if not (scores[0] >= TOLERANCES['score'] and dist[0] <= TOLERANCES['key_error'] * tol[f]):
            continue
        if scores[1] >= TOLERANCES['score'] and dist[1] <= dist[0] + tol[f]:
            continue
        h, w = clip.people[f].shape
        xy = np.rint(np.where(np.isfinite(uv), uv, -1)).astype(int)
        inside = (xy >= 0).all(1) & (xy[:, 0] < w) & (xy[:, 1] < h)
        x, y = xy[inside].T
        seen = inside.copy()
        seen[inside] = clip.people[f][y, x] & ~clip.object_mask[f][y, x]
        if not seen[0]:
            continue
        q = camera_joints[f] @ clip.K[f].T
        fitted = np.divide(q[:, :2], q[:, 2:], out=np.full((21, 2), np.nan), where=q[:, 2:] > 0)
        residual = np.linalg.norm((fitted - fitted[0]) - (uv - uv[0]), axis=1) / tol[f]
        for digit in range(len(DIGITS)):
            distal = slice(4*digit + 3, 4*digit + 5)
            if seen[distal].all():
                errors[f, digit] = residual[distal].min()
    return errors


def evaluate(clip, body, geometry, motion, targets, keys, size, depth=None, device='cuda', alone=None, source_hands=None):
    """Per-frame rows of the checks. motion: the saved npz (dict); targets: the schedule's per-frame grip
    targets per hand (HandTrack carries holding, coverage and confidence separately); keys: the hand keys; alone: the joints in the camera of the
    person fitted alone (the body-only pass), for how far holding the object pulls the body off the image."""
    n, s = clip.n, body.scale * size
    J, V = motion['joints_camera'], motion['vertices_camera']
    rows = dict(frames=np.arange(n), fps=np.float64(units.fps_of(clip)))
    hide = hidden(clip)                                   # keypoints the object hides: guesses, not measurements
    rows['hidden_keypoints'] = hide.sum(1).astype(float)
    rows['keypoint_px'] = keypoint_px(clip, J, hide)
    rows.update(joint_errors(clip, J, alone, hide))
    from .limb_drift import measure as limb_drift_rows
    rows.update(limb_drift_rows(clip, J, targets, hide, TOLERANCES['limb_factor'] * rows['pulled_joint_threshold_px']))
    rows['source_seconds'] = source_seconds(clip, motion)
    if alone is not None:
        rows['pulled_px'] = rows['keypoint_px'] - keypoint_px(clip, alone, hide)
        miss = lambda joints: np.linalg.norm(keypoints_uv(clip, joints) - clip.keypoints, axis=-1)
        more = np.where((clip.keypoint_scores >= TOLERANCES['score']) & ~hide, miss(J) - miss(alone), -np.inf)  # (n, 17): which one
        rows['pulled_joint'], rows['pulled_joint_px'] = more.argmax(1), np.maximum(more.max(1), 0.)
    mask, zbuf = silhouettes(V, body.faces, clip.K, clip.size, device, depth=True)
    if depth is not None:                                       # only what the camera sees: not what is behind a nearer surface
        from .fit import occluders
        hiding = occluders(depth, clip.people)
        mask &= ~((hiding > 0) & (hiding < zbuf * (1 - TOLERANCES['occlusion'])))
        del hiding
    del zbuf
    person = clip.people | (clip.object_mask & mask)            # the object hides parts of the body
    rows['iou'] = (mask & person).sum((1, 2)) / np.maximum((mask | person).sum((1, 2)), 1)
    rows['spill'] = (mask & ~person).sum((1, 2)) / np.maximum(mask.sum((1, 2)), 1)   # the body's outline past the person
    from pytorch3d.transforms import axis_angle_to_matrix
    rv = torch.as_tensor(motion['rotvec'], dtype=torch.float32, device=device)
    for side in HANDS:
        hand = body.hands[side]
        for key in ('grip_cm', 'grip_deg', 'penetration_mm', 'digits', 'digits_needed', 'reach', 'key_deg', 'key_finger_deg', 'key_digit',
                    'key_error'):
            rows[f'{side}_{key}'] = np.full(n, np.nan)
        upper = np.linalg.norm(J[:, ELBOWS[side]] - J[:, SHOULDERS[side]], axis=1)
        lower = np.linalg.norm(J[:, WRISTS[side]] - J[:, ELBOWS[side]], axis=1)
        wrist_R = body.rotation(axis_angle_to_matrix(rv[:, 0]), rv, WRISTS[side]).cpu().numpy()     # (n, 3, 3) camera
        rows.update(hand_motion_rows(clip, hand, side, motion['rotvec'], wrist_R, rows['source_seconds']))
        with torch.no_grad():                                           # the wrist past its range (body.WRIST_LIMITS)
            rows[f'{side}_wrist_range_deg'] = np.rad2deg(hand.wrist_excess(rv[:, WRISTS[side]]).max(-1).values.cpu().numpy())
        hand_joints = J[:, openpose_of_body(side)]
        if source_hands is not None:
            rows[f'{side}_source_digit_error'] = source_digit_errors(clip, side, hand_joints, source_hands)
        shape = np.array([hand_shape(j) for j in hand_joints])
        rows[f'{side}_bend_deg'], rows[f'{side}_odd_deg'] = shape[:, 0], shape[:, 1]
        mine = sorted((k for k in keys if k['side'] == side), key=lambda k: k['frame'])
        rows[f'{side}_odd_key_deg'] = np.zeros(n)                       # the odd finger the keys show
        if mine:
            shown = [hand_shape(np.asarray(k['joints']))[1] for k in mine]
            rows[f'{side}_odd_key_deg'] = np.interp(np.arange(n), [k['frame'] for k in mine], shown)
        for k in mine:
            f = k['frame']
            rows[f'{side}_key_deg'][f] = np.degrees(np.arccos(np.clip((np.trace(wrist_R[f].T @ k['rotation']) - 1) / 2, -1, 1)))
            mine, seen = curls(hand_joints[f]), curls(np.asarray(k['joints']))
            gaps = [abs(mine[d].sum() - seen[d].sum()) for d in DIGITS]
            rows[f'{side}_key_finger_deg'][f], rows[f'{side}_key_digit'][f] = max(gaps), int(np.argmax(gaps))
            uv = hand_joints[f] @ clip.K[f].T; uv = uv[:, :2] / uv[:, 2:]
            rows[f'{side}_key_error'][f] = np.median(np.linalg.norm(uv - k['keypoints'], axis=1)) / tolerance_px(k)
        # the hand's state for the routes: free in the semantics (nothing on the object holds it), and how much the
        # schedule's target still pulls its wrist there (a track's frames, its easing out)
        from .local import free_frames
        rows[f'{side}_free'] = free_frames(clip, targets, side, np.arange(n)).astype(float)
        rows[f'{side}_target_weight'] = np.asarray(targets[side].get('weight', np.zeros(n)), float)
        from .handtrack import holding as holding_state
        held = holding_state(targets[side]) | np.asarray(targets[side].get('coverage', np.zeros(n, bool)))
        # where the hand is on the object (holds, or a contact of its track is active) with a target it follows: the wrist
        # against that target is contact (grip, reach); a track's free frames, or a target an edit released, are not
        active = np.asarray(targets[side].get('contact_active', np.zeros((n, 0), bool)))
        touching = active.any(1) if active.ndim == 2 and active.shape[1] else np.zeros(n, bool)
        physical = (holding_state(targets[side]) | touching) & (np.asarray(targets[side].get('weight', np.ones(n)), float) > 0)
        for a, b in runs(held & clip.valid):
            frames = np.arange(a, b + 1)
            P = clip.object_pose[frames]
            goal = np.einsum('nij,nj->ni', P[:, :3, :3], targets[side]['position'][frames]) + P[:, :3, 3]
            rows[f'{side}_grip_cm'][frames] = np.linalg.norm(J[frames, WRISTS[side]] - goal, axis=1) / s * 100
            # wrist rotation of the fitted body against the grip's
            target = P[:, :3, :3] @ targets[side]['rotation'][frames]
            cosine = (np.einsum('nij,nij->n', wrist_R[frames], target) - 1) / 2
            rows[f'{side}_grip_deg'][frames] = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            local = np.einsum('nji,npj->npi', P[:, :3, :3], V[frames][:, hand.vertices] - P[:, None, :3, 3])
            d = geometry.distance(local.reshape(-1, 3)).reshape(len(frames), -1)
            for i, f in enumerate(frames):                                  # a strap bent to the hand that holds it
                bent = clip.surface_at(f, geometry)
                if bent is not geometry:
                    d[i] = bent.distance(local[i])
            d = d / s
            # Region contact uses absolute surface distance: deep penetration is NOT contact.
            for name, ids in zip(hand.region_names, hand.region_ids):
                key = f'{side}_{name}_surface_mm'
                if key not in rows:
                    rows[key] = np.full(n, np.nan)
                rows[key][frames] = np.min(np.abs(d[:, ids.cpu().numpy()]), axis=1) * 1000
            rows[f'{side}_penetration_mm'][frames] = np.maximum(-d.min(1), 0) * 1000
            # touching is near the surface on either side: a part deep inside the object is not counted as touching
            near = [np.min(np.abs(d[:, ids.cpu().numpy()]), 1) < TOLERANCES['contact_mm'] / 1000 for ids in hand.region_ids]
            groups = {}
            for name, touching in zip(hand.region_names, near):
                groups[name.rstrip('123')] = groups.get(name.rstrip('123'), False) | touching
            rows[f'{side}_digits'][frames] = np.sum(list(groups.values()), 0)
            needed = targets[side].get('digits')
            rows[f'{side}_digits_needed'][frames] = needed[frames] if needed is not None else TOLERANCES['min_digits']
            reach = np.linalg.norm(goal - J[frames, SHOULDERS[side]], axis=1) / (upper[frames] + lower[frames])
            rows[f'{side}_reach'][frames] = reach
            off = frames[~physical[frames]]                              # free there: no grip to leave, none to reach
            for key in ('grip_cm', 'grip_deg', 'reach'):
                rows[f'{side}_{key}'][off] = np.nan
        rows[f'{side}_stay_mm'] = np.full(n, np.nan)                     # a grasp's contact skin from where it touches
        stay = np.asarray(targets[side].get('stay', np.zeros(n)), float)
        if (stay > 0).any():
            frames = np.flatnonzero(stay > 0)
            P = clip.object_pose[frames]
            ids = np.asarray(hand.vertices)[np.asarray(targets[side]['stay_ids'])[frames]]
            local = np.einsum('kji,ksj->ksi', P[:, :3, :3], np.take_along_axis(V[frames], ids[..., None], 1) - P[:, None, :3, 3])
            gap = np.linalg.norm(local - np.asarray(targets[side]['stay_points'])[frames], axis=-1) / s * 1000
            rows[f'{side}_stay_mm'][frames] = np.percentile(gap, 90, axis=1)
        strapped = np.asarray(targets[side].get('strap', np.zeros(n, bool)), bool)     # a strap has no place on the object:
        for key in ('grip_cm', 'grip_deg', 'reach'):                                    # its length holds the hand (strap.py)
            rows[f'{side}_{key}'][strapped] = np.nan
        rows[f'{side}_strap_cm'] = np.asarray(clip.strap_gaps.get(side, np.full(n, np.nan)), float) if hasattr(clip, 'strap_gaps') else np.full(n, np.nan)
    for side, ids in (('left', (62, 60, 61)), ('right', (65, 63, 64))):
        if clip.floor_point is not None:          # no floor in the scene: feet above it unknown
            h = np.einsum('npk,nk->np', J[:, list(ids)] - clip.floor_point[:, None], clip.floor_normal) / s * 100
            rows[f'{side}_foot_cm'] = h.min(1)
        else:
            rows[f'{side}_foot_cm'] = np.full(n, np.nan)
    rows.update(motion_rows(clip, J, s))
    from .balance import measure, supports
    if clip.floor_point is not None:      # support_feet: the feet on the floor and a resting body part (body_support)
        rows['balance_cm'], rows['support_feet'] = measure(J, clip.floor_point, clip.floor_normal, s, resting=supports(clip, n))
    else:
        rows['balance_cm'], rows['support_feet'] = np.full(n, np.nan), np.zeros(n, int)
    # knees and elbows past their hinge (the fit's limits): sideways bend, twist, overextension
    from .fit import DEFAULTS as LIMITS
    r = np.degrees(motion['rotvec'])
    knee = np.stack([np.abs(r[:, [4, 5], 2]) - LIMITS['knee_varus_deg'], np.abs(r[:, [4, 5], 1]) - LIMITS['knee_twist_deg'],
                     -r[:, [4, 5], 0] - LIMITS['overextension_deg']])
    elbow = np.concatenate([np.abs(r[:, [18, 19], 2]).T - LIMITS['elbow_abduction_deg'],
                            [r[:, 18, 1] - LIMITS['overextension_deg'], -r[:, 19, 1] - LIMITS['overextension_deg']]])
    rows['knee_limit_deg'] = np.maximum(knee.max((0, 2)), 0)
    rows['elbow_limit_deg'] = np.maximum(elbow.max(0), 0)
    local = np.einsum('nji,npj->npi', clip.object_pose[:, :3, :3], V[:, ::20] - clip.object_pose[:, None, :3, 3])
    hand_points = np.zeros(V.shape[1], bool)
    for side in HANDS:
        hand_points[body.hands[side].vertices] = True
    d = geometry.distance(local.reshape(-1, 3)).reshape(n, -1) / s
    d[:, hand_points[::20]] = np.inf
    rows['object_cm'] = np.maximum(-d.min(1), 0) * 100
    near = {side: (targets[side]['weight'] > 0) & clip.valid for side in HANDS}
    for side in HANDS:
        rows[f'{side}_swallow_mm'], rows[f'{side}_crossing'] = inside_hand(clip, body, geometry, J, side, near[side], s)
    from .stability import evaluate as stability
    rows.update(stability(clip, body, geometry, motion, {side: holding_state(targets[side]) & clip.valid for side in HANDS}, s))
    if depth is not None:
        rows['body_depth_offset_cm'], rows['body_depth_spread_cm'] = body_depth(clip, body, V, depth, s, device)
        seen = visible_depth(clip, body, V, depth, s, {side: holding_state(targets[side]) for side in HANDS}, device)
        free = np.concatenate([seen[side]['free'] for side in HANDS])
        baseline = float(np.nanmedian(free)) if np.isfinite(free).sum() >= 10 else 0.     # the depth map's bias for hands here
        rows['hand_depth_baseline_cm'] = np.full(n, baseline)
        for side in HANDS:
            for k in ('local', 'held', 'free'):
                rows[f'{side}_{k}_depth_cm'] = seen[side][k]
    return rows


def body_depth(clip, body, V, depth, s, device):
    """Per frame: the body's depth against the observed depth at its visible surface (hands excluded), as the
    median offset (cm) and the robust spread around it (cm): a part in front of where the depth map has it."""
    from pytorch3d.renderer import MeshRasterizer
    from .render import raster_settings
    from pytorch3d.structures import Meshes
    from pytorch3d.utils import cameras_from_opencv_projection
    from scipy.ndimage import binary_erosion
    weights = body.model.lbs_weights.detach().cpu().numpy()
    hand = weights[:, [20, 21] + list(range(25, 55))].sum(1) > .3
    ids = np.flatnonzero(~hand)[::3]
    W, H = clip.size
    faces = torch.as_tensor(body.faces, device=device)
    offset, spread = np.full(len(V), np.nan), np.full(len(V), np.nan)
    ring = np.ones((5, 5), bool)
    for a in range(0, len(V), 16):
        v = torch.as_tensor(V[a:a + 16], dtype=torch.float32, device=device); m = len(v)
        k = torch.as_tensor(clip.K[a:a + 16], dtype=torch.float32, device=device)
        cameras = cameras_from_opencv_projection(torch.eye(3, device=device).expand(m, 3, 3), torch.zeros(m, 3, device=device), k,
                                                 torch.tensor([[H, W]], device=device).expand(m, 2))
        zbuf = MeshRasterizer(cameras=cameras, raster_settings=raster_settings((H, W), len(faces), m, device)
                              ).forward(Meshes(verts=list(v), faces=[faces] * m)).zbuf[..., 0].cpu().numpy()
        for i in range(m):
            f = a + i
            p = V[f][ids]; uv = p @ clip.K[f].T; uv = np.round(uv[:, :2] / uv[:, 2:]).astype(int)
            ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
            x, y = uv[ok, 0], uv[ok, 1]; z = p[ok, 2]
            usable = binary_erosion(clip.people[f], ring) & ~clip.object_mask[f]
            keep = usable[y, x] & (np.abs(z - zbuf[i, y, x]) < .02 * s) & (depth[f][y, x] > 0)
            if keep.sum() >= 20:
                g = (z[keep] - depth[f][y[keep], x[keep]]) / s * 100
                offset[f] = np.median(g); spread[f] = 1.4826 * np.median(np.abs(g - offset[f]))
    return offset, spread


# What a finding is about; the tier says where to look first. Contact and hand-shape findings come first (the hands'
# contact is what the data is for): a real one is fixed, or escalated when it cannot be; one the boards show to be a
# measurement artifact or of no consequence is kept with the reason. The agent decides (AGENTS.md); the numbers point.
TIERS = dict(contact=('contact', 'stay', 'grip', 'hand_penetration', 'object_in_hand', 'finger_crossing', 'reach', 'support', 'strap',
                      'track_surface', 'track_attach', 'track_oppose', 'track_failed', 'hold_undeclared'),
             soft=(),                     # hand_penetration and object_in_hand no deeper than deep_mm (TOLERANCES)
             hand=('finger_bend', 'odd_finger', 'finger_limit', 'wrist_speed', 'finger_speed', 'wrist_range'),
             body=('keypoints', 'silhouette', 'spill', 'floor', 'slide', 'balance', 'joint_limit', 'object', 'jump', 'pulled_leg',
                   'limb_off', 'unobserved_limb_drift'),
             evidence=('key_turn', 'key_finger', 'key_keypoints', 'source_digit', 'key_set_aside', 'key_conflict', 'grip_conflict', 'tips_uncovered',
                       'pulled', 'pulled_joint', 'track_unverified'),    # the fixed object against the image: checked, then kept with its board
             depth=('hand_object_depth', 'held_depth'))


def tier(check):
    return next((name for name, checks in TIERS.items() if check in checks), 'body')


def grip_conflicts(grips, tol=TOLERANCES):
    """Findings for a grasp's keys whose own hands sit apart from the grip held through the grasp (grasp.Grip.from_keys
    'agree'): beyond conflict_cm or conflict_deg. The grasp holds one grip; the key's difference is the reconstruction's
    or the hand really moved, and what tells them apart is the image: when the held grip shows in the key's frame as the
    key does (its image error within the key's tolerance) the key sits off along the line of sight."""
    out = []
    for g in grips:
        for a in (g.get('metrics') or {}).get('key_agree') or []:
            if a['shift_cm'] <= tol['conflict_cm'] and a['turn_deg'] <= tol['conflict_deg']:
                continue
            said = (f"key {a['key']}'s own hand sits {a['shift_cm']} cm ({a['along_ray']:.0%} of it along the camera ray) and "
                    f"{a['turn_deg']} deg from the grip held through this grasp ({g['metrics'].get('chosen')}'s): ")
            if a['image'] <= 1:
                route = (f"the held grip shows in that frame as the key does ({a['image']} of its tolerance): the key's placement "
                         "is off in depth. One grasp is held; keep this with that reason, or fix the key on the workbench")
            else:
                route = (f"the held grip misses the key's image there ({a['image']} times its tolerance): the object's pose there "
                         "(object stage), the key (its reading, or its placement on the workbench), or the hand really moves on "
                         "the object: where the video shows it sliding along it, the semantics mark those frames slide; where it "
                         "lets go and takes hold again, they split the interval")
            out.append(dict(id=f"grip_conflict:{g['side']}:{a['frame']}", check='grip_conflict', side=g['side'],
                            interval=[a['frame'], a['frame']], worst=a['shift_cm'], route=said + route, tier=tier('grip_conflict')))
    return out


def stretches(flags, tol):
    out = []
    for a, b in runs(flags):
        if out and a - out[-1][1] <= tol['join']:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [w for w in out if w[1] - w[0] + 1 >= tol['min_frames']]


def free_route(side, a, b, weight):
    """What to do about an arm pulled off the image while its hand is free (pulled_joint on free frames)."""
    held = (f'the schedule still pulls this wrist toward a target here (weight up to {weight:.2f}: a hand track\'s frames or '
            'its easing out)' if weight > 0 else 'no schedule target holds this wrist here')
    return (f'The {side} hand is free on these frames (the semantics): nothing on the object holds it, so the fit\'s own '
            f'evidence pulls the arm off the image; {held}. Compare source (green), body-only (yellow) and fit (red). '
            f'Where the source and body-only agree, repair the window, do not keep it: op humanfit_local with '
            f'{{"frames": [{a}, {b}], "move": ["{side}_arm"], "free_hand": "{side}"}} (a target held it) or "follow": "alone", '
            f'and a why from the board. Where the detector is wrong there (occluded, swapped), "ignore" that keypoint on '
            f'those frames, with "bridge": true to carry the arm from the seen frames on either side.')


def quality_findings(rows, valid, tol=TOLERANCES):
    """Local evidence cannot be averaged away or joined across invalid/quiet frames."""
    return _quality_findings(rows, valid, at_clip_rate(tol, rows))


def _quality_findings(rows, valid, tol):
    out = []

    def emit(check, side, values, flags, route, minimum=1, detail=None, edge=False, **extra):
        for a, b in runs(np.asarray(flags) & valid):
            if b - a + 1 < minimum:
                continue
            f = a + int(np.nanargmax(values[a:b + 1]))
            name = f'{check}:{side}' + (f':{detail}' if detail else '')
            out.append(dict(id=f'{name}:{a}-{b}', check=check, side=side, interval=[max(0, a - 1) if edge else a, b],
                            peak_frame=f, worst=round(float(values[f]), 3), route=route,
                            tier=tier(check), **extra))

    for side in HANDS:
        legs = [j for j in LEG_JOINTS if f'{side}_{j}_pulled_px' in rows]
        if legs:
            # a leg the fit pulls off the image, where the person fitted alone has it (the floor, a planted foot, balance)
            pulled = np.full((len(valid), len(legs)), -np.inf)
            for i, joint in enumerate(legs):
                values = np.nan_to_num(rows[f'{side}_{joint}_pulled_px'], nan=-np.inf)
                flags = (values > rows['pulled_joint_threshold_px']) & (rows[f'{side}_{joint}_score'] >= tol['joint_score']) & valid
                for a, b in runs(flags):
                    if b - a + 1 >= tol['joint_frames']:
                        pulled[a:b + 1, i] = values[a:b + 1]
            before = len(out)
            emit('pulled_leg', side, pulled.max(1), np.isfinite(pulled).any(1),
                 f'The {side} leg sits this much further off its keypoints than the person fitted alone (source green, '
                 'body-only yellow, fit red on the board): the floor, a planted foot or balance pulls it. Look at the foot '
                 'states in the semantics first (a foot marked planted while the source shows it lifted, a step marked '
                 'pivot). They right: repair the window with op humanfit_local, move ["' + side + '_leg"] and "follow": '
                 '"alone" (a why from the board); a detector wrong there (hidden by the object, legs swapped): "ignore" the '
                 'keypoint on those frames with "bridge": true.', unit='observation_px')
            for finding in out[before:]:
                a, b = finding['interval']; f = finding['peak_frame']
                joint = legs[int(np.argmax(pulled[f]))]
                finding.update(joint=joint, joints=[j for i, j in enumerate(legs) if np.isfinite(pulled[a:b + 1, i]).any()])
                finding['measurement'] = {k: float(rows[f'{side}_{joint}_{k}'][f]) for k in ('px', 'alone_px', 'score')}
                finding['measurement']['threshold_px'] = float(rows['pulled_joint_threshold_px'][f])
        joints = [j for j in ARM_JOINTS if f'{side}_{j}_pulled_px' in rows]
        if joints:
            # each joint's own lasting stretches (none joined across quiet or unsure frames), then one finding per stretch
            # of any of them: an arm dragged as a whole is one window to look at, not one per joint
            pulled = np.full((len(valid), len(joints)), -np.inf)
            for i, joint in enumerate(joints):
                values = np.nan_to_num(rows[f'{side}_{joint}_pulled_px'], nan=-np.inf)
                flags = (values > rows['pulled_joint_threshold_px']) & (rows[f'{side}_{joint}_score'] >= tol['joint_score']) & valid
                for a, b in runs(flags):
                    if b - a + 1 >= tol['joint_frames']:
                        pulled[a:b + 1, i] = values[a:b + 1]
            before = len(out)
            emit('pulled_joint', side, pulled.max(1), np.isfinite(pulled).any(1),
                 'Compare source (green), body-only (yellow) and fit (red) at the named joints. The object is fixed: check '
                 'the holding interval against the source (a hand kept on the object after it let go, or before it took '
                 'hold) and the grip/key on the bench (a hand held to the wrong place on the object). If both are right, '
                 'the fixed object and the image disagree there: keep it with this board; if the source shows the '
                 'detector wrong (occluded, swapped), record that.', unit='observation_px')
            for finding in out[before:]:
                a, b = finding['interval']; f = finding['peak_frame']
                joint = joints[int(np.argmax(pulled[f]))]
                finding.update(joint=joint, joints=[j for i, j in enumerate(joints) if np.isfinite(pulled[a:b + 1, i]).any()])
                finding['measurement'] = {k: float(rows[f'{side}_{joint}_{k}'][f]) for k in ('px', 'alone_px', 'score')}
                finding['measurement']['threshold_px'] = float(rows['pulled_joint_threshold_px'][f])
                if f'{side}_free' in rows:
                    free = np.asarray(rows[f'{side}_free'][a:b + 1]) > 0
                    weight = np.asarray(rows.get(f'{side}_target_weight', np.zeros(len(valid)))[a:b + 1], float)
                    finding['hand_free_frames'] = [int(a + i) for i in np.flatnonzero(free)]
                    finding['target_weight_max'] = round(float(np.nanmax(weight)) if np.isfinite(weight).any() else 0., 2)
                    if free.all():
                        finding['route'] = free_route(side, a, b, finding['target_weight_max'])
                    elif free.any():
                        fa, fb = max(runs(free), key=lambda r: r[1] - r[0])        # the longest free stretch of it
                        route = free_route(side, a + fa, a + fb, finding['target_weight_max'])
                        finding['route'] = (f"Frames {finding['hand_free_frames']} of it the hand is free: there, "
                                            + route[0].lower() + route[1:] + ' The other frames hold: ' + finding['route'])
        # a visible limb off its keypoints whatever the person alone shows (the two can be off together), where no pulled
        # finding already names it
        for limb, check, names in (('arm', 'pulled_joint', ARM_JOINTS), ('leg', 'pulled_leg', LEG_JOINTS)):
            names = [j for j in names if f'{side}_{j}_px' in rows and f'{side}_{j}_score' in rows]
            if not names or 'pulled_joint_threshold_px' not in rows:
                continue
            off = np.full((len(valid), len(names)), -np.inf)
            for i, joint in enumerate(names):
                values = np.nan_to_num(rows[f'{side}_{joint}_px'], nan=-np.inf)
                flags = ((values > tol['limb_factor'] * rows['pulled_joint_threshold_px']) & (rows[f'{side}_{joint}_score'] >= tol['joint_score'])
                         & valid)
                for a, b in runs(flags):
                    if b - a + 1 >= tol['joint_frames']:
                        off[a:b + 1, i] = values[a:b + 1]
            named = np.zeros(len(valid), bool)
            for f in out:
                if f['check'] == check and f.get('side') == side:
                    named[f['interval'][0]:f['interval'][1] + 1] = True
            before = len(out)
            emit('limb_off', side, off.max(1), np.isfinite(off).any(1) & ~named,
                 f'A visible {side} {limb} sits this far (observation px) off its image keypoints, measured against the image '
                 'itself (the person fitted alone can be off with it). Look at the source: the detector wrong there (the '
                 'other limb, an edge of the object) -> op humanfit_local "ignore" those keypoints with "bridge": true; the '
                 f'fit wrong -> humanfit_local with "move": ["{side}_{limb}"] and "follow": "alone" where the person alone '
                 'sits on the image, or "free_hand" where a target holds a free hand; a hand on the object keeps its grip.',
                 detail=limb, unit='observation_px')
            for finding in out[before:]:
                a, b = finding['interval']; f = finding['peak_frame']
                joint = names[int(np.argmax(off[f]))]
                finding.update(joint=joint, joints=[j for i, j in enumerate(names) if np.isfinite(off[a:b + 1, i]).any()],
                               measurement={k: float(rows[f'{side}_{joint}_{k}'][f]) for k in ('px', 'score')})
                usual = clip_offset(rows, side, joint, tol['joint_score'])
                if usual is not None:
                    # where the detector's joint and the model's differ by definition (a hip: one clip's hips sat 7.5-9 px
                    # off through the clip, fit and alone alike, its knees 3) the finding shows it; the trigger stays raw
                    finding.update(clip_offset_px=usual, route=(
                        f"{side}_{joint} sits {usual} px off its keypoint through this clip's clear frames (the person "
                        f"alone, median): within about that, the detector's joint and the model's differ by definition "
                        f"there; beyond it the limb itself is off. " + finding['route']))
                if limb == 'arm' and f'{side}_free' in rows and not (np.asarray(rows[f'{side}_free'][a:b + 1]) > 0).all():
                    # the hand holds on (some of) these frames: its grip stays; the arm above it or the trunk may follow
                    finding.update(tier='evidence', route=(
                        f'A visible {side} arm sits this far (observation px) off its image keypoints while its hand holds '
                        '(on some or all of these frames): the grip stays (contact first); what is off is the arm above '
                        'it or the trunk. Look at the board: op humanfit_local with "move": ["spine"] and "follow": '
                        '"alone" lets the trunk follow the person fitted alone with the hand kept on the object; if that '
                        'does not bring it onto the image, the fixed object and the image disagree there: keep it with this '
                        'board. A detector wrong there (occluded, swapped): "ignore" it.'))
        if f'{side}_tips_uncovered' in rows:
            flags = rows[f'{side}_tips_uncovered']
            before = len(out)
            emit('tips_uncovered', side, np.ones(len(valid)), flags,
                 'Inspect the source and palm/phalange surface distances on this board. If regions touch within '
                 'contact_mm without crossing/penetration, this grasp is not represented by the fingertip interface: '
                 'report the export coverage gap, do not invent fingertip contacts. If no regions touch, fix the grip '
                 'on the key workbench then rerun track/fit. If the source shows release, correct the semantics first. '
                 'Regrips/straps with no owner also need an explicit export coverage disposition.', unit='uncovered')
            regions = {k[len(side) + 1:-len('_surface_mm')]: np.asarray(v) for k, v in rows.items()
                       if k.startswith(side + '_') and k.endswith('_surface_mm')}
            for finding in out[before:]:
                a, b = finding['interval']
                touching = {k: int(np.sum(v[a:b + 1] <= tol['contact_mm'])) for k, v in regions.items()}
                covered = np.any([v[a:b + 1] <= tol['contact_mm'] for v in regions.values()], axis=0) if regions else []
                finding['region_contact_frames'] = touching
                finding['frames_without_region_contact'] = int(np.sum(~covered)) if len(covered) else None
                finding['contact_interpretation'] = ('region_contact_present' if np.any(covered) else
                                                      'no_region_contact' if regions else 'region_contact_unmeasured')
        if f'{side}_finger_limit_deg' in rows:
            excess = rows[f'{side}_finger_limit_deg']
            for d, digit in enumerate(FINGER_ORDER):
                part = excess[:, d * 3:(d + 1) * 3]
                values = part.max((1, 2)); threshold = tol['thumb_limit_deg' if digit == 'thumb' else 'finger_limit_deg']
                before = len(out)
                emit('finger_limit', side, values, values > threshold,
                     'Inspect the named finger/axis on the close views and its accepted key. Fix an already invalid '
                     'key/grip on the workbench; if the key is within limits, compare schedule and final pose to locate '
                     'track/fit regression and escalate it. Recheck contact and penetration after correction. These '
                     'are approximate HandAnatomy rotvec components, especially the thumb, not clinical ROM; do not '
                     'change axes or thresholds to pass.', detail=digit, digit=digit, threshold_deg=threshold, unit='deg')
                for finding in out[before:]:
                    f = finding['peak_frame']; j, axis = np.unravel_index(part[f].argmax(), (3, 3))
                    finding['joint'] = int(j + 1); finding['axis'] = ('flexion', 'abduction', 'twist')[axis]
                    finding['component_deg'] = float(rows[f'{side}_finger_components_deg'][f, d * 3 + j, axis])
        for part in ('wrist', 'finger'):
            key = f'{side}_{part}_speed_deg_s'
            if key not in rows:
                continue
            raw = rows[key]
            if part == 'wrist' and f'{side}_wrist_local_speed_deg_s' in rows:
                raw = np.column_stack([raw, rows[f'{side}_wrist_local_speed_deg_s']])
            values = raw if raw.ndim == 1 else np.max(raw, axis=1)
            step = rows[f'{side}_{part}_step_deg']
            if part == 'wrist' and f'{side}_wrist_local_step_deg' in rows:
                step = np.column_stack([step, rows[f'{side}_wrist_local_step_deg']])
            step = step if step.ndim == 1 else np.max(step, axis=1)
            threshold = tol[f'{part}_speed_deg_s']
            flags = values > threshold
            sustained = np.zeros(len(valid), bool)
            # Same finger joint must be fast on successive edges, not alternating fingers.
            for series in (raw[:, None] if raw.ndim == 1 else raw).T:
                for a, b in runs((series > threshold) & valid):
                    if b - a + 1 >= tol['speed_frames']:
                        sustained[a:b + 1] = True
            extreme = (values > threshold) & (step > (30 if part == 'wrist' else 20))
            before = len(out)
            emit(part + '_speed', side, values, flags & (sustained | extreme),
                 'Inspect consecutive source and hand panels around the peak edge (f-1 -> f), including both '
                 'window boundaries. Fix a finger-limit/grip finding first; then verify approach/touch/release '
                 'timing against the source. If timing and endpoints are supported, escalate the schedule/track '
                 'SO(3) transition with source PTS; compare schedule and final pose. Do not lengthen release or '
                 'smooth the whole clip merely to pass this engineering speed trigger.', edge=True, unit='deg/s')
            for finding in out[before:]:
                f = finding['peak_frame']
                finding.update(peak_edge=[f - 1, f], step_deg=float(step[f]),
                               transition=bool(rows[f'{side}_transition'][f]),
                               trigger='sustained' if sustained[f] else 'isolated_extreme',
                               dt_seconds=float(rows['source_seconds'][f] - rows['source_seconds'][f - 1]))
                if part == 'wrist':
                    finding['reference_frame'] = ('local' if raw.ndim > 1 and raw[f, 1] > raw[f, 0] else 'world')
                elif raw.ndim > 1:
                    j = int(np.argmax(raw[f])); finding.update(digit=FINGER_ORDER[j // 3], joint=j % 3 + 1)
    return out


def findings(rows, valid, tol=TOLERANCES):
    """Stretches past a tolerance: [{id, check, side, interval, worst, route}]."""
    tol = at_clip_rate(tol, rows)
    out = []

    def add(check, values, flags, worst, route, side=None, frames=None, soft=None):
        for a, b in stretches(flags & valid, dict(tol, min_frames=frames or tol['min_frames'])):
            w = worst(values[a:b + 1])
            out.append(dict(id=f"{check}{':' + side if side else ''}:{a}-{b}", check=check, side=side, interval=[a, b],
                            worst=round(float(w), 2), route=route(a, b) if callable(route) else route,
                            tier='soft' if soft is not None and w <= soft else tier(check)))
    nan = lambda x: np.nan_to_num(x, nan=0.)
    locals_ = [rows[f'{side}_local_depth_cm'] for side in HANDS if f'{side}_local_depth_cm' in rows]
    seen = np.concatenate(locals_) if locals_ else np.zeros(0)
    local_bias = float(np.nanmedian(seen)) if np.isfinite(seen).any() else 0.   # the depth map's own reading of hands on it

    def single(check, side, values, tolerance, route, detail=None):
        for f in np.flatnonzero(nan(values) > tolerance):
            out.append(dict(id=f'{check}:{side}:{f}', check=check, side=side, interval=[int(f), int(f)],
                            worst=round(float(values[f]), 2), route=route + (detail(f) if detail else ''), tier=tier(check)))
    add('keypoints', rows['keypoint_px'], nan(rows['keypoint_px']) > tol['keypoint_px'], np.nanmax,
        'the body misses the image keypoints: look at the source overlay; a wrong keypoint (occlusion) or a pose the hands or feet hold away')
    add('silhouette', rows['iou'], rows['iou'] < tol['iou'], np.min,
        'the body outline misses the person mask: look at the source overlay for a limb in the wrong place')
    if 'spill' in rows:
        add('spill', rows['spill'], rows['spill'] > tol['spill'], np.max,
            'the body spills past the person in the image (this share of its outline outside the person and the object): a '
            'body bigger than the person leans toward the camera to put its joints on the keypoints, its outline wider than '
            'the person round the head, shoulders and back. Look at the source overlay over the whole clip; the body-only '
            "pass's size_search (summary) shows the sizes tried. Else a limb in the wrong place, or the person mask short")
    if 'pulled_px' in rows:
        def worst_joint(a, b):
            if 'pulled_joint_px' not in rows:
                return ''
            f = a + int(np.argmax(rows['pulled_joint_px'][a:b + 1]))
            return (f" (the worst: the {COCO[int(rows['pulled_joint'][f])].replace('_', ' ')} {rows['pulled_joint_px'][f]:.0f} px "
                    f'further off its keypoint than alone, f{f})')
        add('pulled', rows['pulled_px'], nan(rows['pulled_px']) > tol['pulled_px'], np.nanmax,
            lambda a, b: 'the body misses the image keypoints this much more (the median, px) than the person fitted alone' + worst_joint(a, b)
            + ': holding the object pulls it off the image (on the board: source keypoints green, the person alone yellow, this '
            "fit red). The object is fixed: check the holding interval and the grip (its key on the bench); both right, the "
            'object and the image disagree there: keep it with this board',
            frames=tol['pulled_frames'])
    for side in HANDS:
        add('grip', rows[f'{side}_grip_cm'], nan(rows[f'{side}_grip_cm']) > tol['grip_cm'], np.nanmax,
            'the wrist leaves its grip: the arm cannot reach it with this body, or the image pulls it away; compare the hand board', side)
        from .handtrack import CONTACT
        for check, field, limit, route in (
            ('track_surface', 'track_surface_mm', CONTACT.gap_mm, 'the final skin leaves its named region; inspect the patch contact plan and final hand'),
            ('track_attach', 'track_attach_mm', CONTACT.gap_mm, 'attach accumulates displacement from its original anchors; inspect the contact episode and final skin'),
            ('track_oppose', 'track_oppose', tol['opposition_energy'], 'the declared opposing patches do not oppose across the object; inspect their regions and normals')):
            key = f'{side}_{field}'
            if key in rows:
                add(check, rows[key], nan(rows[key]) > limit, np.nanmax, route, side)
        add('hand_penetration', rows[f'{side}_penetration_mm'], nan(rows[f'{side}_penetration_mm']) > tol['penetration_mm'], np.nanmax,
            'the hand sinks into the object: with supported timing and grip, try op humanfit_repair {"run": RUN}; '
            'inspect its boards and separation.json, then refit its grip if the fixed-target repair is rejected', side, soft=tol['deep_mm'])
        ends = {x for interval in runs(np.isfinite(rows[f'{side}_digits'])) for x in interval}
        edge = lambda a, b: ('' if not {a, b} & ends else ' It begins or ends the hold: where the source shows the hand still '
                             'closing (or already opening), those frames are touch in the semantics, not hold')
        if f'{side}_tips' in rows:          # the digits touching (contact_mm) are shown; the anchored fingertips judge
            tips = rows[f'{side}_tips']
            add('contact', tips, np.isfinite(tips) & (nan(tips) < nan(rows[f'{side}_tips_needed'])), np.nanmin,
                lambda a, b: "a holding hand's fingertips leave where its grip has them on the object (fewer stay than the "
                             'grip needs there; the robot hand takes its contact from the grip): look at the hand board; '
                             'the track or the fit moves the hand on the object there, or the grip is off.' + edge(a, b), side)
        if f'{side}_stay_mm' in rows:
            add('stay', rows[f'{side}_stay_mm'], nan(rows[f'{side}_stay_mm']) > tol['stay_mm'], np.nanmax,
                "a grasping hand's contact skin leaves where its grip touches the object (a hand that grasps holds still on "
                "it): the track or the fit could not keep it there against the image or the body (look at pulled and "
                "keypoints here: the object's pose there, object stage); where the video shows the hand moving along the "
                "object, the semantics mark those frames slide; where it lets go and takes hold again, they split the interval", side)
        add('reach', rows[f'{side}_reach'], nan(rows[f'{side}_reach']) > tol['reach'], np.nanmax,
            'the grip is beyond the arm: the object pose, the body size or the holding interval disagree', side)
        if f'{side}_strap_cm' in rows:
            add('strap', rows[f'{side}_strap_cm'], nan(rows[f'{side}_strap_cm']) > tol['strap_cm'], np.nanmax,
                "the hand's hook is this far (cm) off where the strap it holds reaches: carrying the object, the strap would "
                "stretch or hang slack. The object's pose there (it hangs from the strap), the holding interval, or the "
                "strap's length (summary.json straps; the asset's parts)", side)
        if f'{side}_local_depth_cm' in rows:
            local = rows[f'{side}_local_depth_cm'] - local_bias
            add('hand_object_depth', local, np.abs(nan(local)) > tol['local_depth_cm'], lambda x: np.nanmax(np.abs(x)),
                'the hand and the part of the object it holds disagree with the depth map by different amounts (beyond the '
                "clip's usual difference): the grip or the object's pose there; compare the hand board", side, tol['depth_frames'])
            held = rows[f'{side}_held_depth_cm'] - rows['hand_depth_baseline_cm']
            add('held_depth', held, np.abs(nan(held)) > tol['held_depth_cm'], lambda x: np.nanmax(np.abs(x)),
                'the held part of the object sits off the body in depth, beyond what free hands show here: the object '
                'stage or the body (the body-only hands against the object)', side, tol['depth_frames'])
        add('floor', rows[f'{side}_foot_cm'], rows[f'{side}_planted'] & (np.abs(rows[f'{side}_foot_cm']) > tol['foot_cm']), lambda x: np.max(np.abs(x)),
            'a planted foot is off the floor', side)
        add('finger_bend', rows[f'{side}_bend_deg'], rows[f'{side}_bend_deg'] > tol['bend_deg'], np.max,
            'a finger joint bent past what a hand does: look at the hand board; refit the grip', side)
        if f'{side}_wrist_range_deg' in rows:
            add('wrist_range', rows[f'{side}_wrist_range_deg'], rows[f'{side}_wrist_range_deg'] > tol['wrist_range_deg'], np.max,
                'With source-supported timing and grip, first try op humanfit_repair {"run": RUN}; it compensates at the '
                'forearm while preserving the wrist target and audits every result. Inspect its boards and rejected '
                "proposals. The wrist bends past what a wrist does (flexion 75, extension 70, deviation 30 deg): the hand's turn is out of "
                "the arm's reach. Holding: the grip's turn comes from its key; a grip_conflict or key_turn in this window names "
                "keys that disagree: a misread key is fixed on the bench or rejected in anyhand, and where the video shows the "
                "hand turning on the object, the semantics split the interval there. Free: the keys or dense keys of those frames", side)
        odd = rows[f'{side}_odd_deg']
        add('odd_finger', odd, (odd > tol['odd_deg']) & (odd - rows[f'{side}_odd_key_deg'] > tol['odd_key_deg']), np.max,
            'one finger curled unlike both neighbours, and no key nearby shows it: look at the hand board; refit the grip', side)
        single('key_turn', side, rows[f'{side}_key_deg'], tol['key_deg'],
               'the hand is turned away from its key (AnyHand): compare the reference and the fit on the hand board; '
               'a wrong key (look at the reference) or a grip the object forces')
        single('key_finger', side, rows[f'{side}_key_finger_deg'], tol['key_finger_deg'],
               'a finger curls unlike the key while the hand holds it as the key shows: the key or the object\'s pose there '
               'is off (a finger the surface keeps from its curl); compare the reference and the fit on the hand board',
               lambda f: f" (the {DIGITS[int(rows[f'{side}_key_digit'][f])]})")
        single('key_keypoints', side, rows[f'{side}_key_error'], tol['key_error'],
               'the hand misses the key keypoints in the image: the grip or the object is off at this frame')
        if f'{side}_source_digit_error' in rows:
            distal = rows[f'{side}_source_digit_error']
            worst = np.max(np.nan_to_num(distal, nan=0.), axis=1)
            def digits_route(a, b):
                names = [d for i, d in enumerate(DIGITS) if (distal[a:b+1, i] > tol['key_error']).any()]
                return ('Compare the source crop with the final SMPL-X hand. Both distal joints disagree with the source '
                        'reader relative to the wrist on ' + ', '.join(names) + '. Check finger identity and self-occlusion.')
            add('source_digit', worst, worst > tol['key_error'], np.max, digits_route, side)
    if 'support_residual' in rows:
        add('support', rows['support_residual'], nan(rows['support_residual']) > tol['support'], np.nanmax,
            'the hands and what the object rests on cannot carry its weight (with friction): a holding hand that only '
            'touches it, or a hold the semantics should not have; look at the hand board')
    for side in HANDS:
        if f'{side}_swallow_mm' in rows:
            add('object_in_hand', rows[f'{side}_swallow_mm'], nan(rows[f'{side}_swallow_mm']) > tol['swallow_mm'], np.nanmax,
                'the object enters the hand (a thin part or an end inside its flesh, which skin samples miss): look at the '
                'hand board from the side. With supported timing and grip, try op humanfit_repair {"run": RUN}, inspect '
                'its boards and separation.json; if rejected, refit the grip or the track there', side, soft=tol['deep_mm'])
            add('finger_crossing', rows[f'{side}_crossing'], nan(rows[f'{side}_crossing']) > 0, np.nanmax,
                'a finger goes through the object (its bones go in and out, or its tip ends inside): inspect the source '
                'and side hand board. With supported timing and grip, try op humanfit_repair {"run": RUN} for a local '
                'bone-path repair with fixed targets and all audits. If rejected, inspect separation.json, then refit '
                'the grip or the track there', side, 1)  # an isolated bone crossing still needs its own review
    add('slide', rows['slide_cm'], rows['slide_cm'] > tol['slide_cm'], np.max, 'a planted foot slides: check the foot state')
    if 'balance_cm' in rows:
        beyond = nan(rows['balance_cm']) > np.where(rows['support_feet'] >= 2, tol['balance_cm'], tol['step_cm'])
        add('balance', rows['balance_cm'], beyond, np.nanmax,
            'the centre of mass is beyond the feet on the floor: the body leans toward or away from the camera more than a '
            'person stands (look at the side view), or a foot that carries the body is off the floor. A person who sits, '
            'kneels or leans on something is held up there too: the semantics say so in body_support (the part, the frames, '
            'the surface), and the balance then counts it', frames=tol['balance_frames'])
        for joint in ('knee', 'elbow'):
            add('joint_limit', rows[f'{joint}_limit_deg'], rows[f'{joint}_limit_deg'] > tol['limit_deg'], np.max,
                f'a {joint} bends sideways, twists or overextends past what the joint does: look at the side view', joint)
    add('object', rows['object_cm'], rows['object_cm'] > tol['object_cm'], np.max, 'the body goes through the object')
    add('jump', rows['acceleration_cm'], rows['acceleration_cm'] > tol['acceleration_cm'], np.max, 'a joint jumps between frames')
    from .limb_drift import findings as limb_drift_findings
    return out + _quality_findings(rows, valid, tol) + limb_drift_findings(rows, valid)


MERGED_TIERS = ('soft', 'body', 'evidence', 'depth')
SHARED = ('check', 'side', 'tier', 'unit', 'limb')        # what the stretches of one merged finding have in common


def merge(found):
    """One finding per check, hand and tier where several stretches ask the agent the same question: an arm off its
    keypoints here and again later, the depth map against the hand in each hold, a key's turn at each key. The merged
    finding is the worst stretch's (its numbers, peak frame and route) over the hull `interval`, with every stretch in
    `intervals` and, in `parts`, each stretch's own record (id, interval, worst, peak frame, joint, measurement, and its
    route where that differs): nothing is dropped, and expand() gives the stretches back. Findings of the contact and
    hand tiers stay one per stretch: each is a place where the contact or the hand is wrong and gets its own look and
    decision. A finding already merged passes through."""
    out, groups = [], {}
    for f in found:
        if f.get('parts') or f.get('tier') not in MERGED_TIERS or f.get('interval') is None:
            out.append(f)
        else:
            groups.setdefault(tuple(f.get(k) for k in SHARED), []).append(f)
    for members in groups.values():
        if len(members) == 1:
            out.append(members[0])
            continue
        members = sorted(members, key=lambda f: (f['interval'][0], f['interval'][1]))
        size = lambda f: abs(float(f['worst'])) if f.get('worst') is not None and np.isfinite(float(f['worst'])) else -1.
        head = max(members, key=size)
        first, last = members[0]['interval'][0], max(f['interval'][1] for f in members)
        part = lambda f: {k: v for k, v in f.items() if k not in SHARED and k not in ('board', 'board_frames')
                          and not (k == 'route' and v == head.get('route'))}
        merged = {k: v for k, v in head.items() if k not in ('board', 'board_frames')}
        merged.update(id=f"{head['id'].rsplit(':', 1)[0]}:{first}-{last}x{len(members)}", interval=[int(first), int(last)],
                      intervals=[[int(f['interval'][0]), int(f['interval'][1])] for f in members], stretches=len(members),
                      frames=int(sum(f['interval'][1] - f['interval'][0] + 1 for f in members)), worst_id=head['id'],
                      parts=[part(f) for f in members])
        boards = {f.get('board') for f in members}
        if len(boards) == 1 and None not in boards:      # stretches already shown on one board keep it
            merged['board'] = boards.pop()
        out.append(merged)
    return out


def expand(found):
    """The findings one per stretch again (merge's inverse): a merged finding's parts with what they share."""
    out = []
    for f in found:
        if not f.get('parts'):
            out.append(f)
            continue
        shared = {k: f[k] for k in SHARED if k in f}
        out += [dict(shared, route=f.get('route'), **p) if 'route' not in p else dict(shared, **p) for p in f['parts']]
    return out


def stretches_of(finding):
    """[[first, last], ...] of a finding: its own interval, or a merged finding's stretches."""
    return finding.get('intervals') or [finding['interval']]


def summary(rows, found):
    """The rows' statistics and the findings, the tiers that change how the result looks first (TIERS' order: contact,
    soft, hand, body, then what holds the fixed object against the image and the depth map), each in frame order: the
    boards are numbered so, and an agent reads them so. Stretches that ask the same question are one finding (merge)."""
    found = merge(found)
    order = list(TIERS)
    found = sorted(found, key=lambda f: (order.index(f.get('tier')) if f.get('tier') in order else len(order), f['interval'][0]))
    keys = [k for k in rows if k not in ('frames', 'fps') and not k.endswith('planted')]
    stats = {}
    for k in keys:
        x = np.asarray(rows[k], float); x = x[np.isfinite(x)]
        if len(x):
            stats[k] = dict(median=round(float(np.median(x)), 3), p95=round(float(np.percentile(x, 95)), 3), max=round(float(x.max()), 3))
    # how much of each limb the image measures, and how much the object hides (the rest: the body and time complete it)
    visibility = {}
    for side in HANDS:
        for joint in ARM_JOINTS + LEG_JOINTS:
            name = f'{side}_{joint}'
            if f'{name}_px' in rows and f'{name}_hidden' in rows:
                visibility[name] = dict(measured=round(float(np.isfinite(np.asarray(rows[f'{name}_px'], float)).mean()), 3),
                                        hidden=round(float(np.mean(rows[f'{name}_hidden'])), 3))
    return dict(stats=stats, findings=found, status='findings' if found else 'clean', **(dict(visibility=visibility) if visibility else {}))
