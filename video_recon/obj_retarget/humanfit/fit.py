"""One temporal optimisation of the whole person (Adam over all frames together).

Variables: per frame a root rotation correction, offsets of the 21 body joints and the
head's camera position; one body size (log scale, free only in the scale pass). Finger
poses come from the schedule (grips while holding, else the hand keys, else a relaxed hand).
HandTrack-covered frames additionally optimize right-local finger corrections with per-joint
uncertainties and evaluate the shared contact plan on the final SMPL-X skin. Their
composed anatomical angles have a stiff soft limit; actual local corrections have
source-time acceleration regularization and, for solved tracks, a per-joint sigma cap.

Terms (mean squared residual over its tolerance, times a weight):
  keypoints    body joints on the source keypoints (Sapiens COCO-17). Limbs: robust, but wide in the first
               iterations (limb_wide) and narrowing to robust by limb_anneal of them, so a leg the start pose
               put 30-60 px off is pulled in (a stride out from behind a cabinet) before outliers
               stop pulling (the clip keeps the detector's left and right limbs consistent over time, clip.py).
               A keypoint on the visible background behind the person keeps background_weight of its weight:
               were the limb there, the camera would see it. When both of a pair (ankles, knees, wrists, elbows) sit
               on one pixel (within collapse of the person's height), the detector has put a hidden limb on the
               seen one: the lower-scored keeps collapse_weight (a back ankle behind a cabinet).
               The nose and eyes count as far as the face turns toward the camera (face_shown)
  inside       body surface inside the person or object mask, except where the depth map shows something in front
               of it at its pixel (a cabinet the person walks out from behind); cover: person pixels near it
  floor        planted feet on the floor; slide: planted feet still; penetration: none below
  balance      the centre of mass over what holds the body up (balance.py): the feet on the floor and the body parts
               the semantics say rest on something (body_support: a seat under the pelvis, a wall behind the back, a
               knee or an elbow), within balance_cm of their support with both feet down or a part resting and step_cm
               on one foot (a step carries it from one foot to the other): the camera cannot see how far a body leans
               toward or away from it
  limits       knees and elbows bend as hinges: little sideways bend or twist, no overextension
  wrist        the wrists within their range (body.WRIST_LIMITS: flexion, deviation, their own twist) and the forearm's turn at
               the elbow within ELBOW_TWIST_DEG. A hand held to a grip is measured with the grip's turn against the forearm
               (by the grip's weight): the arm reaches the grip within the range, the hand keeps its place on the object
  posture      (scale and fit passes) the trunk (pelvis to neck) within posture_deg of the person fitted alone (body_only;
               else Human3R's start): holding hands do not drag the body over. Beyond it a grip cannot be reached
               naturally, which the audit shows (pulled, reach), rather than a body bent to it. The shoulder line is
               left to the fit: the person alone turns it in depth as the image allows, and held to that, one clip's right
               hand left its grip by 0.9 cm and the silhouette fit worse (IoU .747 -> .736)
  object       no body surface inside the object (hands excluded)
  near         (scale pass) a holding hand's palm at the object's surface
  grip         (fit pass) a holding hand's wrist on its grip on the object (position and
               rotation); approach/release frames follow weaker
  hand_object  (fit pass) no hand surface inside the object
  stay         (fit pass) a grasp's contact skin (its grip's, pipeline.schedule) where it touches the object, within
               stay_mm, on the person's own skin: the track keeps the hand model the grips are fitted with there, and
               the full SMPL-X skin sits 2-5 mm off it at the same pose (its pose correctives)
  body_depth   the observed depth (MoGe on the scene) at the visible body surface, hands excluded: mainly
               relative (each frame's mean log offset removed: which part is in front of which), plus a weak
               absolute term on that offset (monocular depth of a person is off as a whole by some per cent)
  hand_keys    at the hand keys of hands that do not hold (hands.py): the wrist turned as the key shows and the
               hand's joints on the key's keypoints (holding keys already shaped their grips; the keys of a tracked
               approach or release, the track)
  dense_keys   the same for the weak per-frame keys of the source frames (dense.py), weighted by their confidence
               over all frames (they do not dilute the strong keys)
  smooth       joint accelerations, distal joints allowed more (SMOOTH_SCALE), and the elbows' and wrists' own turns
               (turn_deg: a forearm twisting about its axis moves no joint); pose, depth: start pose and depth
               (weak); size: scale prior

Before the fit pass, each arm with a grip target is turned until its wrist meets the grip (place_arms): the fit starts
from the hands where the track put them, on the object, not from the scale pass's hands.
"""
import time

import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle

from . import units
from .feet import plan, views
from .keypoints import SMPLX_OF_COCO
from .losses import spread_points, silhouette_targets, robust, linear_tail, masked_mean, soft_min
from .balance import SOLE, centre_of_mass, floor_axes, support_gap, supports
from .body import HANDS, WRISTS, ROTVEC_BASE
from .hands import openpose_of_body, tolerance_px

TORSO_KEYPOINTS = [0, 1, 2, 3, 4, 5, 6, 11, 12]
LIMB_KEYPOINTS = [7, 8, 9, 10, 13, 14, 15, 16]
FOOT_POINTS = {'left': (62, 60, 61), 'right': (65, 63, 64)}      # heel, big toe, small toe
KNUCKLES = (25, 31, 40, 46)        # index and pinky bases: a wrist turning about its forearm moves them, not the wrist
NOSE = 55
SMOOTH_JOINTS = tuple(range(22)) + KNUCKLES + (60, 61, 62, 63, 64, 65)
# acceleration each of them may have, in smooth_cm: the trunk and head 1, knees, elbows and wrists 2, ankles, feet, toes,
# heels and knuckles 4 (a swinging foot speeds up and stops within a few frames; one tolerance for all held one clip's
# stride back; at 4 the wrists followed noisy hand evidence, 3-12 cm a frame; without the knuckles a
# free hand nothing showed kept its start's turns, one clip's wrists 60° in one frame, 12-16° with them). Where the nose
# and eyes do not count, the nose too, as the head: nothing else holds the head's turn (one head nodded 28° in two
# frames); only there, as a change of every frame's smoothing moved the scale pass and so a nearly tied grip
SMOOTH_SCALE = tuple(2. if j in (4, 5, 18, 19, 20, 21) else 4. if j in (7, 8, 10, 11) + KNUCKLES or j >= 60 else 1.
                     for j in SMOOTH_JOINTS)
PAIRS = ((7, 8), (9, 10), (13, 14), (15, 16))                     # COCO elbows, wrists, knees, ankles
FACE_KEYPOINTS = [0, 1, 2]                                         # COCO nose and eyes (the ears show from behind too)
HAND_JOINTS = [20, 21] + list(range(25, 55))

DEFAULTS = dict(
    iterations=500, lr=.01, fit_shape=False, joint_object=False, object_depth_cm=3., object_turn_deg=5.,
    keypoint_px=4., keypoint_score=.3, inside_px=2., cover_px=3., surface_points=1500, cover_points=200,
    floor_cm=1., near_floor_cm=2., unknown_floor_cm=4., slide_cm=.5, pivot_slide_cm=2., penetration_cm=.5,
    object_cm=.5, near_cm=2., palm_gap_cm=1.5, grip_cm=1.5, grip_deg=8., follow_weight=.3, hand_object_cm=.3, rope_cm=1., strap_object_cm=.6,
    stay_mm=5.,
    handtrack_limit_margin_deg=2., handtrack_limit_sigma_deg=1.,
    handtrack_accel_deg_s2=900., handtrack_correction_sigma=3.,
    place_iterations=200, place_lr=.02,   # place_arms before the fit pass (0: start from the scale pass as it is)
    place_image_cm=2.,                    # ... its shoulders and elbows moving across the line of sight cost beyond this
    smooth_cm=.5, turn_deg=5., step_turn_deg=35., pose_deg=25., root_deg=30., depth_m=.5, size_sigma=.08, feet={},
    stop_at_skin_resolution=True, body_depth_sigma=.03, body_depth_offset=.08, depth_refresh=100, depth_points=3000, depth_edge_px=2, depth_visible_cm=2.,
    hand_key_deg=30., hand_key_fraction=.08, dense_deg=40., dense_fraction=.15,
    occlusion=.15,                     # a surface point is hidden where the depth map is this share nearer than it
    limb_wide=16., limb_anneal=.6, background_weight=.2, keypoint_ring_px=4, collapse=.03, collapse_weight=.1,
    hidden_weight=.15, hidden_ring=.015, hidden_person=.25,   # a keypoint the object hides (hidden_keypoints): a weak prior
    face_seen_deg=100., face_away_deg=120.,   # nose and eyes: full weight with the face this near the camera, none past
    support_cm=2.5, balance_cm=5., step_cm=8., balance_tolerance_cm=5.,    # sole points this near the floor hold the body up
    knee_varus_deg=5., knee_twist_deg=20., elbow_abduction_deg=10., overextension_deg=5., limit_deg=5.,
    posture_deg=12.,                   # the trunk: free within this of the person alone
    weights=dict(object_pose_prior=1., object_outline=1., betas_reg=1., keypoints=4., inside=2., cover=2., floor=5., slide=5., penetration=20., object=10., near=3.,
                 grip=8., hand_object=10., smooth=2., pose=.5, depth=.05, size=1., body_depth=1., body_offset=.2, hand_keys=2.,
                 dense_keys=2., balance=2., limits=4., rope=8., stay=10., wrist=4., posture=4.,
                 handtrack=1., handtrack_rows=1., handtrack_limits=1000., handtrack_smooth=10.,
                 bone_crossing=0.),    # >0: a hand near the object keeps its bones out of it (handtrack.crossing_energy);
                                       # off until it holds on real clips (at 10 two clips' hands went deeper elsewhere)
)


# Tolerances that hold per reference frame (units.py: 1/30 s), converted to the clip's frame rate in one place
# (Problem.__init__): smooth_cm is centimetres per reference frame squared (0.5: 4.5 m/s^2), turn_deg degrees per
# reference frame squared. Everything else is a length of the person, an angle or a pixel count.
TIME = dict(smooth_cm='acceleration', turn_deg='acceleration', step_turn_deg='speed')


SIZES = (.7, .8, .9, 1., 1.1, 1.2)        # size_search: the starts, times the baseline's body size


def grounded_at_size(clip, body, rotvec, translation, size):
    """Camera head translation for `size` anchored at each frame's lowest sole joint (instead of hanging from the head),
    after aligning initial depth with scene-calibrated MoGe person depth and lifting underground soles onto the floor."""
    t0 = np.array(translation, dtype=float, copy=True)
    if not np.any(clip.valid):
        return t0
    T = body.tensor
    sole_ids = list(FOOT_POINTS['left']) + list(FOOT_POINTS['right'])
    torso_ids = [0, 3, 6, 9, 12, 16, 17]
    with torch.no_grad():
        rv = T(rotvec)
        root = axis_angle_to_matrix(rv[:, 0])
        ids = torch.arange(clip.n, device=body.device)
        t_cur = T(t0)
        # 1. Align clip-wide viewing-ray depth with calibrated MoGe depth on the person mask when systematically off (>5%)
        depth = getattr(clip, 'depth', None)
        people = getattr(clip, 'people', None)
        if depth is not None and people is not None:
            _, j_init = body(root, rv, t_cur, ids, 1.)
            ratios = []
            for f in np.flatnonzero(clip.valid):
                own = depth[f][people[f] & (depth[f] > 0)]
                z_mod = float(j_init[f, torso_ids, 2].median())
                if len(own) >= 32 and z_mod > 1e-3:
                    ratios.append(float(np.median(own)) / z_mod)
            if ratios:
                lam = float(np.clip(np.median(ratios), 0.75, 1.25))
                if abs(lam - 1.0) > 0.05:
                    t_cur = t_cur * lam
        if clip.floor_point is None:
            return t_cur.cpu().numpy()
        # 2. Lift any underground soles onto the scene floor along floor_normal
        _, j1 = body(root, rv, t_cur, ids, 1.)
        fp = T(clip.floor_point)
        fn = torch.nn.functional.normalize(T(clip.floor_normal), dim=1)
        soles = j1[:, sole_ids]
        heights = ((soles - fp[:, None]) * fn[:, None]).sum(-1)
        k_min = heights.argmin(dim=1)
        row_ids = torch.arange(clip.n, device=body.device)
        h_min = heights[row_ids, k_min]
        below = torch.clamp(h_min, max=0.0)
        if bool((below < 0).any()):
            t_cur = t_cur - below[:, None] * fn
        # 3. Scale upward/downward about each frame's standing lowest sole joint rather than about the head
        if abs(float(size) - 1.0) > 1e-6:
            _, j_grounded = body(root, rv, t_cur, ids, 1.)
            j_low = j_grounded[:, sole_ids][row_ids, k_min]
            t_cur = t_cur + (1.0 - float(size)) * (j_low - t_cur)
        return t_cur.cpu().numpy()


def size_search(problem_at, sizes=SIZES, iterations=200, log=print):
    """The body size the evidence picks, for a pass to refine (docs/HUMANFIT.md, Size): a short pass (`iterations`) from
    each of `sizes` times the baseline's size, the body scaled about itself where it stands (the floor and the object
    say where that is), ranked by its evidence: every term but the size prior, which each start centres on itself.
    problem_at(size, options) -> a Problem starting at that size. Returns the best start and the table.

    One pass moves the size little from where it starts, as the pose takes up the difference first: one clip's person
    started at 0.9 of the Human3R size stayed at 0.83, started at 1.0 at 0.89, and from 0.74 kept 0.74, which fitted the
    image best by far (IoU .77 against .70 and .62, keypoints 3.5 px against 6 and 9; the larger bodies leaned forward
    to put their joints on the keypoints, their outline spilling past the person). From 0.9 and from 1.0 the search
    picked starts 0.80 and 0.70 of them, and both passes ended at 0.73-0.74. Scaled about the camera instead (the image
    seeing the same person at each start), the bodies left the floor's and the object's depth and came back worse."""
    rows = []
    for size in sizes:
        problem = problem_at(size, dict(iterations=iterations))
        report = problem.solve(log=lambda *a, **k: None)
        evidence = report['total'] - problem.o['weights']['size'] * report['terms'].get('size', 0.)
        rows.append(dict(start=round(float(size), 4), size=round(report['size'], 4), evidence=round(float(evidence), 3)))
        log(f"size search: from {size:.3f} to {report['size']:.3f}, evidence {evidence:.3f}")
    best = min(rows, key=lambda r: r['evidence'])
    return best['start'], rows


def held_excess(body, root, rotvec, side, rotation):
    """(n, 3) how far (radians) a wrist would bend past its range to turn the hand as `rotation` (n, 3, 3 camera) from
    the forearm as it is, the trunk above the collar held as it is (no gradient reaches it)."""
    from pytorch3d.transforms import matrix_to_axis_angle
    from .body import ELBOWS
    forearm = root.detach()
    for j in body.chain(ELBOWS[side]):
        turn = axis_angle_to_matrix(rotvec[:, j])
        forearm = forearm @ (turn if j in ARMS[side] else turn.detach())
    return body.hands[side].wrist_excess(matrix_to_axis_angle(forearm.transpose(1, 2) @ rotation))


def wrist_cost(body, root, rotvec, limit_deg, goals=None, allowance=None, robust=False):
    """(n,) both wrists beyond their range and both forearms turned past ELBOW_TWIST_DEG at the elbow, squared over
    limit_deg (the elbows' twist is about x, the arms' rest axis, as their hinge limits take it). goals: per side
    (rotation (n, 3, 3) camera, weight (n,) in [0, 1]) of a hand held to a grip: by that weight, the wrist is measured
    with the grip's turn against the forearm (held_excess), so the arm reaches the grip within the range and the hand
    keeps its place on the object (measured at the hand's own turn, the hand gave way instead: one clip's right hand went
    12 mm into it). allowance: per side (n, 3) the part of that the arm alone could not remove (place_arms), which is
    not pressed further: there the grip's turn (its key) is what is wrong, and the audit's wrist_range says so. Pressed,
    it turned one clip's whole body off the image (IoU .78 -> .75, the trunk 31 deg off the person alone), through the
    grip pulling the wrist back after the arm turned. robust: linear far past the range instead of squared (place_arms:
    a grip far out of reach does not outweigh the image there)."""
    from .body import ELBOW_TWIST_DEG
    tolerance = np.deg2rad(limit_deg)
    cost_of = (lambda x: 2 * (torch.sqrt(1 + (x / tolerance).square()) - 1)) if robust else (lambda x: (x / tolerance).square())
    total = cost_of(torch.relu(rotvec[:, [18, 19], 0].abs() - np.deg2rad(ELBOW_TWIST_DEG))).sum(-1)
    for side in HANDS:
        cost = cost_of(body.hands[side].wrist_excess(rotvec[:, WRISTS[side]])).sum(-1)
        if goals and side in goals:
            rotation, w = goals[side]
            excess = held_excess(body, root, rotvec, side, rotation)
            if allowance is not None:
                excess = torch.relu(excess - allowance[side])
            cost = (1 - w) * cost + w * cost_of(excess).sum(-1)
        total = total + cost
    return total


def tilt(a, b):
    """(n,) angle (radians) between direction vectors (n, 3)."""
    cosine = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp(min=1e-9)
    return torch.arccos(cosine.clamp(-1 + 1e-6, 1 - 1e-6))


ARMS = {'left': (13, 16, 18, 20), 'right': (14, 17, 19, 21)}     # collar, shoulder, elbow, wrist


def place_arms(body, root, rotvec, translation, ids, size, targets, o, wrists=False):
    """Offsets (n, 21, 3) of the body joints that turn each arm with a grip target (collar, shoulder, elbow, wrist) until
    its wrist meets the grip (place and turn, the fit's grip term), within the elbow's hinge, nothing else moving, and how
    far the wrists were from their grips before and after. targets: per side (goal (n, 3), rotation (n, 3, 3), weight
    (n,)), camera. The scale pass draws a holding palm to the object's surface and can leave the hand inside it for a
    few frames, centimetres in and tens of degrees turned; the fit, which keeps hands out of the object, then pulls the
    neighbours out but leaves the middle frames in, off their grip.
    wrists: a second pass from the placed arms, turning them toward the wrists' range (wrist_cost, robust) with their
    shoulders and elbows held where they are but along the camera's line of sight, which the image does not see; the
    first pass, which reaches the grips, may move them anywhere."""
    from .body import WRISTS as WRIST
    n, s = len(ids), body.scale * size
    weight = {side: t[2] for side, t in targets.items()}
    frames = torch.nonzero(sum(w > 0 for w in weight.values()) > 0)[:, 0]
    offsets = torch.zeros(n, 21, 3, device=body.device)
    if not len(frames):
        return offsets, None
    mask = torch.zeros(len(frames), 21, 1, device=body.device)
    for side, w in weight.items():
        for j in ARMS[side]:
            mask[:, j - 1] = torch.maximum(mask[:, j - 1], (w[frames] > 0).float()[:, None])
    d = torch.zeros(len(frames), 21, 3, device=body.device, requires_grad=True)
    over = lambda x, limit: (torch.relu(x - np.deg2rad(limit)) / np.deg2rad(o['limit_deg'])).square()

    def errors(r):
        _, joints = body(root[frames], r, translation[frames], ids[frames], size)
        out = {}
        for side, (goal, rotation, w) in targets.items():
            R = body.rotation(root[frames], r, WRIST[side])
            cosine = ((R.transpose(1, 2) @ rotation[frames]).diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2
            out[side] = ((joints[:, WRIST[side]] - goal[frames]).norm(dim=-1) / s, cosine, w[frames])
        return out, joints

    # shoulders and elbows stay where the image has them, moving along the camera's line of sight only (which it does
    # not see): turned to the wrist's range without it, the arm swung one clip's right elbow 14 px further off its keypoint
    seen = sorted({j for side in targets for j in ARMS[side][1:3]})
    with torch.no_grad():
        start = body(root[frames], rotvec[frames], translation[frames], ids[frames], size)[1][:, seen]
        ray = torch.nn.functional.normalize(start, dim=-1)

    def across(joints):
        moved = joints[:, seen] - start
        return ((moved - (moved * ray).sum(-1, keepdim=True) * ray).norm(dim=-1) / s / (o['place_image_cm'] / 100)).square().mean()

    def stats(found):
        rows = [(e[w > 0], c[w > 0]) for e, c, w in found.values() if (w > 0).any()]
        cm = torch.cat([e for e, _ in rows]) * 100
        deg = torch.rad2deg(torch.arccos(torch.cat([c for _, c in rows]).clamp(-1, 1)))
        return dict(wrist_cm=dict(median=round(float(cm.median()), 2), max=round(float(cm.max()), 2)),
                    turn_deg=dict(median=round(float(deg.median()), 1), max=round(float(deg.max()), 1)))
    pose = lambda: torch.cat([rotvec[frames, :1], rotvec[frames, 1:22] + d * mask, rotvec[frames, 22:]], 1)
    with torch.no_grad():
        before = stats(errors(rotvec[frames])[0])
    optimizer = torch.optim.Adam([d], lr=o['place_lr'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, o['place_iterations'], eta_min=o['place_lr'] * .05)
    for _ in range(o['place_iterations']):
        r = pose()
        found, joints = errors(r)
        grip = sum((w * ((e / (o['grip_cm'] / 100)) ** 2 + (1 - c) / (1 - np.cos(np.deg2rad(o['grip_deg']))))).sum()
                   for e, c, w in found.values()) / sum((w[frames] > 0).sum() for w in weight.values())
        elbows = r[:, [18, 19]]
        limits = (over(elbows[..., 2].abs(), o['elbow_abduction_deg']).sum(1) + over(elbows[:, 0, 1], o['overextension_deg'])
                  + over(-elbows[:, 1, 1], o['overextension_deg'])).mean()
        prior = ((d * mask).norm(dim=-1) / np.deg2rad(o['pose_deg'])).square().sum(1).mean()
        total = o['weights']['grip'] * grip + o['weights']['limits'] * limits + o['weights']['pose'] * prior
        if wrists:
            goals = {side: (rotation[frames], w[frames]) for side, (_, rotation, w) in targets.items()}
            total = (total + o['weights']['wrist'] * wrist_cost(body, root[frames], r, o['limit_deg'], goals, robust=True).mean()
                     + o['weights']['keypoints'] * across(joints))
        optimizer.zero_grad(); total.backward(); optimizer.step(); schedule.step()
    with torch.no_grad():
        offsets[frames] = d * mask
        return offsets, dict(frames=len(frames), before=before, after=stats(errors(pose())[0]))


def hidden_keypoints(clip, ring=.015, person=.25, score=.3):
    """(n, 17) keypoints the object hides: the image shows the object at the keypoint's pixel, not the person, and the
    person covers less than `person` of a disc of `ring` times the person's height about it (a limb in front of the
    object whose mask misses a sliver still has its own pixels round it). The detector still scores such a joint
    0.8-0.9 (a box carried in front of the legs, a shoulder behind a lifted crate): a guess, not a measurement."""
    from .feet import person_heights
    n, H, W = clip.people.shape
    out = np.zeros(clip.keypoints.shape[:2], bool)
    heights = person_heights(clip.people)
    height = float(np.nanmedian(heights)) if np.isfinite(heights).any() else H
    r = max(2, int(round(ring * height)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = (xx ** 2 + yy ** 2) <= r * r
    dy, dx = yy[disc], xx[disc]
    for f in range(n):
        x, y = np.round(clip.keypoints[f, :, 0]).astype(int), np.round(clip.keypoints[f, :, 1]).astype(int)
        for j in np.flatnonzero((x >= 0) & (x < W) & (y >= 0) & (y < H) & (clip.keypoint_scores[f] >= score)):
            if clip.object_mask[f, y[j], x[j]] and not clip.people[f, y[j], x[j]]:
                around = clip.people[f, np.clip(y[j] + dy, 0, H - 1), np.clip(x[j] + dx, 0, W - 1)]
                out[f, j] = around.mean() < person
    return out


def plausible(clip, o):
    """Per frame and keypoint, a factor on its weight: background_weight where its pixel shows what lies behind the
    person (not the person or the object within keypoint_ring_px, nor anything nearer that can hide a limb),
    collapse_weight for the lower-scored of a pair drawn on one pixel, and hidden_weight where the object hides the
    joint (hidden_keypoints): a prior the clear frames on either side and the body outweigh, not a measurement."""
    from scipy.ndimage import binary_dilation
    from .feet import person_heights
    out = np.ones(clip.keypoints.shape[:2])
    if getattr(clip, 'object_mask', None) is not None and o.get('hidden_weight', 1.) < 1:
        out[hidden_keypoints(clip, o['hidden_ring'], o['hidden_person'], o['keypoint_score'])] = o['hidden_weight']
    height = person_heights(clip.people)
    for a, b in PAIRS:                                  # one limb of a pair drawn on the other: the lower score is hidden
        close = np.linalg.norm(clip.keypoints[:, a] - clip.keypoints[:, b], axis=-1) < o['collapse'] * np.nan_to_num(height)
        lower = np.where(clip.keypoint_scores[:, a] <= clip.keypoint_scores[:, b], a, b)
        out[np.flatnonzero(close), lower[close]] = o['collapse_weight']
    if clip.depth is None:
        return out
    H, W = clip.people.shape[1:]
    ring = np.ones((2 * o['keypoint_ring_px'] + 1,) * 2, bool)
    for f in range(clip.n):
        d, person = clip.depth[f], clip.people[f]
        own = d[person & (d > 0)]
        if not len(own):
            continue
        shown = binary_dilation(person | clip.object_mask[f], ring) | ((d > 0) & (d < np.median(own) * (1 - o['occlusion'])))
        x, y = np.round(clip.keypoints[f, :, 0]).astype(int), np.round(clip.keypoints[f, :, 1]).astype(int)
        inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        out[f, inside] *= np.where(shown[y[inside], x[inside]], 1., o['background_weight'])
    return out


def face_shown(joints, seen_deg, away_deg):
    """Per frame, how much the nose and eyes count: 1 while the face (SMPL-X ears 58/59 to nose 55) is within
    seen_deg of the camera, 0 past away_deg, linear between. The detector still puts them on the back of a head,
    scored 0.5-1 (walking away: on its right edge, a profile), and the fit turned the face up to
    55 deg to meet them."""
    ears = (joints[:, 58] + joints[:, 59]) / 2
    face = joints[:, NOSE] - ears
    cosine = (face * -ears).sum(-1) / (face.norm(dim=-1) * ears.norm(dim=-1)).clamp(min=1e-12)
    angle = torch.rad2deg(torch.arccos(cosine.clamp(-1., 1.)))
    return ((away_deg - angle) / (away_deg - seen_deg)).clamp(0., 1.)


def occluders(depth, people):
    """The depth map where something can hide the person: off their own pixels, which show the person whatever depth
    the map reads there (0: nothing known)."""
    return np.where(people, 0, depth).astype(np.float32)


def made_once(clip, name, options, arrays, make):
    """make(), a value of the clip's own data, made once for the clip. arrays: everything of the clip it reads; options:
    the option values it reads. Every Problem of a clip made its silhouette distances, its keypoints' plausibility and
    its usable depth pixels again (half a minute of image morphology on 600 frames), and a person-alone pass makes
    seven Problems of one clip. The stored value serves as long as those arrays hold the same bytes (their checksums
    are part of its key: a pass that edits the clip's keypoints or masks gets its own)."""
    import zlib
    key = (name, tuple(options), tuple(None if a is None else (np.shape(a), str(np.asarray(a).dtype), zlib.crc32(np.ascontiguousarray(a)))
                                       for a in arrays))
    memo = clip.__dict__.setdefault('_made_once', {})
    if key not in memo:
        memo[key] = make()
    return memo[key]


def options_with(options):
    options = dict(options or {})
    merged = dict(DEFAULTS, **options)
    merged['weights'] = dict(DEFAULTS['weights'], **options.get('weights', {}))
    return merged


class Problem:
    """stage 'body': the person alone (free size, no object: the body-only pass, whose hands check the
    object stage); stage 'scale': free body size, holding hands drawn to the object's surface;
    stage 'fit': fixed size, holding hands on their grips."""

    def __init__(self, clip, body, geometry, fingers, stage, start=None, grips=None, options=None, keys=(), ropes=(), reference=None):
        """reference: dict(joints (n, J, 3) camera, valid (n,)) of the person fitted alone, the posture the holding hands
        may not drag the body far from; None: Human3R's start."""
        self.clip, self.body, self.stage = clip, body, stage
        self.o = units.at_rate(options_with(options), clip, TIME)          # per reference frame -> per frame of this clip
        self.device = device = body.device
        T = self.T = body.tensor
        # what stays still or moves smoothly does so in a fixed frame, not in the camera (units.steady; None: at rest)
        fixed = units.steady_of(clip)
        self.steady = None if fixed is None else T(fixed)
        n, self.s = clip.n, body.scale
        self.ids = torch.arange(n, device=device)
        start = start or dict(rotvec=clip.rotvec, translation=clip.root_translation, size=1.)
        rv = np.array(start['rotvec'], dtype=float, copy=True)
        for side in HANDS:                                               # the finger schedule
            rv[:, ROTVEC_BASE[side]:ROTVEC_BASE[side] + 15] = fingers[side]
        self.rv0 = T(rv)
        self.root0 = axis_angle_to_matrix(self.rv0[:, 0])
        self.t0 = T(start['translation'])
        self.size0 = float(start.get('size', 1.))
        self.K = T(clip.K)
        with torch.no_grad():
            _, self.j0 = body(self.root0, self.rv0, self.t0, self.ids, self.size0)
        self.valid = T(clip.valid)
        if reference is not None:
            self.reference, self.reference_valid = T(reference['joints']), T(np.asarray(reference['valid'], float) * clip.valid)
        else:
            with torch.no_grad():
                rv = T(clip.rotvec)
                _, self.reference = body(axis_angle_to_matrix(rv[:, 0]), rv, T(clip.root_translation), self.ids, 1.)
            self.reference_valid = self.valid
        self.allowance = None                  # per side: the wrist excess the arm alone could not remove (solve, place_arms)
        self.follow = None                     # local repair (local.py): (n, J) weights of joints held near the reference,
        self.follow_anchor = None              # each measured from its anchor joint (J,): the limb's pose, not its place
        self.extra_predictions = [(r['kind'],r['indices'],T(r['points']),T(r['sigma']),T(r['confidence']))
                                  for r in getattr(clip,'extra_predictions',[])]
        self.keypoints = T(clip.keypoints)
        masks = (clip.people, getattr(clip, 'object_mask', None), clip.depth)
        likely = made_once(clip, 'plausible', [self.o.get(k) for k in ('hidden_weight', 'hidden_ring', 'hidden_person', 'keypoint_score',
                                                                    'collapse', 'collapse_weight', 'keypoint_ring_px', 'occlusion',
                                                                    'background_weight')],
                           (clip.keypoints, clip.keypoint_scores) + masks, lambda: plausible(clip, self.o))
        weight = np.where(clip.keypoint_scores >= self.o['keypoint_score'], clip.keypoint_scores, 0.) * likely
        completed = getattr(clip, 'legs_completed', None)
        if completed is not None and completed.any():          # legs completed standing: their knee and ankle keypoints
            weight[np.ix_(np.flatnonzero(completed), [13, 14, 15, 16])] = 0.     # are guesses of hidden limbs (clip.standing)
        self.keypoint_weight = T(weight)
        self.progress = 1.                                               # share of the iterations done (solve sets it)
        # the knuckles keep a free hand from turning between frames; the scale pass leaves them out, as its pose starts the
        # grips (smoothing them there changed one clip's grip, and its hand then closed through the handle)
        kept = [i for i, j in enumerate(SMOOTH_JOINTS) if stage != 'scale' or j not in KNUCKLES]
        self.smooth_ids, self.smooth_scale = [SMOOTH_JOINTS[i] for i in kept], T([SMOOTH_SCALE[i] for i in kept])
        template = body.model.v_template.detach().cpu().numpy()
        self.surface = torch.as_tensor(spread_points(template, self.o['surface_points']), device=device)
        outside, cover, cover_weight = made_once(clip, 'silhouette_targets', [self.o['cover_points']], masks[:2],
                                                 lambda: silhouette_targets(clip.people, clip.object_mask, self.o['cover_points']))
        self.outside, self.cover, self.cover_weight = T(outside)[:, None], T(cover), T(cover_weight)
        self.width, self.height = clip.size
        weights = body.model.lbs_weights.detach().cpu().numpy()
        hand = weights[:, HAND_JOINTS].sum(1) > .3
        self.body_points = self.surface[torch.as_tensor(~hand[self.surface.cpu().numpy()], device=device)]
        # no floor in the scene (only the upper body over a table): no floor, penetration or balance terms; the floor's
        # normal stands in for the up direction and its point for the camera's origin (slide is measured across it)
        self.has_floor = clip.floor_point is not None
        self.floor_point = T(clip.floor_point if self.has_floor else np.zeros((n, 3)))
        self.floor_normal = torch.nn.functional.normalize(T(clip.floor_normal if self.has_floor else clip.up), dim=1)
        self.floor_axes = floor_axes(self.floor_normal)
        if clip.object_pose is not None:
            self.R_obj, self.t_obj = T(clip.object_pose[:, :3, :3]), T(clip.object_pose[:, :3, 3])
        self.grid = geometry                                             # None: no object (stage 'body')
        # feet
        self.feet = plan(clip.feet, clip.keypoints, clip.keypoint_scores, clip.people, clip.valid, self.o['feet'], floor=self.has_floor,
                         fps=units.fps_of(clip), view=views(clip, self.j0.cpu().numpy()) if self.steady is not None else None)
        planted = np.stack([self.feet[s]['planted'] for s in FOOT_POINTS], 1)
        near = np.stack([self.feet[s]['near'] for s in FOOT_POINTS], 1)
        state = np.stack([clip.feet[s] for s in FOOT_POINTS], 1)
        self.planted, self.near_floor = T(planted), T(near)
        self.unknown = T(np.all(state == 'unknown', 1) & ~(planted | near).any(1) & clip.valid & self.has_floor)
        self.slide_runs = [(i, a, b, 'fixed') for i, s in enumerate(FOOT_POINTS) for a, b in self.feet[s]['runs']]
        self.slide_runs += [(i, a, b, 'pivot') for i, s in enumerate(FOOT_POINTS) for a, b in self.feet[s]['pivots'] if b > a]
        # body parts the semantics say rest on something (a seat under the pelvis, a wall behind the back): with the feet,
        # what holds the body up (balance.supports)
        resting_joints, resting = supports(clip, n)
        self.resting_joints = [int(j) for j in resting_joints]
        self.resting = torch.as_tensor(resting, device=device) if len(resting_joints) else None
        # hands
        self.holding = {s: T(clip.holding(s)) for s in HANDS}
        self.palm_ids = {s: torch.as_tensor(body.hands[s].vertices[body.hands[s].region_ids[-1].cpu().numpy()], device=device)
                         for s in HANDS}
        # a holding hand and its forearm stay out of the object (the elbow turns the forearm clear of it)
        from .body import ELBOWS, FINGER_BASE
        self.hand_ids = {}
        for s in HANDS:
            arm = [ELBOWS[s], WRISTS[s]] + list(range(FINGER_BASE[s], FINGER_BASE[s] + 15))
            self.hand_ids[s] = torch.as_tensor(np.flatnonzero(weights[:, arm].sum(1) > .5)[::3], device=device)
        self.grips = grips
        self.handtracks, self.d_fingers = {}, {}
        finger_seconds = None
        if stage == 'fit':
            self.goal, self.goal_rotation, self.goal_weight, self.near_object = {}, {}, {}, {}
            for s in HANDS:
                g = grips[s]
                self.goal[s] = T(np.einsum('nij,nj->ni', clip.object_pose[:, :3, :3], g['position']) + clip.object_pose[:, :3, 3])
                self.goal_rotation[s] = T(clip.object_pose[:, :3, :3] @ g['rotation'])
                strapped = np.asarray(g.get('strap', np.zeros(len(g['weight']), bool)), bool)
                self.goal_weight[s] = T(np.where(strapped, 0., g['weight']))       # a strap holds the hand by its length
                self.near_object[s] = T(np.asarray(g['weight']) > 0)
                covered = np.asarray(g.get('coverage', np.zeros(n, bool))) & clip.valid
                if covered.any():
                    from .handtrack import plan_from_target, regions_for
                    regions = regions_for(clip, self.s * self.size0)
                    plan_ = plan_from_target(body.hands[s], regions, g)
                    frames = np.flatnonzero(covered)
                    points = regions.points
                    near = np.linalg.norm(points[:, None] - g['position'][frames[::max(1, len(frames) // 20)]][None], axis=-1).min(1) < .12 * self.s * self.size0
                    points = points[near][::max(1, int(near.sum()) // 3000)]
                    skin_ids = np.union1d(body.hands[s].vertices, self.hand_ids[s].cpu().numpy())
                    self.handtracks[s] = dict(plan=plan_, frames=torch.as_tensor(frames, device=device), coverage=T(covered),
                                             skin_ids=torch.as_tensor(skin_ids, dtype=torch.long, device=device),
                                             active=np.asarray(g['contact_active'])[frames], points=T(points),
                                             **{k: T(g[k]) for k in ('sigma_position_mm', 'sigma_rotation_deg', 'sigma_rows_deg')})
                    from .handtrack_fingers import FingerCorrections, correction_seconds
                    if finger_seconds is None:
                        finger_seconds = correction_seconds(clip)
                    tr = self.handtracks[s]
                    tr['correction'] = FingerCorrections(body.hands[s], covered, g.get('solved', np.zeros(n, bool)),
                                                        tr['sigma_rows_deg'], finger_seconds, self.o)
                    self.d_fingers[s] = torch.zeros(n, 15, 3, device=device, requires_grad=True)
            self.stay = {}                                                   # a grasp's skin where it touches (camera)
            for s in HANDS:
                g = grips[s]
                if 'stay' in g and np.any(g['stay']):
                    points = np.einsum('nij,npj->npi', clip.object_pose[:, :3, :3], g['stay_points']) + clip.object_pose[:, None, :3, 3]
                    self.stay[s] = (T(np.asarray(g['stay'], float) * clip.valid * ~np.asarray(g.get('coverage', np.zeros(n, bool)))), T(points),
                                    torch.as_tensor(body.hands[s].vertices[np.asarray(g['stay_ids'])], dtype=torch.long, device=device))
        # straps held (strap.py): the hand's channel within the strap's reach of its ends, on it while the object hangs,
        # the hook opening away from the pull
        self.ropes = [dict(side=r['side'], frames=T(r['frames']), hanging=T(r['hanging']), a=T(r['a']), b=T(r['b']),
                           length=float(r['length']), channel=T(r['channel']), opening=T(r['opening'])) for r in ropes]
        # keys of hands that do not hold (every key without the object): wrist turn and hand keypoints; strong keys and
        # the weak dense ones apart
        free = [k for k in keys if clip.valid[k['frame']] and (stage == 'body' or not clip.holding(k['side'])[k['frame']])]
        self.hand_keys, self.dense_keys = {}, {}
        for group, dense, fraction in ((self.hand_keys, False, self.o['hand_key_fraction']), (self.dense_keys, True, self.o['dense_fraction'])):
            for s in HANDS:
                mine = [k for k in free if k['side'] == s and bool(k.get('dense')) == dense]
                if mine:
                    group[s] = dict(frames=torch.as_tensor([k['frame'] for k in mine], device=device),
                                    rotation=T(np.stack([k['rotation'] for k in mine])), uv=T(np.stack([k['keypoints'] for k in mine])),
                                    tolerance=T([tolerance_px(k, fraction) for k in mine]),
                                    weight=T([k['confidence'] for k in mine]), joints=torch.as_tensor(openpose_of_body(s), device=device))
        # observed depth at the visible body surface (not the hands): refreshed every depth_refresh steps
        self.depth_map = T(clip.depth) if clip.depth is not None else None
        self.occluders = T(occluders(clip.depth, clip.people)) if clip.depth is not None else None
        self.use_depth = self.depth_map is not None and self.o['weights']['body_depth'] > 0
        if self.use_depth:
            from scipy.ndimage import binary_erosion
            ring = np.ones((2 * self.o['depth_edge_px'] + 1,) * 2, bool)
            usable = made_once(clip, 'depth_usable', [self.o['depth_edge_px']], masks, lambda: np.stack(
                [binary_erosion(p, ring) & ~o_ for p, o_ in zip(clip.people, clip.object_mask)]) & (clip.depth > 0))
            self.depth_usable = torch.as_tensor(usable, device=device)
            points = np.flatnonzero(~hand)
            self.depth_ids = torch.as_tensor(points[spread_points(template[points], self.o['depth_points'])], device=device)
            self.depth_obs = torch.zeros(n, len(self.depth_ids), device=device)
            self.depth_weight = torch.zeros(n, len(self.depth_ids), device=device)
        # variables: a correction per frame; in a clip of more than 30 frames a second, one per reference frame (1/30 s)
        # and linear between them (units.knots), so the unknowns a second and their conditioning against the smoothness
        # tolerances do not grow with the frame rate (per frame at 60 fps the optimiser's own step noise is the size of
        # the tolerance, and the image is left unfitted). knot_frames: the frames the unknowns sit at (None: every frame)
        knots = units.knots(n, clip)
        self.knot_frames, self.knot_weights = (None, None) if knots is None else (knots[0], T(knots[1]))
        m = n if knots is None else len(knots[0])
        self.d_root = torch.zeros(m, 3, device=device, requires_grad=True)
        self.d_pose = torch.zeros(m, 21, 3, device=device, requires_grad=True)
        self.d_translation = torch.zeros(m, 3, device=device, requires_grad=True)       # body metres
        self.held_pose = None
        if stage == 'fit' and self.o['joint_object']:
            from .held_pose import HeldPose, active_spans
            spans = active_spans(n, clip.object_states, clip.object_priors,
                                 (clip.grasping('left') | clip.grasping('right')) & clip.valid,
                                 kinematics=getattr(clip, 'kinematics', None))
            if not spans:
                raise ValueError('Joint object fit needs visually declared unsupported_holds with a grasp')
            if ropes:
                raise ValueError('A flexible load-bearing attachment needs its own moving contact model')
            self.held_pose = HeldPose(clip, spans, self.s * self.size0, self.o['object_depth_cm'],
                                      self.o['object_turn_deg'], device)
            self.local_goals = {side: (T(g['position']), T(g['rotation'])) for side, g in grips.items()}
            self.local_stay = {side: T(grips[side]['stay_points']) for side in self.stay}
        self.d_betas = None
        if stage == 'body' and self.o['fit_shape'] and np.any(clip.valid) and np.any(clip.keypoint_scores[clip.valid] > 0):
            self.d_betas = torch.zeros(10, device=device, requires_grad=True)
        self.log_size = torch.zeros(1, device=device, requires_grad=stage in ('scale', 'body'))

    # ------------------------------------------------------------------ model
    def project(self, points):
        uv = points @ self.K.transpose(1, 2)
        return uv[..., :2] / uv[..., 2:].clamp(min=1e-6)

    @property
    def size(self):
        return self.size0 * torch.exp(self.log_size)

    def per_frame(self, value):
        """A correction variable at every frame (linear between its knots, units.knots; as it is with one a frame)."""
        return value if self.knot_weights is None else torch.einsum('nk,k...->n...', self.knot_weights, value)

    def posed_body(self, root, rotvec, translation):
        if self.d_betas is None:
            return self.body(root, rotvec, translation, self.ids, self.size)
        return self.body(root, rotvec, translation, self.ids, self.size, self.d_betas)

    def state(self):
        root = axis_angle_to_matrix(self.per_frame(self.d_root)) @ self.root0
        rotvec = torch.cat([self.rv0[:, :1], self.rv0[:, 1:22] + self.per_frame(self.d_pose), self.rv0[:, 22:]], 1)
        if self.d_fingers:
            rotvec = rotvec.clone()
            for side, delta in self.d_fingers.items():
                base = ROTVEC_BASE[side]
                target = self.rv0[:, base:base + 15]
                rotvec[:, base:base + 15] = self.handtracks[side]['correction'].rows(target, delta)
        translation = self.t0 + self.per_frame(self.d_translation) * self.s
        return root, rotvec, translation

    def bones_inside(self, joints, vertices, side, s):
        """Per frame, the side's finger bones inside the object (handtrack.crossing_energy on the audit's 21 joints)."""
        from .body import FINGER_BASE, DIGITS, TIPS
        from .handtrack import crossing_energy
        jids = [WRISTS[side]] + list(range(FINGER_BASE[side], FINGER_BASE[side] + 15))
        j = torch.cat([self.object_local(joints[:, jids]), self.object_local(vertices[:, [TIPS[side][d] for d in DIGITS]])], 1)
        return crossing_energy(self.grid, j, s)

    def object_local(self, points):
        """(n, P, 3) camera points -> each frame's object frame."""
        return (points - self.t_obj[:, None]) @ self.R_obj

    # ------------------------------------------------------------------ terms
    def terms(self):
        o, s = self.o, self.s * self.size
        root, rotvec, translation = self.state()
        vertices, joints = self.posed_body(root, rotvec, translation)
        out = {}
        if self.held_pose is not None:
            self.R_obj, self.t_obj = self.held_pose.state()
            for side, (point, R) in self.local_goals.items():
                self.goal[side] = (self.R_obj @ point[...,None])[...,0] + self.t_obj
                self.goal_rotation[side] = self.R_obj @ R
            for side, local in self.local_stay.items():
                weight, _, ids = self.stay[side]
                self.stay[side] = weight, local @ self.R_obj.transpose(1,2) + self.t_obj[:,None], ids
            out['object_pose_prior'], out['object_outline'] = self.held_pose.terms(self.R_obj, self.t_obj, o['cover_px'])
        uv = self.project(vertices[:, self.surface])
        seen = ((uv[..., 0] >= 0) & (uv[..., 0] <= self.width - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= self.height - 1)).float()
        grid = torch.stack([uv[..., 0] / (self.width - 1), uv[..., 1] / (self.height - 1)], -1) * 2 - 1
        away = torch.nn.functional.grid_sample(self.outside, grid[:, :, None], align_corners=True, padding_mode='border')[:, 0, :, 0]
        if self.occluders is not None:                     # hidden behind what the depth map shows in front of it
            with torch.no_grad():
                scene = torch.nn.functional.grid_sample(self.occluders[:, None], grid[:, :, None], mode='nearest', align_corners=True,
                                                        padding_mode='border')[:, 0, :, 0]
                seen = seen * ~((scene > 0) & (scene < vertices[:, self.surface, 2] * (1 - o['occlusion'])))
        out['inside'] = masked_mean(linear_tail((away / o['inside_px']) ** 2) * seen, self.valid[:, None] * seen)
        nearest = torch.cdist(self.cover, uv).min(dim=2).values
        out['cover'] = masked_mean(linear_tail((nearest / o['cover_px']) ** 2), self.cover_weight * self.valid[:, None])
        uv = self.project(joints[:, SMPLX_OF_COCO])
        squared = lambda target: ((uv - target).norm(dim=-1) / o['keypoint_px']) ** 2
        w = self.keypoint_weight * self.valid[:, None]
        face = face_shown(joints.detach(), o['face_seen_deg'], o['face_away_deg'])
        shown = torch.ones_like(w)
        shown[:, FACE_KEYPOINTS] = face[:, None]
        w = w * shown
        torso = (linear_tail(squared(self.keypoints)[:, TORSO_KEYPOINTS]) * w[:, TORSO_KEYPOINTS]).sum(1)
        limit = 64. * o['limb_wide'] ** max(0., 1 - self.progress / o['limb_anneal'])
        limbs = (robust(squared(self.keypoints)[:, LIMB_KEYPOINTS], limit) * w[:, LIMB_KEYPOINTS]).sum(1)
        out['keypoints'] = (torso + limbs).sum() / w[:, TORSO_KEYPOINTS + LIMB_KEYPOINTS].sum().clamp(min=1e-6)
        for kind, indices, observed, uncertainty, confidence in self.extra_predictions:
            predicted = joints[:, indices]
            if kind == 'landmarks_2d':
                predicted = self.project(predicted)
            weights = confidence * self.valid[:,None]
            value = linear_tail(((predicted-observed)/uncertainty).square().sum(-1))
            out['keypoints'] = out['keypoints'] + masked_mean(value, weights)
        # feet
        feet = joints[:, [list(FOOT_POINTS['left']), list(FOOT_POINTS['right'])]]          # (n, 2, 3, 3)
        height = ((feet - self.floor_point[:, None, None]) * self.floor_normal[:, None, None]).sum(-1) / s
        lowest = soft_min(height, 2)
        out['penetration'] = masked_mean((torch.relu(-height) / (o['penetration_cm'] / 100)).square().mean((1, 2)), self.valid * self.has_floor)
        floor = (self.planted * (lowest / (o['floor_cm'] / 100)).square() + self.near_floor * (lowest / (o['near_floor_cm'] / 100)).square()).sum()
        floor = floor + (self.unknown * (soft_min(lowest, 1) / (o['unknown_floor_cm'] / 100)).square()).sum()
        out['floor'] = floor / (self.planted.sum() + self.near_floor.sum() + self.unknown.sum()).clamp(min=1.) * self.has_floor
        slide, count = 0., 0
        for side, a, b, kind in self.slide_runs:
            p = feet[a:b + 1, side]
            p = p - (((p - self.floor_point[a:b + 1, None]) * self.floor_normal[a:b + 1, None]).sum(-1))[..., None] * self.floor_normal[a:b + 1, None]
            if self.steady is not None:                    # still on the floor of the world, whatever the camera does
                p = units.fixed(p, self.steady[a:b + 1])
            if kind == 'pivot':
                p = p.mean(1, keepdim=True)
            tolerance = (o['slide_cm'] if kind == 'fixed' else o['pivot_slide_cm']) / 100
            slide = slide + ((p - p.mean(0)).norm(dim=-1) / s / tolerance).square().sum()
            count += p.shape[0] * p.shape[1]
        out['slide'] = slide / max(count, 1)
        # the object
        if self.grid is not None:
            inside = torch.relu(-self.grid(self.object_local(vertices[:, self.body_points]))) / s / (o['object_cm'] / 100)
            out['object'] = masked_mean(inside.square().mean(1), self.valid)
        if self.stage == 'body':
            out['size'] = (self.log_size / o['size_sigma']).square().sum()
        elif self.stage == 'scale':
            near, count = 0., 0.
            for side in HANDS:
                palm = vertices[:, self.palm_ids[side]].mean(1, keepdim=True)
                gap = self.grid(self.object_local(palm))[:, 0] / s
                near = near + (self.holding[side] * (torch.relu(gap - o['palm_gap_cm'] / 100) / (o['near_cm'] / 100)).square()).sum()
                count = count + self.holding[side].sum()
            out['near'] = near / count.clamp(min=1.)
            out['size'] = (self.log_size / o['size_sigma']).square().sum()
        else:
            grip, hand_object, crossing, count = 0., 0., 0., 0.
            for side in HANDS:
                w, near = self.goal_weight[side], self.near_object[side]
                error = (joints[:, WRISTS[side]] - self.goal[side]).norm(dim=-1) / s / (o['grip_cm'] / 100)
                R = self.body.rotation(root, rotvec, WRISTS[side])
                cosine = ((R.transpose(1, 2) @ self.goal_rotation[side]).diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2
                cost = error ** 2 + (1 - cosine) / (1 - np.cos(np.deg2rad(o['grip_deg'])))
                if side in self.handtracks:
                    tr = self.handtracks[side]
                    pos = ((joints[:, WRISTS[side]] - self.goal[side]) / s / (tr['sigma_position_mm'][:, None] / 1000)).square().sum(-1)
                    turn = matrix_to_axis_angle(self.goal_rotation[side].transpose(1, 2) @ R)
                    turn = (turn / torch.deg2rad(tr['sigma_rotation_deg'])[:, None]).square().sum(-1)
                    cost = torch.where(tr['coverage'] > 0, pos + turn, cost)
                grip = grip + (w * cost).sum()
                d = self.grid(self.object_local(vertices[:, self.hand_ids[side]])) / s
                legacy_near = near * (1 - self.handtracks[side]['coverage']) if side in self.handtracks else near
                hand_object = hand_object + (legacy_near * (torch.relu(-d) / (o['hand_object_cm'] / 100)).square().mean(1)).sum()
                if o['weights'].get('bone_crossing', 0) > 0:
                    crossing = crossing + (near * self.bones_inside(joints, vertices, side, s)).sum()
                count = count + near.sum()
            out['grip'] = grip / count.clamp(min=1.)
            out['hand_object'] = hand_object / count.clamp(min=1.)
            if o['weights'].get('bone_crossing', 0) > 0:
                out['bone_crossing'] = crossing / count.clamp(min=1.)
            if self.handtracks:
                from .body import FINGER_BASE, DIGITS, TIPS
                from .handtrack import penetration_energy
                out.update(handtrack=0., handtrack_rows=0., handtrack_limits=0., handtrack_smooth=0.)
                for side, tr in self.handtracks.items():
                    hand, frames = self.body.hands[side], tr['frames']
                    v = self.object_local(vertices[:, hand.vertices])[frames]
                    cost, _ = tr['plan'].evaluate(v, tr['active'], s)
                    jids = [WRISTS[side]] + list(range(FINGER_BASE[side], FINGER_BASE[side] + 15))
                    j = torch.cat([self.object_local(joints[:, jids])[frames],
                                   self.object_local(vertices[:, [TIPS[side][d] for d in DIGITS]])[frames]], 1)
                    flesh = torch.cat([hand.inside(tr['points'][None].expand(len(x), -1, -1), x, s) for x in j.split(32)], 0)
                    # Keep the legacy forearm/wrist collision coverage as well as the
                    # complete hand skin when replacing its old penetration residual.
                    skin = self.object_local(vertices[:, tr['skin_ids']])[frames]
                    cost = cost + penetration_energy(self.grid(skin), s, flesh)
                    out['handtrack'] = out['handtrack'] + cost.mean()
                    base = ROTVEC_BASE[side]
                    for name, value in tr['correction'].terms(rotvec[:, base:base + 15], self.d_fingers[side]).items():
                        out[name] = out[name] + value
            if self.stay:
                stay, staying = 0., 0.
                for w, points, ids in self.stay.values():
                    gap = (torch.gather(vertices, 1, ids[..., None].expand(-1, -1, 3)) - points).norm(dim=-1) / s
                    stay = stay + (w[:, None] * (torch.relu(gap - o['stay_mm'] / 1000) / (o['stay_mm'] / 1000)).square()).mean(1).sum()
                    staying = staying + w.sum()
                out['stay'] = stay / staying.clamp(min=1.)
            if self.ropes:
                rope, held = 0., 0.
                for r in self.ropes:
                    R = self.body.rotation(root, rotvec, WRISTS[r['side']])
                    points = self.object_local(torch.einsum('nij,cj->nci', R, r['channel']) * s + joints[:, WRISTS[r['side']]][:, None])
                    first, last = points[:, 0], points[:, -1]                       # either end of the hand to either end
                    reach = torch.minimum((first - r['a']).norm(dim=-1) + (last - r['b']).norm(dim=-1),
                                          (last - r['a']).norm(dim=-1) + (first - r['b']).norm(dim=-1)) - r['length']
                    error = torch.where(r['hanging'] > 0, reach, torch.relu(reach)) / (o['rope_cm'] / 100 * s)
                    point = points.mean(1)
                    pull = (r['a'] - point) / (r['a'] - point).norm(dim=-1, keepdim=True) + (r['b'] - point) / (r['b'] - point).norm(dim=-1, keepdim=True)
                    pull = pull / pull.norm(dim=-1, keepdim=True).clamp(min=1e-9)
                    opening = torch.einsum('nji,nj->ni', self.R_obj, torch.einsum('nij,j->ni', R, r['opening']))   # object frame
                    away = torch.relu((opening * pull).sum(-1) + .2) / .2
                    # nothing of the hand in the object it carries (summed: a few fingertips are what goes in)
                    d = self.grid(self.object_local(vertices[:, self.hand_ids[r['side']]])) / s
                    inside = (torch.relu(-d) / (o['strap_object_cm'] / 100)).square().sum(1)
                    rope = rope + (r['frames'] * (error.square() + r['hanging'] * away.square() + inside)).sum()
                    held = held + r['frames'].sum()
                out['rope'] = rope / held.clamp(min=1.)
        if self.use_depth:
            z = vertices[:, self.depth_ids, 2].clamp(min=1e-3)
            r = torch.log(z / self.depth_obs.clamp(min=1e-3)) * (self.depth_weight > 0)
            weight = self.depth_weight
            offset = (r * weight).sum(1) / weight.sum(1).clamp(min=1e-6)                   # each frame's mean log offset
            relative = linear_tail(((r - offset[:, None]) / o['body_depth_sigma']) ** 2)
            seen = (weight.sum(1) > 20).float()
            out['body_depth'] = masked_mean(relative, weight * seen[:, None])
            out['body_offset'] = masked_mean((offset / o['body_depth_offset']) ** 2, seen * self.valid)
        for name, group, degrees in (('hand_keys', self.hand_keys, o['hand_key_deg']), ('dense_keys', self.dense_keys, o['dense_deg'])):
            if not group:
                continue
            cost, weight = 0., 0.
            for side, k in group.items():
                f = k['frames']
                R = self.body.rotation(root[f], rotvec[f], WRISTS[side])
                cosine = ((R.transpose(1, 2) @ k['rotation']).diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2
                turn = (1 - cosine) / (1 - np.cos(np.deg2rad(degrees)))
                uv = joints[f][:, k['joints']] @ self.K[f].transpose(1, 2); uv = uv[..., :2] / uv[..., 2:].clamp(min=1e-6)
                err = (uv - k['uv']).norm(dim=-1) / k['tolerance'][:, None]
                image = torch.nn.functional.huber_loss(err, torch.zeros_like(err), reduction='none').mean(-1)
                cost = cost + (k['weight'] * (turn + image)).sum(); weight = weight + k['weight'].sum()
            # strong keys: their weighted mean; dense keys: their weighted sum per frame, so many weak ones stay weak
            out[name] = cost / weight if name == 'hand_keys' else cost / self.valid.sum().clamp(min=1.)
        j = units.fixed(joints[:, self.smooth_ids], self.steady)          # the world's accelerations, not the camera's
        acceleration = (j[2:] - 2 * j[1:-1] + j[:-2]).norm(dim=-1) / s / (o['smooth_cm'] / 100 * self.smooth_scale)
        nose = units.fixed(joints[:, [NOSE]], self.steady)[:, 0]
        nodding = (nose[2:] - 2 * nose[1:-1] + nose[:-2]).norm(dim=-1) / s / (o['smooth_cm'] / 100)
        smooth = acceleration.square().mean(1) + (1 - face[1:-1]) * nodding.square() / acceleration.shape[1]
        # Geodesic SO(3) turn smoothness on shoulders, elbows, and wrists (axial twists move no joint), plus an
        # antipodal axis-angle step seam guard across collar/shoulder/elbow/wrist so exported rotvec never wraps 2*pi.
        arm_chain = rotvec[:, [13, 14, 16, 17, 18, 19, 20, 21]]
        R_arm = axis_angle_to_matrix(arm_chain)
        R_step = R_arm[:-1].transpose(-1, -2) @ R_arm[1:]
        R_accel = R_step[:-1, 2:].transpose(-1, -2) @ R_step[1:, 2:]
        eye3 = torch.eye(3, device=self.device, dtype=R_accel.dtype)
        chord2 = .5 * (R_accel - eye3).square().sum((-1, -2))
        turn_tol = torch.tensor([2., 2., 1., 1., 1., 1.], device=self.device, dtype=R_accel.dtype) * np.deg2rad(o['turn_deg'])
        smooth = smooth + (chord2 / turn_tol.square()).mean(1)
        out['smooth'] = masked_mean(smooth, self.valid[2:] * self.valid[1:-1] * self.valid[:-2])
        if len(arm_chain) > 1:
            seam = (torch.relu((arm_chain[1:] - arm_chain[:-1]).norm(dim=-1) - np.deg2rad(o['step_turn_deg']))
                    / np.deg2rad(o['limit_deg'])).square().mean(1)
            out['smooth'] = out['smooth'] + masked_mean(seam, self.valid[1:] * self.valid[:-1])
        # balance: the centre of mass over the sole points on the floor
        sole = joints[:, list(SOLE)] - self.floor_point[:, None]
        on = ((sole * self.floor_normal[:, None]).sum(-1).detach() / s < o['support_cm'] / 100) & (self.valid[:, None] > 0)
        flat = lambda x: torch.stack([(x * e[:, None]).sum(-1) for e in self.floor_axes], -1) / s
        two = on[:, :3].any(1) & on[:, 3:].any(1)
        if self.resting is not None:               # and the body parts that rest on something, dropped onto the floor
            sole = torch.cat([sole, joints[:, self.resting_joints] - self.floor_point[:, None]], 1)
            on = torch.cat([on, self.resting & (self.valid[:, None] > 0)], 1)
            two = two | self.resting.any(1)
        gap = support_gap(flat(centre_of_mass(joints)[:, None] - self.floor_point[:, None])[:, 0], flat(sole), on)
        margin = torch.where(two, o['balance_cm'], o['step_cm']) / 100
        out['balance'] = masked_mean((torch.relu(torch.nan_to_num(gap) - margin) / (o['balance_tolerance_cm'] / 100)).square(),
                                     on.any(1).float() * self.has_floor)
        # limits: knees (flexion about x) and elbows (flexion about y: left negative, right positive) bend as hinges
        knees, elbows = rotvec[:, [4, 5]], rotvec[:, [18, 19]]
        over = lambda x, limit: (torch.relu(x - np.deg2rad(limit)) / np.deg2rad(o['limit_deg'])).square()
        out['limits'] = masked_mean(over(knees[..., 2].abs(), o['knee_varus_deg']).sum(1) + over(knees[..., 1].abs(), o['knee_twist_deg']).sum(1)
                                    + over(-knees[..., 0], o['overextension_deg']).sum(1) + over(elbows[..., 2].abs(), o['elbow_abduction_deg']).sum(1)
                                    + over(elbows[:, 0, 1], o['overextension_deg']) + over(-elbows[:, 1, 1], o['overextension_deg']), self.valid)
        goals = {side: (self.goal_rotation[side], self.goal_weight[side]) for side in self.goal_rotation} if self.stage == 'fit' else None
        out['wrist'] = masked_mean(wrist_cost(self.body, root, rotvec, o['limit_deg'], goals, self.allowance), self.valid)
        if self.stage != 'body':          # the trunk and the shoulder line stay near the person fitted alone
            ref = self.reference
            beyond = lambda a, b: (torch.relu(tilt(a, b) - np.deg2rad(o['posture_deg'])) / np.deg2rad(o['limit_deg'])).square()
            out['posture'] = masked_mean(beyond(joints[:, 12] - joints[:, 0], ref[:, 12] - ref[:, 0]), self.reference_valid)
        if self.follow is not None:            # local repair: these joints as the person fitted alone has them (follow_cm),
            m = self.follow.shape[1]           # each from its anchor (the chest for an arm, the pelvis for a leg): that
            anchor = self.follow_anchor        # pass's body may stand a few cm elsewhere; its limbs' pose is what it adds
            mine = joints[:, :m] - joints[:, anchor]
            theirs = self.reference[:, :m] - self.reference[:, anchor]
            gap = (mine - theirs).norm(dim=-1) / s
            # per frame and joint, as the clip's other terms are (normalised over every frame): a prior the image outweighs
            # where it shows the limb, and what carries it where it does not (averaged over its own few entries, it pulled
            # a repaired wrist 3 px off the keypoints the image had it on)
            out['follow'] = (self.follow * (gap / (o['follow_cm'] / 100)).square()).sum() / (self.valid.sum() * m).clamp(min=1.)
        out['pose'] = masked_mean((self.per_frame(self.d_pose).norm(dim=-1) / np.deg2rad(o['pose_deg'])).square().mean(1)
                                  + (self.per_frame(self.d_root).norm(dim=-1) / np.deg2rad(o['root_deg'])).square(), self.valid)
        out['depth'] = masked_mean(((joints[:, 0, 2] - self.j0[:, 0, 2]) / s / o['depth_m']).square(), self.valid)
        if self.d_betas is not None:
            out['betas_reg'] = self.d_betas.square().sum()
        total = sum(o['weights'][k] * v for k, v in out.items())
        return total, out

    @torch.no_grad()
    def refresh_depth(self, vertices, batch=16):
        """Which depth points each frame shows (front-most at their pixel, on usable person pixels) and the observed
        depth there."""
        from pytorch3d.renderer import MeshRasterizer
        from .render import raster_settings
        from pytorch3d.structures import Meshes
        from pytorch3d.utils import cameras_from_opencv_projection
        faces = torch.as_tensor(self.body.faces, device=self.device)
        W, H = self.width, self.height
        tolerance = self.o['depth_visible_cm'] / 100 * self.s * float(self.size)
        for a in range(0, len(vertices), batch):
            v = vertices[a:a + batch]; k = self.K[a:a + batch]; m = len(v)
            cameras = cameras_from_opencv_projection(torch.eye(3, device=self.device).expand(m, 3, 3), torch.zeros(m, 3, device=self.device),
                                                     k, torch.tensor([[H, W]], device=self.device).expand(m, 2))
            zbuf = MeshRasterizer(cameras=cameras, raster_settings=raster_settings((H, W), len(faces), m, self.device)
                                  ).forward(Meshes(verts=list(v), faces=[faces] * m)).zbuf[..., 0]          # (m, H, W), camera z
            p = v[:, self.depth_ids]
            uv = (p @ k.transpose(1, 2)); uv = (uv[..., :2] / uv[..., 2:]).round().long()
            inside = (uv[..., 0] >= 0) & (uv[..., 0] < W) & (uv[..., 1] >= 0) & (uv[..., 1] < H)
            x, y = uv[..., 0].clamp(0, W - 1), uv[..., 1].clamp(0, H - 1)
            frames = torch.arange(a, a + m, device=self.device)[:, None].expand_as(x)
            front = (p[..., 2] - zbuf[torch.arange(m, device=self.device)[:, None], y, x]).abs() < tolerance
            usable = self.depth_usable[frames, y, x] & inside & front
            self.depth_obs[a:a + m] = self.depth_map[frames, y, x]
            self.depth_weight[a:a + m] = usable.float() * self.valid[a:a + m, None]

    def solve(self, log=print):
        o = self.o
        placed = None
        if self.stage == 'fit' and o['place_iterations'] > 0:         # the fit starts from the hands on their grips
            with torch.no_grad():
                root, rotvec, translation = self.state()
            targets = {s: (self.goal[s], self.goal_rotation[s], self.goal_weight[s] * self.valid) for s in HANDS}
            offsets, placed = place_arms(self.body, root, rotvec, translation, self.ids, float(self.size), targets, o)
            with torch.no_grad():
                self.d_pose += offsets if self.knot_frames is None else offsets[self.knot_frames]
                root, rotvec, translation = self.state()
            offsets, _ = place_arms(self.body, root, rotvec, translation, self.ids, float(self.size), targets, o, wrists=True)
            with torch.no_grad():
                self.d_pose += offsets if self.knot_frames is None else offsets[self.knot_frames]
                root, rotvec, _ = self.state()            # what the arm alone left past the range is the grip's (wrist_cost)
                self.allowance = {s: held_excess(self.body, root, rotvec, s, self.goal_rotation[s]) for s in HANDS}
            if placed:
                log(f"place arms on {placed['frames']} frames: wrist {placed['before']['wrist_cm']} -> {placed['after']['wrist_cm']} cm, "
                    f"turn {placed['before']['turn_deg']} -> {placed['after']['turn_deg']} deg")
        variables = [self.d_root, self.d_pose, self.d_translation] + list(self.d_fingers.values()) + ([self.log_size] if self.log_size.requires_grad else [])
        if self.d_betas is not None:
            variables.append(self.d_betas)
        if self.held_pose is not None:
            variables.extend(self.held_pose.parameters())
        optimizer = torch.optim.Adam(variables, lr=o['lr'])
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, o['iterations'], eta_min=o['lr'] * .05)
        started, best = time.time(), None
        previous_skin, stable = None, 0
        settled = int(np.ceil(o['limb_anneal'] * o['iterations']))      # the objective is fixed from here on
        for step in range(o['iterations'] + 1):
            self.progress = step / max(o['iterations'], 1)
            if self.use_depth and step % o['depth_refresh'] == 0:
                with torch.no_grad():
                    root, rotvec, translation = self.state()
                    self.refresh_depth(self.posed_body(root, rotvec, translation)[0])
            total, terms = self.terms()
            value = float(total.detach())
            if step >= settled and (best is None or value < best[0]):
                best = (value, [v.detach().clone() for v in variables], {k: round(float(x), 4) for k, x in terms.items()})
            if step % 100 == 0 or step == o['iterations']:
                log(f'{self.stage} step {step:4d} total {value:8.3f} ' + ' '.join(f'{k} {float(x):.3f}' for k, x in terms.items())
                    + (f' size {float(self.size):.3f}' if self.stage != 'fit' else ''))
            skin_every = max(1, min(25, o['depth_refresh']))
            if o['stop_at_skin_resolution'] and step >= settled and step % skin_every == 0:
                from .handtrack import CONTACT
                with torch.no_grad():
                    skin = self.posed_body(*self.state())[0].detach()
                    if previous_skin is not None:
                        moved = (skin - previous_skin).norm(dim=-1).amax() / (self.s * float(self.size)) * 1000
                        tol_mm = CONTACT.skin_mm * min(1., skin_every / max(float(o['depth_refresh']), 1.) * 2.)
                        stable = stable + 1 if float(moved) < tol_mm else 0
                    previous_skin = skin.clone()
                if stable >= 2:
                    break
            if step == o['iterations']:
                break
            optimizer.zero_grad(); total.backward(); optimizer.step(); schedule.step()
        with torch.no_grad():
            for v, b in zip(variables, best[1]):
                v.copy_(b)
        return dict(iterations=step, stopped_at_skin_resolution=stable>=2,total=round(best[0], 4), terms=best[2], seconds=round(time.time() - started, 1), size=float(self.size),
                    **(dict(placed=placed) if placed else {}))

    def result(self):
        """rotvec (n,53,3) with the root as axis-angle, head camera positions (n,3), size, joints, vertices."""
        with torch.no_grad():
            root, rotvec, translation = self.state()
            vertices, joints = self.posed_body(root, rotvec, translation)
            rotvec = rotvec.clone(); rotvec[:, 0] = matrix_to_axis_angle(root)
        return dict(rotvec=rotvec.cpu().numpy(), translation=translation.cpu().numpy(), size=float(self.size),
                    joints=joints.cpu().numpy(), vertices=vertices.cpu().numpy(),
                    **({'betas': (self.body.betas[0] + self.d_betas).detach().cpu().numpy()} if self.d_betas is not None else {}))
