"""The hand on the object over time: approach, hold and release of one holding interval, solved together.

The grips fix the hand at their keys' frames. A hand that holds does not move on the object
(it does not slip), except where its grips change (a regrip). Before the hold the hand comes
to the object without touching it until the hold begins, its fingers opened wider than the
grip and closing onto it. After the hold it opens and leaves. A straight interpolation does
none of this: it slid a hand 4-7 cm along the pole while holding, and passed fingers through
the pole on the way in.

Per holding interval and hand, every frame from the first approach frame to the last
release frame is solved together in the object frame (wrist turn and place, finger
angles). It starts from the schedule (grips held over their spans, the fingers' aperture
on approach and release, see pipeline.schedule). On approach and release the hand starts
at its grip drawn back along the way the palm faces, by up to `retract_cm` far from the
hold: it comes to the object from the palm's side. Starting from the scale pass's wrist
instead put a hand on the far side of a thin pole, and no local step brings it round
(12 mm in).

  penetration  no hand skin inside the object (every frame)
  swallow      no part of the object inside the hand's flesh (capsules about its bones): a thin part or an end that
               the skin's samples miss (every frame)
  contact      the regions touching at the grips keep touching (holding frames; on touch frames as far as the
               fingers have closed)
  touch        a holding hand touches the object with as many digits as its grip needs (any of them, the palm
               counting as one), in a regrip too: a hand that holds does not let go between its grips. On touch
               frames (on the object before the grasp, or after it) from one digit up to the grip's
  stay         a grasp's contact skin (its still grip's, pipeline.schedule) stays where it touches the object, within
               stay_mm: slip prices each step, and a hand drifted centimetres over many small ones (right hand
               2.5-3.7 cm off its grip over 17 frames, each step within slip_cm, while the image pulled it); this bounds the
               drift itself, and the hand may still turn about where it touches
  slip         the hand does not move on the object between consecutive holding frames, except in a regrip, nor
               from the last approach frame into the hold or from the hold to the first release frame: it comes
               to rest on the object as it grasps and leaves it from rest (else the approach's speed carried on
               into the hold, sliding the hand along the object for a few frames). Its fingers
               keep still too, except on touch frames, where they close into the grip (open out of it)
  clearance    on approach and release the hand stays clear of the object, by up to clear_cm far from the
               hold, nothing at its first and last frame
  approach     on approach and release the wrist follows the scale pass (the image and the body), and the hand
               turns as the free hand shows it (its keys and dense keys, else the scale pass), more so the farther from
               the hold: the window ends where the free hand goes on (else one clip's right hand kept its grip's turn to
               the window's end, 58 deg from the hand seen there, and turned 40 deg in the next frame)
  shape        finger angles near the schedule's (the grips while holding, the aperture around them), far more so on
               approach and release far from the hold: there the hand is the free hand outside the window, whose
               fingers the fit keeps (else the dense keys bent them inside the window only, and the fingers snapped
               30-36 degrees where the window met the free frames)
  wrist        the wrist on its image keypoint (Sapiens), the forearm continuing to its elbow and clear of
               the object, and off the hold the wrist within its range against that forearm (body.WRIST_LIMITS:
               flexion and deviation, which the hand's turn and the forearm's direction give without the rest of the
               arm); on holding frames the grip's turn stays and the arm takes the range
  smooth       accelerations of the wrist's place and turn and of the finger angles, up to moving_smooth times larger on
               approach and release, the farther from the hold the more (the hand off the object)
  keys         the hand keys of hands that do not hold, inside the window (an approach seen clearly): the hand's
               turn and keypoints, as strong as the fit holds them (so that the fit, which follows them too, agrees)
  dense        the weak per-frame AnyHand keys of the source frames (dense.py): the hand's turn and keypoints
  anchor       a grip's key frames keep the grip (its evidence was fitted there)

The result replaces the schedule there. The track reports how far it moved the hand and how
deep the hand went into the object before and after.

HandTrack coverage replaces static contact, slip/stay and shape terms with the shared
mode-aware plan and per-frame uncertainties. Solved upstream tracks bypass this solver.
"""
import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix

from . import units
from .body import ELBOWS, WRISTS
from .grasp import OPENPOSE, WRIST_KEYPOINT
from .hands import tolerance_px

DEFAULTS = dict(
    iterations=300,                   # L-BFGS iterations (all frames of an interval together)
    penetration_mm=1., contact_mm=4., wrist_px=5., forearm_cm=4., wrist_deg=5., forearm_radius_cm=3.,
    sigma_deg=(20., 8., 4.),            # finger angles against the schedule (flexion, abduction, twist)
    smooth_cm=.3, smooth_deg=2., smooth_finger_deg=3.,   # accelerations per reference frame squared (units.py: 1/30 s)
    moving_smooth=4.,                                    # approach/release: this many times those (the hand is off the object)
    slip_cm=.15, slip_deg=1., slip_finger_deg=1.5,        # a holding hand's motion on the object per reference frame
    stay_mm=5.,                                          # a grasp's contact skin from where it touches the object
    clear_cm=1.5, clear_tolerance_cm=.3,                 # approach/release: clearance far from the hold
    approach_cm=5., approach_deg=20.,                    # approach/release: the wrist's tolerance to the scale pass, the
                                                         # hand's turn to the free hand's (keys, dense keys, the scale pass)
    free_shape=100.,                                     # approach/release: the schedule's fingers held this much more far from the hold
    retract_cm=6.,                                       # approach/release: the start drawn back from the grip
    voxel_mm=2., margin=.2, max_voxels=8e6,
    swallow_mm=2., swallow_tolerance_mm=1., swallow_reach=.12, swallow_points=3000,
    dense_deg=40., dense_fraction=.15,  # a dense key's turn and keypoint tolerances (fraction of the hand's image size)
    key_deg=30., key_fraction=.08,      # a hand key's
    limit_deg=5.,                       # the fingers within their range (body.LIMITS), squared over this past it
    weights=dict(penetration=1., crossing=0., contact=5., slip=1., clearance=1., approach=1., shape=1., wrist=1., forearm=4., clear=1.,
                 smooth=2., dense=1., keys=2., swallow=1., touch=5., stay=20., limits=5., handtrack=1., handtrack_target=1.),
)
TIME = dict(smooth_cm='acceleration', smooth_deg='acceleration', smooth_finger_deg='acceleration',
            slip_cm='speed', slip_deg='speed', slip_finger_deg='speed')   # units.at_rate: the clip's frame rate


def deeper(before_mm, after_mm):
    """A solve that took the hand deeper into the object than the start was, by more than skin gives (the audit's
    penetration tolerance), and past that tolerance."""
    from .audit import TOLERANCES as T
    return after_mm > max(before_mm, T['penetration_mm']) + T['penetration_mm']


class Track:
    def __init__(self, clip, body, geometry, side, frames, grips, rows, position, rotation, scale, start, phase,
                 options=None, dense=(), keys=()):
        """frames: the interval's frames with its approach and release; grips: its grips (each with 'span' and
        'key_frames'); rows (n, 15, 3), position (n, 3), rotation (n, 3, 3): the schedule there (object frame);
        scale: scene units per body metre; start: the scale pass (its camera 'joints'); phase: per frame 'hold'
        (bool), 'approach' and 'release' (0 outside them, else how far from the free hand toward the hold, (0, 1]),
        'regrip' (holding frames between grips), 'digits' (how many digits a holding frame needs touching) and
        'closing' (touch frames: how far the fingers have closed into the grip, (0, 1); else 0), and where a grasp's
        skin stays: 'stay' (1 there), 'stay_ids' (n, S) hand vertices, 'stay_points' (n, S, 3) object frame."""
        o = self.o = units.at_rate(dict(DEFAULTS, **(options or {})), clip, TIME)   # per reference frame -> this clip's
        self.o['weights'] = dict(DEFAULTS['weights'], **(options or {}).get('weights', {}))
        self.clip, self.side, self.span, self.s = clip, side, np.asarray(frames), float(scale)
        self.hand = hand = body.hands[side]
        self.device = device = body.device
        f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        n = len(self.span)
        covered = np.asarray(phase.get('coverage', np.zeros(n, bool)), bool)
        self.coverage = f32(covered)
        self.handtrack = None
        if covered.any():
            from .handtrack import plan_from_target, regions_for
            self.handtrack = plan_from_target(hand, regions_for(clip, scale), phase)
            self.track_sigma = {k: f32(phase[k]) for k in ('sigma_position_mm', 'sigma_rotation_deg', 'sigma_rows_deg')}
            self.contact_active = np.asarray(phase['contact_active']) & covered[:, None]
        P = clip.object_pose[self.span]
        self.R_obj, self.t_obj, self.K = f32(P[:, :3, :3]), f32(P[:, :3, 3]), f32(clip.K[self.span])
        hold, approach, release = (np.asarray(phase[k]) for k in ('hold', 'approach', 'release'))
        regrip = np.asarray(phase['regrip'], bool)
        closing = np.asarray(phase.get('closing', np.zeros(len(hold))), float)  # touch frames: (0, 1) into the grip
        moving = np.maximum(approach, release)                                  # (0, 1]: toward the hold
        moving[covered] = 0.
        self.hold, self.moving = f32(hold), f32(moving)
        self.coming = f32(((approach > 0) | (release > 0)) & ~covered)
        # off the object the hand turns and moves as fast as a hand does, the more so the farther from the hold (it leaves
        # the hold from rest): held to the holding hand's smoothness, one clip's right hand turned 25 of the 55 deg between its
        # grip and the free hand over a five-frame release, and the rest at its end; freed alike right at the hold,
        # one clip's left hand turned 41 deg in the frame after it let go
        self.smooth_scale = 1 + (o['moving_smooth'] - 1) * (self.coming * (1 - self.moving))[1:-1]
        self.slipping = f32((hold[1:] | hold[:-1]) & ~regrip[1:] & ~regrip[:-1] & ~covered[1:] & ~covered[:-1])
        self.still = self.slipping * f32((closing[1:] == 0) & (closing[:-1] == 0))   # fingers: not while touch frames close
        # the scale pass's wrist on the object, which approach and release frames follow far from the hold
        wrists = np.stack([clip.to_object(f, start['joints'][f, WRISTS[side]]) for f in self.span])
        position, rotation = np.array(position, float), np.array(rotation, float)
        free_turn = self.free_turns(clip, side, start, keys, dense, P)
        if free_turn is not None:
            # one free turn per approach (release): the mean of the hand shown at its outer edge, from which it turns evenly
            # into the grip's. Per frame the dense keys jitter 5-37 deg; the track held to them far from the hold, then
            # turned the rest in three frames (left approach, 34 deg a frame)
            from scipy.spatial.transform import Rotation, Slerp
            from .clip import runs
            outer = {}
            for a, b in runs(approach > 0):
                outer.update({i: Rotation.from_matrix(free_turn[a:min(a + 3, b + 1)]).mean() for i in range(a, b + 1)})
            for a, b in runs(release > 0):
                outer.update({i: Rotation.from_matrix(free_turn[max(b - 2, a):b + 1]).mean() for i in range(a, b + 1)})
        for i in np.flatnonzero(moving > 0):                                  # the grip, drawn back off the palm
            t = moving[i] * moving[i] * (3 - 2 * moving[i])
            palm = rotation[i] @ np.array([0., -1., 0.])                       # the way the palm faces (at rest: -y)
            position[i] = position[i] - palm * o['retract_cm'] / 100 * self.s * (1 - t)
            if free_turn is not None:                                         # turning from the free hand's into the grip's
                rotation[i] = Slerp([0, 1], Rotation.concatenate([outer[i], Rotation.from_matrix(rotation[i])]))(t).as_matrix()
        self.rows0, self.t0, self.R0 = f32(rows), f32(position), f32(rotation)
        self.c0 = hand.components(self.rows0)                                   # (n, 15, 3) finger angles
        # the fingers' range, widened to the schedule's own angles: the track bends none further past it, and a grip
        # outside it stays as it is (held to the range, one clip's reviewed right grip stood one finger out 128 deg)
        self.lo, self.hi = torch.minimum(hand.limits[..., 0], self.c0), torch.maximum(hand.limits[..., 1], self.c0)
        self.free_wrist = f32(wrists)
        self.wrist_2d = f32(clip.keypoints[self.span, WRIST_KEYPOINT[side]])
        score = clip.keypoint_scores[self.span, WRIST_KEYPOINT[side]]
        self.wrist_w = f32(np.where(score >= .3, score, 0.))
        elbows = np.stack([clip.to_object(f, start['joints'][f, ELBOWS[side]]) for f in self.span])
        self.elbows = f32(elbows)
        self.forearm_length = float(np.median(np.linalg.norm(wrists - elbows, axis=1)))
        # grid over everything the hand reaches (coarser when that is large)
        half = o['margin'] * self.s
        reach = np.concatenate([position, wrists])
        lo, hi = reach.min(0) - half, reach.max(0) + half
        step = max(o['voxel_mm'] / 1000 * self.s, (np.prod(hi - lo) / o['max_voxels']) ** (1 / 3))
        self.grid = geometry.grid(lo, hi, step, device)
        surface = geometry.surface()                                           # the object where the hand goes
        near = np.linalg.norm(surface[:, None] - position[None, ::max(1, n // 20)], axis=-1).min(1) < o['swallow_reach'] * self.s
        points = surface[near]
        if len(points) > o['swallow_points']:
            points = points[np.random.default_rng(0).choice(len(points), o['swallow_points'], replace=False)]
        self.object_points = f32(points)
        # anchors: the grips' key frames keep their grips
        self.free = torch.ones(n, 1, device=device)
        for g in grips:
            for f in g.get('key_frames') or []:
                if self.span[0] <= f <= self.span[-1]:
                    if not covered[f - self.span[0]]:
                        self.free[f - self.span[0]] = 0.
        # contact: the regions touching at each grip, held over its span (to the grasp's edge before a touch key: the
        # schedule's 'stops'), interpolated between grips
        with torch.no_grad():
            times, touching = [], []
            for g in sorted(grips, key=lambda g: g['span'][0]):
                v, _ = hand.place(f32(g['fingers'])[None], f32(g['rotation'])[None], f32(g['position'])[None], self.s)
                inside = (self.region_distance(self.grid(v))[0] / self.s < o['contact_mm'] / 1000).float().cpu().numpy()
                for t in g.get('stops', sorted(set(g['span']))):
                    times.append(float(t)); touching.append(inside)
            weight = (np.stack([np.interp(self.span, times, [t[r] for t in touching]) for r in range(len(hand.region_ids))], -1)
                      if times else np.zeros((n, len(hand.region_ids))))
        weight[covered] = 0.
        self.contact_w = f32(weight * (hold * np.where(closing > 0, closing, 1.))[:, None])   # (n, regions), holding frames
        # touch: the regions of each digit (the palm one more), and per holding frame how many of them must touch
        digits = sorted({name.rstrip('123') for name in hand.region_names})
        self.digit_regions = [torch.as_tensor([i for i, name in enumerate(hand.region_names) if name.rstrip('123') == d], device=device)
                              for d in digits]
        needed = np.where(hold, np.nan_to_num(np.asarray(phase.get('digits', np.zeros(n)), float)), 0.)
        needed[covered] = 0.
        self.touch_mask = f32(np.arange(len(digits))[None] < needed[:, None])
        evidence = lambda group, fraction: dict(
            index=torch.as_tensor([k['frame'] - self.span[0] for k in group], device=device),
            rotation=f32(np.stack([k['rotation'] for k in group])), uv=f32(np.stack([k['keypoints'] for k in group])),
            tolerance=f32([tolerance_px(k, fraction) for k in group]), weight=f32([k['confidence'] for k in group]))
        mine = [k for k in dense if k['side'] == side and self.span[0] <= k['frame'] <= self.span[-1]]
        self.dense = evidence(mine, o['dense_fraction']) if mine else None    # weak evidence in between keys
        seen = [k for k in keys if k['side'] == side and self.span[0] <= k['frame'] <= self.span[-1]
                and not hold[k['frame'] - self.span[0]]]
        self.keys = evidence(seen, o['key_fraction']) if seen else None       # strong keys on approach and release
        self.stay_w = f32(np.where(covered, 0., phase.get('stay', np.zeros(n))))
        self.stay_ids = torch.as_tensor(np.asarray(phase.get('stay_ids', np.zeros((n, 1), int))), dtype=torch.long, device=device)
        self.stay_points = f32(phase.get('stay_points', np.zeros((n, 1, 3))))
        self.d_rot = torch.zeros(n, 3, device=device, requires_grad=True)
        self.d_pos = torch.zeros(n, 3, device=device, requires_grad=True)       # body metres
        self.d_comp = torch.zeros(n, 15, 3, device=device, requires_grad=True)

    def free_turns(self, clip, side, start, keys, dense, P, reach=8):
        """Per window frame, the hand's turn on the object as the hand shows it apart from the object: the nearest
        key or dense key of a frame it does not hold (within `reach` frames), else the scale pass's wrist. Approach
        and release turn from it into the grip's: from the grip's own turn the hand snapped round as an approach
        began (right wrist, 158 degrees in a frame). None without the scale pass's wrists."""
        if 'wrists' not in start:
            return None
        holding = clip.holding(side)
        shown = {k['frame']: k['rotation'] for k in sorted(list(dense) + list(keys), key=lambda k: k.get('confidence', 1.))
                 if k['side'] == side and not holding[k['frame']]}                 # a strong key wins a frame
        out = []
        for i, f in enumerate(self.span):
            near = min(shown, key=lambda g: abs(g - f), default=None)
            seen = shown[near] if near is not None and abs(near - f) <= reach else start['wrists'][side][f]
            out.append(P[i][:3, :3].T @ seen)
        return np.stack(out)

    def region_distance(self, d):
        return torch.stack([-torch.topk(-d[..., ids], k=min(5, len(ids)), dim=-1).values.mean(-1)
                            for ids in self.hand.region_ids], -1)

    def state(self):
        R = axis_angle_to_matrix(self.d_rot * self.free) @ self.R0
        t = self.t0 + self.d_pos * self.free * self.s
        c = self.c0 + self.d_comp * self.free[..., None]
        if self.handtrack is not None:
            from .handtrack import compose_rows
            rows = compose_rows(self.rows0, self.d_comp)
            c = torch.where(self.coverage[:, None, None] > 0, self.hand.components(rows), c)
        return R, t, c

    def terms(self):
        o, s = self.o, self.s
        R, t, c = self.state()
        v, j = self.hand.place(self.hand.rotations(c), R, t, s)
        d = self.grid(v)
        out = dict(penetration=(torch.relu(-d) / (o['penetration_mm'] / 1000 * s)).square().sum(1).mean())
        if o['weights'].get('crossing', 0) > 0:          # off by default (handtrack.crossing_energy: not yet held on real clips)
            from .handtrack import CHAINS_OPENPOSE, crossing_energy
            out['crossing'] = crossing_energy(self.grid, j[:, OPENPOSE], s, CHAINS_OPENPOSE).mean()
        if len(self.object_points):
            depth = torch.cat([self.hand.inside(self.object_points[None].expand(len(x), -1, -1), x, s) for x in j.split(32)]) / s
            out['swallow'] = (torch.relu(depth - o['swallow_mm'] / 1000) / (o['swallow_tolerance_mm'] / 1000)).square().sum(-1).mean()
        if self.handtrack is not None:
            from .handtrack import penetration_energy, rows_energy
            skin = penetration_energy(d, s, depth * s if len(self.object_points) else None)
            contact, _ = self.handtrack.evaluate(v, self.contact_active, s)
            out['handtrack'] = ((contact + skin) * self.coverage).sum() / self.coverage.sum().clamp(min=1.)
            # Covered frames use the shared tolerances, not the legacy penetration/shape weights.
            legacy = 1 - self.coverage
            out['penetration'] = ((torch.relu(-d) / (o['penetration_mm'] / 1000 * s)).square().sum(1) * legacy).mean()
            if len(self.object_points):
                out['swallow'] = ((torch.relu(depth - o['swallow_mm'] / 1000) / (o['swallow_tolerance_mm'] / 1000)).square().sum(-1) * legacy).mean()
            sigma = self.track_sigma
            target = ((t - self.t0) / (s * sigma['sigma_position_mm'][:, None] / 1000)).square().sum(-1)
            target = target + (self.d_rot / torch.deg2rad(sigma['sigma_rotation_deg'])[:, None]).square().sum(-1)
            target = target + rows_energy(self.d_comp, sigma['sigma_rows_deg'])
            out['handtrack_target'] = (target * self.coverage).sum() / self.coverage.sum().clamp(min=1.)
        dist = torch.relu(self.region_distance(d)) / s
        gap = lambda x: (torch.relu(x - o['contact_mm'] / 1000) / (o['contact_mm'] / 1000)).square()
        out['contact'] = (self.contact_w * gap(dist)).sum(1).mean()
        closest = torch.stack([dist[:, ids].min(1).values for ids in self.digit_regions], 1).sort(1).values   # per digit
        out['touch'] = (self.touch_mask * gap(closest)).sum() / self.hold.sum().clamp(min=1.)
        if self.stay_w.sum() > 0:
            gap = self.stayed(v) / 1000
            out['stay'] = (self.stay_w[:, None] * (torch.relu(gap - o['stay_mm'] / 1000) / (o['stay_mm'] / 1000)).square()).mean(1).sum() / self.stay_w.sum()
        if len(self.span) > 1:                                                  # no slipping while holding
            step = lambda x: (x[1:] - x[:-1]).flatten(1).norm(dim=-1)
            slip = self.slipping * ((step(t) / s / (o['slip_cm'] / 100)).square() + (step(R) / np.deg2rad(o['slip_deg'])).square())
            slip = slip + self.still * (step(c) / np.deg2rad(o['slip_finger_deg'])).square()
            out['slip'] = slip.sum() / self.slipping.sum().clamp(min=1.)
        nearest = -torch.logsumexp(-d / (.002 * s), dim=1) * (.002 * s) / s       # soft closest skin to the object (body m)
        wanted = o['clear_cm'] / 100 * (1 - self.moving)                       # clearance, none at the hold's edge
        out['clearance'] = (self.coming * (torch.relu(wanted - nearest) / (o['clear_tolerance_cm'] / 100)).square()).sum() / self.coming.sum().clamp(min=1.)
        far = self.coming * (1 - self.moving)
        cosine = ((R.transpose(1, 2) @ self.R0).diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2       # R0 there: the free hand's turn
        turned = (1 - cosine) / (1 - np.cos(np.deg2rad(o['approach_deg'])))
        out['approach'] = (far * (((t - self.free_wrist).norm(dim=-1) / s / (o['approach_cm'] / 100)).square() + turned)).sum() / self.coming.sum().clamp(min=1.)
        # nothing here bends a finger past its range (the track's terms had none: one clip's right pinky twisted 27 deg beyond)
        out['limits'] = ((torch.relu(c - self.hi) + torch.relu(self.lo - c)) / np.deg2rad(o['limit_deg'])).square().sum((1, 2)).mean()
        sigma = torch.tensor(np.deg2rad(o['sigma_deg']), dtype=torch.float32, device=self.device)
        out['shape'] = (((c - self.c0) / sigma).square().sum((1, 2)) * (1 + o['free_shape'] * far) * (1 - self.coverage)).mean() * .05
        wrist = j[:, 0]
        cam = torch.einsum('nij,nj->ni', self.R_obj, wrist) + self.t_obj
        uv = torch.einsum('nij,nj->ni', self.K, cam); uv = uv[:, :2] / uv[:, 2:].clamp(min=1e-6)
        err = (uv - self.wrist_2d).norm(dim=-1) / o['wrist_px']
        out['wrist'] = (self.wrist_w * torch.nn.functional.huber_loss(err, torch.zeros_like(err), reduction='none')).sum() / self.wrist_w.sum().clamp(min=1e-6)
        forearm = wrist - self.elbows
        length = forearm.norm(dim=-1)
        stretch = ((length - self.forearm_length) / (o['forearm_cm'] / 100 * s)).square()
        # the wrist within its range against the forearm (body.WRIST_LIMITS: flexion, deviation): a cone of 55 deg about
        # the forearm let one clip's right hand turn with the pole as it was lifted, 30 deg past the range, between two
        # grips whose own turns were both within it. Only off the hold: on holding frames the grip's turn is fixed on the
        # object and the arm takes the range (the grips are chosen within it); asked there, the term rolled one clip's
        # holding hands 15-22 deg round the pole and slid them up to 2 cm along it over the hold
        bend = self.hand.wrist_bend_excess(R, forearm) / np.deg2rad(o['wrist_deg'])
        out['forearm'] = (stretch + (1 - self.hold) * bend.square().sum(-1)).mean()
        ts = torch.tensor([.15, .3, .5, .7, .9], device=self.device)
        points = wrist[:, None] + ts[None, :, None] * (self.elbows - wrist)[:, None]
        out['clear'] = (torch.relu(o['forearm_radius_cm'] / 100 - self.grid(points) / s) / .01).square().mean()
        for name, dk, degrees in (('dense', self.dense, o['dense_deg']), ('keys', self.keys, o['key_deg'])):
            if dk is None:
                continue
            i = dk['index']
            Rc = self.R_obj[i] @ R[i]
            cosine = ((Rc.transpose(1, 2) @ dk['rotation']).diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2
            turn = (1 - cosine) / (1 - np.cos(np.deg2rad(degrees)))
            cam = torch.einsum('nij,npj->npi', self.R_obj[i], j[i][:, OPENPOSE]) + self.t_obj[i][:, None]
            uv = torch.einsum('nij,npj->npi', self.K[i], cam); uv = uv[..., :2] / uv[..., 2:].clamp(min=1e-6)
            err = (uv - dk['uv']).norm(dim=-1) / dk['tolerance'][:, None]
            image = torch.nn.functional.huber_loss(err, torch.zeros_like(err), reduction='none').mean(-1)
            # dense: their weighted sum per frame (many weak ones stay weak); keys: their weighted mean
            out[name] = (dk['weight'] * (turn + image)).sum() / (len(self.span) if name == 'dense' else dk['weight'].sum())
        if len(self.span) > 2:
            acc = lambda x: (x[2:] - 2 * x[1:-1] + x[:-2]).flatten(1).norm(dim=-1) / self.smooth_scale
            smooth = (acc(t) / s / (o['smooth_cm'] / 100)).square().mean()
            smooth = smooth + (acc(R) / np.deg2rad(o['smooth_deg'])).square().mean()
            smooth = smooth + (acc(c) / np.deg2rad(o['smooth_finger_deg'])).square().mean()
            out['smooth'] = smooth
        return sum(o['weights'][k] * x for k, x in out.items()), out

    def stayed(self, v):
        """(n, S) how far (mm) a grasp's contact skin is from where it touches the object, v the hand's vertices."""
        return (torch.gather(v, 1, self.stay_ids[..., None].expand(-1, -1, 3)) - self.stay_points).norm(dim=-1) / self.s * 1000

    @torch.no_grad()
    def penetration_mm(self, R, t, c):
        v, _ = self.hand.place(self.hand.rotations(c), R, t, self.s)
        return torch.relu(-self.grid(v)).max(1).values / self.s * 1000

    def run(self, log=None):
        before = self.penetration_mm(self.R0, self.t0, self.c0)
        variables = [self.d_rot, self.d_pos, self.d_comp]
        optimizer = torch.optim.LBFGS(variables, lr=1, max_iter=self.o['iterations'], history_size=50,
                                      line_search_fn='strong_wolfe', tolerance_grad=1e-9, tolerance_change=1e-12)

        def closure():
            optimizer.zero_grad()
            total, _ = self.terms()
            total.backward()
            return total
        optimizer.step(closure)
        with torch.no_grad():
            _, terms = self.terms()
            R, t, c = self.state()
            after = self.penetration_mm(R, t, c)
            hold = self.hold > 0
            slipping = self.slipping > 0
            slid = ((t[1:] - t[:-1]).norm(dim=-1)[slipping] / self.s * 100) if slipping.any() else torch.zeros(1)
            staying = self.stay_w > 0
            stayed = self.stayed(self.hand.place(self.hand.rotations(c), R, t, self.s)[0])[staying] if staying.any() else None
        report = dict(side=self.side, span=[int(self.span[0]), int(self.span[-1])], terms={k: round(float(x), 4) for k, x in terms.items()},
                      penetration_mm_before=round(float(before.max()), 2), penetration_mm=round(float(after.max()), 2),
                      penetration_mm_moving=round(float(after[~hold].max()), 2) if (~hold).any() else None,
                      slip_cm_per_frame=round(float(slid.max()), 3),
                      stay_mm=round(float(stayed.quantile(.9, dim=1).max()), 2) if stayed is not None else None)
        if log:
            log(f'track {self.side} {report["span"]}: penetration {report["penetration_mm_before"]} -> {report["penetration_mm"]} mm '
                f'(approach/release {report["penetration_mm_moving"]}), slip at most {report["slip_cm_per_frame"]} cm/frame, '
                f'grasp skin at most {report["stay_mm"]} mm from where it touches (90th percentile)')
        if deeper(float(before.max()), float(after.max())):
            # the track it started from held the object better: a continuation that pushes the hand into it is not kept
            # (one clip: 1.0 -> 19.9 mm, its fingers through a thin edge, while the shared energy went down)
            report['kept_start'] = (f'penetration {report["penetration_mm_before"]} -> {report["penetration_mm"]} mm: '
                                    'the track it started from is kept')
            if log:
                log(f'track {self.side} {report["span"]}: {report["kept_start"]}')
            R, t, c = self.R0, self.t0, self.c0
        return self.hand.rotations(c).cpu().numpy(), t.cpu().numpy(), R.cpu().numpy(), report
