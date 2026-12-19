"""A holding hand conformed to the object: seated on it, its digits closed onto it from the base.

A grip starts where its evidence put it: an agent's key or a reading placed on the object (the prior where the image
shows the hand), or the grip search. Its fingers then come from that reading, and a reading of a blurry fist is a fist
round nothing: placed on a pole it touches with its fingertips, the finger bases 1-3 cm off (3-8 of the 12 finger
segments on the object over 29 reviewed holds, poles and boxes alike), a hand that rests on the object rather than holds
it. A hand that holds conforms: the object rests against the palm and the digits bend from the base until each segment
meets it, and the geometry, not the image, says how far. So each grip is

  opened   its digits straightened (their spread and twist kept: the reading's habit),
  seated   moved along its palm's normal until its base (palm, the fingers' first segments) rests on the object, the
           nearest place where it does not go in; a digit that went in is opened out of it,
  closed   each engaged digit curled from the base: the proximal joint until anything past it meets the surface (more
           than tol_mm inside), then the middle joint, then the distal one. A digit that meets nothing on the way keeps
           its habit's curl (it reaches past the object: curled to its limit it made a fist in the air).

Engaged digits: those the agent named on the object (relate), else those within engage_mm of it at the start; a digit
the agent set free stays as it was. On a pole this gives a wrap, on a face a hand flat on it, over an edge fingers
round it: the same three steps, the object's shape deciding. The start and a few neighbours (shifted along the hand,
turned about the palm's normal, rolled about the hand's axis) are conformed alike; the kept one goes no deeper than
tol_mm and has the most segments, palm and thumb on the object, less one per pixel its wrist moves away from the image
(Sapiens' wrist keypoint over the grip's holding frames, the hand carried with the object). Measured on the reviewed
holds: 2-7 -> 8-12 segments of 12, thumbs on, at most 1.5 mm in, the wrist's image distance within a few pixels.
"""
import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix

from .body import DIGITS, digit_joint

DEFAULTS = dict(tol_mm=1., seat_mm=.5, touch_mm=3., engage_mm=15., swallow_mm=4., wrist_deg=5., steps=32, margin_cm=10., voxel_mm=2.5,
                seat_back_cm=4., seat_in_cm=6., shifts_cm=(-2., -1., 0., 1., 2.), turns_deg=(-20., 0., 20.),
                rolls_deg=(-15., 0., 15.), across_deg=(-20., 0., 20.), thin_cm=6., wrap_deg_per_segment=60., px_per_segment=1.,
                cm_per_segment=1., deg_per_segment=10., keypoint_score=.3)
NEIGHBOURS = dict(index=('middle',), middle=('index', 'ring'), ring=('middle', 'pinky'), pinky=('ring',))


class Conformer:
    def __init__(self, hand, grid, s, options=None):
        self.hand, self.grid, self.s = hand, grid, s
        self.o = dict(DEFAULTS, **(options or {}))
        device = hand.device
        segment = torch.as_tensor(hand.segment, device=device)
        # the hand's base: the palm and the fingers' first segments, what rests on the object before the digits close
        # (seated whole, the thumb met a pole first and held the palm 13 mm off it)
        self.base = torch.isin(segment, torch.tensor([0] + [1 + digit_joint(d, 0) for d in ('index', 'middle', 'ring', 'pinky')],
                                                     device=device))
        # per digit and joint k: the vertices at and past that joint (what may meet the object as it bends)
        self.beyond = {d: [torch.isin(segment, torch.tensor([1 + digit_joint(d, j) for j in range(k, 3)], device=device))
                           for k in range(3)] for d in DIGITS}
        self.region = dict(zip(hand.region_names, hand.region_ids))

    def mm(self, x):
        return x / self.s * 1000.

    def place(self, c, R, t):
        return self.hand.place(self.hand.rotations(c), R, t, self.s)

    def seat(self, c, R, t):
        """Each hand moved along its palm's normal (from seat_back_cm out to seat_in_cm in) to the place nearest the
        object where its base (palm and the fingers' first segments) goes no more than seat_mm into it; the digits make
        way afterwards (clear). A palm turned away keeps its place."""
        B, o = len(R), self.o
        normal = R @ torch.tensor([0., -1., 0.], device=R.device)                         # the palm faces -y at rest
        d = torch.linspace(-o['seat_back_cm'] / 100, o['seat_in_cm'] / 100, 101, device=R.device) * self.s
        tt = t[:, None] + d[None, :, None] * normal[:, None]
        v, _ = self.place(c.repeat_interleave(len(d), 0), R.repeat_interleave(len(d), 0), tt.reshape(-1, 3))
        sdf = self.grid(v)[:, self.base]
        inside = torch.relu(-sdf).amax(-1).view(B, len(d))
        gap = sdf.amin(-1).view(B, len(d)).clamp(min=0)
        ok = inside <= o['seat_mm'] / 1000 * self.s
        k = torch.where(ok, gap, torch.full_like(gap, float('inf'))).argmin(1)
        return tt[torch.arange(B), k]

    def clear(self, c, R, t, digits):
        """Each digit the seated hand put into the object opened out of it: its joints together toward their extension
        limits, to the first angle where nothing of it is more than tol_mm inside (else as open as it goes)."""
        hand, S, B = self.hand, self.o['steps'], len(R)
        tol = self.o['tol_mm'] / 1000 * self.s
        c = c.clone()
        frac = torch.linspace(0, 1, S, device=c.device)
        idx = torch.arange(S, device=c.device)[None].expand(B, -1)
        for d in digits:
            rows = [digit_joint(d, k) for k in range(3)]
            start, limit = c[:, rows, 0], hand.limits[rows, 0, 0][None].expand(B, -1)
            angles = start[:, None] + frac[None, :, None] * (limit - start).clamp(max=0)[:, None]          # (B, S, 3)
            trial = c[:, None].repeat(1, S, 1, 1)
            trial[:, :, rows, 0] = angles
            v, _ = self.place(trial.view(B * S, 15, 3), R.repeat_interleave(S, 0), t.repeat_interleave(S, 0))
            deep = torch.relu(-self.grid(v)).view(B, S, -1)[:, :, self.beyond[d][0]].amax(-1)
            first = torch.where(deep <= tol, idx, torch.full_like(idx, S - 1)).min(1).values
            c[:, rows, 0] = angles[torch.arange(B), first]
        return c

    def close(self, c, R, t, habit, digits):
        """Engaged digits curled from the base, joint by joint, each as far as it goes with nothing past it more than
        tol_mm inside the object; a joint whose digit meets nothing on the way takes the habit's angle."""
        hand, S, B = self.hand, self.o['steps'], len(R)
        tol = self.o['tol_mm'] / 1000 * self.s
        c = c.clone()
        if not digits:
            return c
        met = {}
        for k in range(3):
            rows = [digit_joint(d, k) for d in digits]
            lo, hi = c[:, rows, 0], hand.limits[rows, 0, 1][None].expand(B, -1)
            frac = torch.linspace(0, 1, S, device=c.device)
            angles = lo[:, None] + frac[None, :, None] * (hi - lo).clamp(min=0)[:, None]          # (B, S, D)
            trial = c[:, None].repeat(1, S, 1, 1)
            trial[:, :, rows, 0] = angles
            v, _ = self.place(trial.view(B * S, 15, 3), R.repeat_interleave(S, 0), t.repeat_interleave(S, 0))
            deep = torch.relu(-self.grid(v)).view(B, S, -1)
            idx = torch.arange(S, device=c.device)[None].expand(B, -1)
            for i, d in enumerate(digits):
                bad = deep[:, :, self.beyond[d][k]].amax(-1) > tol
                stop = (torch.where(bad, idx, torch.full_like(idx, S)).min(1).values - 1).clamp(min=0)
                free = torch.minimum(torch.maximum(habit[:, rows[i], 0], lo[:, i]), hi[:, i])
                c[:, rows[i], 0] = torch.where(bad.any(1), angles[torch.arange(B), stop, i], free)
                met[d] = met.get(d, torch.zeros(B, dtype=torch.bool, device=c.device)) | bad.any(1)
        return self.follow(c, R, t, digits, met)

    def follow(self, c, R, t, digits, met):
        """A finger that met nothing (it reaches past the object) curls as its neighbours that met it do, a hand's
        fingers moving together (kept with its own curl where that would take it into the object): left at the
        reading's curl, two fingers stood out straight beside a fist."""
        tol = self.o['tol_mm'] / 1000 * self.s
        out = c.clone()
        for d in digits:
            if d not in NEIGHBOURS:
                continue
            near = [e for e in NEIGHBOURS[d] if e in met]
            if not near:
                continue
            rows = [digit_joint(d, k) for k in range(3)]
            weight = torch.stack([met[e].float() for e in near], -1)                                     # (B, N)
            curls = torch.stack([c[:, [digit_joint(e, k) for k in range(3)], 0] for e in near], -1)       # (B, 3, N)
            mean = (curls * weight[:, None]).sum(-1) / weight.sum(-1, keepdim=True).clamp(min=1)
            use = ~met[d] & (weight.sum(-1) > 0)
            out[:, rows, 0] = torch.where(use[:, None], mean, c[:, rows, 0])
        v, _ = self.place(out, R, t)
        for d in digits:                                    # back to its own curl where following goes in
            deep = torch.relu(-self.grid(v))[:, self.beyond[d][0]].amax(-1) > tol
            rows = [digit_joint(d, k) for k in range(3)]
            out[:, rows] = torch.where(deep[:, None, None], c[:, rows], out[:, rows])
        return out

    def measure(self, c, R, t, near=None):
        """Per hand: deepest skin in the object, how deep the object (`near`: its surface points by the hand) enters
        the hand's flesh (the audit's object_in_hand), per palmar region its gap (mm), the finger segments on it (of
        12), palm and thumb on it."""
        v, j = self.place(c, R, t)
        sdf = self.grid(v)
        out = dict(inside_mm=self.mm(torch.relu(-sdf).amax(-1)))
        if near is not None and len(near):
            out['flesh_mm'] = self.mm(torch.cat([self.hand.inside(near[None].expand(len(x), -1, -1), x, self.s).amax(-1)
                                                 for x in j.split(16)]))
        fingers, thumb = [], []
        for name, ids in self.region.items():
            gap = self.mm(sdf[:, ids].amin(-1))
            out[f'{name}_mm'] = gap
            (thumb if name.startswith('thumb') else fingers if name != 'palm' else []).append(gap)
        on = lambda gaps: torch.stack(gaps, -1) <= self.o['touch_mm']
        out['segments'] = on(fingers).sum(-1)
        out['palm'] = out['palm_mm'] <= self.o['touch_mm']
        out['thumb'] = on(thumb).any(-1) if thumb else torch.zeros_like(out['palm'])
        return out, v

    def engaged(self, c, R, t, named=(), free=()):
        """The digits to close: named on the object, else within engage_mm of it; never one set free."""
        v, _ = self.place(c, R, t)
        sdf = self.grid(v)[0]
        seg = torch.as_tensor(self.hand.segment, device=sdf.device)
        out = []
        for d in DIGITS:
            if d in free:
                continue
            mine = torch.isin(seg, torch.tensor([1 + digit_joint(d, k) for k in range(3)], device=sdf.device))
            if d in named or float(self.mm(sdf[mine].min())) <= self.o['engage_mm']:
                out.append(d)
        return out


def rotation(axis, deg):
    return axis_angle_to_matrix(torch.nn.functional.normalize(axis, dim=-1) * np.deg2rad(deg))


def thin_axis(geometry, centre, s, o):
    """Where the object near the palm is a thin part (a pole, a handle, a strap: its surface within 6 cm of the
    palm's centre spread along one direction and less than thin_cm across): (that direction, the part's centre there),
    object frame; else None."""
    surface = geometry.surface()
    near = surface[np.linalg.norm(surface - centre, axis=1) < .06 * s]
    if len(near) < 30:
        return None
    _, sv, vt = np.linalg.svd(near - near.mean(0), full_matrices=False)
    width = 2 * np.sqrt(sv[1] ** 2 / len(near)) * 2                    # about the part's breadth
    return (vt[0], near.mean(0)) if sv[0] > 2 * sv[1] and width < o['thin_cm'] / 100 * s else None


def wrapped(v, sdf, part, touch):
    """Per hand (B): how far round a thin part (axis, centre) its skin on the part reaches (degrees, 0-360: 360 less
    the widest gap between the touching skin's directions about the axis). Counting the segments on the part alone
    favoured fingers lying straight along a pole (every segment on it) over fingers closed round it."""
    axis, centre = (torch.as_tensor(np.asarray(x, np.float32), device=v.device) for x in part)
    u = torch.nn.functional.normalize(torch.linalg.cross(axis, torch.tensor([1., 0., 0.], device=v.device) if abs(float(axis[0])) < .9
                                                          else torch.tensor([0., 1., 0.], device=v.device), dim=0), dim=0)
    w = torch.linalg.cross(axis, u, dim=0)
    out = []
    for b in range(len(v)):
        rel = v[b][sdf[b] <= touch] - centre
        if len(rel) < 3:
            out.append(0.); continue
        angle = torch.sort(torch.rad2deg(torch.atan2(rel @ w, rel @ u))).values
        gaps = torch.cat([angle[1:] - angle[:-1], (angle[:1] + 360.) - angle[-1:]])
        out.append(float(360. - gaps.max()))
    return np.asarray(out)


def variants(hand, R0, t0, s, o, part_axis=None):
    """The start and its neighbours about the palm's centre: (R (B, 3, 3), t (B, 3), tags). By a thin part
    (part_axis) also the hand turned about its palm's normal so that the part runs across the palm (from the index's
    knuckle to the little finger's, give or take across_deg), the thumb toward either end: a wrap needs the part
    across the palm, and a start with it along the fingers left them nothing to close round (they hung beside it)."""
    dev = R0.device
    along = torch.nn.functional.normalize(hand.rest_j[1 + digit_joint('middle', 0)], dim=0)    # wrist to the middle knuckle
    normal, axis = R0 @ torch.tensor([0., -1., 0.], device=dev), R0 @ along
    centre = R0 @ (hand.palm_center * s) + t0
    turns = [(turn, roll) for turn in o['turns_deg'] for roll in o['rolls_deg']]
    if part_axis is not None:
        knuckles = hand.rest_j[1 + digit_joint('index', 0)] - hand.rest_j[1 + digit_joint('pinky', 0)]
        across = R0 @ torch.nn.functional.normalize(knuckles, dim=0)
        a = torch.as_tensor(np.asarray(part_axis[0], np.float32), device=dev)
        a = torch.nn.functional.normalize(a - (a @ normal) * normal, dim=0)                    # in the palm's plane
        aligned = float(torch.rad2deg(torch.atan2(torch.cross(across, a, dim=0) @ normal, across @ a)))
        turns += [(aligned + flip + d, 0.) for flip in (0., 180.) for d in o['across_deg']]
    Rs, ts, tags = [], [], []
    for shift in o['shifts_cm']:
        for turn, roll in turns:
            Rt = rotation(normal, turn) @ rotation(axis, roll)
            Rs.append(Rt @ R0)
            ts.append(Rt @ (t0 - centre) + centre + axis * shift / 100 * s)
            tags.append((shift, round(turn, 1), roll))
    return torch.stack(Rs), torch.stack(ts), tags


def wrist_image_px(clip, side, frames, wrists, score=.3):
    """Per wrist (object frame, (B, 3)): its median image distance (observation px) from Sapiens' wrist keypoint over
    the frames, carried with the object; nan without a scored keypoint."""
    from .grasp import WRIST_KEYPOINT
    P, K = clip.object_pose[frames], clip.K[frames]
    cam = np.einsum('fij,bj->bfi', P[:, :3, :3], wrists) + P[None, :, :3, 3]
    uv = np.einsum('fij,bfj->bfi', K, cam)
    uv = uv[..., :2] / np.maximum(uv[..., 2:], 1e-9)
    ok = clip.keypoint_scores[frames, WRIST_KEYPOINT[side]] >= score
    err = np.linalg.norm(uv - clip.keypoints[frames, WRIST_KEYPOINT[side]][None], axis=-1)
    return np.array([np.median(e[ok]) if ok.any() else np.nan for e in err])


def conform_grip(clip, body, geometry, grip, s, options=None, forearm=None):
    """One grip conformed (module docstring): the grip updated (rotation, position, fingers, contact samples) and a
    report of what changed. forearm: (F, 3) the arm's elbow-to-wrist direction over the grip's holding frames, object
    frame (the scale pass's): a variant whose wrist would have to bend past its range there loses a segment per
    wrist_deg past (the 90th percentile over the frames: the audit flags a few frames past it). The search runs on
    the hand's bare skin (no finger correctives), where its seat and close tolerances were set: with them a wrap round
    a pole read the creases' bulge as going in and turned the hand over; that bulge is soft contact, the audit's."""
    with body.hands[grip['side']].bare():
        return _conform_grip(clip, body, geometry, grip, s, options, forearm)


def _conform_grip(clip, body, geometry, grip, s, options=None, forearm=None):
    from .grasp import CONTACT_SAMPLES, farthest
    o = dict(DEFAULTS, **(options or {}))
    side, hand = grip['side'], body.hands[grip['side']]
    device = hand.device
    f32 = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=device)
    R0, t0, c0 = f32(grip['rotation']), f32(grip['position']), hand.components(f32(grip['fingers']))[None]
    # the grid round the whole hand as it starts, and as far again as a variant moves it: about the wrist alone it left
    # the fingertips outside, where the grid reads 'outside the object' (fingers 17 mm into a box went unseen)
    with torch.no_grad():
        start = hand.place(f32(grip['fingers'])[None], R0[None], t0[None], s)[0][0].cpu().numpy()
    margin = o['margin_cm'] / 100 * s
    grid = geometry.grid(start.min(0) - margin, start.max(0) + margin, o['voxel_mm'] / 1000 * s, device)
    cf = Conformer(hand, grid, s, o)
    with torch.no_grad():
        digits = cf.engaged(c0, R0[None], t0[None], grip.get('named') or (), grip.get('free') or ())
        palm_centre = (R0 @ (hand.palm_center * s) + t0).cpu().numpy()
        part = thin_axis(geometry, palm_centre, s, o)
        R, t, tags = variants(hand, R0, t0, s, o, part)
        B = len(R)
        c = c0.repeat(B, 1, 1).clone()
        opened = [digit_joint(d, k) for d in digits for k in range(3)]
        c[:, opened, 0] = torch.minimum(c[:, opened, 0], torch.zeros_like(c[:, opened, 0]))
        if 'palm' not in (grip.get('free') or ()):
            t = cf.seat(c, R, t)
        c = cf.clear(c, R, t, DIGITS)                       # every digit out of the object, a free one too
        c = cf.close(c, R, t, c0.repeat(B, 1, 1), digits)   # only the engaged ones onto it
        surface = geometry.surface()
        near = f32(surface[np.linalg.norm(surface - start.mean(0), axis=1) < .25 * s])
        after, v = cf.measure(c, R, t, near)
        before, _ = cf.measure(c0, R0[None], t0[None], near)
    a, b = grip['holding']
    frames = np.arange(int(a), int(b) + 1)
    px = wrist_image_px(clip, side, frames, t.cpu().numpy(), o['keypoint_score'])
    px0 = float(wrist_image_px(clip, side, frames, t0[None].cpu().numpy(), o['keypoint_score'])[0])
    worse = np.nan_to_num(np.maximum(px - (px0 if np.isfinite(px0) else 0.), 0.))
    past = np.zeros(len(R))
    if forearm is not None and len(forearm):
        fa = f32(forearm)
        with torch.no_grad():
            excess = hand.wrist_bend_excess(R[:, None].expand(-1, len(fa), -1, -1), fa[None].expand(len(R), -1, -1))
        past = np.degrees(torch.quantile(excess.amax(-1), .9, dim=-1).cpu().numpy())     # the hold's worst tenth
    score = (after['segments'].float() + 2 * after['palm'].float() + 2 * after['thumb'].float()).cpu().numpy() \
        - worse / o['px_per_segment'] - past / o['wrist_deg']
    # the start is evidence (the agent's key, the reading where the image shows the hand): a variant pays for leaving
    # it. Scored on proxies alone, a hand an agent had closed round a pole was traded for fingers along it
    turned = lambda tag: abs(((tag[1] + 180.) % 360.) - 180.) + abs(tag[2])
    score = score - np.array([abs(tag[0]) / o['cm_per_segment'] + turned(tag) / o['deg_per_segment'] for tag in tags])
    reach = np.zeros(len(R))
    if part is not None:                                   # round a thin part: how far round it the hand closes
        with torch.no_grad():
            reach = wrapped(v, cf.grid(v), part, o['touch_mm'] / 1000 * s)
        score = score + reach / o['wrap_deg_per_segment']
    deep = after['inside_mm'].cpu().numpy() > o['tol_mm'] + .5
    if 'flesh_mm' in after:                                # nor the object into its flesh (a wrap too tight round a pole)
        deep |= after['flesh_mm'].cpu().numpy() > max(o['swallow_mm'], float(before['flesh_mm'][0]))
    score = np.where(deep, -np.inf, score)
    best = int(np.argmax(score))
    if not np.isfinite(score[best]):                                    # nothing conforms without going in: keep it
        return grip, dict(side=side, holding=[int(a), int(b)], kept=True, why='every variant went into the object')
    with torch.no_grad():
        sdf = cf.grid(v[best])
        touching = torch.nonzero(sdf / s < o['touch_mm'] / 1000)[:, 0].cpu().numpy()
    ids = touching[farthest(v[best][touching].cpu().numpy(), CONTACT_SAMPLES)] if len(touching) else touching
    pick = lambda m, i: {k: round(float(x[i]), 2) for k, x in m.items()}
    report = dict(version=2, side=side, holding=[int(a), int(b)], digits=digits, variant=list(tags[best]),
                  moved_mm=round(float(cf.mm(torch.norm(t[best] - t0))), 1), wrist_past_deg=round(float(past[best]), 1),
                  wrapped_deg=round(float(reach[best]), 0), thin=part is not None,
                  wrist_px=[round(px0, 2), round(float(px[best]), 2)], before=pick(before, 0), after=pick(after, best))
    out = dict(grip, rotation=R[best].cpu().numpy(), position=t[best].cpu().numpy(),
               fingers=hand.rotations(c[best]).cpu().numpy(), contact_ids=ids, contact_points=v[best][ids].cpu().numpy())
    out['metrics'] = dict(grip.get('metrics') or {}, conform=report)
    return out, report


def conform_grips(clip, body, geometry, grips, size, options=None, log=None, joints=None):
    """Every holding grip conformed (straps are held by their own rule): (grips, reports). joints: the scale pass's
    camera joints (n, 127, 3), whose forearms the wrist's range is measured against."""
    from .body import ELBOWS, WRISTS
    s = body.scale * size
    out, reports = [], []
    for g in grips:
        if g.get('strap') or not g.get('holding'):
            out.append(g)
            continue
        forearm = None
        if joints is not None:
            a, b = g['holding']
            f = np.arange(int(a), int(b) + 1)
            arm = joints[f, WRISTS[g['side']]] - joints[f, ELBOWS[g['side']]]
            forearm = np.einsum('fji,fj->fi', clip.object_pose[f][:, :3, :3], arm)              # object frame
        g2, r = conform_grip(clip, body, geometry, g, s, options, forearm)
        out.append(g2); reports.append(r)
        if log and not r.get('kept'):
            log(f"conform {r['side']} {r['holding']}: segments {r['before']['segments']:.0f} -> {r['after']['segments']:.0f} of 12, "
                f"palm {r['before']['palm']:.0f}->{r['after']['palm']:.0f}, thumb {r['before']['thumb']:.0f}->{r['after']['thumb']:.0f}, "
                f"{r['after']['inside_mm']} mm in, moved {r['moved_mm']} mm, wrist {r['wrist_px'][0]} -> {r['wrist_px'][1]} px, "
                f"{r['wrist_past_deg']} deg past its range")
    return out, reports
