"""A grip: the person's own SMPL-X hand on the object, for some hand keys or a whole holding interval.

While a hand holds the object, its place follows from the object: the hand lands on the
object in the image, so the object's surface near the ray through the hand is where it holds.
A hand that holds does not move on the object: a grasp's keys are one grip (pipeline.hold_groups),
the hand of the key that serves them all best (each key's image and turn, the arm's reach), and
where each other key's own hand sits from it is reported, not taken for a regrip. An interval
without keys has one grip. Both start from an anchor: the object surface point nearest the ray through
the hand. At a key the ray goes through the key's palm keypoints. Otherwise it goes through
each frame's hand centre (the wrist keypoint pushed along the forearm), and the anchor is the
median over a spread of frames.

With keys, the grip is the hand as they read it, touched up the way a modeler poses a hand on an
object (touchup.py): AnyHand's own hand placed on the chosen key's ray where the digits the
agent saw touching meet the object (without entering it or hiding, behind it, the hand the image
shows), the whole hand turned and moved as little as makes those parts rest on the surface, then
one digit at a time turned out of the object or onto it, twice over; the person's own hand then
takes the result. There is no search over placements and no digit count: the digits that touch are
those the evidence brings to the surface (a pinch holds with two). A palm on a face, fingers hooked
over an edge, a fist round a pole and a pinch are one problem. The placement search that served
keys before turned three of one clip's four box keys 150-165 deg (it closed the fingers into the
faces first, set the keys aside for touching nothing, and fitted the hands from the geometry alone).

Without keys, per grip:
1. place: the open hand with its palm on the surface near the anchor. It may sit on any side
   of the object (the hand may hold it from behind), at every turn about the surface normal,
   two tilts, a few palm gaps and shifts. Candidates continue if they fit the wrist keypoints
   and the forearm.
2. close: every finger curls, proximal joint first, toward the joint limit until it meets the
   surface (a hand that wraps the object ranks first). In the grip finally chosen a finger that
   touches nothing then closes only as far as it comes nearest the surface.
3. rank: holding candidates (enough digits on the surface: min_digits, or fewer when the
   agent's contact estimate sees the others off it) come first, then one objective: penetration,
   contact, wrist keypoints, forearm and joint limits. The best few that differ (in turn or place)
   are polished with the same objective.

Output per grip: the wrist rotation and position in the object frame, the 15 finger rows
(axis-angle, SMPL-X order), the frames of its keys, the skin it holds the object with (up to
CONTACT_SAMPLES hand vertices on the surface and where they touch it) and metrics.
"""
import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix

from .body import DIGITS, digit_joint, rotation_angle
from .hands import PALM_POINTS, openpose_of_skin, tolerance_px

WRIST_KEYPOINT = {'left': 9, 'right': 10}
ELBOW_KEYPOINT = {'left': 7, 'right': 8}
DEFAULTS = dict(
    frames=12,                 # frames of an interval that place its grip (spread, wrist and elbow seen)
    min_score=.4,
    hand_reach=.3,             # hand centre = wrist + this fraction of the forearm beyond it (image)
    wrist_px=5.,               # wrist keypoint tolerance (observation pixels)
    wrist_deg=5.,              # the wrist past its range (body.WRIST_LIMITS: flexion, deviation) against the forearm,
                               # squared over this
    forearm_cm=4.,             # wrist-elbow distance tolerance
    sides=8, side_radius=.04,  # surface points around the anchor (within this many body metres) facing apart
    turns=24, tilts=(0., 20.), gaps=(.008, .014, .02, .028), shifts=(-.015, 0., .015),   # body metres
    keep=3,                    # candidates polished after ranking, apart by more than distinct_deg or distinct_cm
    distinct_deg=15., distinct_cm=1.,
    prune=400,                 # candidates kept (by the wrist keypoints and the forearm) before closing fingers
    levels=24,                 # flexion levels tried when closing a finger
    visible=.25,               # with keys: the hand the key's frame shows: its person pixels within this share of its size
    key_reach=3,               # ... its wrist and forearm are those of the frames this near its keys
    slide_cm=5.,               # keys of one grip land this near each other on the object (body cm): farther, the hand slid
    touchup={},                # ... touchup.SETTINGS changed
    key_hands=None,            # ... a keys workbench (keys.py) whose states an agent left: those keys' hands as left there
    contact_mm=4., attract_mm=15., penetration_mm=1., free_mm=3., min_digits=3,
    swallow_mm=2., swallow_tolerance_mm=1., swallow_reach=.15,   # the object inside the hand's flesh (capsules)
    forearm_radius_cm=3.,      # the forearm (wrist to elbow) keeps this clear of the object
    sigma_deg=(20., 8., 4.),   # finger change from the closed pose while polishing (no key)
    wrap_deg=30., wrap_tolerance_deg=15.,   # without a key, a thin part runs across the fingers within this of their knuckles
    part_reach=.05, elongated=2.,          # ... a thin part: the surface this near the anchor, this much longer than wide
    key_deg=30.,               # the key's orientation tolerance (AnyHand's, after the crop correction)
    key_fraction=.08,          # the key's keypoint tolerance, a fraction of the hand's image size
    voxel_mm=1.5, margin=.06, iterations=40,
    weights=dict(penetration=1., contact=20., attract=1., wrist=1., forearm=1., clear=1., limits=10., prior=1., swallow=1., wrap=2.),
)
OPENPOSE = openpose_of_skin()
CONTACT_SAMPLES = 48    # skin points a grip holds the object with (the track and the fit keep them where they touch it)
REACH_SHARE = .03       # choosing a grasp's key: a wrist this share of the arm beyond its reach weighs as a key's tolerance


def part_axis(surface, anchor, reach, elongated):
    """The direction of a thin part at the anchor (a pole, a handle, a strap): the main axis of the surface within reach
    of it, when that is `elongated` times longer than wide; else None (a face, a corner)."""
    near = surface[np.linalg.norm(surface - anchor, axis=1) < reach]
    if len(near) < 10:
        return None
    _, sv, vt = np.linalg.svd(near - near.mean(0), full_matrices=False)
    return vt[0] if sv[0] > elongated * sv[1] else None


def estimate(keys):
    """The keys' contact estimate: (contact, free), the regions (digits and palm) at least half of the keys
    with an estimate name; ([], []) without one."""
    told = [k for k in keys if k['contact'] or k['free']]
    often = lambda field: [d for d in (*DIGITS, 'palm') if told and 2 * sum(d in k[field] for k in told) >= len(told)]
    return often('contact'), often('free')


def required_digits(default, free):
    """Digits a holding hand needs on the surface. An estimate names what it sees, so the digits it does not
    name may touch: only digits seen off the object lower the count."""
    return min(default, len(DIGITS) - len([d for d in free if d in DIGITS]))


def choose(image, turn, weight, beyond):
    """Of hands serving a grasp's keys (image, turn: (hands, keys) in the keys' tolerances; weight: the keys'
    confidences; beyond: (hands,) how far beyond the arm's reach, a share of it), the one that serves them best, and
    each hand's cost: the keys' weighted mean of image and turn, a wrist REACH_SHARE beyond the reach weighing one."""
    cost = ((image + turn) * weight[None]).sum(1) / weight.sum() + (beyond / REACH_SHARE).square()
    return int(torch.argmin(cost)), cost


def farthest(points, count):
    """Indices of up to count of the points, spread over them (farthest-point sampling from the first)."""
    points = np.asarray(points, float)
    chosen, d = [0], np.linalg.norm(points - points[0], axis=1)
    while len(chosen) < min(count, len(points)):
        chosen.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(points - points[chosen[-1]], axis=1))
    return np.array(chosen)


def spread(frames, count):
    frames = np.asarray(frames)
    if len(frames) <= count:
        return frames
    return frames[np.round(np.linspace(0, len(frames) - 1, count)).astype(int)]


def ray_anchor(clip, geometry, f, pixel, depth):
    """The object point (object frame) nearest the ray through `pixel` of frame f, between .6 and 1.4 times `depth`
    (the camera depth of the wrist)."""
    ray = clip.rays(f, pixel)
    P = clip.object_pose[f]
    origin, direction = (-P[:3, 3]) @ P[:3, :3], ray @ P[:3, :3]
    return geometry.closest_to_ray(origin, direction, .6 * depth / ray[2], 1.4 * depth / ray[2])[0]


def key_anchor(clip, geometry, key, start_joints):
    """Where a key's palm lands on the object: the anchor of the ray through its palm keypoints."""
    from .body import WRISTS
    f = key['frame']
    return ray_anchor(clip, geometry, f, key['keypoints'][PALM_POINTS].mean(0), float(start_joints[f, WRISTS[key['side']], 2]))


def basis(normal, hint):
    """Unit tangents (t1, t2) at a surface normal, t1 nearest the hint direction."""
    t1 = hint - (hint @ normal) * normal
    if np.linalg.norm(t1) < 1e-6:
        t1 = np.eye(3)[np.argmin(np.abs(normal))]; t1 = t1 - (t1 @ normal) * normal
    t1 /= np.linalg.norm(t1)
    return t1, np.cross(normal, t1)


class Grip:
    def __init__(self, clip, body, geometry, side, interval, scale, start_joints, keys=(), options=None):
        """interval: the frames this grip covers (a holding interval, or the part of one its keys hold);
        scale: scene units per body metre (body scale times the fitted size); start_joints: camera joints
        (n, J, 3) of the scale pass (elbows and wrists); keys: the hand keys this grip holds (hands.py)."""
        self.o = o = dict(DEFAULTS, **(options or {}))
        self.o['weights'] = dict(DEFAULTS['weights'], **(options or {}).get('weights', {}))
        self.clip, self.geo, self.side, self.interval, self.s = clip, geometry, side, interval, float(scale)
        self.start_joints = start_joints
        self.keys = keys = list(keys)
        self.hand = hand = body.hands[side]
        self.device = device = body.device
        a, b = interval
        frames = np.arange(a, b + 1)
        if keys:                                     # a keyed grip is the hand at its keys: the track moves it between them
            frames = frames[np.abs(frames[:, None] - np.array([k['frame'] for k in keys])[None]).min(1) <= o['key_reach']]
        scores = np.minimum(clip.keypoint_scores[frames, WRIST_KEYPOINT[side]], clip.keypoint_scores[frames, ELBOW_KEYPOINT[side]])
        seen = frames[scores >= o['min_score']]
        self.frames = spread(seen if len(seen) >= 3 else frames, o['frames'])
        if keys:
            self.frames = np.union1d(self.frames, [k['frame'] for k in keys])
        f32 = self.f32 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=device)
        P = clip.object_pose[self.frames]
        self.R_obj, self.t_obj, self.K = f32(P[:, :3, :3]), f32(P[:, :3, 3]), f32(clip.K[self.frames])
        self.wrist_2d = f32(clip.keypoints[self.frames, WRIST_KEYPOINT[side]])
        self.wrist_w = f32(clip.keypoint_scores[self.frames, WRIST_KEYPOINT[side]])
        from .body import WRISTS, ELBOWS, SHOULDERS
        elbows = np.stack([clip.to_object(f, start_joints[f, ELBOWS[side]]) for f in self.frames])
        wrists = np.stack([clip.to_object(f, start_joints[f, WRISTS[side]]) for f in self.frames])
        self.elbows = f32(elbows)
        self.forearm_length = float(np.median(np.linalg.norm(wrists - elbows, axis=1)))
        self.palm_rest = f32(hand.rest_joints[np.r_[0, [1 + digit_joint(d, 0) for d in DIGITS]]])   # PALM_POINTS, at rest
        self.target, self.contact, self.free, self.contact_groups, self.free_ids = None, [], [], [], []
        self.min_digits = o['min_digits']                                     # holding: digits on the surface
        self.limits = hand.limits.clone()                                     # joint ranges: the hand's, and what its key shows
        if keys:
            P = np.stack([clip.object_pose[k['frame']] for k in keys])
            self.key_R = f32(np.stack([Pk[:3, :3].T @ k['rotation'] for Pk, k in zip(P, keys)]))   # (k, 3, 3) on the object
            self.key_P, self.key_K = f32(P), f32(np.stack([clip.K[k['frame']] for k in keys]))
            rays = np.stack([clip.rays(k['frame'], k['keypoints'][PALM_POINTS].mean(0)) for k in keys])
            self.key_ray = f32(np.einsum('kji,kj->ki', P[:, :3, :3], rays))   # each key's ray through its palm, on the object
            self.key_uv = f32(np.stack([k['keypoints'] for k in keys]))
            self.key_tol = f32([tolerance_px(k, o['key_fraction']) for k in keys])
            self.key_w = f32([k['confidence'] for k in keys])
            shapes = hand.components(f32(np.stack([k['rows'] for k in keys])))  # (k, 15, 3) the keys' finger angles
            self.target = (self.key_w[:, None, None] * shapes).sum(0) / self.key_w.sum()
            self.limits[..., 0] = torch.minimum(self.limits[..., 0], shapes.min(0).values)
            self.limits[..., 1] = torch.maximum(self.limits[..., 1], shapes.max(0).values)
            names = hand.region_names
            ids = lambda digits: [i for i, r in enumerate(names) if r.rstrip('123') in digits]
            self.contact, self.free = estimate(keys)                          # the agent's contact estimate
            self.contact_groups = [ids([d]) for d in self.contact if ids([d])]
            self.free_ids = ids(self.free)
            self.min_digits = required_digits(self.min_digits, self.free)
            span = np.arange(a, b + 1)                                       # the arm's reach over the grip's frames
            self.shoulders = f32(np.stack([clip.to_object(f, start_joints[f, SHOULDERS[side]]) for f in span]))
            self.arm = float(np.median(np.linalg.norm(start_joints[span, ELBOWS[side]] - start_joints[span, SHOULDERS[side]], axis=1)
                                       + np.linalg.norm(start_joints[span, WRISTS[side]] - start_joints[span, ELBOWS[side]], axis=1)))
        self.anchor, self.anchors = self.find_anchor(start_joints)
        surface = geometry.surface()                                          # the object near the hand, which must not enter it
        self.object_points = f32(surface[np.linalg.norm(surface - self.anchor, axis=1) < o['swallow_reach'] * self.s])
        self.part_axis = part_axis(surface, self.anchor, o['part_reach'] * self.s, o['elongated'])
        self.part_axis = None if self.part_axis is None else f32(self.part_axis)
        rest = hand.rest_joints
        knuckles = rest[1 + digit_joint('pinky', 0)] - rest[1 + digit_joint('index', 0)]
        self.knuckles = f32(knuckles / np.linalg.norm(knuckles))

    # ------------------------------------------------------------------ anchor
    def find_anchor(self, start_joints):
        """Object point nearest the hand's ray: the key's palm at its frame, else the median over the used frames."""
        clip, side, o = self.clip, self.side, self.o
        from .body import WRISTS
        points = []
        for f in self.frames:
            w, e = clip.keypoints[f, WRIST_KEYPOINT[side]], clip.keypoints[f, ELBOW_KEYPOINT[side]]
            points.append(ray_anchor(clip, self.geo, f, w + o['hand_reach'] * (w - e), float(start_joints[f, WRISTS[side], 2])))
        points = np.asarray(points)
        if self.keys:
            return np.median([key_anchor(clip, self.geo, k, start_joints) for k in self.keys], 0), points
        return np.median(points, 0), points

    def sides(self):
        """Surface points near the anchor whose normals face apart, the anchor itself first."""
        o = self.o
        chosen = [(self.anchor, self.geo.normal(self.anchor)[0])]
        points = self.geo.surface()
        near = points[np.linalg.norm(points - self.anchor, axis=1) < o['side_radius'] * self.s]
        if len(near):
            normals = self.geo.normal(near)
            gap = 1 - normals @ chosen[0][1]
            while len(chosen) < o['sides'] and gap.max() > .05:
                i = int(np.argmax(gap))
                chosen.append((near[i], normals[i]))
                gap = np.minimum(gap, 1 - normals @ normals[i])
        return chosen

    # ------------------------------------------------------------------ hand pose
    def pose(self, params, R0):
        """params (B, 51): finger components (15x3), wrist rotation correction (3), wrist position (3);
        R0 (B, 3, 3) base wrist rotations."""
        components = params[:, :45].view(-1, 15, 3)
        R = axis_angle_to_matrix(params[:, 45:48]) @ R0
        v, j = self.hand.place(self.hand.rotations(components), R, params[:, 48:51], self.s)
        return v, j, R

    def candidates(self):
        """Open-hand placements (B, 51) and their base rotations, palm on the surface near the anchor."""
        o, hand, s = self.o, self.hand, self.s
        axis = np.linalg.svd(self.geo.vertices - self.geo.vertices.mean(0), full_matrices=False)[2][0]   # the object's long axis
        rest = hand.rest_joints
        finger = rest[1 + digit_joint('middle', 0)]; up = np.array([0., 1., 0.])        # back of the hand at rest: +y
        finger = finger - (finger @ up) * up; finger /= np.linalg.norm(finger)
        rest_basis = np.stack([finger, up, np.cross(finger, up)], 1)
        palm = hand.palm_center.cpu().numpy()
        rows, rotations = [], []
        for point, normal in self.sides():
            t1, t2 = basis(normal, axis)
            for k in range(o['turns']):
                phi = 2 * np.pi * k / o['turns']
                u = np.cos(phi) * t1 + np.sin(phi) * t2
                for tilt in o['tilts']:
                    for tilt_axis in ([u, np.cross(normal, u)] if tilt else [u]):
                        for sign in ((1, -1) if tilt else (1,)):
                            turn = axis_angle_to_matrix(torch.tensor(sign * np.deg2rad(tilt) * tilt_axis, dtype=torch.float32)).numpy()
                            target = turn @ np.stack([u, normal, np.cross(u, normal)], 1)
                            R = target @ rest_basis.T
                            for gap in o['gaps']:
                                for shift in o['shifts']:
                                    center = point + normal * gap * s + t1 * shift * s
                                    rotations.append(R)
                                    rows.append(center - R @ palm * s)
        self.R0_all = torch.tensor(np.stack(rotations), dtype=torch.float32, device=self.device)
        params = torch.zeros(len(rows), 51, device=self.device)
        params[:, 48:51] = torch.tensor(np.stack(rows), dtype=torch.float32, device=self.device)
        return params

    # ------------------------------------------------------------------ costs
    def wrist_cost(self, wrist):
        """Wrist keypoint error and forearm cost per candidate; wrist (B, 3) object frame."""
        o = self.o
        cam = torch.einsum('fij,bj->bfi', self.R_obj, wrist) + self.t_obj[None]
        uv = torch.einsum('fij,bfj->bfi', self.K, cam)
        uv = uv[..., :2] / uv[..., 2:].clamp(min=1e-6)
        err = (uv - self.wrist_2d[None]).norm(dim=-1) / o['wrist_px']
        image = (self.wrist_w[None] * torch.nn.functional.huber_loss(err, torch.zeros_like(err), reduction='none')).sum(1) / self.wrist_w.sum()
        forearm = wrist[:, None] - self.elbows[None]                      # (B, F, 3)
        length = forearm.norm(dim=-1)
        stretch = ((length - self.forearm_length) / (self.o['forearm_cm'] / 100 * self.s)).square().mean(1)
        return image, stretch, forearm / length[..., None]

    def bend_cost(self, R, direction):
        """The wrist bent past its range (body.WRIST_LIMITS: flexion, deviation) by the hand turned R (B, 3, 3) on its
        forearms `direction` (B, F, 3), per candidate. A cone of 55 deg about the forearm let a grip bend 90 deg toward
        the palm's side and 50 deg sideways, which no arm then reached: the fit's wrist went past its range for most of
        a hold, or the elbow left the image."""
        excess = self.hand.wrist_bend_excess(R[:, None].expand(-1, direction.shape[1], -1, -1), direction)   # (B, F, 2)
        return (excess / np.deg2rad(self.o['wrist_deg'])).square().sum(-1).mean(1)

    def clear_cost(self, wrist):
        """The forearm, from a few centimetres past the wrist to the elbow, through the object."""
        t = torch.tensor([.15, .3, .5, .7, .9], device=self.device)
        points = wrist[:, None, None] + t[None, None, :, None] * (self.elbows[None, :, None] - wrist[:, None, None])   # (B, F, 5, 3)
        d = self.grid(points) / self.s
        return (torch.relu(self.o['forearm_radius_cm'] / 100 - d) / .01).square().mean((1, 2))

    def region_distance(self, d):
        return torch.stack([-torch.topk(-d[..., ids], k=min(5, len(ids)), dim=-1).values.mean(-1)
                            for ids in self.hand.region_ids], -1)

    def digits_touching(self, d):
        """Digits (and the palm) with a region within contact_mm of the surface, per candidate."""
        dist = self.region_distance(d) / self.s
        names = self.hand.region_names
        groups = [[i for i, r in enumerate(names) if r.rstrip('123') == g] for g in (*DIGITS, 'palm')]
        touching = torch.stack([dist[..., g].min(-1).values for g in groups if g], -1) < self.o['contact_mm'] / 1000
        return touching.sum(-1)

    # ------------------------------------------------------------------ search
    @torch.no_grad()
    def close(self, params, R0, chunk=2048, nearest=False, digits=DIGITS):
        """Curl each of `digits`, proximal joint first, toward the joint limit until it meets the surface (nothing
        met: on to the limit, or with `nearest` where it came nearest the surface)."""
        o, hand = self.o, self.hand
        params = params.clone()
        B = len(params)
        tolerance = o['penetration_mm'] / 1000 * self.s
        segments = hand.segment
        steps = torch.linspace(0., 1., o['levels'], device=self.device)
        for digit in digits:
            rows = [digit_joint(digit, k) for k in range(3)]
            for k in range(3):
                moving = rows[k:]
                lo, hi = self.limits[moving, 0, 0].clamp(min=0.), self.limits[moving, 0, 1]
                levels = lo[None] + steps[:, None] * (hi - lo)[None]                  # (L, moving)
                moved = torch.tensor(np.flatnonzero(np.isin(segments, [1 + r for r in moving])), device=self.device)
                trials = params[:, None].repeat(1, len(steps), 1)                     # (B, L, 51)
                for i, r in enumerate(moving):
                    trials[:, :, 3 * r] = levels[None, :, i]
                flat, flat_R0 = trials.view(-1, 51), R0.repeat_interleave(len(steps), 0)
                depth = []
                for c in range(0, len(flat), chunk):
                    v, _, _ = self.pose(flat[c:c + chunk], flat_R0[c:c + chunk])
                    depth.append(self.grid(v[:, moved]).min(-1).values)
                depth = torch.cat(depth).view(B, len(steps))
                blocked = depth < -tolerance
                first = blocked.float().argmax(1)
                rest = depth.argmin(1) if nearest else torch.full_like(first, len(steps) - 1)
                chosen = torch.where(blocked.any(1), first - 1, rest).clamp(min=0)
                params = trials[torch.arange(B, device=self.device), chosen]
        return params

    def energy(self, params, R0, keep, prior):
        """The keyless objective (module docstring)."""
        o, w = self.o, self.o['weights']
        v, j, R = self.pose(params, R0)
        d = self.grid(v)
        out = dict(penetration=(torch.relu(-d) / (o['penetration_mm'] / 1000 * self.s)).square().sum(1))
        dist = torch.relu(self.region_distance(d)) / self.s
        out['contact'] = (keep * (dist / (o['contact_mm'] / 1000)).square()).sum(1)
        c = o['attract_mm'] / 1000
        out['attract'] = ((~keep) * dist.square() / (dist.square() + c * c)).sum(1)
        image, stretch, direction = self.wrist_cost(j[:, 0])
        out['wrist'] = image
        out['forearm'] = stretch + self.bend_cost(R, direction)
        out['clear'] = self.clear_cost(j[:, 0])
        components = params[:, :45].view(-1, 15, 3)
        out['limits'] = (torch.relu(self.limits[None, ..., 0] - components) + torch.relu(components - self.limits[None, ..., 1])).square().sum((1, 2)) / np.deg2rad(5) ** 2
        sigma = torch.tensor(np.deg2rad(o['sigma_deg']), dtype=torch.float32, device=self.device)
        out['prior'] = ((components - prior.view(-1, 15, 3)) / sigma).square().sum((1, 2)) * .05
        if self.part_axis is not None:                                    # common sense without a key: a thin part runs across the fingers
            angle = torch.rad2deg(torch.arccos(((R @ self.knuckles) @ self.part_axis).abs().clamp(max=1.)))
            out['wrap'] = (torch.relu(angle - o['wrap_deg']) / o['wrap_tolerance_deg']).square()
        else:
            out['wrap'] = torch.zeros(len(params), device=self.device)
        if len(self.object_points):                                        # the object inside the hand (a thin part, an end)
            depth = torch.cat([self.hand.inside(self.object_points[None].expand(len(c), -1, -1), c, self.s)
                               for c in j.split(256)]) / self.s
            out['swallow'] = (torch.relu(depth - o['swallow_mm'] / 1000) / (o['swallow_tolerance_mm'] / 1000)).square().sum(-1)
        else:
            out['swallow'] = torch.zeros(len(params), device=self.device)
        return {k: w[k] * x for k, x in out.items()}

    def polish(self, params, R0, keep):
        prior = params[:45].clone()
        params = params.clone().requires_grad_(True)
        optimizer = torch.optim.LBFGS([params], lr=1, max_iter=self.o['iterations'], history_size=20,
                                      line_search_fn='strong_wolfe', tolerance_grad=1e-7, tolerance_change=1e-9)

        def closure():
            optimizer.zero_grad()
            loss = sum(self.energy(params[None], R0, keep, prior).values()).sum()
            loss.backward()
            return loss
        optimizer.step(closure)
        return params.detach()

    # ------------------------------------------------------------------ from the keys
    def hand_mask(self, k):
        """Where key k's frame shows this hand: the person's pixels near the key's keypoints."""
        from .touchup import seen_hand
        key = self.keys[k]
        return seen_hand(self.clip.people[key['frame']], key['keypoints'], self.o['visible'])

    def key_hand(self, k, before=False):
        """Key k's hand on the object (touchup.KeyHand) as an agent left it on its board (key_hands), else as the
        automatic touch-up places and settles it; and which of the two. `before`: the touch-up before joint ranges
        (touchup.SETTINGS)."""
        import json
        from pathlib import Path
        from .touchup import KeyHand
        key = self.keys[k]
        hand = KeyHand(key, self.clip.object_pose[key['frame']], self.clip.K[key['frame']], self.geo, self.hand, self.s,
                       self.hand_mask(k), float(self.key_tol[k]), self.device, dict(self.o['touchup'], before=before))
        from .body import ELBOWS, WRISTS
        f = key['frame']
        direction = self.clip.to_object(f, self.start_joints[f, WRISTS[self.side]]) - self.clip.to_object(f, self.start_joints[f, ELBOWS[self.side]])
        hand.forearm = hand.f32(direction / max(np.linalg.norm(direction), 1e-9))
        saved = Path(self.o['key_hands']) / key['name'] / 'state.json' if self.o['key_hands'] else None
        if saved is not None and saved.is_file():
            hand.restore(json.loads(saved.read_text()))
            if any(e.get('op') == 'relate' for e in hand.edits):
                from .handtrack import regions_for
                hand.regions = regions_for(self.clip, self.s)
            if not before:                                      # a digit an older touch-up bent past its range: out and back
                hand.fix(hand.past_range(), set(hand.named))
            return hand, 'agent'
        hand.place().settle()
        return hand, 'automatic'

    @torch.no_grad()
    def serves(self, placed):
        """How hands on the object (each (rows, R, wrist)) serve the grip's keys: per hand and key the image error (the
        median keypoint distance in the key's tolerance) and the turn from the key (in key_deg), and per hand how far
        beyond the arm's reach (a share of it) its wrist goes over the grip's frames (the scale pass's shoulders)."""
        image, turn, beyond = [], [], []
        for rows, R, wrist in placed:
            _, j = self.hand.place(rows[None], R[None], wrist[None], self.s)
            cam = torch.einsum('kij,pj->kpi', self.key_P[:, :3, :3], j[0][OPENPOSE]) + self.key_P[:, None, :3, 3]
            uv = torch.einsum('kij,kpj->kpi', self.key_K, cam); uv = uv[..., :2] / uv[..., 2:].clamp(min=1e-6)
            image.append((uv - self.key_uv).norm(dim=-1).median(-1).values / self.key_tol)
            turn.append(torch.rad2deg(rotation_angle(R[None], self.key_R)) / self.o['key_deg'])
            beyond.append(torch.relu((wrist[None] - self.shoulders).norm(dim=-1) / self.arm - 1).max())
        return torch.stack(image), torch.stack(turn), torch.stack(beyond)

    def from_keys(self, log=None):
        """The keyed grip (module docstring, touchup.py): of the keys' hands, each as an agent left it on its board
        (key_hands) or as the automatic touch-up places and settles it, the one that serves all the keys best (their
        image and turn, weighted by their confidence, and the arm's reach), then the person's own hand on it. A grasp's
        keys disagree where the reconstruction does (a key placed off along the line of sight: one clip's two keys 12 cm
        apart, 99% of it along the ray, 8 px apart in the image), not where the hand moves; the hand of the most
        confident key, the grip before, was no better a choice. Where each other key's own hand sits from the chosen
        one goes into the metrics ('agree'). A key whose own hand holds worse than its touch-up's (through the object,
        the verdict 'fix', fewer parts on it) is touched up again as before joint ranges, kept where the person's hand
        holds better from that (touchup.holds up to the verdict; 'fallback'): contact first, then the range over
        millimetres (left hook: the ring finger through the handle within its range, not as before)."""
        from .touchup import holds
        o = self.o
        hands = [self.key_hand(k) for k in range(len(self.keys))]
        placed = [h.to_grip() for h, _ in hands]
        fallback = []
        for k, (h, _) in enumerate(hands):     # the person's hand holding worse than the touch-up's (a few mm apart: a thin
            ours = holds(placed[k][3], h.free)  # handle through the person's fingers, not the bench's): the touch-up before
            if ours[:3] <= holds(h.measure(), h.free)[:3]:     # joint ranges, where the person's hand holds better from it
                continue
            old = self.key_hand(k, before=True)
            again = old[0].to_grip()
            kept = holds(again[3], h.free)[:4] < ours[:4]                  # held alike (millimetres aside): in range
            brief = lambda m: dict(through=m['through'], call=m['verdict']['call'], touching=-holds(m, h.free)[2])
            fallback.append(dict(key=self.keys[k]['name'], now=brief(placed[k][3]), before=brief(again[3]), kept='before' if kept else 'now'))
            if kept:
                hands[k], placed[k] = old, again
            if log:
                log(f'{self.side} {self.interval} key {self.keys[k]["name"]}: the person\'s hand holds worse than the touch-up\'s: {fallback[-1]}')
        image, turn, beyond = self.serves([p[:3] for p in placed])
        lead, cost = choose(image, turn, self.key_w, beyond)
        (hand, source), (rows, R, wrist, own) = hands[lead], placed[lead]
        agree = []
        for k, key in enumerate(self.keys):
            if k == lead:
                continue
            gap = placed[k][2] - wrist
            ray = torch.nn.functional.normalize(self.key_ray[k], dim=0)
            with torch.no_grad():
                tips = self.hand.place(placed[k][0][None], placed[k][1][None], placed[k][2][None], self.s)[1][0, 16:]
            agree.append(dict(key=key['name'], frame=int(key['frame']), shift_cm=round(float(gap.norm()) / self.s * 100, 1),
                              along_ray=round(float((gap @ ray).abs() / gap.norm().clamp(min=1e-9)), 2),
                              turn_deg=round(float(torch.rad2deg(rotation_angle(R[None], placed[k][1][None]))[0]), 1),
                              image=round(float(image[lead, k]), 2), tips=tips.cpu().numpy()))
        if log and len(self.keys) > 1:
            log(f'{self.side} {self.interval}: grasp keys {[k["name"] for k in self.keys]} cost {[round(float(c), 2) for c in cost]}: '
                f'{self.keys[lead]["name"]} holds; ' + '; '.join(f"{a['key']} {a['shift_cm']} cm ({a['along_ray']:.0%} along its ray), "
                                                                f"{a['turn_deg']} deg, image {a['image']}" for a in agree))
        return self.held(hand, source, placed[lead], self.keys[lead]['name'], agree, fallback, log)

    def held(self, hand, source, placed, chosen, agree=(), fallback=(), log=None):
        """The grip from a touched-up hand on the object and the person's own hand on it (to_grip): its parameters and
        what it rests on."""
        rows, R, wrist, own = placed
        self.grid = hand.field                                               # around the hand, wherever it was placed
        params = torch.cat([self.hand.components(rows).flatten(), torch.zeros(3, device=self.device), wrist])
        with torch.no_grad():
            digits = int(self.digits_touching(self.grid(self.pose(params[None], R[None])[0]))[0])
        self.min_digits = min(self.min_digits, digits)                       # a pinch holds with the digits it has
        measure = hand.measure()
        if log:
            log(f'{self.side} {self.interval} {chosen}: touched up ({source}): {measure}; '
                f'own hand turned {own["turned_deg"]} deg, moved {own["moved_mm"]} mm: {own["verdict"]}')
        terms = dict(keypoints_px=measure['keypoints_px'], inside_mm=measure['inside_mm'])
        return dict(params=params, R0=R[None], objective=sum(terms.values()), terms=terms, digits=digits, start=source,
                    touchup=dict(measure, own=own, edits=hand.edits, decision=hand.decision, fallback=list(fallback)),
                    chosen=chosen, agree=list(agree), named=list(getattr(hand, 'named', None) or []),
                    free=list(getattr(hand, 'free', None) or []))

    def hold_choice(self):
        """The grip decided for the hold these frames belong to on the keys bench (holds.py: key_hands/holds.json, the
        hold of this hand overlapping them most; of a hold decided in phases, the phase overlapping them most): (its
        key, its bench state, how it was decided), or None."""
        import json
        from pathlib import Path
        from .holds import load_key
        bench = Path(self.o['key_hands']) if self.o['key_hands'] else None
        if bench is None or not (bench / 'holds.json').is_file():
            return None
        a, b = self.interval
        overlap = lambda frames: min(b, frames[1]) - max(a, frames[0]) + 1
        mine = [h for h in json.loads((bench / 'holds.json').read_text())['holds'] if h['side'] == self.side and h.get('choice')
                and overlap(h['frames']) > 0]
        if not mine:
            return None
        hold = max(mine, key=lambda h: overlap(h['frames']))
        name, how = hold['choice'], 'agent' if hold.get('decision') else 'default'
        if hold.get('phases'):
            phase = max(hold['phases'], key=lambda p: overlap(p['frames']))
            name, how = phase['name'], f"{how}, phase f{phase['frames'][0]}-{phase['frames'][1]}"
        if not (bench / name / 'key.json').is_file() or not (bench / name / 'state.json').is_file():
            return None
        return load_key(bench / name / 'key.json'), json.loads((bench / name / 'state.json').read_text()), f"hold {hold['id']} ({how})"

    def from_hold(self, choice, log=None):
        """The grip as decided for its hold on the keys bench (holds.py): the chosen hand, the person's own hand on it."""
        from .hands import tolerance_px
        from .touchup import KeyHand, seen_hand
        key, state, how = choice
        f = int(key['frame'])
        hand = KeyHand(key, self.clip.object_pose[f], self.clip.K[f], self.geo, self.hand, self.s,
                       seen_hand(self.clip.people[f], key['keypoints'], self.o['visible']), float(tolerance_px(key)), self.device,
                       self.o['touchup']).restore(state)
        if any(e.get('op') == 'relate' for e in hand.edits):
            from .handtrack import regions_for
            hand.regions = regions_for(self.clip, self.s)
        from .body import ELBOWS, WRISTS
        direction = self.clip.to_object(f, self.start_joints[f, WRISTS[self.side]]) - self.clip.to_object(f, self.start_joints[f, ELBOWS[self.side]])
        hand.forearm = hand.f32(direction / max(np.linalg.norm(direction), 1e-9))
        hand.fix(hand.past_range(), set(hand.named))          # a digit an older touch-up bent past its range (as key_hand)
        return self.held(hand, how, hand.to_grip(), key['name'], log=log)

    def run(self, log=None):
        o = self.o
        # grid around the anchor, fine enough for fingers
        half = (.12 + o['margin']) * self.s
        self.grid = self.geo.grid(self.anchor - half, self.anchor + half, o['voxel_mm'] / 1000 * self.s, self.device)
        choice = self.hold_choice()                                          # decided for its hold on the keys bench
        if choice:
            return self.result(self.from_hold(choice, log))
        if self.keys:
            return self.result(self.from_keys(log))
        base = self.candidates()
        with torch.no_grad():
            image, stretch, direction = self.wrist_cost(base[:, 48:51])
            score = image + stretch + self.bend_cost(self.R0_all, direction)
            order = torch.argsort(score)[:o['prune']]
        params, R0 = base[order], self.R0_all[order]
        params = self.close(params, R0)
        with torch.no_grad():
            v, _, _ = self.pose(params, R0)
            digits = self.digits_touching(self.grid(v))
            none = torch.zeros(len(params), len(self.hand.region_ids), dtype=torch.bool, device=self.device)
            total = sum(self.energy(params, R0, none, params[:, :45]).values()) + 1e6 * (digits < self.min_digits)
        chosen = []
        for i in torch.argsort(total).tolist():                           # the best few that differ
            R_i = axis_angle_to_matrix(params[i, 45:48]) @ R0[i]
            if all(float(torch.rad2deg(rotation_angle(R_i, axis_angle_to_matrix(params[c, 45:48]) @ R0[c]))) > o['distinct_deg']
                   or float((params[i, 48:51] - params[c, 48:51]).norm()) / self.s * 100 > o['distinct_cm'] for c in chosen):
                chosen.append(i)
            if len(chosen) == o['keep']:
                break
        results = []
        for i in chosen:
            start, base_R = params[i], R0[i:i + 1]
            with torch.no_grad():
                dist = self.region_distance(self.grid(self.pose(start[None], base_R)[0]))[0] / self.s
            keep = dist < o['contact_mm'] / 1000
            out = self.polish(start, base_R, keep)
            with torch.no_grad():
                terms = {k: float(x) for k, x in self.energy(out[None], base_R, keep, start[:45]).items()}
                digits = int(self.digits_touching(self.grid(self.pose(out[None], base_R)[0]))[0])
            objective = sum(terms.values()) + (0. if digits >= self.min_digits else 1e6)
            results.append(dict(params=out, R0=base_R, objective=objective, terms=terms, digits=digits))
            if log:
                log(f'{self.side} {self.interval}: candidate {len(results)} '
                    f'objective {objective:.2f} digits {digits} ' + ' '.join(f'{k} {x:.2f}' for k, x in terms.items()))
        best = min(results, key=lambda r: r['objective'])
        return self.result(self.relax(best))

    @torch.no_grad()
    def relax(self, best):
        """The chosen keyless grip with its digits that touch nothing closed again, from open, only as far as they
        come nearest the object: curled on to the limit, a thumb that passed a thin pole made a ring in the air. The search keeps them curled, where a hand that wraps ranks first: with them closed nearest,
        one clip's right hand swapped two turns 176 deg apart on 0.4 cm of start pose. The placement and the digits
        on the object stay."""
        params, R0 = best['params'][None], best['R0']
        dist = self.region_distance(self.grid(self.pose(params, R0)[0]))[0] / self.s
        names = self.hand.region_names
        touch = lambda d: any(dist[i] < self.o['contact_mm'] / 1000 for i, r in enumerate(names) if r.rstrip('123') == d)
        free = [d for d in DIGITS if not touch(d)]
        if not free:
            return best
        params = self.close(params, R0, nearest=True, digits=free)
        digits = int(self.digits_touching(self.grid(self.pose(params, R0)[0]))[0])
        return dict(best, params=params[0], digits=digits)

    @torch.no_grad()
    def result(self, best):
        params = best['params'][None]
        v, j, R = self.pose(params, best['R0'])
        d = self.grid(v)[0]
        image, stretch, direction = self.wrist_cost(j[:, 0])
        bend = torch.rad2deg(self.hand.wrist_bend(R[0][None].expand(len(direction[0]), -1, -1), direction[0]))   # (F, 2)
        past = torch.rad2deg(self.hand.wrist_bend_excess(R[0][None].expand(len(direction[0]), -1, -1), direction[0]).max(-1).values)
        cam = torch.einsum('fij,j->fi', self.R_obj, j[0, 0]) + self.t_obj
        uv = torch.einsum('fij,fj->fi', self.K, cam); uv = uv[:, :2] / uv[:, 2:]
        along = (self.anchors - self.anchor)
        axis = np.linalg.svd(self.geo.vertices - self.geo.vertices.mean(0), full_matrices=False)[2][0]
        components = params[0, :45].view(15, 3)
        metrics = dict(digits=best['digits'], objective=round(best['objective'], 3),
                       penetration_mm=round(float(torch.relu(-d).max()) / self.s * 1000, 2),
                       wrist_px=round(float((uv - self.wrist_2d).norm(dim=-1).median()), 2),
                       flexion_deg=round(float(bend[:, 0].median()), 1), deviation_deg=round(float(bend[:, 1].median()), 1),
                       wrist_past_deg=round(float(past.median()), 1),
                       forearm_cm=round(float((j[0, 0][None] - self.elbows).norm(dim=-1).median()) / self.s * 100, 1),
                       forearm_start_cm=round(self.forearm_length / self.s * 100, 1),
                       anchor_spread_cm=round(float(np.percentile(np.abs(along @ axis), 90)) / self.s * 100, 1),
                       terms={k: round(x, 3) for k, x in best['terms'].items()})
        if self.keys:
            cam = torch.einsum('kij,pj->kpi', self.key_P[:, :3, :3], j[0][OPENPOSE]) + self.key_P[:, None, :3, 3]
            key_uv = torch.einsum('kij,kpj->kpi', self.key_K, cam); key_uv = key_uv[..., :2] / key_uv[..., 2:]
            flexion = lambda c: torch.stack([c[[digit_joint(dg, k) for k in range(3)], 0].sum() for dg in DIGITS])
            metrics.update(key_turn_deg=[round(float(x), 1) for x in torch.rad2deg(rotation_angle(R[0][None], self.key_R))],
                           key_px=[round(float(x), 2) for x in (key_uv - self.key_uv).norm(dim=-1).median(-1).values],
                           key_flexion_deg=round(float(torch.rad2deg((flexion(components) - flexion(self.target)).abs().mean())), 1),
                           key_contact=list(self.contact), start=best.get('start'), touchup=best.get('touchup'),
                           chosen=best.get('chosen'), key_agree=best.get('agree'))
            if self.contact_groups:                                       # how far the digits seen touching stay off it
                dist = self.region_distance(d[None])[0] / self.s
                metrics['contact_gap_mm'] = round(float(max(dist[g].min() for g in self.contact_groups)) * 1000, 1)
        elif best.get('start'):                                           # a hold decided on the bench, without keys
            metrics.update(start=best['start'], touchup=best.get('touchup'), chosen=best.get('chosen'))
        touching = torch.nonzero(d / self.s < self.o['contact_mm'] / 1000)[:, 0].cpu().numpy()   # skin on the surface, or in it
        ids = touching[farthest(v[0][touching].cpu().numpy(), CONTACT_SAMPLES)] if len(touching) else touching
        return dict(side=self.side, interval=list(self.interval), frames=self.frames.tolist(), min_digits=int(self.min_digits),
                    keys=[k['name'] for k in self.keys], key_frames=[int(k['frame']) for k in self.keys],
                    rotation=R[0].cpu().numpy(), position=j[0, 0].cpu().numpy(),
                    fingers=self.hand.rotations(components).cpu().numpy(), metrics=metrics,
                    contact_ids=ids, contact_points=v[0][ids].cpu().numpy(),
                    named=best.get('named') or [], free=best.get('free') or [])     # the parts an agent put on or off it
