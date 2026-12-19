"""A key's hand touched up the way a modeler poses a hand on an object: AnyHand's hand kept as it read it, changed
only where it must be, by an agent that looks at the result (grasp.py, docs/HUMANFIT.md).

The automatic part proposes, the agent decides. KeyHand holds one key's hand and its edits:
- place: AnyHand's own hand (MANO) as it read it, its size scaled to the person's hand, turned into the key frame's
  camera (hands.py's crop correction), slid along the ray through its palm keypoints to the depth where most of it
  meets the object: the parts that come near the surface, those the agent saw touching twice over, without the palm
  entering the object or taking it into its flesh, and without the object hiding the hand the image shows. A fist
  round a pole sits where the pole passes through it, not where only its thumb meets the pole's end;
- settle: the whole hand turned about its palm and moved (six numbers, the shape untouched) so the parts the agent saw
  touching and those the reading holds near the surface rest on it, the palm and the named parts stay out of the
  object and the object out of the palm, the palm keypoints stay on the image, and it moves as little as it can; then
  one digit at a time, only its own joints: a digit inside the object, or with the object inside it, comes out onto
  the surface, a touching digit that hovers curls down until it touches, a digit seen off it stays off. The two
  alternate (`rounds`);
- edits an agent makes looking at the board (boards.key_hand): move or turn the whole hand in the camera's terms,
  bend or spread a digit, snap digits onto the surface, free them, name the parts that touch, settle again, reset;
- to_grip: the person's own SMPL-X hand takes the result (the same joint turns, by hands.py's conventions) and settles
  once, for the few millimetres the two hands differ by.
The agent names what touches only where the image shows it; digits the object hides from the camera may touch all the
same (the reading holds them near the surface).

Validated on one clip's four box keys (validation/hands_evidence_first_20261031): the reading as placed touched with
1-3 parts, its fingers up to 9 cm off the face or 9.6 mm into the box; after the automatic part every named part
touched, at most 0.9 mm inside, every palm toward the box, within 3-5 px of the keypoints. Without the near parts and
the flesh check, one clip's fists were left beside the pole's end or round the pole through the palm, which an agent
sees at once on the board and an automatic rule only learns case by case."""
import json
from pathlib import Path

import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle

from .body import DIGITS, digit_joint
from .hands import PALM_POINTS, openpose_of_skin

SETTINGS = dict(
    rounds=2,                    # place the whole hand, then the fingers, this many times
    place_steps=600, finger_steps=300,
    touch_mm=1., touch_scale_mm=2.,   # a touching part comes within touch_mm (beyond it costs per touch_scale_mm)
    inside_mm=1.,                # depth inside the object's tolerance
    swallow_mm=2.,               # depth of the object inside the hand's flesh (capsules) allowed
    fix_mm=3.,                   # a touching digit farther than this is fixed; one deeper than inside_mm too
    near_mm=15.,                 # parts the reading holds this near the surface touch too
    nearest=3,                   # ... and with none near and none named, the nearest few
    cover_mm=30.,                # placing: a part farther than this counts as far
    still_deg=15., still_cm=2.,  # the whole hand's turn and move from where it started
    finger_deg=8.,               # a joint's turn
    limit_deg=3.,                # a joint's turn past its range (body.LIMITS) costs per this
    before=False,                # the touch-up before joint ranges (a grip's fallback)
    key_depth=.3, depth_step=.002,   # placing: palm depths along the ray within this of where it first meets the object
    hidden=.1, hidden_mm=3.,     # placing: a start hiding all of the hand the image shows behind the object costs this (body m)
    margin=.12, voxel_mm=1.5,    # the distance grid: the hand's box this far around it (body metres), its spacing
    reach=.2,                    # object surface points this near the hand are checked against its flesh (body metres)
    relate_steps=500, relate_reach=.2,   # relate: steps; a named region's surface this near the hand is where it holds
    wrist_deg=5.,                # relate: the wrist past its range against the forearm (body.WRIST_LIMITS) costs per this
    weights=dict(touch=4., inside=40., swallow=10., image=1., still=.2, finger=1., tip=.3, wrap=4., limits=40., wrist=10.),
)
TIPS = dict(thumb=4, index=8, middle=12, ring=16, pinky=20)                  # OpenPose
CHAINS = {g: list(range(t - 3, t + 1)) for g, t in TIPS.items()}             # a digit's four OpenPose keypoints, base to tip
MANO_TO_OPENPOSE = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
MIRROR = np.diag([-1., 1., 1.])
PARTS = (*DIGITS, 'palm')
OPENPOSE = openpose_of_skin()


class Mano:
    """AnyHand's hand model: smplx's MANO layer on rotation matrices (right hand); joints in the hand skin's order
    (wrist, 15 finger joints in SMPL-X order, the five fingertip vertices), the digit (or the palm) each vertex follows."""
    _loaded = {}

    @classmethod
    def load(cls, device):
        if device not in cls._loaded:
            cls._loaded[device] = cls(device)
        return cls._loaded[device]

    def __init__(self, device):
        import smplx
        from smplx.vertex_ids import vertex_ids
        import os
        from ..frontend.runtime import load_runtime
        folder = load_runtime(os.environ.get('OBJ_RETARGET_WORKFLOW_RUNTIME') or Path(__file__).resolve().parents[2] / 'configs' / 'workflow_runtime.json')['anyhand']['mano_dir']
        self.layer = smplx.MANOLayer(model_path=folder, is_rhand=True, use_pca=False).to(device)
        self.tips = torch.tensor([vertex_ids['mano'][d] for d in DIGITS], device=device)
        self.faces = np.asarray(self.layer.faces, np.int64)
        owner = self.layer.lbs_weights.argmax(1).cpu().numpy()                       # MANO joint = SMPL-X finger row + 1
        self.parts = {d: torch.tensor(np.isin(owner, [1 + digit_joint(d, k) for k in range(3)]), device=device) for d in DIGITS}
        self.parts['palm'] = torch.tensor(owner == 0, device=device)

    def __call__(self, G, pose, betas):
        """(3, 3), (15, 3, 3), (10,) -> vertices (778, 3), skin-order joints (21, 3), metres, right hand."""
        out = self.layer(betas=betas[None], global_orient=G[None, None], hand_pose=pose[None])
        v = out.vertices[0]
        return v, torch.cat([out.joints[0], v[self.tips]])


def seen_hand(people, keypoints, share=.25):
    """Where a frame shows a hand: the person's pixels (H, W) within `share` of the hand's image size of its keypoints."""
    import cv2
    uv = np.asarray(keypoints)
    region = np.zeros(people.shape, np.uint8)
    cv2.fillConvexPoly(region, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
    grow = max(1, int(share * float(np.ptp(uv, 0).max())))
    return people & (cv2.dilate(region, np.ones((3, 3), np.uint8), iterations=grow) > 0)


def chains(joints):
    """Wrist-to-tip lengths of the five digits from OpenPose joints (21, 3)."""
    return np.array([np.linalg.norm(np.diff(joints[[0, 1 + 4 * i, 2 + 4 * i, 3 + 4 * i, 4 + 4 * i]], axis=0), axis=1).sum() for i in range(5)])


def softmin(d, tau):
    return -torch.logsumexp(-d / tau, 0) * tau


def turned(rotvec, delta):
    """Finger rows (15, 3) turned by delta (15, 3), each joint in its own frame."""
    return matrix_to_axis_angle(axis_angle_to_matrix(rotvec) @ axis_angle_to_matrix(delta))


def verdict(inside_mm, flesh_mm, through, gaps):
    """How the audit takes a key's hand once it holds over its grip (audit.TOLERANCES): 'fix' for a digit through the
    object or either deeper than deep_mm into the other, 'soft' beyond penetration_mm (swallow_mm) since skin gives that
    much, else 'ok'; why, and the parts barely touching (the hold counts contact_mm: they slip off over a long hold)."""
    from .audit import TOLERANCES as T
    fix = ([f"{', '.join(through)} through the object"] if through else []) + \
          ([f'{inside_mm:.1f} mm inside the object'] if inside_mm > T['deep_mm'] else []) + \
          ([f'the object {flesh_mm:.1f} mm in the flesh'] if flesh_mm > T['deep_mm'] else [])
    soft = ([f'{inside_mm:.1f} mm inside the object'] if T['penetration_mm'] < inside_mm <= T['deep_mm'] else []) + \
           ([f'the object {flesh_mm:.1f} mm in the flesh'] if T['swallow_mm'] < flesh_mm <= T['deep_mm'] else [])
    loose = [f'{g} {x:.1f} mm' for g, x in gaps.items() if T['contact_mm'] / 2 < x <= T['contact_mm']]
    return dict(call='fix' if fix else 'soft' if soft else 'ok', why=fix + soft,
                touching=sum(x <= T['contact_mm'] for x in gaps.values()), barely=loose)


def kept_contact(met, required):
    """A converted hand's contact (KeyHand.contact) checked against the parts the hand it came from touched: `lost`
    names each of those now further than contact_mm from the surface, and the verdict becomes 'fix' (the hand handed on
    is not the hand that was reviewed). The same parts and the same tolerance as the audit's contact."""
    from .audit import TOLERANCES as T
    lost = {g: met['gaps_mm'][g] for g in required if g in met['gaps_mm'] and met['gaps_mm'][g] > T['contact_mm']}
    out = dict(met, required=list(required), lost=lost)
    if lost:
        why = [f"lost the contact of {', '.join(f'{g} ({x:.1f} mm off)' for g, x in lost.items())} the hand it came from had"]
        out['verdict'] = dict(met['verdict'], call='fix', why=why + list(met['verdict']['why']))
    return out


def holds(m, free=()):
    """How a measured hand (KeyHand.contact) holds the object, contact first, for choosing between hands (smaller holds
    better): digits through the object, the verdict 'fix', parts on the surface (within the audit's contact_mm; digits
    seen free aside), the verdict 'soft', then how deep."""
    from .audit import TOLERANCES as T
    on = sum(x <= T['contact_mm'] for g, x in m['gaps_mm'].items() if g not in free)
    call = m['verdict']['call']
    return len(m['through']), call == 'fix', -on, call == 'soft', m['inside_mm'] + m['flesh_mm']


class Flesh:
    """The object inside a hand's flesh: capsules between its skin-order joints (body.HandAnatomy.flesh: the palm from the
    wrist to each digit's base, each finger bone), against object surface points near the hand."""

    def __init__(self, capsules, points, scale):
        self.a, self.b = capsules['pairs'][:, 0], capsules['pairs'][:, 1]
        self.radius = capsules['radius'] * scale
        self.points = points
        owner = [DIGITS[c // 4] if c % 4 else 'palm' for c in range(len(self.a))]       # capsule c: digit c // 4, bone c % 4
        self.owner = {p: torch.tensor([o == p for o in owner], device=points.device) for p in PARTS}

    def depth(self, joints):
        """(P, C) depths of the points inside each capsule (>= 0)."""
        a, b = joints[self.a], joints[self.b]
        ab = b - a
        t = (((self.points[:, None] - a[None]) * ab[None]).sum(-1) / (ab * ab).sum(-1)[None].clamp(min=1e-12)).clamp(0, 1)
        gap = (self.points[:, None] - (a[None] + t[..., None] * ab[None])).norm(dim=-1)
        return torch.relu(self.radius[None] - gap)

    def of(self, joints, part):
        """The deepest any point lies inside `part`'s capsules."""
        if not len(self.points):
            return joints.new_zeros(())
        return self.depth(joints)[:, self.owner[part]].max()


class KeyHand:
    """One key's hand on the object as a modeler edits it (module docstring). State: the parts seen touching (`named`)
    and seen off (`free`), the reading's slide along its ray (`shift`), the whole hand's turn about the palm's centre
    there (`omega`) and move (`move`), each joint's turn (`delta`, MANO rows), the edits made and the decision.
    Object frame, scene units.

    key: a hand key (hands.py) with its AnyHand prediction; pose: (4, 4) object -> camera at the key's frame; K: (3, 3);
    geometry: the object (objects.Geometry); hand: the person's body.HandAnatomy for the key's side; scale: scene units
    per metre of the person; mask: (H, W) where the key's frame shows the hand; tolerance: the keypoints' (px)."""

    def __init__(self, key, pose, K, geometry, hand, scale, mask, tolerance, device='cuda', settings=None):
        self.o = o = dict(SETTINGS, **(settings or {}))
        self.o['weights'] = dict(SETTINGS['weights'], **(settings or {}).get('weights', {}))
        self.key, self.geo, self.hand, self.s, self.mask, self.device = key, geometry, hand, float(scale), mask, device
        f32 = self.f32 = lambda x: torch.as_tensor(x if torch.is_tensor(x) else np.asarray(x), dtype=torch.float32, device=device)
        self.P, self.K, self.tol = f32(pose), f32(K), float(tolerance)
        self.uv = f32(key['keypoints'])
        self.mano = mano = Mano.load(device)
        self.right = key['side'] == 'right'
        with np.load(key['prediction'], allow_pickle=False) as z:
            self.q = f32(z['mano_rotation_matrices_canonical'])
            self.betas = f32(z['mano_betas'])
        M = f32(MIRROR)
        self.G = self.q[0] if self.right else M @ self.q[0] @ M                    # its wrist turn by hands.py's conventions
        rest = np.concatenate([hand.rest_joints, hand.rest_vertices[[hand.tips[d] for d in DIGITS]]])[OPENPOSE]
        with torch.no_grad():
            _, j = mano(self.q[0], self.q[1:], self.betas)
        self.size = float(np.median(chains(rest) / chains(j.cpu().numpy()[OPENPOSE])))   # the reading at the person's size
        self.R_rig = f32(pose[:3, :3].T) @ f32(key['rotation']) @ self.G.T           # the crop's correction, on the object
        P = np.asarray(pose)
        self.origin = (-P[:3, 3]) @ P[:3, :3]                                         # the camera on the object
        ray = np.linalg.inv(np.asarray(K)) @ np.r_[np.asarray(key['keypoints'])[PALM_POINTS].mean(0), 1.]
        self.ray = P[:3, :3].T @ (ray / np.linalg.norm(ray))                          # through the palm keypoints
        self.axes = f32(np.stack([P[:3, :3].T @ e for e in np.eye(3)]))               # the camera's x (right), y (down), z
        self.named = [g for g in key.get('contact', []) if g in PARTS]
        self.free = [g for g in key.get('free', []) if g in DIGITS]
        self.wraps = False                                                            # an agent sees the hand round the object
        self.shift = torch.zeros(3, device=device)
        self.omega, self.move, self.delta = torch.zeros(3, device=device), torch.zeros(3, device=device), torch.zeros(15, 3, device=device)
        self.edits, self.decision, self.field, self.flesh, self._centre = [], None, None, None, None
        self.forearm = None             # elbow to wrist (object frame) of the person fitted alone at this frame (Bench.hand)
        mirror = f32([1., 1., 1.]) if self.right else f32([1., -1., -1.])          # the side's rows -> MANO's (right) rows
        self.flex, self.spread = f32(hand.axes[:, 0]) * mirror, f32(hand.axes[:, 1]) * mirror   # flexion and abduction axes

    # ------------------------------------------------------------------ the hand
    def local(self, pose):
        v, j = self.mano(self.q[0], pose, self.betas)
        if not self.right:
            M = self.f32(MIRROR)
            v, j = v @ M, j @ M
        return j[0] + self.size * (v - j[0]), j[0] + self.size * (j - j[0])

    def placed(self, delta=None):
        """Vertices and skin-order joints of the reading slid to `shift` (before the whole hand's turn and move)."""
        v, j = self.local(self.q[1:] @ axis_angle_to_matrix(self.delta if delta is None else delta))
        return (v @ self.R_rig.T) * self.s + self.shift, (j @ self.R_rig.T) * self.s + self.shift

    def hollow(self, v, j):
        """The middle of the space a closing hand holds: between its palm and its four fingertips."""
        jj = j[OPENPOSE]
        return (v[self.mano.parts['palm']].mean(0) + jj[[8, 12, 16, 20]].mean(0)) / 2

    def centre(self):
        """The palm's centre of the reading as slid (the whole hand turns about it)."""
        if self._centre is None:
            with torch.no_grad():
                _, j = self.placed(torch.zeros(15, 3, device=self.device))
            self._centre = j[OPENPOSE][PALM_POINTS].mean(0)
        return self._centre

    def hand_turn(self, omega=None):
        """The hand's turn on the object as the person's own hand takes it (to_grip)."""
        return axis_angle_to_matrix(self.omega if omega is None else omega) @ self.R_rig @ self.G

    def wrist_past(self, omega=None):
        """How far (radians, (2,): flexion, deviation) the wrist bends past its range against the forearm of the person
        fitted alone (body.WRIST_LIMITS), or None without one. The hand's place on the object is free; this says whether an
        arm can hold it so."""
        if self.forearm is None:
            return None
        return self.hand.wrist_bend_excess(self.hand_turn(omega), self.forearm)

    def posed(self, omega=None, move=None, delta=None):
        """Vertices (778, 3) and skin-order joints (21, 3) of the hand as it now stands, or with the given parts."""
        v, j = self.placed(delta)
        R = axis_angle_to_matrix(self.omega if omega is None else omega)
        c = self.centre()
        m = self.move if move is None else move
        return (v - c) @ R.T + c + m, (j - c) @ R.T + c + m

    def near_flesh(self, points):
        """The hand's flesh against the object's surface near `points` (V, 3)."""
        o, s = self.o, self.s
        surface = self.geo.surface()
        near = surface[np.linalg.norm(surface - points.mean(0), axis=1) < o['reach'] * s + float(np.ptp(points, 0).max())]
        return Flesh(self.hand.capsules, self.f32(near), s)

    def prepare(self, points):
        """The distance grid and the flesh check around the hand placed at `points` (V, 3)."""
        o, s = self.o, self.s
        lo, hi = points.min(0) - o['margin'] * s, points.max(0) + o['margin'] * s
        self.field = self.geo.grid(lo, hi, o['voxel_mm'] / 1000 * s, self.device)
        self.flesh = self.near_flesh(points)

    # ------------------------------------------------------------------ automatic
    def place(self):
        """The reading's depth along its palm ray (module docstring), exact distances; then the grid around it."""
        o, s = self.o, self.s
        with torch.no_grad():
            v, j = self.local(self.q[1:])
            v, j = (v @ self.R_rig.T * s).cpu().numpy(), (j @ self.R_rig.T * s).cpu().numpy()
        palm = j[OPENPOSE][PALM_POINTS].mean(0)
        hit = float(self.geo.hits(self.origin, self.ray[None])[0])
        if not np.isfinite(hit):                                                      # the ray passes beside the object
            hit = float((self.geo.closest_to_ray(self.origin, self.ray, .1 * s, 10 * s)[0] - self.origin) @ self.ray)
        depths = hit + np.arange(-o['key_depth'], o['key_depth'] + 1e-9, o['depth_step']) * s
        offsets = self.origin[None] + depths[:, None] * self.ray[None] - palm[None]
        trials = v[None] + offsets[:, None]                                           # (D, V, 3)
        flat = trials.reshape(-1, 3)
        d = self.geo.distance(flat).reshape(len(depths), -1)
        cap = o['cover_mm'] / 1000 * s
        parts = {g: m.cpu().numpy() for g, m in self.mano.parts.items()}
        weight = {g: 2. if g in self.named else 1. for g in PARTS}
        cover = sum(weight[g] * np.minimum(np.abs(d[:, m]).min(1), cap) for g, m in parts.items()) / sum(weight.values())
        inside = 3 * np.maximum(-d[:, parts['palm']], 0).max(1) + np.maximum(-d, 0).max(1)
        rays = flat - self.origin
        far = np.linalg.norm(rays, axis=1)
        behind = self.geo.hits(self.origin, rays / far[:, None]) < far - o['hidden_mm'] / 1000 * s
        P, K = self.P.cpu().numpy(), self.K.cpu().numpy()
        uv = (flat @ P[:3, :3].T + P[:3, 3]) @ K.T
        uv = np.round(uv[:, :2] / uv[:, 2:]).astype(int)
        on = (uv[:, 0] >= 0) & (uv[:, 0] < self.mask.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < self.mask.shape[0])
        shown = np.zeros(len(flat), bool)
        shown[on] = self.mask[uv[on, 1], uv[on, 0]]
        hidden = (shown & behind).reshape(len(depths), -1).sum(1) / np.maximum(shown.reshape(len(depths), -1).sum(1), 1)
        score = cover + inside + o['hidden'] * s * hidden
        best = np.argsort(score)[:8]                                                  # of the best few, the palm taking
        flesh = self.near_flesh(trials[best].reshape(-1, 3))                          # the object in least
        swallow = np.array([float(flesh.of(self.f32(j + offsets[i]), 'palm')) for i in best])
        i = int(best[int(np.argmin(score[best] + 3 * swallow))])
        self.shift, self._centre = self.f32(offsets[i]), None
        self.prepare(trials[i])
        self.edits.append(dict(op='place', depth_cm=round(float(depths[i] - hit) / s * 100, 1)))
        return self

    def touching(self, d, parts):
        o = self.o
        touch, scale = o['touch_mm'] / 1000 * self.s, o['touch_scale_mm'] / 1000 * self.s
        return torch.stack([(torch.relu(softmin(d[self.mano.parts[g]].abs(), touch / 2) - touch) / scale).square() for g in parts]).mean() \
            if parts else d.new_zeros(())

    def image(self, j, ids):
        cam = j[OPENPOSE][ids] @ self.P[:3, :3].T + self.P[:3, 3]
        px = cam @ self.K.T
        return (((px[:, :2] / px[:, 2:]) - self.uv[ids]).norm(dim=-1) / self.tol).square().mean()

    def touch_set(self):
        """The parts to bring onto the surface: those named, and those the hand holds within near_mm of it; a hand that
        holds the object touches it, so without either its nearest `nearest` parts (an agent names better ones)."""
        with torch.no_grad():
            d = self.field(self.posed()[0])
        gaps = {g: float(d[m].abs().min()) for g, m in self.mano.parts.items() if g not in self.free}
        near = [g for g, gap in gaps.items() if gap < self.o['near_mm'] / 1000 * self.s]
        if not (self.named or near):
            near = sorted(gaps, key=gaps.get)[:self.o['nearest']]
        return sorted(set(self.named) | set(near), key=PARTS.index)

    def settle(self, rounds=None):
        """Place the whole hand, then fix the digits, `rounds` times (module docstring)."""
        o, s, w = self.o, self.s, self.o['weights']
        parts = self.touch_set()
        held = self.mano.parts['palm'].clone()
        for g in self.named:
            held |= self.mano.parts[g]
        inside_tol, swallow_tol = o['inside_mm'] / 1000 * s, o['swallow_mm'] / 1000 * s
        omega0, move0 = self.omega.clone(), self.move.clone()                        # still about where it starts: an
        for _ in range(rounds or o['rounds']):                                       # agent's moves stay
            turn, shift = self.omega.clone().requires_grad_(True), self.move.clone().requires_grad_(True)
            optimizer = torch.optim.Adam([dict(params=[turn], lr=.01), dict(params=[shift], lr=.002 * s)])
            for _ in range(o['place_steps']):
                v, j = self.posed(turn, shift)
                d = self.field(v)
                loss = w['touch'] * self.touching(d, parts) + w['inside'] * (torch.relu(-d[held]) / inside_tol).square().mean() \
                    + w['swallow'] * (torch.relu(self.flesh.of(j, 'palm') - swallow_tol) / swallow_tol).square() \
                    + w['image'] * self.image(j, PALM_POINTS) \
                    + (w['wrap'] * (torch.relu(self.field(self.hollow(v, j)[None])[0] + inside_tol) / (o['touch_scale_mm'] / 1000 * s)).square()
                       if self.wraps else 0.) \
                    + w['still'] * (((turn - omega0).norm() / np.deg2rad(o['still_deg'])).square() + ((shift - move0).norm() / (o['still_cm'] / 100 * s)).square())
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            self.omega, self.move = turn.detach(), shift.detach()
            self.fix([g for g in DIGITS], parts)
        self.edits.append(dict(op='settle', touching=parts))
        return self

    def fix(self, digits, parts, force=False):
        """One digit at a time, only its own joints (module docstring); `force` works each digit even when nothing is
        wrong. Of the digit as it is, its local step within its range, it taken out and put back (reseat) and that with the
        local step, and the local step free of the range (the old fix: the last resort), the best is kept, contact first:
        not through the object, still on it when it was, no deeper in it nor its flesh than it was, then the rest (rank).
        A joint is past its range where the audit flags it (beyond its allowance: the thumb's axes are rough); one within
        that stays as read (right thumbs, 17 deg past and under the palm in the image, brought into the range
        came out above the index finger). `before`: the local step free of the range alone (the touch-up before ranges)."""
        done = {}
        for digit in digits:
            if not (force or self.wrong(digit, parts, self.delta)):
                continue
            start = self.delta.clone()
            if self.o['before']:
                self.delta = self.polish(digit, parts, start, ranged=False)
                done[digit] = round(float(torch.rad2deg((self.delta - start)[[digit_joint(digit, k) for k in range(3)]].norm(dim=1)).max()), 1)
                continue
            touched = self.touches(digit, start)          # one on the object goes back onto it and stays there
            seat = self.reseat(digit, digit in parts or touched, start)
            options = [start, self.polish(digit, parts, start), seat, self.polish(digit, parts, seat),
                       self.polish(digit, parts, start, ranged=False)]
            limit = [max(a, tol) for a, tol in zip(self.depths(digit, start), self.tolerances())]

            def order(d):                                 # a digit through a thin part (a bag's handle) may have no skin
                deeper = sum(max(a / b - 1, 0.) for a, b in zip(self.depths(digit, d), limit))   # deep in it: crossing too
                return self.crosses(digit, d), touched and not self.touches(digit, d), deeper > 1e-6, self.rank(digit, parts, d)
            self.delta = min(options, key=order)
            rows = [digit_joint(digit, k) for k in range(3)]
            done[digit] = round(float(torch.rad2deg((self.delta - start)[rows].norm(dim=1)).max()), 1)
        return done

    @torch.no_grad()
    def depths(self, digit, delta):
        """The digit's deepest point inside the object and the object's depth in its flesh (scene units)."""
        v, j = self.posed(delta=delta)
        return float(torch.relu(-self.field(v)[self.mano.parts[digit]]).max()), float(self.flesh.of(j, digit))

    @torch.no_grad()
    def crosses(self, digit, delta):
        """Whether the digit's bones go through the object (through: the audit's finger crossing)."""
        return digit in self.through(self.posed(delta=delta)[1][OPENPOSE])

    @torch.no_grad()
    def touches(self, digit, delta):
        """Whether the digit's skin is within fix_mm of the object's surface."""
        return float(self.field(self.posed(delta=delta)[0])[self.mano.parts[digit]].abs().min()) <= self.o['fix_mm'] / 1000 * self.s

    def tolerances(self):
        return self.o['inside_mm'] / 1000 * self.s, self.o['swallow_mm'] / 1000 * self.s

    def polish(self, digit, parts, start, ranged=True):
        """The digit's own joints from `start` (a delta): out of the object and its flesh, onto the surface when it is to
        touch, off it when seen free, within its range (with `ranged`: a joint past it beyond the allowance into it, the
        others no further past), near where it starts and on the image (all of its keypoints; its tip alone in the
        touch-up before ranges)."""
        o, s, w = self.o, self.s, self.o['weights']
        inside_tol, swallow_tol, fix = o['inside_mm'] / 1000 * s, o['swallow_mm'] / 1000 * s, o['fix_mm'] / 1000 * s
        rows = [digit_joint(digit, k) for k in range(3)]
        seen = [TIPS[digit]] if o['before'] else CHAINS[digit]
        with torch.no_grad():
            past = self.excess(start)
            past = torch.where((past.max(-1).values > self.allowance())[:, None], torch.zeros_like(past), past)
        mine = torch.zeros(3, 3, device=self.device, requires_grad=True)
        optimizer = torch.optim.Adam([mine], lr=.01)
        for _ in range(o['finger_steps']):
            delta = start.clone(); delta[rows] = delta[rows] + mine
            v, j = self.posed(delta=delta)
            d = self.field(v)
            own = d[self.mano.parts[digit]]
            loss = w['inside'] * ((torch.relu(-own) / inside_tol).square().mean() + (torch.relu(-d) / inside_tol).square().mean()) \
                + w['swallow'] * (torch.relu(self.flesh.of(j, digit) - swallow_tol) / swallow_tol).square() \
                + ranged * w['limits'] * (torch.relu(self.excess(delta) - past)[rows] / np.deg2rad(o['limit_deg'])).square().sum() \
                + w['finger'] * (mine.norm(dim=1) / np.deg2rad(o['finger_deg'])).square().sum() + w['tip'] * self.image(j, seen)
            if digit in parts:
                loss = loss + w['touch'] * self.touching(d, [digit])
            if digit in self.free:
                loss = loss + w['touch'] * (torch.relu(fix - own.abs().min()) / fix).square()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        out = start.clone(); out[rows] = out[rows] + mine.detach()
        return out

    @torch.no_grad()
    def reseat(self, digit, touch, delta):
        """The digit taken out of the object and put back: of poses spread over its range (the base joint's curl, spread
        and twist, the others' curl as read, half open and open), those clear of the object and of its flesh, the one
        nearest its keypoints in the image (the way the image shows it), then, when it is to touch, curled joint by
        joint, proximal first, up to the surface: a delta. No gradient on the way: from a digit stuck in the object a local
        step only twists it further (left thumb, 12 deg past its range as read, came out of the box 43 deg past),
        and straightening it does not take out a digit turned into the object."""
        o, s, hand = self.o, self.s, self.hand
        ids = [digit_joint(digit, k) for k in range(3)]
        lo, hi = hand.limits[ids, :, 0], hand.limits[ids, :, 1]                       # (3 joints, 3 axes)
        read = hand.components(hand.within(self.rows_of(torch.zeros_like(delta))))
        limit = [max(a, tol) for a, tol in zip(self.depths(digit, delta), self.tolerances())]   # clear: no deeper than it
                                                                                 # starts (an edge in the thumb's base stays)
        crossed = self.crosses(digit, delta)

        def look(c):
            d = self.turned_to(hand.rotations(c), ids, delta)
            clear = all(a <= b for a, b in zip(self.depths(digit, d), limit)) and (crossed or not self.crosses(digit, d))
            return clear, float(self.image(self.posed(delta=d)[1], CHAINS[digit]))
        best, best_error = None, np.inf
        for flex in torch.linspace(0., 1., 7):
            for spread in torch.linspace(0., 1., 5):
                for twist in (read[ids[0], 2], read[ids[0], 2].clamp(lo[0, 2], hi[0, 2]) * 0.):
                    for curl in (1., .5, 0.):
                        c = read.clone()
                        c[ids[0], 0] = lo[0, 0] + flex * (hi[0, 0] - lo[0, 0])
                        c[ids[0], 1] = lo[0, 1] + spread * (hi[0, 1] - lo[0, 1])
                        c[ids[0], 2] = twist
                        c[ids[1:], 0] = read[ids[1:], 0] * curl
                        clear, error = look(c)
                        if clear and error < best_error:
                            best, best_error = c, error
        if best is None:
            return delta
        c = best
        if touch:                                                             # back: proximal first, up to the surface
            for k in range(3):
                moving, kept = ids[k:], c
                for t in np.linspace(0., 1., 21)[1:]:
                    trial = c.clone(); trial[moving, 0] = c[moving, 0] + t * (hi[k:, 0] - c[moving, 0])
                    if not look(trial)[0]:
                        break
                    kept = trial
                c = kept
        return self.turned_to(hand.rotations(c), ids, delta)

    @torch.no_grad()
    def wrong(self, digit, parts, delta):
        return self.rank(digit, parts, delta)[0] > 0

    @torch.no_grad()
    def rank(self, digit, parts, delta):
        """(how many checks the digit fails, how far past them): inside the object, the object in its flesh, off the
        surface when it is to touch (on it when seen free), past its range beyond the allowance (but `before`)."""
        o, s = self.o, self.s
        v, j = self.posed(delta=delta)
        d = self.field(v)[self.mano.parts[digit]]
        rows = [digit_joint(digit, k) for k in range(3)]
        ratios = [float(torch.relu(-d).max()) / (o['inside_mm'] / 1000 * s), float(self.flesh.of(j, digit)) / (o['swallow_mm'] / 1000 * s)]
        if not o['before']:
            ratios.append(float((self.excess(delta).max(-1).values / self.allowance())[rows].max()))
        gap = float(d.abs().min()) / (o['fix_mm'] / 1000 * s)
        if digit in parts:
            ratios.append(gap)
        if digit in self.free:
            ratios.append(1 / max(gap, 1e-6))
        return sum(r > 1 for r in ratios), sum(max(r - 1, 0.) for r in ratios)

    def rows_of(self, delta=None):
        """The person's finger rows (15, 3): the reading turned by `delta`, in the hand's own convention."""
        mirror = self.f32([1., 1., 1.]) if self.right else self.f32([1., -1., -1.])
        return matrix_to_axis_angle(self.q[1:] @ axis_angle_to_matrix(self.delta if delta is None else delta)) * mirror

    def excess(self, delta=None):
        """(15, 3) how far (radians) each joint lies past its range (body.LIMITS)."""
        c, limits = self.hand.components(self.rows_of(delta)), self.hand.limits
        return torch.relu(c - limits[..., 1]) + torch.relu(limits[..., 0] - c)

    def turned_to(self, rows, ids, delta=None):
        """`delta` with joints `ids` turned so that the person's rows there are `rows` (15, 3)."""
        mirror = self.f32([1., 1., 1.]) if self.right else self.f32([1., -1., -1.])
        out = (self.delta if delta is None else delta).clone()
        out[ids] = matrix_to_axis_angle(self.q[1:][ids].transpose(1, 2) @ axis_angle_to_matrix(rows[ids] * mirror))
        return out

    def allowance(self):
        """(15,) how far (radians) a joint may lie past its range before the audit flags it: finger_limit_deg, the thumb's
        thumb_limit_deg (its axes are rough)."""
        from .audit import TOLERANCES as T
        if not hasattr(self, '_allowance'):
            self._allowance = torch.full((15,), np.deg2rad(T['finger_limit_deg']), device=self.device)
            self._allowance[[digit_joint('thumb', k) for k in range(3)]] = np.deg2rad(T['thumb_limit_deg'])
        return self._allowance

    @torch.no_grad()
    def opened(self, digit, delta=None):
        """`delta` with the digit straightened: each joint's curl at its extension limit, spread and twist kept."""
        hand, ids = self.hand, [digit_joint(digit, k) for k in range(3)]
        c = hand.components(self.rows_of(delta))
        c[ids, 0] = hand.limits[ids, 0, 0]
        return self.turned_to(hand.rotations(c), ids, delta)

    @torch.no_grad()
    def closed(self, digit, delta=None, steps=20, refine=6):
        """`delta` with the digit curled from where it is, all its joints, then the outer two, then the tip, each as far as
        it goes before it enters the object or takes it into its flesh (beyond inside_mm, swallow_mm) or crosses it: how
        a hand closes round what its palm is on (GraspIt's auto-grasp). A digit that meets nothing curls to its limit."""
        hand, ids = self.hand, [digit_joint(digit, k) for k in range(3)]
        delta = self.delta if delta is None else delta
        hi, tol = hand.limits[ids, 0, 1], self.tolerances()

        def clear(c):
            d = self.turned_to(hand.rotations(c), ids, delta)
            return all(a <= b for a, b in zip(self.depths(digit, d), tol)) and not self.crosses(digit, d)
        c = hand.components(self.rows_of(delta))
        for k in range(3):
            curl = lambda t: torch.cat([c[ids[:k], 0], c[ids[k:], 0] + t * (hi[k:] - c[ids[k:], 0])])
            at = lambda t: c.index_put((torch.tensor(ids, device=c.device), torch.zeros(3, dtype=torch.long, device=c.device)), curl(t))
            good, bad = 0., None
            for t in np.linspace(0., 1., steps + 1)[1:]:
                if not clear(at(t)):
                    bad = t
                    break
                good = t
            for _ in range(refine if bad is not None else 0):                       # the contact, finer
                mid = (good + bad) / 2
                good, bad = (mid, bad) if clear(at(mid)) else (good, mid)
            c = at(good)
        return self.turned_to(hand.rotations(c), ids, delta)

    def relate(self, targets, free=(), wrap=False, views=(), steps=None):
        """The whole hand and its digits moved together so that each part rests on the surface an agent named for it
        (docs/HUMANFIT.md, Relations): targets, part -> object-frame points of its region (regions.py). Its contact skin
        comes onto its region, the rest out of the object and its flesh, every joint into its range, the free parts off
        the surface, the object inside the hand with `wrap`; the wrist and the knuckles stay on this frame's image and
        on that of `views` (other frames of the hold: (pose, K, keypoints, tolerance, weight); the hand is the same on
        the object there), the wrist within its range against the forearm of the person fitted alone (an arm can hold
        the hand so: which way round a pole the palm goes, the forearm says), and it moves no further than that asks. One solve for every way of holding: round a pole,
        across a box's edge, over a handle, on a face; which it is, the regions say. Penetration counts per part as well
        as over the whole hand, as touching does: a mean over the hand's vertices hardly sees a palm 10 mm into a thin
        pole while five parts are asked onto it. Then each digit still through the object or deep
        in it is fixed on its own, as settle does."""
        o, s, w = self.o, self.s, self.o['weights']
        steps = steps or o['relate_steps']
        reach = o['relate_reach'] * s
        with torch.no_grad():
            here = self.posed()[0]
        centre = here.mean(0)
        near = {}
        for g, pts in targets.items():                        # the region near the hand: where it takes hold
            pts = self.f32(pts)
            d = (pts - centre).norm(dim=1)
            keep = d < reach
            near[g] = pts[keep] if int(keep.sum()) >= 10 else pts[torch.argsort(d)[:300]]
            if len(near[g]) > 3000:
                near[g] = near[g][torch.randperm(len(near[g]), device=self.device)[:3000]]
        self.prepare(torch.cat([here] + list(near.values())).cpu().numpy())
        ids = {g: [g2 for g2 in (['index', 'middle', 'ring', 'pinky'] if g == 'fingers' else [g])] for g in targets}
        touch, scale = o['touch_mm'] / 1000 * s, o['touch_scale_mm'] / 1000 * s
        inside_tol, swallow_tol, fix = o['inside_mm'] / 1000 * s, o['swallow_mm'] / 1000 * s, o['fix_mm'] / 1000 * s
        omega0, move0, delta0 = self.omega.clone(), self.move.clone(), self.delta.clone()
        turn, shift, delta = omega0.clone().requires_grad_(True), move0.clone().requires_grad_(True), delta0.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([dict(params=[turn, delta], lr=.01), dict(params=[shift], lr=.002 * s)])
        knuckles = PALM_POINTS
        seen = [(self.f32(P), self.f32(K), self.f32(uv), float(tol), float(wt)) for P, K, uv, tol, wt in views]
        for _ in range(steps):
            v, j = self.posed(turn, shift, delta)
            d = self.field(v)
            on = []
            for g, pts in near.items():
                for part in ids[g]:
                    gap = torch.cdist(v[self.mano.parts[part]], pts).min(1).values
                    on.append((torch.relu(softmin(gap, touch / 2) - touch) / scale).square())
            deep = torch.stack([torch.relu(-d[self.mano.parts[g]]).max() for g in PARTS])     # each part's deepest point
            loss = w['touch'] * torch.stack(on).mean() + w['inside'] * ((torch.relu(-d) / inside_tol).square().mean()
                                                                        + (deep / inside_tol).square().mean()) \
                + w['swallow'] * sum((torch.relu(self.flesh.of(j, g) - swallow_tol) / swallow_tol).square() for g in PARTS) \
                + w['limits'] * (self.excess(delta) / np.deg2rad(o['limit_deg'])).square().sum() \
                + w['image'] * self.image(j, knuckles) \
                + w['finger'] * .05 * ((delta - delta0).norm(dim=1) / np.deg2rad(o['finger_deg'])).square().sum() \
                + w['still'] * .25 * (((turn - omega0).norm() / np.deg2rad(o['still_deg'])).square() + ((shift - move0).norm() / (o['still_cm'] / 100 * s)).square())
            for P, K, uv, tol, wt in seen:
                cam = j[OPENPOSE][knuckles] @ P[:3, :3].T + P[:3, 3]
                px = cam @ K.T
                loss = loss + w['image'] * wt * (((px[:, :2] / px[:, 2:]) - uv[knuckles]).norm(dim=-1) / tol).square().mean()
            past = self.wrist_past(turn)
            if past is not None:                              # an arm can hold the hand so
                loss = loss + w['wrist'] * (past / np.deg2rad(o['wrist_deg'])).square().sum()
            for g in free:
                loss = loss + w['touch'] * (torch.relu(fix - d[self.mano.parts[g]].abs().min()) / fix).square()
            if wrap:
                loss = loss + w['wrap'] * (torch.relu(self.field(self.hollow(v, j)[None])[0] + inside_tol) / scale).square()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        self.omega, self.move, self.delta = turn.detach(), shift.detach(), delta.detach()
        self.named = sorted({p for g in targets for p in ids[g]}, key=PARTS.index)
        self.free = [g for g in free if g in DIGITS]
        self.wraps = bool(wrap)
        with torch.no_grad():
            self.prepare(self.posed()[0].cpu().numpy())
        self.fix(list(DIGITS), self.touch_set())
        return self

    def local_axis(self):
        """Where the object runs at the hand (object frame): the middle of its surface within 10 cm of the hand and the
        direction it runs in there (a pole's, a handle's, an edge's), toward the object's middle; a zero direction where
        the surface near the hand is too small to tell."""
        with torch.no_grad():
            here = self.posed()[0].mean(0).cpu().numpy()
        surface = self.geo.surface()
        near = surface[np.linalg.norm(surface - here, axis=1) < .1 * self.s]
        if len(near) <= 10:
            return here, np.zeros(3)
        centre = near.mean(0)
        axis = np.linalg.svd(near - centre, full_matrices=False)[2][0]
        return centre, (axis if axis @ (self.geo.vertices.mean(0) - here) >= 0 else -axis)

    def past_range(self):
        """The digits with a joint past its range beyond the allowance (an agent's hand from an older touch-up)."""
        with torch.no_grad():
            past = self.excess().max(-1).values > self.allowance()
        return [g for g in DIGITS if bool(past[[digit_joint(g, k) for k in range(3)]].any())]

    # ------------------------------------------------------------------ an agent's edits
    def apply(self, op):
        """One edit: {"op": "move", "right_cm", "up_cm", "depth_cm"} (in the camera's terms; depth along the palm's ray,
        away from the camera), {"op": "slide", "toward_middle_cm"} (along the object where the hand is: a pole's or an
        edge's own direction, + toward the object's middle, - toward its end), {"op": "orbit", "deg"} (the whole hand round
        that direction, right-handed about it: which side of a pole or a handle the palm and the thumb are on),
        {"op": "open", "digits"} (straightened; all by default), {"op": "close", "digits"} (curled from the base until each
        meets the surface: with the palm where the object is, a fist round a pole, fingers over an edge or a handle),
        {"op": "turn", "roll_deg" (clockwise as the camera sees it), "pitch_deg" (the hand's top
        in the image away from the camera), "yaw_deg" (its right side in the image away from the camera)},
        {"op": "bend", "digit", "deg" (+ curls toward the palm), "joint" (0 base .. 2 tip, all three by default),
        "spread_deg"}, {"op": "snap", "digits"} (onto the surface), {"op": "free", "digits"} (out of the object and off it),
        {"op": "contact", "parts"} (what touches; then settles), {"op": "wrap", "on"} (the hand closes round the object,
        a fist round a pole or a handle: the object fills the space between its palm and fingertips; then settles),
        {"op": "relate", "parts": {"thumb": "F2", "fingers": "F4", "palm": "F4"}, "wrap", "frames"} (each part onto the
        region an agent names for it, regions.py: a face F, an edge Fa/Fb, bands B, parts P, combined with & and , ; or
        "free"; the hand and its digits solve together, relate(); frames: other frames of the hold whose image counts too),
        {"op": "settle"}, {"op": "reset"} (the reading placed
        again), {"op": "accept"}, {"op": "conflict", "why"} (the image and the object disagree beyond an edit)."""
        kind = op['op']
        s = self.s
        x, y, z = self.axes
        if kind == 'move':
            self.move = self.move + (op.get('right_cm', 0.) * x - op.get('up_cm', 0.) * y) / 100 * s + op.get('depth_cm', 0.) / 100 * s * self.f32(self.ray)
        elif kind == 'turn':
            spin = axis_angle_to_matrix(np.deg2rad(op.get('roll_deg', 0.)) * self.f32(self.ray) - np.deg2rad(op.get('pitch_deg', 0.)) * x
                                        - np.deg2rad(op.get('yaw_deg', 0.)) * y)
            self.omega = matrix_to_axis_angle(spin @ axis_angle_to_matrix(self.omega))
        elif kind == 'slide':                                                         # along the object where the hand is
            _, axis = self.local_axis()
            self.move = self.move + op.get('toward_middle_cm', 0.) / 100 * s * self.f32(axis)
        elif kind in ('open', 'close'):                       # how a hand takes hold: open, palm on, close (auto-grasp)
            for g in op.get('digits', DIGITS):
                self.delta = self.opened(g) if kind == 'open' else self.closed(g)
        elif kind == 'orbit':                                                         # round the object where the hand is
            centre, axis = self.local_axis()
            spin = axis_angle_to_matrix(np.deg2rad(op.get('deg', 0.)) * self.f32(axis))
            c, line = self.centre(), self.f32(centre)
            self.omega = matrix_to_axis_angle(spin @ axis_angle_to_matrix(self.omega))
            self.move = spin @ (c + self.move - line) + line - c
        elif kind == 'bend':
            rows = [digit_joint(op['digit'], k) for k in ([op['joint']] if op.get('joint') is not None else range(3))]
            for r in rows:
                self.delta[r] = self.delta[r] + np.deg2rad(op.get('deg', 0.)) / len(rows) * self.flex[r]
            if op.get('spread_deg'):                                              # at the base, about its abduction axis
                base = digit_joint(op['digit'], 0)
                self.delta[base] = self.delta[base] + np.deg2rad(op['spread_deg']) * self.spread[base]
        elif kind == 'snap':
            self.fix(op['digits'], set(op['digits']), force=True)
        elif kind == 'free':
            self.free = sorted(set(self.free) | set(op['digits']), key=DIGITS.index)
            self.named = [g for g in self.named if g not in op['digits']]
            self.fix(op['digits'], set(), force=True)
        elif kind == 'contact':
            self.named = [g for g in op['parts'] if g in PARTS]
            self.free = [g for g in self.free if g not in self.named]
            self.edits.append(dict(op))
            self.settle()
        elif kind == 'wrap':
            self.wraps = bool(op.get('on', True))
            self.edits.append(dict(op))
            self.settle()
        elif kind == 'relate':                         # where each part holds, in the object's own names (regions.py)
            parts = dict(op.get('parts', {}))
            if 'fingers' in parts and any(g in parts for g in ('index', 'middle', 'ring', 'pinky')):
                raise ValueError('relate: name the fingers together or one by one, not both')
            unknown = sorted(set(parts) - set(PARTS) - {'fingers'})
            if unknown or not parts:
                raise ValueError(f'relate: parts are thumb, index, middle, ring, pinky, fingers, palm (got {sorted(parts)})')
            if getattr(self, 'regions', None) is None:
                raise ValueError('relate: this hand has no object regions (open it from a bench)')
            free = [g for g, where in parts.items() if where == 'free']
            free = [d for g in free for d in (('index', 'middle', 'ring', 'pinky') if g == 'fingers' else (g,))]
            targets = {g: self.regions.points_of(where)[0] for g, where in parts.items() if where != 'free'}
            views = self.views_of(op.get('frames', ())) if getattr(self, 'views_of', None) else ()
            self.relate(targets, free, bool(op.get('wrap', False)), views)
        elif kind == 'settle':
            self.settle(op.get('rounds'))
        elif kind == 'reset':
            self.omega, self.move, self.delta = torch.zeros(3, device=self.device), torch.zeros(3, device=self.device), torch.zeros(15, 3, device=self.device)
        elif kind in ('accept', 'conflict'):
            self.decision = dict(op)
        else:
            raise ValueError(f'unknown edit {kind}')
        if kind not in ('settle', 'contact', 'wrap'):
            self.edits.append(dict(op))
        return self

    # ------------------------------------------------------------------ what it is now
    @torch.no_grad()
    def measure(self):
        """Distances of each part to the surface (mm, all its vertices), the deepest point inside, the object inside the
        flesh, the image error (px), where the palm faces, and how far the hand moved and its digits turned."""
        s = self.s
        v, j = self.posed()
        jj = j[OPENPOSE]
        cam = jj @ self.P[:3, :3].T + self.P[:3, 3]
        px = cam @ self.K.T
        err = ((px[:, :2] / px[:, 2:]) - self.uv).norm(dim=-1)
        sign = 1 if self.right else -1
        palm = torch.cross(jj[5] - jj[0], jj[17] - jj[0], dim=0) * sign
        centre = jj[[0, 5, 9, 13, 17]].mean(0).cpu().numpy()
        normal = self.geo.normal(centre[None])[0]
        return dict(**self.contact(v, j, self.mano.parts), keypoints_px=round(float(err.median()), 1),
                    palm_toward_object=bool(float(palm.cpu().numpy() @ normal) < 0),
                    turned_deg=round(float(torch.rad2deg(self.omega.norm())), 1), moved_cm=round(float(self.move.norm()) / s * 100, 1),
                    digits_turned_deg={dg: round(float(torch.rad2deg(self.delta[[digit_joint(dg, k) for k in range(3)]].norm(dim=1).max())), 1) for dg in DIGITS},
                    named=list(self.named), free=list(self.free), **self.wrist_measure())

    @torch.no_grad()
    def wrist_measure(self):
        """The wrist's flexion and deviation against the forearm of the person fitted alone (degrees) and how far past
        its range (body.WRIST_LIMITS); None without that forearm."""
        if self.forearm is None:
            return dict(wrist_flexion_deg=None, wrist_deviation_deg=None, wrist_past_deg=None)
        bend = torch.rad2deg(self.hand.wrist_bend(self.hand_turn(), self.forearm))
        return dict(wrist_flexion_deg=round(float(bend[0]), 1), wrist_deviation_deg=round(float(bend[1]), 1),
                    wrist_past_deg=round(float(torch.rad2deg(self.wrist_past().max())), 1))

    @torch.no_grad()
    def contact(self, v, j, parts):
        """Where a hand (its skin v, skin-order joints j and parts' vertices) meets the object: each part's gap to the
        surface and the deepest point inside (mm), the object inside the flesh, the digits through it, the verdict, and
        how it holds (hold)."""
        s = self.s
        d = self.field(v)
        inside = {g: round(float(torch.relu(-d[m]).max()) / s * 1000, 1) for g, m in parts.items()}
        flesh = {g: round(float(self.flesh.of(j, g)) / s * 1000, 1) for g in PARTS}
        gaps = {g: round(float(d[m].abs().min()) / s * 1000, 1) for g, m in parts.items()}
        through = self.through(j[OPENPOSE])
        return dict(gaps_mm=gaps, inside_mm=max(inside.values()), inside_by_part={g: x for g, x in inside.items() if x > .5},
                    flesh_mm=max(flesh.values()), flesh_by_part={g: x for g, x in flesh.items() if x > .5}, through=through,
                    verdict=verdict(max(inside.values()), max(flesh.values()), through, gaps), **self.hold(v, d, parts))

    @torch.no_grad()
    def hold(self, v, d, parts):
        """How a hand (skin v, its distances d to the surface, its parts' vertices) holds the object, as physics has it
        (stability.py, the audit's): `grasp`, the Ferrari-Canny epsilon x1000 of its skin within contact_mm of the surface
        (0: the contacts cannot resist some push, all on one side; more the better it encloses the object), and
        `thumb_vs_fingers_deg`, the angle between the thumb's surface normal where it touches and the touching fingers'
        (about 180 opposed, round a pole or across a box; near 0 on the same side; None unless both touch)."""
        from .audit import TOLERANCES as T
        from .stability import DEFAULTS as S, cones, epsilon, mass_centre, thin
        if getattr(self, '_mass_centre', None) is None:
            self._mass_centre = mass_centre(self.geo)
        near = d.abs() <= T['contact_mm'] / 1000 * self.s
        normal = lambda mask: self.geo.normal(v[mask].cpu().numpy()).mean(0) if bool(mask.any()) else None
        thumb = normal(near & parts['thumb'])
        fingers = [n for g in ('index', 'middle', 'ring', 'pinky') if (n := normal(near & parts[g])) is not None]
        angle = None
        if thumb is not None and fingers:
            a, b = thumb / np.linalg.norm(thumb), np.mean(fingers, 0); b = b / max(np.linalg.norm(b), 1e-9)
            angle = round(float(np.degrees(np.arccos(np.clip(a @ b, -1, 1)))))
        grasp = 0.
        if bool(near.any()):
            points = v[near].cpu().numpy()
            points, normals = thin(points, self.geo.normal(points), S['cell_mm'] / 1000 * self.s)
            grasp = epsilon(cones(points, normals, self._mass_centre, S['mu'], S['edges'], S['length_cm'] / 100 * self.s))
        return dict(grasp=round(1000 * grasp, 1), thumb_vs_fingers_deg=angle)

    def through(self, joints, samples=20):
        """Digits whose bones (wrist to tip, OpenPose joints) go in and out of the object, or whose tip is in beyond the
        audit's tip_inside_mm: the audit's finger crossing (audit.inside_hand), which it always has fixed."""
        from .audit import TOLERANCES
        t = torch.linspace(0, 1, samples + 1, device=joints.device)[:-1]
        out = []
        for i, digit in enumerate(DIGITS):
            chain = joints[[0, 1 + 4 * i, 2 + 4 * i, 3 + 4 * i, 4 + 4 * i]]
            a, b = chain[:-1], chain[1:]
            line = torch.cat([(a[:, None] + t[None, :, None] * (b - a)[:, None]).reshape(-1, 3), chain[-1:]])
            d = self.field(line) / self.s * 1000
            side = torch.sign(d[d.abs() > 1.])                                # skin on the surface (1 mm) is neither
            if int((side[1:] != side[:-1]).sum()) >= 2 or float(d[-1]) < -TOLERANCES['tip_inside_mm']:
                out.append(digit)
        return out

    def state(self):
        tolist = lambda t: t.cpu().numpy().round(6).tolist()
        result = dict(key=self.key['name'], prediction=str(self.key['prediction']), named=self.named, free=self.free, wraps=self.wraps,
                    shift=tolist(self.shift), omega=tolist(self.omega), move=tolist(self.move), delta=tolist(self.delta),
                    edits=self.edits, decision=self.decision, measure=self.measure())
        if getattr(self, '_verified_grip', None) is not None:
            result['smplx_grip'] = [tolist(x) for x in self._verified_grip]
        return result

    def restore(self, state):
        f32 = self.f32
        self.named, self.free, self.wraps = list(state['named']), list(state['free']), bool(state.get('wraps', False))
        self.shift, self.omega, self.move, self.delta = f32(state['shift']), f32(state['omega']), f32(state['move']), f32(state['delta'])
        self._centre = None
        self.edits, self.decision = list(state['edits']), state.get('decision')
        self._verified_grip = tuple(f32(x) for x in state['smplx_grip']) if state.get('smplx_grip') else None
        with torch.no_grad():
            self.prepare(self.posed()[0].cpu().numpy())
        return self

    def save(self, path):
        Path(path).write_text(json.dumps(self.state(), indent=1))

    # ------------------------------------------------------------------ the person's own hand
    def to_grip(self, fallback=None):
        """Convert, reattach and verify on SMPL-X; optionally reuse a verified grip.

        Failed proposals retain diagnostics in metrics.conversion and are never
        labelled OK. ``fallback`` is (rows, rotation, position), rechecked against
        this key's contacts, geometry, wrist and image before it can be selected.
        """
        from .hand_conversion import convert
        result = convert(self, self._to_grip_proposal(), fallback if fallback is not None else getattr(self, '_verified_grip', None))
        if result[3]['feasibility']['solved']:
            self._verified_grip = tuple(x.detach().clone() for x in result[:3])
        return result

    def _to_grip_proposal(self):
        """The person's own SMPL-X hand on the result, settled once: finger rows (15, 3), wrist rotation (3, 3) and
        wrist position (3,) on the object, and what the settling did and how that hand meets the object (contact())."""
        o, s, w, device = self.o, self.s, self.o['weights'], self.device
        hand = self.hand
        rows = matrix_to_axis_angle(self.q[1:] @ axis_angle_to_matrix(self.delta)) * (1. if self.right else self.f32([1., -1., -1.]))
        R_wrist = self.hand_turn()
        with torch.no_grad():
            wrist = self.posed()[1][0]
            _, j = hand.place(rows[None], R_wrist[None], wrist[None], s)
        c = j[0][OPENPOSE][PALM_POINTS].mean(0)
        segment = torch.as_tensor(hand.segment, device=device)
        parts = {dg: torch.isin(segment, torch.tensor([1 + digit_joint(dg, k) for k in range(3)], device=device)) for dg in DIGITS}
        parts['palm'] = segment == 0

        def own(omega, move, delta):
            v, j = hand.place(turned(rows, delta)[None], R_wrist[None], wrist[None], s)
            R = axis_angle_to_matrix(omega)
            return (v[0] - c) @ R.T + c + move, (j[0] - c) @ R.T + c + move
        touch, scale = o['touch_mm'] / 1000 * s, o['touch_scale_mm'] / 1000 * s
        inside_tol, swallow_tol = o['inside_mm'] / 1000 * s, o['swallow_mm'] / 1000 * s
        # every part the bench hand touches is one the person's hand must touch: the reviewed hand is the contact, and a
        # part that lands far from the surface on the other hand model is the conversion's error to settle, not a part to
        # drop (one key's palm and thumb, 0.9/1.2 mm on the bench, landed 36/20 mm off and the hand was called ok)
        target = self.touch_set()
        from .audit import TOLERANCES as T
        with torch.no_grad():
            d = self.field(self.posed()[0])
        bench = {g: float(d[m].abs().min()) / s * 1000 for g, m in self.mano.parts.items()}
        required = [g for g in target if g in self.named or bench.get(g, np.inf) <= T['contact_mm']]   # what it touches
        turn = torch.zeros(3, device=device, requires_grad=True)
        shift = torch.zeros(3, device=device, requires_grad=True)
        delta = torch.zeros(15, 3, device=device, requires_grad=True)
        optimizer = torch.optim.Adam([dict(params=[turn, delta], lr=.005), dict(params=[shift], lr=.001 * s)])
        for _ in range(o['place_steps']):
            v, j = own(turn, shift, delta)
            d = self.field(v)
            close = torch.stack([(torch.relu(softmin(d[parts[g]].abs(), touch / 2) - touch) / scale).square() for g in target]).mean() if target else d.new_zeros(())
            loss = w['touch'] * close + w['inside'] * (torch.relu(-d) / inside_tol).square().mean() \
                + w['swallow'] * sum((torch.relu(self.flesh.of(j, g) - swallow_tol) / swallow_tol).square() for g in PARTS) \
                + w['image'] * self.image(j, list(range(21))) + w['finger'] * (delta.norm(dim=1) / np.deg2rad(o['finger_deg'])).square().sum() \
                + w['still'] * ((turn.norm() / np.deg2rad(5.)).square() + (shift.norm() / (.005 * s)).square())
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        with torch.no_grad():
            R = axis_angle_to_matrix(turn)
            met = kept_contact(self.contact(*own(turn, shift, delta), parts), required)
            return (turned(rows, delta), R @ R_wrist, (wrist - c) @ R.T + c + shift,
                    dict(turned_deg=round(float(torch.rad2deg(turn.norm())), 1), moved_mm=round(float(shift.norm()) / s * 1000, 1), **met))
