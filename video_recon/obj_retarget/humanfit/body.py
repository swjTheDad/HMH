"""SMPL-X in the source camera, the anatomy of its hands, and a fast hand-only model.

Camera placement follows Human3R: x_camera = (x_local - c) R_root^T * s + t, with x_local
the SMPL-X body at zero global orientation, c the frame's local head centre in its
Human3R pose (so a pose change does not move the head), s scene units per metre and t
the head's camera position. One body shape (betas) holds for the whole clip.

rotvec (n, 53, 3) holds the root, the 21 body joints, 15 left-hand joints, 15 right-hand
joints and the jaw, in SMPL-X order (flat hands at zero).

Hand joints are local rotations in the rest (T-pose) frame, where both palms face -y.
Each finger joint has anatomical axes (flexion, abduction, twist); positive flexion
curls toward the palm. The hand-only model skins the hand's own vertices from the wrist
and the 15 finger joints with the fingers' pose correctives: what a grasp search needs, the
body's own skin for those vertices up to the wrist joint's correctives.
"""
import contextlib

import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix

HANDS = ('left', 'right')
WRISTS = {'left': 20, 'right': 21}
FINGER_BASE = {'left': 25, 'right': 40}           # first finger joint; SMPL-X order below
ROTVEC_BASE = {'left': 22, 'right': 37}           # first finger row in rotvec
FINGER_ORDER = ('index', 'middle', 'pinky', 'ring', 'thumb')   # three joints each, proximal first
DIGITS = ('thumb', 'index', 'middle', 'ring', 'pinky')
TIPS = {'left': {'thumb': 5361, 'index': 4933, 'middle': 5058, 'ring': 5169, 'pinky': 5286},
        'right': {'thumb': 8079, 'index': 7669, 'middle': 7794, 'ring': 7905, 'pinky': 8022}}
ELBOWS = {'left': 18, 'right': 19}
FINGER_CORRECTIVES = True       # the hand-only model with SMPL-X's finger pose correctives (HandAnatomy.finger_pose_dirs):
                                # the body's own skin within ~0.3 mm instead of ~3 mm (p95); on the five test videos the
                                # final skin's new penetrations fell 341 -> 178 hand frames, contacts unchanged
SHOULDERS = {'left': 16, 'right': 17}
# total-angle limits (deg): (flexion, abduction, twist) per joint, proximal first
LIMITS = {'thumb': [[-40, 70], [-40, 40], [-35, 35]], 'thumb2': [[-25, 80], [-15, 15], [-15, 15]],
          'finger': [[-25, 95], [-22, 22], [-12, 12]], 'finger2': [[-8, 110], [-8, 8], [-8, 8]],
          'finger3': [[-8, 100], [-8, 8], [-8, 8]]}
# the wrist (deg): flexion toward the palm (extension negative), deviation to either side, and its own twist about the
# forearm; a forearm's turn (pronation, supination) belongs to the elbow, within ELBOW_TWIST_DEG of rest. The fit bent
# one clip's left wrist 109 deg and kept one clip's bent 45 deg a whole clip to meet grips, where the arm could turn instead
WRIST_LIMITS = [[-70, 75], [-30, 30], [-30, 30]]
ELBOW_TWIST_DEG = 90.


def digit_joint(digit, k):
    """Row (0..14) of a finger joint in the hand pose: digit, k = 0 proximal .. 2 distal."""
    return 3 * FINGER_ORDER.index(digit) + k


def rotation_angle(A, B):
    """Angle (radians) between rotations (..., 3, 3)."""
    cosine = ((A.transpose(-1, -2) @ B).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.arccos(cosine.clamp(-1 + 1e-6, 1 - 1e-6))


def fitting_model(config, betas):
    """Map the archived SMPL-X rest shape into the requested template's coefficient basis."""
    from ..human_model import ensure_readable
    source = config['smplx_model']
    target = config.get('fit_smplx_model') or source
    gender = config.get('gender', 'neutral')
    target_gender = config.get('fit_gender') or gender
    if target == source and gender == target_gender:
        return source, gender, betas
    import smplx
    for path in (source, target):
        ensure_readable(path)
    layers = [smplx.create(path, model_type='smplx', gender=g, num_betas=10, ext='pkl',
                          use_pca=False, flat_hand_mean=True) for path, g in ((source, gender), (target, target_gender))]
    a, b = layers
    if not np.array_equal(a.faces, b.faces):
        raise ValueError('Source and fitting SMPL-X templates must have corresponding vertices and faces')
    with torch.no_grad():
        shape = torch.as_tensor(betas, dtype=a.v_template.dtype)
        rest = a.v_template + a.shapedirs[:, :, :10] @ shape
        diff = rest - b.v_template
        dirs = b.shapedirs[:, :, :10]
        # Translation is a separate fitted parameter.
        coefficients = torch.linalg.lstsq((dirs - dirs.mean(0)).reshape(-1, 10),
                                          (diff - diff.mean(0)).reshape(-1)).solution
    return target, target_gender, coefficients.numpy()


class Body:
    def __init__(self, clip, device='cuda'):
        import smplx
        from ..human_model import ensure_readable
        ensure_readable(clip.smplx_model)
        self.device = device
        self.model = smplx.create(clip.smplx_model, model_type='smplx', gender=clip.gender, ext='pkl', num_betas=10,
                                  use_pca=False, flat_hand_mean=True).to(device)
        self.model.requires_grad_(False)
        T = self.tensor
        self.n = clip.n
        self.betas = T(np.repeat(clip.betas[None], clip.n, 0))
        self.expression = T(clip.expression)
        self.scale = float(clip.scale)
        self.parents = self.model.parents.tolist()
        self.faces = np.asarray(self.model.faces, np.int64)
        with torch.no_grad():                         # each frame's local head centre in its start pose
            rv = T(clip.rotvec)
            self.center = torch.cat([self.local(rv[a:a + 32], torch.arange(a, min(a + 32, self.n), device=device)).joints[:, 15:16]
                                     for a in range(0, self.n, 32)])
        self.reference_pose = rv[:, :22]
        self._head_directions = None
        self.hands = {side: HandAnatomy(self, side) for side in HANDS}

    def tensor(self, x):
        return torch.as_tensor(np.asarray(x, dtype=np.float32), device=self.device)

    def head_directions(self):
        # At a fixed pose the SMPL-X joint chain is affine in the ten shape coefficients.
        if self._head_directions is None:
            with torch.no_grad():
                directions = torch.einsum('jv,vck->jck', self.model.J_regressor[:22], self.model.shapedirs[:, :, :10])
                result = directions[0].expand(self.n, -1, -1).clone()
                rotation = torch.eye(3, device=self.device).expand(self.n, -1, -1)
                for j in self.chain(15):
                    result += rotation @ (directions[j] - directions[self.parents[j]])
                    rotation = rotation @ axis_angle_to_matrix(self.reference_pose[:, j])
                self._head_directions = result
        return self._head_directions

    def local(self, rotvec, ids, d_betas=None):
        n = len(ids); zero = torch.zeros(n, 3, device=self.device)
        return self.model(global_orient=zero, body_pose=rotvec[:, 1:22].flatten(1), left_hand_pose=rotvec[:, 22:37].flatten(1),
                          right_hand_pose=rotvec[:, 37:52].flatten(1), jaw_pose=rotvec[:, 52], leye_pose=zero, reye_pose=zero,
                          transl=zero, betas=self.betas[ids] if d_betas is None else self.betas[ids] + d_betas, expression=self.expression[ids])

    def __call__(self, root, rotvec, translation, ids, scale=1., d_betas=None):
        """root (n,3,3), rotvec (n,53,3) (row 0 ignored), translation (n,3) -> camera vertices, joints."""
        local = self.local(rotvec, ids, d_betas)
        center = self.center[ids]
        if d_betas is not None:
            center = center + (self.head_directions()[ids] @ d_betas)[:, None]
        s = self.scale * scale
        place = lambda x: (x - center) @ root.transpose(1, 2) * s + translation[:, None]
        return place(local.vertices), place(local.joints)

    def chain(self, joint):
        """Ancestors of a joint from the first below the root, the joint itself last."""
        out = [joint]
        while self.parents[out[-1]] > 0:
            out.append(self.parents[out[-1]])
        return out[::-1]

    def rotation(self, root, rotvec, joint):
        """Camera rotation of a body joint's frame (joints up to the wrists)."""
        R = root
        for j in self.chain(joint):
            R = R @ axis_angle_to_matrix(rotvec[:, j])
        return R

    def rest(self):
        """Rest (T-pose, flat hands) vertices and joints of the clip's shape, metres."""
        with torch.no_grad():
            out = self.model(betas=self.betas[:1], expression=self.expression[:1])
        return out.vertices[0].cpu().numpy(), out.joints[0].cpu().numpy()


class HandAnatomy:
    """One hand of the clip's body: its vertices, palmar regions, joint axes and limits, and a
    hand-only skinning model placed by a wrist rotation and position."""

    def __init__(self, body, side):
        import trimesh
        self.side, self.device = side, body.device
        model = body.model
        v_rest, j_rest = body.rest()
        wrist, base = WRISTS[side], FINGER_BASE[side]
        joints = [wrist] + list(range(base, base + 15))
        weights = model.lbs_weights.detach().cpu().numpy()
        mass = weights[:, joints].sum(1)
        self.vertices = np.flatnonzero(mass > .99)                 # skinned by the hand alone
        w = weights[self.vertices][:, joints]
        self.weights = torch.tensor(w / w.sum(1, keepdims=True), dtype=torch.float32, device=self.device)
        self.segment = w.argmax(1)                                 # 0 wrist (palm), 1.. finger joints
        parents = np.asarray(body.parents)
        self.local_parent = [-1] + [joints.index(int(parents[j])) for j in joints[1:]]
        self.rest_joints = j_rest[joints] - j_rest[wrist]          # wrist at the origin, metres
        self.rest_vertices = v_rest[self.vertices] - j_rest[wrist]
        # for pictures: all the skin the hand moves (some share of weight), the rest of each weight given to the wrist
        whole = np.flatnonzero(mass > .3)
        w = weights[whole][:, joints]; w[:, 0] += 1 - w.sum(1)
        ids = np.full(len(weights), -1); ids[whole] = np.arange(len(whole))
        faces = ids[body.faces]
        self.whole_faces = faces[(faces >= 0).all(1)]
        self.whole_weights = torch.tensor(w, dtype=torch.float32, device=self.device)
        self.whole_rest = torch.tensor(v_rest[whole] - j_rest[wrist], dtype=torch.float32, device=self.device)
        self.tips = {d: int(np.flatnonzero(self.vertices == TIPS[side][d])[0]) for d in DIGITS}
        # anatomical axes per finger joint: flexion toward the palm (palm faces -y at rest)
        normals = trimesh.Trimesh(v_rest, body.faces, process=False).vertex_normals[self.vertices]
        # HandTrack samples the same rest-skin patches in the hand model and the full body.
        remap = np.full(len(v_rest), -1); remap[self.vertices] = np.arange(len(self.vertices))
        faces = remap[body.faces]
        self.rest_faces = faces[(faces >= 0).all(1)]
        self.rest_normals = np.asarray(normals)
        self.palm_normal = np.array([0., -1., 0.])
        down = np.array([0., -1., 0.])
        index1, thumb1 = self.rest_joints[1 + digit_joint('index', 0)], self.rest_joints[1 + digit_joint('thumb', 0)]
        axes, limits, regions = np.zeros((15, 3, 3)), np.zeros((15, 3, 2)), {}
        for digit in DIGITS:
            for k in range(3):
                row = digit_joint(digit, k)
                start = self.rest_joints[1 + row]
                end = self.rest_joints[1 + row + 1] if k < 2 else self.rest_vertices[self.tips[digit]]
                bone = (end - start) / np.linalg.norm(end - start)
                if digit == 'thumb':                              # the thumb pad faces the palm and the index finger
                    toward = index1 - thumb1; toward -= (toward @ bone) * bone
                    pad = down + .6 * toward / np.linalg.norm(toward); pad /= np.linalg.norm(pad)
                else:
                    pad = down
                flex = np.cross(bone, pad); flex /= np.linalg.norm(flex)
                axes[row] = np.stack([flex, np.cross(bone, flex), bone])
                name = ('thumb' if k == 0 else 'thumb2') if digit == 'thumb' else ('finger', 'finger2', 'finger3')[k]
                limits[row] = np.deg2rad(LIMITS[name])
                region = np.flatnonzero((self.segment == 1 + row) & (normals @ pad > 0.))
                if len(region) >= 3:                              # the thumb's base has little palmar skin
                    regions[f'{digit}{k + 1}'] = region
        palm = (self.segment == 0) & (normals @ down > .5)
        ahead = self.rest_vertices @ (self.rest_joints[1 + digit_joint('middle', 0)] / np.linalg.norm(self.rest_joints[1 + digit_joint('middle', 0)]))
        regions['palm'] = np.flatnonzero(palm & (ahead > .02))
        self.region_names = list(regions)
        self.region_ids = [torch.tensor(r, device=self.device) for r in regions.values()]
        self.axes = torch.tensor(axes, dtype=torch.float32, device=self.device)
        self.limits = torch.tensor(limits, dtype=torch.float32, device=self.device)
        # the wrist's axes as the fingers' (flexion, deviation, twist): the forearm (elbow to wrist at rest) is its bone
        forearm = j_rest[wrist] - j_rest[ELBOWS[side]]; forearm /= np.linalg.norm(forearm)
        pad = down - (down @ forearm) * forearm; pad /= np.linalg.norm(pad)
        flex = np.cross(forearm, pad); flex /= np.linalg.norm(flex)
        self.wrist_axes = torch.tensor(np.stack([flex, np.cross(forearm, flex), forearm]), dtype=torch.float32, device=self.device)
        self.wrist_limits = torch.tensor(np.deg2rad(WRIST_LIMITS), dtype=torch.float32, device=self.device)
        self.rest_j = torch.tensor(self.rest_joints, dtype=torch.float32, device=self.device)
        self.rest_v = torch.tensor(self.rest_vertices, dtype=torch.float32, device=self.device)
        # SMPL-X's pose correctives of the 15 finger joints on the hand's own vertices: with them the hand model is the
        # body's skin within ~0.3 mm (p95) at a straight wrist (~1-2 mm at 30-60 deg of wrist bend: the wrist's own
        # correctives need the forearm and are left out); without them it lay up to ~7 mm off (p95 ~3 mm)
        posedirs = getattr(model, 'posedirs', None)
        self.finger_pose_dirs = None
        if posedirs is not None:
            P = posedirs.detach().cpu().numpy()                                  # ((J-1) * 9, V * 3), joint-major
            ids = np.concatenate([np.arange((j - 1) * 9, j * 9) for j in range(base, base + 15)])
            self.finger_pose_dirs = torch.tensor(P[ids].reshape(135, -1, 3)[:, self.vertices], dtype=torch.float32, device=self.device)
        self.pose_dirs = self.finger_pose_dirs if FINGER_CORRECTIVES else None
        self.palm_center = torch.tensor(self.rest_vertices[regions['palm']].mean(0), dtype=torch.float32, device=self.device)
        self.capsules = self.flesh()

    def flesh(self, reach=.04, share=10):
        """The hand's flesh as capsules between skinned joints (ids into skin()'s joints: wrist, 15 finger joints,
        5 tips): each finger bone, and the palm from the wrist to each digit's base. Each rest vertex belongs to its
        nearest bone (within `reach` metres); a radius is the `share` percentile of a bone's vertices' distance from
        it (low: capsules inside the flesh, so whatever enters one is inside the hand). For whether the object
        enters the hand."""
        pairs = []
        for i, digit in enumerate(DIGITS):
            chain = [1 + digit_joint(digit, k) for k in range(3)] + [16 + i]
            pairs += [(0, chain[0])] + [(chain[k], chain[k + 1]) for k in range(3)]
        rest = np.concatenate([self.rest_joints, self.rest_vertices[[self.tips[d] for d in DIGITS]]])
        a, b = rest[[q[0] for q in pairs]], rest[[q[1] for q in pairs]]
        ab = b - a
        t = np.clip(np.einsum('vcj,cj->vc', self.rest_vertices[:, None] - a[None], ab) / (ab * ab).sum(1), 0, 1)
        gap = np.linalg.norm(self.rest_vertices[:, None] - (a[None] + t[..., None] * ab[None]), axis=-1)    # (V, C)
        owner, nearest = gap.argmin(1), gap.min(1)
        radii = [float(np.percentile(nearest[(owner == c) & (nearest < reach)], share)) if ((owner == c) & (nearest < reach)).any()
                 else np.nan for c in range(len(pairs))]
        radii = np.where(np.isnan(radii), np.nanmedian(radii), radii)
        return dict(pairs=torch.tensor(pairs, device=self.device), radius=torch.tensor(radii, dtype=torch.float32, device=self.device))

    def inside(self, points, joints, scale):
        """How deep points (B, P, 3) lie inside the hand's flesh (capsules of joints (B, 21, 3) at `scale`), >= 0."""
        a, b = joints[:, self.capsules['pairs'][:, 0]], joints[:, self.capsules['pairs'][:, 1]]          # (B, C, 3)
        ab = b - a
        t = (((points[:, :, None] - a[:, None]) * ab[:, None]).sum(-1) / (ab * ab).sum(-1)[:, None].clamp(min=1e-12)).clamp(0, 1)
        gap = (points[:, :, None] - (a[:, None] + t[..., None] * ab[:, None])).norm(dim=-1)          # (B, P, C)
        return torch.relu(self.capsules['radius'] * scale - gap).max(-1).values

    @contextlib.contextmanager
    def bare(self):
        """For a while the hand-only model without the fingers' pose correctives (a tool tuned on the bare skin)."""
        keep, self.pose_dirs = self.pose_dirs, None
        try:
            yield self
        finally:
            self.pose_dirs = keep

    def relaxed(self):
        """A resting hand: fingers slightly curled (flexion per joint, degrees), as rotvec rows (15, 3)."""
        components = torch.zeros(15, 3, device=self.device)
        for digit in DIGITS:
            for k, angle in enumerate((10., 10., 5.) if digit == 'thumb' else (15., 20., 10.)):
                components[digit_joint(digit, k), 0] = np.deg2rad(angle)
        return self.rotations(components)

    def rotations(self, components):
        """(..., 15, 3) flexion/abduction/twist angles -> local axis-angle rows (..., 15, 3)."""
        return (components[..., None] * self.axes).sum(-2)

    def components(self, rotvec):
        """Inverse of rotations for (near) axis-aligned rows."""
        return (rotvec[..., None, :] * self.axes).sum(-1)

    def within(self, rows):
        """Finger rows (..., 15, 3) with each joint's angles brought inside its limits: a reading AnyHand bent past what a
        finger does (a twisted pinky, a thumb turned through its base) is not carried into a grip."""
        c = self.components(rows)
        return self.rotations(torch.minimum(torch.maximum(c, self.limits[..., 0]), self.limits[..., 1]))

    def wrist_excess(self, rotvec):
        """How far (radians, >= 0) wrist rotations (..., 3) lie beyond WRIST_LIMITS: (..., 3) flexion, deviation, twist."""
        c = (rotvec[..., None, :] * self.wrist_axes).sum(-1)
        return torch.relu(c - self.wrist_limits[:, 1]) + torch.relu(self.wrist_limits[:, 0] - c)

    def wrist_bend(self, R, forearm):
        """The wrist's flexion and deviation (radians, (..., 2)) of the hand turned R (..., 3, 3) at the end of a forearm
        pointing `forearm` (..., 3, elbow to wrist), both in one frame: the swing that brings the forearm's rest
        direction to where the hand sees it. Neither the forearm's own turn (the elbow's) nor the wrist's twist changes
        it, so it needs no more of the arm than its direction: a hand placed on an object, before any arm reaches it."""
        a = torch.nn.functional.normalize(forearm, dim=-1)
        seen = (R.transpose(-1, -2) @ a[..., None])[..., 0]                    # the forearm as the hand sees it
        x, y, z = ((seen * self.wrist_axes[i]).sum(-1) for i in range(3))
        side = torch.sqrt(x * x + y * y + 1e-12)
        angle = torch.atan2(side, z)
        return torch.stack([angle * y / side, -angle * x / side], -1)

    def wrist_bend_excess(self, R, forearm):
        """How far (radians, >= 0, (..., 2)) wrist_bend lies beyond WRIST_LIMITS' flexion and deviation."""
        b, limits = self.wrist_bend(R, forearm), self.wrist_limits[:2]
        return torch.relu(b - limits[:, 1]) + torch.relu(limits[:, 0] - b)

    def whole(self, finger_rotvec, R, t, scale):
        """All the hand's skin for pictures (whole_faces among it), placed as `place` places the hand: (B, W, 3)."""
        G_R, G_t = self.transforms(finger_rotvec)
        local = self.whole_rest[None, :, None] - self.rest_j[None, None]
        moved = (G_R[:, None] @ local[..., None])[..., 0] + G_t[:, None]
        v = (self.whole_weights[None, :, :, None] * moved).sum(2)
        return (v * scale) @ R.transpose(1, 2) + t[:, None]

    def transforms(self, finger_rotvec):
        """Each hand joint's rotation and place in the wrist frame: (B, 16, 3, 3), (B, 16, 3)."""
        B = finger_rotvec.shape[0]
        R = axis_angle_to_matrix(finger_rotvec)                               # (B, 15, 3, 3)
        G_R = [torch.eye(3, device=self.device).expand(B, 3, 3)]
        G_t = [torch.zeros(B, 3, device=self.device)]
        for k in range(1, 16):
            p = self.local_parent[k]
            offset = self.rest_j[k] - self.rest_j[p]
            G_t.append(G_t[p] + (G_R[p] @ offset[:, None])[..., 0])
            G_R.append(G_R[p] @ R[:, k - 1])
        return torch.stack(G_R, 1), torch.stack(G_t, 1)

    def skin(self, finger_rotvec):
        """Hand vertices and joints (+ fingertips) in the wrist frame, metres: (B, V, 3), (B, 21, 3); the fingers' pose
        correctives on the rest skin first, as SMPL-X does."""
        G_R, G_t = self.transforms(finger_rotvec)                               # (B, 16, 3, 3), (B, 16, 3)
        rest = self.rest_v[None]
        if self.pose_dirs is not None:
            feature = (axis_angle_to_matrix(finger_rotvec) - torch.eye(3, device=finger_rotvec.device)).flatten(-3)   # (B, 135)
            rest = rest + torch.einsum('bk,kvc->bvc', feature, self.pose_dirs)
        local = rest[:, :, None] - self.rest_j[None, None]                     # (B, V, 16, 3)
        moved = (G_R[:, None] @ local[..., None])[..., 0] + G_t[:, None]       # (B, V, 16, 3)
        v = (self.weights[None, :, :, None] * moved).sum(2)
        tips = v[:, [self.tips[d] for d in DIGITS]]
        return v, torch.cat([G_t, tips], 1)

    def place(self, finger_rotvec, R, t, scale):
        """Hand at wrist rotation R (B,3,3), wrist position t (B,3), scene units: vertices, joints."""
        v, j = self.skin(finger_rotvec)
        return (v * scale) @ R.transpose(1, 2) + t[:, None], (j * scale) @ R.transpose(1, 2) + t[:, None]


SMPLX_PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19,
                 15, 15, 15,
                 20, 25, 26, 20, 28, 29, 20, 31, 32, 20, 34, 35, 20, 37, 38,
                 21, 40, 41, 21, 43, 44, 21, 46, 47, 21, 49, 50, 21, 52, 53)


def fk_rotations(rotvec):
    """Exact camera-frame joint rotations (T, 55, 3, 3) from SMPL-X rotvec (T, 53, 3) without loading SMPLX_MALE.pkl."""
    from scipy.spatial.transform import Rotation
    rv = np.asarray(rotvec, float)
    T = len(rv)
    R_local = Rotation.from_rotvec(rv.reshape(-1, 3)).as_matrix().reshape(T, 53, 3, 3)
    G_R = np.zeros((T, 55, 3, 3), float)
    G_R[:, 0] = R_local[:, 0]
    for j in range(1, 22):
        G_R[:, j] = G_R[:, SMPLX_PARENTS[j]] @ R_local[:, j]
    for k in range(15):
        G_R[:, 25 + k] = G_R[:, SMPLX_PARENTS[25 + k]] @ R_local[:, 22 + k]
        G_R[:, 40 + k] = G_R[:, SMPLX_PARENTS[40 + k]] @ R_local[:, 37 + k]
    return G_R


class ArchivedHand:
    """Read-only hand anatomy reconstructed directly from saved `motion.npz` (`vertices_camera`, `joints_camera`,
    `faces`, `rotvec`, `global_scale`) when `SMPLX_MALE.pkl` is unavailable on mounted storage. Never fabricates new
    forward-kinematics skinning; used solely for rendering, patch distance auditing, and read-only anchor export."""

    def __init__(self, motion, side, G_R=None):
        from collections import deque
        import trimesh
        self.side = side
        rotvec = np.asarray(motion['rotvec'], float)
        j_cam = np.asarray(motion['joints_camera'], float)
        v_cam = np.asarray(motion['vertices_camera'], float)
        faces = np.asarray(motion['faces'], np.int64)
        scale = float(motion['global_scale'])
        T = len(rotvec)
        G_R = fk_rotations(rotvec) if G_R is None else G_R
        wrist, elbow, base = WRISTS[side], ELBOWS[side], FINGER_BASE[side]
        j_list = [wrist] + list(range(base, base + 15))
        rest_j = np.zeros((16, 3), float)
        for idx in range(1, 16):
            p_global = SMPLX_PARENTS[j_list[idx]]
            p_local = j_list.index(p_global)
            offsets = np.einsum('tji,tj->ti', G_R[:, p_global], (j_cam[:, j_list[idx]] - j_cam[:, p_global]) / scale)
            rest_j[idx] = rest_j[p_local] + np.median(offsets, axis=0)
        self.rest_joints = rest_j
        forearm = np.median(np.einsum('tji,tj->ti', G_R[:, elbow], (j_cam[:, wrist] - j_cam[:, elbow]) / scale), axis=0)
        forearm /= max(np.linalg.norm(forearm), 1e-12)
        adj = [[] for _ in range(v_cam.shape[1])]
        for a, b, c in faces:
            adj[a].extend((b, c)); adj[b].extend((a, c)); adj[c].extend((a, b))
        seen = set(TIPS[side].values())
        q = deque(seen)
        for _ in range(30):
            nq = deque()
            while q:
                u = q.popleft()
                for w in adj[u]:
                    if w not in seen:
                        seen.add(w); nq.append(w)
            q = nq
        cand = np.array(sorted(seen), dtype=np.int64)
        sub_t = np.linspace(0, T - 1, min(T, 16)).round().astype(int)
        locals_med = np.zeros((len(cand), 16, 3), float)
        stds = np.zeros((len(cand), 16), float)
        for k in range(16):
            rel = np.einsum('tji,tvj->tvi', G_R[sub_t, j_list[k]],
                            (v_cam[sub_t][:, cand] - j_cam[sub_t, j_list[k]][:, None]) / scale)
            locals_med[:, k] = np.median(rel, axis=0) + rest_j[k]
            stds[:, k] = np.linalg.norm(rel.std(0), axis=-1)
        wrist_proj = locals_med[:, 0] @ forearm
        self.whole_vertices = cand[wrist_proj > -0.025]
        pure_mask = wrist_proj > -0.005
        self.vertices = cand[pure_mask]
        d_posed = np.linalg.norm(v_cam[sub_t[0], self.vertices][:, None] - j_cam[sub_t[0], j_list][None, :], axis=-1)
        k_init = d_posed.argmin(1)
        if T > 1 and stds[pure_mask].max() > 1e-4:
            k_best = stds[pure_mask].argmin(1)
            k_use = np.where(stds[pure_mask, k_best] + 1e-4 < stds[pure_mask, k_init], k_best, k_init)
        else:
            k_use = k_init
        self.rest_vertices = locals_med[pure_mask, k_use]
        self.tips = {d: int(np.flatnonzero(self.vertices == TIPS[side][d])[0]) for d in DIGITS}
        self.palm_normal = np.array([0., -1., 0.])
        seg = np.zeros(len(self.vertices), dtype=np.int64)
        best_d = np.linalg.norm(self.rest_vertices - rest_j[0], axis=-1) * 0.65
        for digit in DIGITS:
            mcp = rest_j[1 + digit_joint(digit, 0)]
            ab = mcp - rest_j[0]
            t = np.clip((self.rest_vertices - rest_j[0]) @ ab / max(ab @ ab, 1e-12), 0, 1)
            best_d = np.minimum(best_d, np.linalg.norm(self.rest_vertices - (rest_j[0] + t[:, None] * ab), axis=-1))
        for digit in DIGITS:
            ids = [1 + digit_joint(digit, k) for k in range(3)]
            pts = np.concatenate([rest_j[ids], self.rest_vertices[[self.tips[digit]]]])
            a, ab = pts[:-1], np.diff(pts, axis=0)
            t = np.einsum('vcj,cj->vc', self.rest_vertices[:, None] - a, ab) / np.maximum((ab * ab).sum(-1), 1e-12)
            gap = np.linalg.norm(self.rest_vertices[:, None] - (a + np.clip(t, 0, 1)[..., None] * ab), axis=-1)
            for k in range(3):
                closer = (gap[:, k] < best_d) & ((t[:, 0] >= -0.05) if k == 0 else True)
                seg[closer] = ids[k]
                best_d = np.minimum(best_d, gap[:, k])
        self.segment = seg
        remap = np.full(v_cam.shape[1], -1, dtype=np.int64)
        remap[self.vertices] = np.arange(len(self.vertices))
        rf = remap[faces]
        self.rest_faces = rf[(rf >= 0).all(1)]
        self.rest_normals = np.asarray(trimesh.Trimesh(self.rest_vertices, self.rest_faces, process=False).vertex_normals)


class ArchivedBody:
    """Read-only body wrapper backed by saved `motion.npz` buffers (`model = None`)."""

    def __init__(self, motion):
        required = ('vertices_camera', 'joints_camera', 'faces', 'rotvec', 'global_scale')
        missing = [k for k in required if k not in motion]
        if missing:
            raise ValueError(f'ArchivedBody requires saved motion buffers {missing}')
        self.model = None
        self.faces = np.asarray(motion['faces'], np.int64)
        self.n = len(motion['vertices_camera'])
        self.n_vertices = int(motion['vertices_camera'].shape[1])
        self.scale = float(motion['global_scale'])
        self.parents = list(SMPLX_PARENTS[:22])
        G_R = fk_rotations(motion['rotvec'])
        self.hands = {side: ArchivedHand(motion, side, G_R=G_R) for side in HANDS}


def load_body_or_archived(clip, motion, device='cuda'):
    """Prefer live SMPL-X `Body` when `clip.smplx_model` is readable; fall back to read-only `ArchivedBody` from
    saved `motion` buffers when the SMPL-X template file is unreachable."""
    try:
        return Body(clip, device)
    except FileNotFoundError:
        if motion is not None and all(k in motion for k in ('vertices_camera', 'joints_camera', 'faces', 'rotvec', 'global_scale')):
            return ArchivedBody(motion)
        raise
