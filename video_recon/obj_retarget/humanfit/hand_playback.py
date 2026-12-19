"""SMPL-X joint/skin playback with conservative object-relative speed bounds.

Local joints and the world root/object rotations follow shortest SO(3) arcs;
world translations, expression and the reference head centre are linear. Tips
use the receiving body's complete pose correctives and linear blend skinning.
The speed bounds include every ancestor, skinning influence and corrective.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .body import DIGITS, FINGER_BASE, ROTVEC_BASE, TIPS, WRISTS


def _array(value):
    return value.detach().cpu().numpy().astype(float)


def _arcs(matrices):
    if len(matrices) < 2:
        return np.zeros((0,) + matrices.shape[1:-2] + (3,))
    return Rotation.from_matrix((matrices[:-1].swapaxes(-1, -2) @ matrices[1:]).reshape(-1, 3, 3)).as_rotvec().reshape(
        (len(matrices) - 1,) + matrices.shape[1:-2] + (3,))


class BodyPlayback:
    """Evaluate the declared exported-motion playback, without fitting a pose.

    ``at(edges, fractions)`` returns the hand's 21 object-frame joints. ``speed``
    bounds their displacement per unit interval fraction, throughout each edge.
    World root and object transforms are formed before interpolation: camera
    motion is common to the person and object and must not be interpolated twice.
    """
    interpolation = 'smplx_slerp_world_se3'

    def __init__(self, body, motion, object_pose, c2w, side):
        model = body.model
        rv = np.asarray(motion['rotvec'], float)
        self.n, self.side = len(rv), side
        self.scale = float(motion['global_scale'])
        self.parents = np.asarray(model.parents.cpu(), int)
        count = len(self.parents)
        self.local = np.broadcast_to(np.eye(3), (self.n, count, 3, 3)).copy()
        self.local[:, 1:22] = Rotation.from_rotvec(rv[:, 1:22].reshape(-1, 3)).as_matrix().reshape(self.n, 21, 3, 3)
        self.local[:, 22] = Rotation.from_rotvec(rv[:, 52]).as_matrix()
        for sd in ('left', 'right'):
            a, b = FINGER_BASE[sd], ROTVEC_BASE[sd]
            self.local[:, a:a + 15] = Rotation.from_rotvec(rv[:, b:b + 15].reshape(-1, 3)).as_matrix().reshape(self.n, 15, 3, 3)
        c2w, object_pose = np.asarray(c2w, float), np.asarray(object_pose, float)
        self.c2w = c2w
        self.root = c2w[:, :3, :3] @ Rotation.from_rotvec(rv[:, 0]).as_matrix()
        self.head = np.einsum('nij,nj->ni', c2w[:, :3, :3], motion['camera_root_translation']) + c2w[:, :3, 3]
        self.object = c2w @ object_pose
        self.centre = np.asarray(motion['reference_head_center_local'], float).reshape(self.n, 3)
        self.expression = np.asarray(motion['expression'], float)
        beta = np.asarray(motion['shape'], float)
        if not np.allclose(beta, beta[:1], rtol=0, atol=1e-7):
            raise ValueError('playback requires the exported fixed body shape')
        shape = _array(model.v_template) + np.einsum('vck,k->vc', _array(model.shapedirs), beta[0])
        expr = _array(model.expr_dirs)[:, :, :self.expression.shape[1]]
        regressor = _array(model.J_regressor)
        self.joint_base = regressor @ shape
        self.joint_expr = np.einsum('jv,vce->jce', regressor, expr)
        tips = [TIPS[side][d] for d in DIGITS]
        self.tip_base, self.tip_expr = shape[tips], expr[tips]
        self.weights = _array(model.lbs_weights)[tips]
        posedirs = _array(model.posedirs).reshape((count - 1, 9, -1, 3))
        self.correctives = posedirs[:, :, tips]
        self.jids = [WRISTS[side]] + list(range(FINGER_BASE[side], FINGER_BASE[side] + 15))
        self.local_arc, self.root_arc, self.object_arc = _arcs(self.local), _arcs(self.root), _arcs(self.object[:, :3, :3])
        self.speed = self._speed_bound()

    def _sample(self, edges, fractions):
        e, t = np.asarray(edges, int), np.asarray(fractions, float)
        last = np.minimum(e + 1, self.n - 1)
        # An isolated/final frame has no outgoing arc.
        arc_ids = np.minimum(e, max(self.n - 2, 0))
        def turns(base, arc):
            delta = arc[arc_ids] * t.reshape((-1,) + (1,) * (arc.ndim - 1)) if len(arc) else np.zeros(base[e].shape[:-2] + (3,))
            q = Rotation.from_rotvec(delta.reshape(-1, 3)).as_matrix().reshape(base[e].shape)
            return base[e] @ q
        def linear(value):
            u = t.reshape((-1,) + (1,) * (value.ndim - 1))
            return value[e] * (1 - u) + value[last] * u
        local = turns(self.local, self.local_arc)
        root = turns(self.root, self.root_arc)
        obj_R = turns(self.object[:, :3, :3], self.object_arc)
        expr = linear(self.expression)
        rest = self.joint_base[None] + np.einsum('ne,jce->njc', expr, self.joint_expr)
        joints = np.empty_like(rest)
        global_R = np.empty_like(local)
        global_R[:, 0] = root
        joints[:, 0] = linear(self.head) + self.scale * np.einsum('nij,nj->ni', root, rest[:, 0] - linear(self.centre))
        for j in range(1, len(self.parents)):
            p = self.parents[j]
            global_R[:, j] = global_R[:, p] @ local[:, j]
            joints[:, j] = joints[:, p] + self.scale * np.einsum('nij,nj->ni', global_R[:, p], rest[:, j] - rest[:, p])
        posed = self.tip_base[None] + np.einsum('ne,vce->nvc', expr, self.tip_expr)
        features = (local[:, 1:] - np.eye(3)).reshape(len(e), -1, 9)
        posed += np.einsum('njk,jkvc->nvc', features, self.correctives)
        offset = posed[:, :, None] - rest[:, None]
        tips = (self.weights[None, :, :, None] *
                (self.scale * np.einsum('njab,nvjb->nvja', global_R, offset) + joints[:, None])).sum(2)
        world = np.concatenate([joints[:, self.jids], tips], 1)
        obj_t = linear(self.object[:, :3, 3])
        return np.einsum('nji,nvj->nvi', obj_R, world - obj_t[:, None]), world, posed, rest

    def at(self, edges, fractions):
        """Evaluate unique edge/time queries together; callers may repeat bones."""
        query = np.column_stack([edges, fractions])
        unique, inverse = np.unique(query, axis=0, return_inverse=True)
        return self._sample(unique[:, 0].astype(int), unique[:, 1])[0][inverse]

    def at_torch(self, edges, fractions, rotvec):
        """The same FK/LBS path with gradients to local rotation variables.

        Translation, shape and expression remain the declared playback inputs.
        This lets a local solver act on a located continuous-path witness.
        """
        import torch
        from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=rotvec.dtype, device=rotvec.device)
        e = np.asarray(edges, int); last = np.minimum(e + 1, self.n - 1)
        t = T(fractions)
        def linear(value):
            u = t.reshape((-1,) + (1,) * (value.ndim - 1))
            return T(value[e]) * (1 - u) + T(value[last]) * u
        def interpolate(a, b):
            delta = matrix_to_axis_angle(a.transpose(-1, -2) @ b)
            u = t.reshape((-1,) + (1,) * (delta.ndim - 1))
            return a @ axis_angle_to_matrix(delta * u)
        lo, hi = axis_angle_to_matrix(rotvec[e]), axis_angle_to_matrix(rotvec[last])
        joint_rows = [None] + list(range(1, 22)) + [52, None, None] + list(range(22, 52))
        identity = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device).expand(len(e), 3, 3)
        local = torch.stack([identity if j is None else interpolate(lo[:, j], hi[:, j]) for j in joint_rows], 1)
        root = interpolate(T(self.c2w[e, :3, :3]) @ lo[:, 0], T(self.c2w[last, :3, :3]) @ hi[:, 0])
        rest = T(self.joint_base)[None] + torch.einsum('ne,jce->njc', linear(self.expression), T(self.joint_expr))
        rotations = [root]
        joints = [linear(self.head) + self.scale * (root @ (rest[:, 0] - linear(self.centre))[..., None])[..., 0]]
        for j in range(1, len(self.parents)):
            p = self.parents[j]
            rotations.append(rotations[p] @ local[:, j])
            joints.append(joints[p] + self.scale * (rotations[p] @ (rest[:, j] - rest[:, p])[..., None])[..., 0])
        rotations, joints = torch.stack(rotations, 1), torch.stack(joints, 1)
        posed = T(self.tip_base)[None] + torch.einsum('ne,vce->nvc', linear(self.expression), T(self.tip_expr))
        features = (local[:, 1:] - identity[:, None]).reshape(len(e), -1, 9)
        posed = posed + torch.einsum('njk,jkvc->nvc', features, T(self.correctives))
        tips = (T(self.weights)[None, :, :, None] *
                (self.scale * torch.einsum('njab,nvjb->nvja', rotations, posed[:, :, None] - rest[:, None]) + joints[:, None])).sum(2)
        world = torch.cat([joints[:, self.jids], tips], 1)
        # Object motion is fixed during repair, so its interpolation is constant.
        obj = self.object
        arc = self.object_arc[np.minimum(e, max(self.n - 2, 0))] if self.n > 1 else np.zeros((len(e), 3))
        obj_R = obj[e, :3, :3] @ Rotation.from_rotvec(arc * np.asarray(fractions)[:, None]).as_matrix()
        return torch.einsum('nji,nvj->nvi', T(obj_R), world - linear(obj[:, :3, 3])[:, None])

    def _speed_bound(self):
        if self.n < 2:
            return np.zeros((0, 21))
        theta = np.linalg.norm(self.local_arc, axis=-1)
        omega = np.zeros_like(theta)
        omega[:, 0] = np.linalg.norm(self.root_arc, axis=-1)
        expr = np.diff(self.expression, axis=0)
        drest = np.einsum('ne,jce->njc', expr, self.joint_expr)
        rest = self.joint_base[None] + np.einsum('ne,jce->njc', self.expression, self.joint_expr)
        centre = rest[:, 0] - self.centre
        head_speed = np.linalg.norm(np.diff(self.head, axis=0), axis=-1)
        speed = np.zeros_like(theta)
        speed[:, 0] = head_speed + self.scale * (
            np.linalg.norm(np.diff(centre, axis=0), axis=-1) + omega[:, 0] *
            np.maximum(np.linalg.norm(centre[:-1], axis=-1), np.linalg.norm(centre[1:], axis=-1)))
        for j in range(1, len(self.parents)):
            p = self.parents[j]
            omega[:, j] = omega[:, p] + theta[:, j]
            offset = rest[:, j] - rest[:, p]
            radius = np.maximum(np.linalg.norm(offset[:-1], axis=-1), np.linalg.norm(offset[1:], axis=-1))
            speed[:, j] = speed[:, p] + self.scale * (np.linalg.norm(drest[:, j] - drest[:, p], axis=-1) + omega[:, p] * radius)
        # ||dR/dt||_F = sqrt(2) theta. Frobenius norms of the
        # corrective linear maps upper-bound their operator norms.
        coefficient = np.linalg.norm(self.correctives, axis=(1, 3))
        posed_speed = np.linalg.norm(np.einsum('ne,vce->nvc', expr, self.tip_expr), axis=-1)
        posed_speed += np.sqrt(2.) * np.einsum('nj,jv->nv', theta[:, 1:], coefficient)
        _, world, posed, mid_rest = self._sample(np.arange(self.n - 1), np.full(self.n - 1, .5))
        drest_norm = np.linalg.norm(drest, axis=-1)
        radius = np.linalg.norm(posed[:, :, None] - mid_rest[:, None], axis=-1)
        radius += .5 * (posed_speed[:, :, None] + drest_norm[:, None])
        tip_speed = (self.weights[None] * (speed[:, None] + self.scale *
                     (omega[:, None] * radius + posed_speed[:, :, None] + drest_norm[:, None]))).sum(2)
        world_speed = np.concatenate([speed[:, self.jids], tip_speed], axis=1)
        object_speed = np.linalg.norm(np.diff(self.object[:, :3, 3], axis=0), axis=-1)
        middle = (self.object[:-1, :3, 3] + self.object[1:, :3, 3]) / 2
        radius = np.linalg.norm(world - middle[:, None], axis=-1) + .5 * (world_speed + object_speed[:, None])
        return world_speed + object_speed[:, None] + np.linalg.norm(self.object_arc, axis=-1)[:, None] * radius


def from_result(clip, body, result, side):
    """Build the exported playback for a solver result, before writing its NPZ."""
    motion = dict(rotvec=result['rotvec'], global_scale=body.scale * float(result['size']),
                  shape=np.repeat(np.asarray(clip.betas)[None], clip.n, axis=0), expression=clip.expression,
                  camera_root_translation=result['translation'], reference_head_center_local=body.center.cpu().numpy())
    return BodyPlayback(body, motion, clip.object_pose, clip.c2w, side)


FRAME_ARRAYS = ('local', 'c2w', 'root', 'head', 'object', 'centre', 'expression')     # one row per frame
EDGE_ARRAYS = ('local_arc', 'root_arc', 'object_arc', 'speed')                        # one row per edge (f, f + 1)


def window(playback, first, last):
    """The same playback on frames first..last only. Every frame's pose and every edge's arcs and speed bound are
    computed from that frame or edge alone, so at() and speed of the window are the whole clip's on its frames and
    edges: a path certified on the window is the whole clip's there (hand_path.around)."""
    import copy
    out = copy.copy(playback)
    out.n = last - first + 1
    for name in FRAME_ARRAYS:
        setattr(out, name, getattr(playback, name)[first:last + 1])
    for name in EDGE_ARRAYS:
        setattr(out, name, getattr(playback, name)[first:last])
    return out
