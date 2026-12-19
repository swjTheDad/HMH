"""A source-reviewed unsupported grasp can propose a bounded new rigid trajectory."""
import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix


def active_spans(n, states, priors, grasp, kinematics=None):
    from ..workflow.object_environment import reviewed_grasp_support
    if kinematics is not None and kinematics.is_constrained:
        allowed = np.ones(n, dtype=bool)
    else:
        allowed, _ = reviewed_grasp_support(states, n)
    def set_intervals(mask, intervals, value):
        for a, b in intervals:
            if type(a) is not int or type(b) is not int or not 0 <= a <= b < n:
                raise ValueError('Bad unsupported grasp or support interval')
            mask[a:b + 1] = value
    set_intervals(allowed, states.get('static_intervals', []), False)
    if not (kinematics is not None and kinematics.is_constrained):
        for row in priors.get('relations', []):
            if row['kind'] == 'patch' or (row['kind'] == 'gap' and row.get('maximum') is not None):
                set_intervals(allowed, row['intervals'], False)
    allowed &= np.asarray(grasp, bool)
    cuts = set(states.get('cuts', []))
    spans = []
    for f in np.flatnonzero(allowed):
        if spans and f == spans[-1][1] + 1 and f not in cuts:
            spans[-1][1] = int(f)
        else:
            spans.append([int(f), int(f)])
    return spans


class HeldPose:
    def __init__(self, clip, spans, scale, depth_cm, angle_deg, device):
        from . import units
        if min(depth_cm, angle_deg, scale) <= 0:
            raise ValueError('Pose prior scales must be positive')
        self.spans = spans
        self.depth_unit, self.angle_unit = scale * depth_cm / 100, np.deg2rad(angle_deg)
        self.T = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
        self.base = self.T(clip.object_pose)
        vertices = np.asarray(clip.object_vertices)
        self.center = self.T((vertices.max(0) + vertices.min(0)) / 2)
        self.kinematics = getattr(clip, 'kinematics', None)
        self.constrained = self.kinematics is not None and self.kinematics.is_constrained
        self.indices = []
        start = 0
        for a, b in spans:
            n = b - a + 1
            item = units.knots(n, clip)
            basis = self.T(item[1]) if item is not None else None
            count = n if basis is None else basis.shape[1]
            self.indices.append((a, b, slice(start, start + count), basis))
            start += count
        if self.constrained:
            world_init = np.asarray(clip.c2w, float) @ np.asarray(clip.object_pose, float)
            self.q0 = self.T(self.kinematics.q_from_poses(world_init, unwrap=True, clamp=False))
            self.w2c = self.T(np.linalg.inv(np.asarray(clip.c2w, float)))
            self.q_unit = float(self.angle_unit if self.kinematics.dof_type == 'hinge' else self.depth_unit)
            self.d_q = self.T(np.zeros((start, 1))).requires_grad_()
            self.d_obj_z = None
            self.d_obj_rot = None
        else:
            self.d_q = None
            self.d_obj_z = self.T(np.zeros((start, 1))).requires_grad_()
            self.d_obj_rot = self.T(np.zeros((start, 3))).requires_grad_()
        angles = np.arange(8) * np.pi / 4
        dirs = np.stack((np.cos(angles), np.sin(angles)), 1)
        self.directions = self.T(dirs)
        self.K = self.T(clip.K)
        self.observations = []
        import cv2
        for a, b in spans:
            for f in range(a, b + 1):
                mask = np.asarray(clip.object_mask[f], np.uint8)
                h, w = mask.shape
                y, x = np.nonzero(mask)
                if not len(x):
                    continue
                # Ignore silhouette extrema whose neighbour is the person or the edge of the image.
                uv = np.stack((x, y), 1)
                edge = uv[np.argmax(uv @ dirs.T, axis=0)]
                person = cv2.dilate(np.asarray(clip.people[f], np.uint8), np.ones((3, 3), np.uint8))
                safe = ((edge > 0) & (edge < [w-1, h-1])).all(1) & ~person[edge[:,1], edge[:,0]].astype(bool)
                if not safe.any():
                    continue
                pose = clip.object_pose[f]
                xyz = vertices @ pose[:3,:3].T + pose[:3,3]
                projected = xyz @ np.asarray(clip.K[f]).T
                valid = xyz[:,2] > 0
                if not valid.any():
                    continue
                projected = projected[valid,:2] / projected[valid,2:]
                for j in np.flatnonzero(safe):
                    i = np.flatnonzero(valid)[np.argmax(projected @ dirs[j])]
                    self.observations.append((f, i, j, edge[j] @ dirs[j]))
        if self.observations:
            frame, vertex, direction, target = np.array(self.observations).T
            self.obs = (frame.astype(int), self.T(vertices[vertex.astype(int)]), self.directions[direction.astype(int)], self.T(target))
        else:
            self.obs = None

    def parameters(self):
        return (self.d_q,) if self.constrained else (self.d_obj_z, self.d_obj_rot)

    def state(self):
        if self.constrained:
            dq = self.base.new_zeros((len(self.base), 1))
            for a, b, section, basis in self.indices:
                dq[a:b+1] = self.d_q[section] if basis is None else basis @ self.d_q[section]
            q = self.q0 + dq[:, 0] * self.q_unit
            if self.kinematics.q_range is not None:
                q = q.clamp(min=float(self.kinematics.q_range[0]), max=float(self.kinematics.q_range[1]))
            return self.kinematics.poses_from_q_torch(q, self.w2c)
        ctrl = torch.cat((self.d_obj_z, self.d_obj_rot), 1)
        residual = self.base.new_zeros((len(self.base), 4))
        for a, b, section, basis in self.indices:
            residual[a:b+1] = ctrl[section] if basis is None else basis @ ctrl[section]
        base_R, base_t = self.base[:,:3,:3], self.base[:,:3,3]
        offset = base_R @ self.center
        ray = torch.nn.functional.normalize(base_t + offset, dim=1)
        delta = axis_angle_to_matrix(residual[:,1:] * self.angle_unit)
        return delta @ base_R, base_t + (offset - (delta @ offset[...,None])[...,0]) + ray * residual[:,:1] * self.depth_unit

    def terms(self, R, t, pixel_sigma):
        ctrl = self.d_q if self.constrained else torch.cat((self.d_obj_z, self.d_obj_rot), 1)
        prior = ctrl.square().mean()
        for _, _, section, _ in self.indices:
            v = ctrl[section]
            if len(v) > 1:
                prior = prior + torch.diff(v, dim=0).square().sum() / ctrl.numel()
        if self.obs is None:
            return prior, prior.new_zeros(())
        f, local, direction, target = self.obs
        xyz = (R[f] @ local[...,None])[...,0] + t[f]
        uvw = (self.K[f] @ xyz[...,None])[...,0]
        edge = ((uvw[:,:2] / uvw[:,2:].clamp(min=1e-6)) * direction).sum(1)
        return prior, torch.nn.functional.smooth_l1_loss((edge-target)/pixel_sigma, torch.zeros_like(edge))

    def candidate(self, parent):
        R, t = self.state()
        pose = np.array(parent, copy=True)
        for a, b in self.spans:
            pose[a:b+1,:3,:3] = R[a:b+1].detach().cpu().numpy()
            pose[a:b+1,:3,3] = t[a:b+1].detach().cpu().numpy()
        return pose
