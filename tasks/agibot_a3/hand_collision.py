"""Native hand self-distance derivatives with vendor collision filtering."""

import itertools

import mujoco
import numpy as np

from tasks.shared_trajectory.collision import ConvexOracle


class HandSelfCollision:
    def __init__(self, model, native_model):
        self.model = model
        geoms = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
        excluded = set(map(int, model.exclude_signature))
        native_excluded = {
            frozenset((native_model.body(int(s) >> 16).name, native_model.body(int(s) & 65535).name))
            for s in native_model.exclude_signature
        }
        self.pairs = []
        for a, b in itertools.combinations(geoms, 2):
            ba, bb = int(model.geom_bodyid[a]), int(model.geom_bodyid[b])
            wa, wb = int(model.body_weldid[ba]), int(model.body_weldid[bb])
            if (
                wa == wb
                or int(model.body_weldid[model.body_parentid[wa]]) == wb
                or int(model.body_weldid[model.body_parentid[wb]]) == wa
            ):
                continue
            if (min(ba, bb) << 16) + max(ba, bb) in excluded:
                continue
            if frozenset((model.body(ba).name, model.body(bb).name)) in native_excluded:
                continue
            if not (
                (model.geom_contype[a] & model.geom_conaffinity[b])
                or (model.geom_contype[b] & model.geom_conaffinity[a])
            ):
                continue
            self.pairs.append((int(a), int(b)))
        self.oracle = ConvexOracle(model, self.pairs)

    def depths(self, hand):
        model, data = self.model, hand.data
        self.oracle.update(data)
        rotation = data.geom_xmat.reshape(-1, 3, 3)
        centers = data.geom_xpos + np.einsum("gij,gj->gi", rotation, model.geom_aabb[:, :3])
        radius = np.einsum("gij,gj->gi", abs(rotation), model.geom_aabb[:, 3:])
        depth = np.zeros(len(self.pairs))
        jac = np.zeros((len(self.pairs), hand.mapping.shape[1]))
        for row, (a, b) in enumerate(self.pairs):
            if np.any(abs(centers[a] - centers[b]) > radius[a] + radius[b]):
                continue
            distance, points = self.oracle.distance(a, b)
            if distance >= -1e-9:
                continue
            direction = points[:3] - points[3:]
            norm = np.linalg.norm(direction)
            if norm < 1e-10:
                depth[row] = -distance
                jac[row] = self._difference(hand, a, b)
                continue
            normal = -direction / norm
            ja, jb = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            mujoco.mj_jac(model, data, ja, None, points[:3], int(model.geom_bodyid[a]))
            mujoco.mj_jac(model, data, jb, None, points[3:], int(model.geom_bodyid[b]))
            depth[row] = -distance
            jac[row] = -normal @ (ja - jb) @ hand.mapping
        return depth, jac

    def _difference(self, hand, a, b):
        """Same-oracle derivative at a degenerate convex witness."""
        model, data = self.model, hand.data
        original = data.qpos.copy()
        derivative = np.zeros(hand.mapping.shape[1])
        try:
            for k in range(6, len(derivative)):
                values = []
                for sign in (-1, 1):
                    data.qpos[:] = original
                    mujoco.mj_integratePos(model, data.qpos, hand.mapping[:, k], sign * 1e-5)
                    mujoco.mj_kinematics(model, data)
                    self.oracle.update(data, (a, b))
                    values.append(self.oracle.distance(a, b)[0])
                derivative[k] = -(values[1] - values[0]) / 2e-5
        finally:
            data.qpos[:] = original
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            self.oracle.update(data)
        return derivative
