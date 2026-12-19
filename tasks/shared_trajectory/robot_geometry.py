"""Robot morphology supplied by adapters, with the original G1 default."""

from dataclasses import dataclass

import mujoco
import numpy as np

from human2robot.retarget.omni.kinematics import (
    G1_SOLE_LOCAL_POINTS,
    G1_SOLE_RADIUS_M,
    center_of_mass_and_jacobian,
    support_margin,
    support_polygon,
)


@dataclass(frozen=True)
class Sole:
    points: np.ndarray
    radii: np.ndarray
    support_points: np.ndarray

    @property
    def ankle_height(self):
        return float(np.max(self.radii - self.points[:, 2]))

    @property
    def width(self):
        return float(np.max(self.points[:, 1] + self.radii) - np.min(self.points[:, 1] - self.radii))


def sole(backend, side):
    if hasattr(backend, "sole_geometry"):
        return backend.sole_geometry[side]
    return Sole(
        G1_SOLE_LOCAL_POINTS, np.full(len(G1_SOLE_LOCAL_POINTS), G1_SOLE_RADIUS_M), G1_SOLE_LOCAL_POINTS
    )


def sole_points_and_jacobians(backend, side):
    model, data = backend.model, backend.data
    bid = backend.foot_body_ids[side]
    rotation = data.xmat[bid].reshape(3, 3)
    points = data.xpos[bid] + sole(backend, side).points @ rotation.T
    jac = []
    for point in points:
        jp = np.zeros((3, model.nv))
        mujoco.mj_jac(model, data, jp, None, point, bid)
        jac.append(jp[:, backend.dofs])
    return points, np.asarray(jac)


def support_state(backend, contacts):
    center, jac = center_of_mass_and_jacobian(backend.model, backend.data, backend.robot_bodies, backend.dofs)
    points = []
    for side in ("left", "right"):
        if contacts[side]:
            bid = backend.foot_body_ids[side]
            rotation = backend.data.xmat[bid].reshape(3, 3)
            points.extend(backend.data.xpos[bid] + sole(backend, side).support_points @ rotation.T)
    polygon = support_polygon(np.asarray(points)[:, :2]) if points else np.zeros((0, 2))
    return center, jac, polygon, support_margin(center[:2], polygon)


def joint_speed_limit(backend, name, fallback):
    return min(fallback, getattr(backend, "joint_velocity_limits", {}).get(name, fallback))
