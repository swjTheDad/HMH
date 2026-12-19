"""Conservative contact constraints for paths whose closest-point normal changes side."""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from human2robot.trajopt.schedule import intervals


@dataclass(frozen=True)
class Plane:
    """Signed center-to-face distance minus sphere radius bounds box separation from below."""

    normal: np.ndarray
    offset: float

    def distance(self, p: np.ndarray) -> float:
        return float(p @ self.normal - self.offset)


def swing_face(points: np.ndarray, radius: float, center: np.ndarray, rotation: np.ndarray, half: np.ndarray) -> Plane | None:
    """Find a face shared by both stance endpoints when a sole sphere crossed a finite box.

    A shortest exit at a single frame can point to the wrong side of a thin obstacle
    (such as a chair leg). Crossing the box mid-plane inside the finite face and
    returning to the starting side identifies a single consistent separating plane
    across the swing interval.
    """
    xyz = (points - center) @ rotation
    candidates = []
    for axis in range(3):
        side = np.sign(xyz[0, axis])
        if side == 0.0:
            continue
        coordinate = side * xyz[:, axis]
        extent = half[axis] + radius
        if min(coordinate[0], coordinate[-1]) < extent or coordinate.min() >= 0.0:
            continue
        transitions = np.flatnonzero((coordinate[1:] < 0.0) != (coordinate[:-1] < 0.0))
        if not len(transitions):
            continue
        u = coordinate[transitions] / (coordinate[transitions] - coordinate[transitions + 1])
        crossings = xyz[transitions] + u[:, None] * (xyz[transitions + 1] - xyz[transitions])
        outside = np.maximum(0.0, np.abs(crossings) - half)
        if not np.any(np.linalg.norm(outside, axis=1) < radius):
            continue
        normal = side * rotation[:, axis]
        cost = float(np.linalg.norm(np.maximum(0.0, extent - coordinate)))
        candidates.append((cost, Plane(normal, float(center @ normal + extent))))
    return min(candidates, key=lambda p: p[0])[1] if candidates else None


def swing_planes(model, data, world, soles, position, rotation, stance) -> list[dict[tuple[int, int], Plane]]:
    """Build per-frame separating planes keyed by ``(sole_sphere_geom, static_box_geom)``."""
    boxes = np.flatnonzero(
        ~world.robot_geom
        & ~world.object_geom
        & (model.body_weldid[model.geom_bodyid] == 0)
        & (model.geom_type == mujoco.mjtGeom.mjGEOM_BOX)
        & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
    )
    windows: list[dict[tuple[int, int], Plane]] = [{} for _ in range(len(stance))]
    for side, ids in enumerate(soles):
        for i, j in intervals(~stance[:, side]):
            if not i or j == len(stance):
                continue
            span = slice(i - 1, j + 1)
            for sphere in ids:
                path = position[span, side] + rotation[span, side] @ model.geom_pos[sphere]
                for box in boxes:
                    if not (
                        (model.geom_contype[sphere] & model.geom_conaffinity[box])
                        or (model.geom_contype[box] & model.geom_conaffinity[sphere])
                    ):
                        continue
                    face = swing_face(
                        path,
                        float(model.geom_size[sphere, 0]),
                        data.geom_xpos[box],
                        data.geom_xmat[box].reshape(3, 3),
                        model.geom_size[box],
                    )
                    if face is not None:
                        for row in windows[i:j]:
                            row[int(sphere), int(box)] = face
    return windows


def apply_planes(witnesses: dict, planes: dict[tuple[int, int], Plane], data) -> None:
    """Replace ambiguous box-sphere witnesses with consistent swing separating planes."""
    for (sphere, obstacle), face in planes.items():
        p = data.geom_xpos[sphere].copy()
        witnesses.pop((obstacle, sphere), None)
        witnesses[sphere, obstacle] = (face.distance(p), p, -face.normal)


def _translation(model, data, pairs: list, budget: float) -> np.ndarray | None:
    """Find a minimal planar translation clearing every blocked sample in one stance interval."""
    pairs.sort(key=lambda p: p[0])
    if not pairs or pairs[0][0] >= 0.0:
        return None
    guard = 0.0004
    minimum = -pairs[0][0] + guard
    if minimum > budget:
        return None
    angles = np.arange(40) * (np.pi / 20.0)
    directions = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    for distance in np.linspace(minimum, budget, 1 + int(np.ceil((budget - minimum) / 0.005))):
        for delta in directions * distance:
            feasible = True
            for gap, sphere, other, center, pos, rot, required in pairs:
                if gap >= distance + guard:
                    break
                data.geom_xpos[other] = pos
                data.geom_xmat[other] = rot
                data.geom_xpos[sphere] = center
                data.geom_xpos[sphere, :2] += delta
                if mujoco.mj_geomDistance(model, data, other, sphere, required + 0.001, None) < required + guard:
                    feasible = False
                    break
            if feasible:
                return delta
    return None


def clear_stances(model, world, poses, stance, soles, position, rotation, budget: float):
    """Replan a pinned stance foothold when the swept object or static furniture blocks it."""
    from human2robot.scene.proximity import nearby_pairs

    data = mujoco.MjData(model)
    corrected, changes = position.copy(), []
    obstacles = np.flatnonzero(
        world.object_geom
        | (
            ~world.robot_geom
            & ~world.plane_geom
            & (model.body_weldid[model.geom_bodyid] == 0)
            & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
        )
    )
    for side, ids in enumerate(soles):
        for a, b in intervals(stance[:, side]):
            points = model.geom_pos[ids] @ rotation[a, side].T + position[a, side]
            pairs = []
            for t in range(a, b):
                data.qpos[:] = poses[t]
                mujoco.mj_kinematics(model, data)
                data.geom_xpos[ids] = points
                search = budget + world.config.detection_m
                for i, j in nearby_pairs(model, data, ids, obstacles, search):
                    required = world.required_distance(i, j, world.phase[t])
                    if required is None or required <= 0.0:
                        continue
                    gap = mujoco.mj_geomDistance(model, data, j, i, search, None) - required
                    if gap < budget + 0.001:
                        pairs.append(
                            (
                                float(gap),
                                int(i),
                                int(j),
                                data.geom_xpos[i].copy(),
                                data.geom_xpos[j].copy(),
                                data.geom_xmat[j].copy(),
                                float(required),
                            )
                        )
            shift = _translation(model, data, pairs, budget)
            if shift is not None:
                corrected[a:b, side, :2] += shift
                changes.append(
                    {
                        "foot": int(side),
                        "start": int(a),
                        "stop": int(b),
                        "shift_m": shift.tolist(),
                        "initial_deficit_m": float(-pairs[0][0]),
                    }
                )
    return corrected, changes
