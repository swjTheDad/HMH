"""Gravity-aligned static rest hypotheses from the compiled MuJoCo collision model."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class SupportPose:
    cost: float
    surface: str
    position: np.ndarray
    quaternion: np.ndarray


def _collision_vertices(m: mj.MjModel, d: mj.MjData, body: int) -> np.ndarray | None:
    arrays = []
    for i in np.flatnonzero(m.geom_bodyid == body):
        if not (m.geom_contype[i] or m.geom_conaffinity[i]):
            continue
        k = int(m.geom_dataid[i])
        if m.geom_type[i] != mj.mjtGeom.mjGEOM_MESH:
            return None
        start = int(m.mesh_vertadr[k])
        vertices = m.mesh_vert[start : start + int(m.mesh_vertnum[k])]
        arrays.append(vertices @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i])
    return np.vstack(arrays) if arrays else None


def _planes(m: mj.MjModel, d: mj.MjData, down: np.ndarray):
    for i in range(m.ngeom):
        if m.body_weldid[m.geom_bodyid[i]] != 0 or not (m.geom_contype[i] or m.geom_conaffinity[i]):
            continue
        frame, center = d.geom_xmat[i].reshape(3, 3), d.geom_xpos[i]
        if m.geom_type[i] == mj.mjtGeom.mjGEOM_PLANE and frame[:, 2] @ down < -0.5:
            yield i, center, frame[:, 2], None
        if m.geom_type[i] != mj.mjtGeom.mjGEOM_BOX:
            continue
        size = m.geom_size[i]
        for k, axis in enumerate(frame.T):
            dot = float(axis @ down)
            if abs(dot) < 0.5:
                continue
            n = -np.sign(dot) * axis
            yield i, center + size[k] * n, n, k


def _inside_face(triangle: np.ndarray, down: np.ndarray, height: float, normal: np.ndarray) -> bool:
    intersection = down * (-height / float(down @ normal))
    edges = np.roll(triangle, -1, axis=0) - triangle
    side = np.cross(edges, intersection - triangle) @ normal
    return float(np.min(side)) >= -1e-12 or float(np.max(side)) <= 1e-12


def _slide_inside(points: np.ndarray, tangent: np.ndarray, half_size: np.ndarray) -> np.ndarray | None:
    """Smallest in-plane shift placing a contact triangle inside a finite box face."""
    projected = points @ tangent
    if np.any(projected.min(0) > half_size) or np.any(projected.max(0) < -half_size):
        return None
    lo, hi = -half_size - projected.min(0), half_size - projected.max(0)
    return tangent @ np.clip(np.zeros(2), lo, hi) if np.all(lo <= hi) else None


def support_poses(
    m: mj.MjModel, d: mj.MjData, body: int, *, max_shift: float, max_angle: float
) -> list[SupportPose]:
    """Generate gravity-aligned resting pose seeds from finite support facets.

    Exact unmodified native contacts must still validate the returned candidates.
    """
    com = d.xipos[body].copy()
    pos = d.xpos[body].copy()
    ori = Rotation.from_quat(d.xquat[body], scalar_first=True)
    magnitude = float(np.linalg.norm(m.opt.gravity))
    if not magnitude:
        return []
    down = m.opt.gravity / magnitude
    points = _collision_vertices(m, d, body)
    if points is None:
        return []
    try:
        hull = ConvexHull(points - com)
    except QhullError:
        return []
    normals = hull.equations[:, :3]
    out: list[SupportPose] = []
    radius = float(np.linalg.norm(points - com, axis=1).max())
    for i, point, n, k in _planes(m, d, down):
        if abs(float((com - point) @ n)) > radius + max_shift + float(np.linalg.norm(pos - com)) * max_angle:
            continue
        candidates = np.flatnonzero(normals @ n <= -np.cos(max_angle))
        for j in candidates:
            axis = np.cross(normals[j], -n)
            a = float(np.linalg.norm(axis))
            angle = float(np.arcsin(np.clip(a, 0.0, 1.0)))
            rot = Rotation.from_rotvec(axis * (angle / a if a > 1e-12 else 1.0))
            height = float(-hull.equations[j, 3])
            shift = down * ((height - float((com - point) @ n)) / float(down @ n))
            triangle = rot.apply(hull.points[hull.simplices[j]])
            if not _inside_face(triangle, down, height, n):
                continue
            if k is not None:
                axes = np.arange(3) != k
                tangent = d.geom_xmat[i].reshape(3, 3)[:, axes]
                slide = _slide_inside(com + shift + triangle - point, tangent, m.geom_size[i, axes])
                if slide is None:
                    continue
                shift = shift + slide
            p = com + shift + rot.apply(pos - com)
            dp = float(np.linalg.norm(p - pos))
            if dp > max_shift or float(np.linalg.norm(shift)) > max_shift:
                continue
            q = (rot * ori).as_quat(scalar_first=True)
            cost = (dp / max_shift) ** 2 + (angle / max_angle) ** 2
            out.append(SupportPose(float(cost), m.geom(i).name, p, q))
    return sorted(out, key=lambda row: row.cost)
