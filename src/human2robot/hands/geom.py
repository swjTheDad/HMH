"""Geometry primitives shared by the solver and the quality gate."""

from __future__ import annotations

import numpy as np
import trimesh

# qpos = [tx, ty, tz, rx, ry, rz, q0..q11]  (6 wrist + 12 finger joints)
WRIST_XYZ = slice(0, 3)
WRIST_ROT = slice(3, 6)
WRIST = slice(0, 6)
JOINTS = slice(6, 18)


def sample_points(points: np.ndarray, max_points: int) -> np.ndarray:
    """Deterministic down-sample via evenly-spaced indices."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) <= max_points:
        return points
    idx = np.linspace(0, len(points) - 1, max_points, dtype=np.int64)
    return points[idx]


def signed_inside_depths(points: np.ndarray, obj_mesh: trimesh.Trimesh) -> np.ndarray:
    """Signed inside depth (m) at each query point via nearest-face normal.

    Positive = that distance inside the surface. Only meaningful for watertight
    meshes (the caller is responsible for gating on that).
    """
    if len(points) == 0:
        return np.zeros(0, dtype=np.float64)
    closest, _, tri_idx = trimesh.proximity.closest_point(obj_mesh, points)
    depths = np.zeros(len(points), dtype=np.float64)
    valid = tri_idx >= 0
    if not np.any(valid):
        return depths
    normals = np.asarray(obj_mesh.face_normals[tri_idx[valid]], dtype=np.float64)
    offset = points[valid] - closest[valid]
    depths[valid] = -np.sum(offset * normals, axis=1)
    return depths


def signed_union_inside_depths(
    points: np.ndarray,
    meshes: tuple[trimesh.Trimesh, ...],
) -> np.ndarray:
    """Positive depth inside any watertight part, with an AABB broad phase."""

    points = np.asarray(points, dtype=np.float64)
    depths = np.zeros(len(points), dtype=np.float64)
    for mesh in meshes:
        bounds = np.asarray(mesh.bounds, dtype=np.float64)
        candidate = np.all(points >= bounds[0], axis=1) & np.all(points <= bounds[1], axis=1)
        if not np.any(candidate):
            continue
        candidate_points = points[candidate]
        if mesh.is_convex:
            normals = np.asarray(mesh.face_normals, dtype=np.float64)
            face_points = np.asarray(mesh.triangles[:, 0], dtype=np.float64)
            plane_offsets = np.einsum("ij,ij->i", normals, face_points)
            signed_planes = candidate_points @ normals.T - plane_offsets[None, :]
            max_plane = signed_planes.max(axis=1)
            part_depths = np.where(max_plane <= 1.0e-9, -max_plane, 0.0)
        else:
            part_depths = np.maximum(signed_inside_depths(candidate_points, mesh), 0.0)
        depths[candidate] = np.maximum(depths[candidate], part_depths)
    return depths


def deepest_convex_union_penetration(
    points: np.ndarray,
    meshes: tuple[trimesh.Trimesh, ...],
) -> tuple[float, np.ndarray]:
    """Return the deepest inside depth and its outward convex-face normal."""

    points = np.asarray(points, dtype=np.float64)
    best_depth = 0.0
    best_normal = np.zeros(3, dtype=np.float64)
    for mesh in meshes:
        bounds = np.asarray(mesh.bounds, dtype=np.float64)
        candidate_mask = np.all(points >= bounds[0], axis=1) & np.all(points <= bounds[1], axis=1)
        if not np.any(candidate_mask):
            continue
        candidate_points = points[candidate_mask]
        if not mesh.is_convex:
            closest, _, triangle_index = trimesh.proximity.closest_point(mesh, candidate_points)
            valid = triangle_index >= 0
            if not np.any(valid):
                continue
            normals = np.asarray(mesh.face_normals[triangle_index[valid]], dtype=np.float64)
            offsets = candidate_points[valid] - closest[valid]
            part_depths = -np.einsum("ij,ij->i", offsets, normals)
            local_index = int(np.argmax(part_depths))
            local_depth = float(part_depths[local_index])
            if local_depth > best_depth:
                best_depth = local_depth
                best_normal = normals[local_index].copy()
            continue
        normals = np.asarray(mesh.face_normals, dtype=np.float64)
        face_points = np.asarray(mesh.triangles[:, 0], dtype=np.float64)
        plane_offsets = np.einsum("ij,ij->i", normals, face_points)
        signed_planes = candidate_points @ normals.T - plane_offsets[None, :]
        nearest_faces = np.argmax(signed_planes, axis=1)
        max_planes = signed_planes[np.arange(len(candidate_points)), nearest_faces]
        inside = max_planes <= 1.0e-9
        if not np.any(inside):
            continue
        inside_depths = -max_planes[inside]
        local_index = int(np.argmax(inside_depths))
        local_depth = float(inside_depths[local_index])
        if local_depth > best_depth:
            inside_indices = np.flatnonzero(inside)
            best_depth = local_depth
            best_normal = normals[int(nearest_faces[inside_indices[local_index]])].copy()
    return best_depth, best_normal
