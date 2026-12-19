"""Bounded native MuJoCo distance queries between two sets of collision geoms."""

import mujoco
import numpy as np


def nearby_pairs(model, data, left, right, radius):
    """Cull disjoint world AABBs. MuJoCo planes are unbounded."""
    left, right = np.asarray(left, dtype=int), np.asarray(right, dtype=int)
    ids = np.r_[left, right]
    rot = data.geom_xmat[ids].reshape(-1, 3, 3)
    center = data.geom_xpos[ids] + np.einsum("nij,nj->ni", rot, model.geom_aabb[ids, :3])
    extent = np.einsum("nij,nj->ni", abs(rot), model.geom_aabb[ids, 3:])
    n = len(left)
    separation = np.maximum(abs(center[:n, None] - center[None, n:]) - extent[:n, None] - extent[None, n:], 0.)
    possible = np.einsum("ijk,ijk->ij", separation, separation) <= radius**2
    plane = model.geom_type[ids] == mujoco.mjtGeom.mjGEOM_PLANE
    a, b = np.nonzero(possible | plane[:n, None] | plane[None, n:])
    return zip(left[a], right[b], strict=True)


def nearest_surface(model, data, left, right, radius=.10):
    """Return distance, geom pair and witness segment within the search radius."""
    best, pair, witness = radius, None, None
    segment = np.empty(6)
    for a, b in nearby_pairs(model, data, left, right, radius):
        distance = mujoco.mj_geomDistance(model, data, a, b, radius, segment)
        if distance < best:
            best, pair, witness = distance, (a, b), segment.copy()
    return best, pair, witness
