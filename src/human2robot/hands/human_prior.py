"""Build object-local human hand priors from processed SMPL-X geometry."""

from __future__ import annotations

import numpy as np

MANO_TIP_VIDS = [745, 317, 444, 673, 556]  # thumb, index, middle, ring, pinky

SMPLX_MANO_JOINT_IDS = {
    "left": [20, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39],
    "right": [21, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54],
}

SMPLX_TIP_VERTEX_NAMES = {
    "left": ["lthumb", "lindex", "lmiddle", "lring", "lpinky"],
    "right": ["rthumb", "rindex", "rmiddle", "rring", "rpinky"],
}


def _build_hand_submesh_topology(
    weights: np.ndarray,
    faces: np.ndarray,
    joint_ids: list[int],
    threshold: float = 0.01,
) -> dict[str, np.ndarray]:
    vertex_mask = weights[:, joint_ids].sum(axis=1) > threshold
    face_mask = vertex_mask[faces].all(axis=1)
    vertex_ids = np.flatnonzero(vertex_mask).astype(np.int32)
    remap = -np.ones(vertex_mask.shape[0], dtype=np.int32)
    remap[vertex_ids] = np.arange(vertex_ids.shape[0], dtype=np.int32)
    return {
        "vertex_ids": vertex_ids,
        "faces": remap[faces[face_mask]].astype(np.int32),
    }


def _build_smplx_hand_prior(
    all_vertices: np.ndarray,
    all_joints: np.ndarray,
    topology: dict[str, np.ndarray],
    side: str,
) -> dict[str, np.ndarray]:
    mano_joints = all_joints[SMPLX_MANO_JOINT_IDS[side]].astype(np.float32)
    mano_vertices = np.repeat(mano_joints[0:1], 778, axis=0).astype(np.float32)
    mano_vertices[MANO_TIP_VIDS] = all_vertices[topology["tip_vertex_ids"]].astype(np.float32)
    mesh_vertices = all_vertices[topology["vertex_ids"]].astype(np.float32)
    return {
        "joints": mano_joints,
        "vertices": mano_vertices,
        "mesh_vertices": mesh_vertices,
        "mesh_faces": topology["faces"].astype(np.int32),
        "transl": mano_joints[0].astype(np.float32),
        "global_orient": np.zeros(3, dtype=np.float32),
    }
