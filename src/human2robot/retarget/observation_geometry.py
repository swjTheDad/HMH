"""Reconstruct rejected joint observations from nearby corresponding surface vertices."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from human2robot.trajopt.schedule import clean_landmarks, intervals


@lru_cache(maxsize=2)
def _body_model(path):
    with np.load(path) as model:
        return model["f"], csr_matrix(model["J_regressor"][:3])


def mesh_pelvis(joints, vertices, faces, model_path, uncertainty_m=.035):
    """Regress the pelvis and two hip centres from a verified SMPL-X surface topology."""
    if model_path is None or not Path(model_path).is_file() or vertices is None or faces is None or joints.shape[1] != 55:
        return None
    topology, regressor = _body_model(Path(model_path))
    if regressor.shape[1] != vertices.shape[1] or not np.array_equal(topology, faces):
        return None
    core = np.stack([regressor @ frame for frame in vertices])
    if not np.isfinite(core).all():
        return None
    residual = np.linalg.norm(core - joints[:, :3], axis=2)
    valid = np.isfinite(residual).all(axis=1)
    if not valid.any() or np.max(np.median(residual[valid], axis=0)) > uncertainty_m:
        return None
    return core


def condition_skeleton(joints, vertices, fps, uncertainty_m=.035, *, pelvis=None):
    """Transport joints with the local skin on both sides of short capture failures.

    A vertex index must identify the same surface point throughout the clip.
    Unseen neighbouring frames validate the fit before it replaces an observation.
    Rigid translations are reproduced exactly by construction.
    """
    observed = np.array(joints, dtype=float, copy=True)
    if pelvis is not None:
        observed[:, :3] = pelvis
    filtered = clean_landmarks(observed, fps, uncertainty_m)
    corrected = []
    if vertices is None or len(vertices) != len(observed) or vertices.shape[1] < 8:
        return filtered, corrected
    bad = ~np.isfinite(observed).all(axis=2) | (np.linalg.norm(observed-filtered, axis=2) > 1e-8)
    length = max(8, round(.5 * fps))
    n_vertices = min(32, vertices.shape[1])
    trees = {}
    for joint in np.flatnonzero(bad.any(axis=0)):
        for a, b in intervals(bad[:, joint]):
            if b-a > length:
                continue
            nearby = np.r_[max(0, a-length):a, b:min(len(vertices), b+length)]
            valid = nearby[~bad[nearby, joint]]
            if valid.size < 8:
                continue
            anchor = valid[np.argmin(abs(valid - (a+b-1)/2))]
            if anchor not in trees:
                surface = vertices[anchor]
                if not np.isfinite(surface).all():
                    continue
                trees[anchor] = cKDTree(surface)
            _, ids = trees[anchor].query(observed[anchor, joint], k=n_vertices)
            support = np.asarray(vertices[:, ids], dtype=float)
            centroid = support.mean(axis=1)
            local = support - centroid[:, None]
            if not np.isfinite(local[np.r_[valid, a:b]]).all():
                continue
            def transport(t, reference):
                left = reference[reference < t]
                right = reference[reference > t]
                neighbours = [side[index] for side, index in ((left, -1), (right, 0)) if side.size]
                estimates = []
                for source in neighbours:
                    u, _, vh = np.linalg.svd(local[source].T @ local[t])
                    u[:, -1] *= np.linalg.det(u @ vh)
                    offset = observed[source, joint] - centroid[source]
                    estimates.append(centroid[t] + offset @ (u @ vh))
                return np.average(estimates, axis=0, weights=1. / abs(np.asarray(neighbours)-t))

            train, check = valid[1::2], valid[::2]
            error = [np.linalg.norm(transport(t, train) - observed[t, joint]) for t in check]
            if max(error) <= uncertainty_m / 5:
                # A real rapid motion visible in the mesh retains its measured joint.
                predicted = np.array([transport(t, valid) for t in range(a, b)])
                gap = np.linalg.norm(predicted-observed[a:b, joint], axis=1)
                use_surface = ~np.isfinite(gap) | (gap > uncertainty_m)
                filtered[a:b, joint] = np.where(use_surface[:, None], predicted, observed[a:b, joint])
                corrected.extend((int(t), int(joint)) for t in np.flatnonzero(use_surface)+a)
    return filtered, corrected
