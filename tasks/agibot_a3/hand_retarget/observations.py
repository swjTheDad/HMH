"""Condition hand landmarks at the capture rate using redundant points when available."""

import numpy as np
from scipy.spatial import cKDTree

from human2robot.trajopt.schedule import clean_landmarks, intervals

from .config import HandRetargetConfig


def native_hand_points(joints, tips, body_hand, mesh, fps, uncertainty=.035, *, anchors=None, weights=None):
    """Recover a displaced MANO palm from a matching skeleton and observed hand surface.

    All coordinates are in the object frame. A sustained displacement cannot be
    distinguished from intended movement by temporal filtering alone. Registration
    is accepted only when both the clip-wide correspondence and the independently
    stored hand surface support it.
    """
    count = joints.shape[1]
    points = np.concatenate([joints, tips], axis=1).astype(float)
    changed = []
    if body_hand is not None and body_hand.shape == joints.shape and mesh is not None:
        difference = np.linalg.norm(joints - body_hand, axis=-1)
        finite = np.isfinite(difference).all(axis=1)
        if finite.any() and np.median(difference[finite]) < uncertainty / 4:
            bad = (np.median(difference, axis=1) > uncertainty) & finite
            for t in np.flatnonzero(bad):
                a, b = joints[t], body_hand[t]
                if not np.isfinite(tips[t]).all() or not np.isfinite(mesh[t]).all():
                    continue
                ac, bc = a.mean(axis=0), b.mean(axis=0)
                u, _, vh = np.linalg.svd((a-ac).T @ (b-bc))
                u[:, -1] *= np.linalg.det(u @ vh)
                corrected = (points[t]-ac) @ (u @ vh) + bc
                if np.median(np.linalg.norm(corrected[:count]-b, axis=-1)) > uncertainty / 4:
                    continue
                tree = cKDTree(mesh[t])
                old_gap = np.median(tree.query(tips[t])[0])
                new_gap = np.median(tree.query(corrected[count:])[0])
                if new_gap < uncertainty / 4 and old_gap - new_gap > uncertainty / 4:
                    points[t] = corrected
                    changed.append(int(t))
    contact_frames = []
    if anchors is not None and weights is not None:
        # Fingertip vertices sit off the physical contact patch. Estimate each
        # offset from neighbouring surface-consistent frames of this same hold.
        # One anchor constrains translation; it provides no wrist orientation.
        skin = HandRetargetConfig().hand_joint_skin_radius_m
        error = points[:, count:] - anchors
        active = (weights > .5) & np.isfinite(error).all(axis=2)
        distance = np.linalg.norm(error, axis=-1)
        prediction = np.zeros_like(error)
        for tip in range(tips.shape[1]):
            for a, b in intervals(active[:, tip]):
                valid = np.flatnonzero(distance[a:b, tip] <= skin) + a
                if valid.size:
                    for axis in range(3):
                        prediction[a:b, tip, axis] = np.interp(np.arange(a, b), valid, error[valid, tip, axis])
                else:
                    # Without a calibrated offset choose the smallest displacement
                    # that places the observed fingertip in the pad neighbourhood.
                    prediction[a:b, tip] = error[a:b, tip] * (skin / distance[a:b, tip, None])
        inconsistent = active.any(axis=1) & np.all(~active | (distance > skin), axis=1)
        for t in np.flatnonzero(inconsistent):
            shift = (prediction[t] - error[t])[active[t]]
            consensus = np.median(shift, axis=0)
            if np.linalg.norm(shift-consensus, axis=1).max() <= skin:
                points[t] += consensus
                contact_frames.append(int(t))
    clean = clean_landmarks(points, fps, uncertainty, coherent_root=0)
    # Ignore sub-micrometre reconstruction roundoff when selecting nonlinear IK branches.
    return np.round(clean, 6), {"registered": changed, "contact": contact_frames}
