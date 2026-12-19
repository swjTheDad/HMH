"""Hand readings as the sequence solver takes them: per frame a list (possibly empty; several readers allowed) of
dict(rows [15,3] the side's own finger rows, R_cam [3,3] the hand's turn in the real camera, uv [21,2] the joints in the
image (OpenPose order, bench pixels), model (the reader's name), weak (True: kept, but its identity is uncertain)).
scene.py makes them from the body-only pass's dense readings (dense.py), whose left hands are already unmirrored."""
import numpy as np


def place_in_camera(joints_local, R_cam, uv, K, weights=None):
    """Camera translation of a hand whose joints (wrist frame, [21,3], scene units) turned R_cam best fit image
    points uv [21,2]: linear least squares (fx tx - (u-cx) tz = (u-cx) Z - fx X, the same for y)."""
    P = joints_local @ R_cam.T
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    du, dv = uv[:, 0] - cx, uv[:, 1] - cy
    w = np.ones(len(P)) if weights is None else np.asarray(weights, float)
    A = np.concatenate([np.stack([np.full_like(du, fx), np.zeros_like(du), -du], 1),
                        np.stack([np.zeros_like(dv), np.full_like(dv, fy), -dv], 1)]) * np.r_[w, w][:, None]
    b = np.concatenate([du * P[:, 2] - fx * P[:, 0], dv * P[:, 2] - fy * P[:, 1]]) * np.r_[w, w]
    return np.linalg.lstsq(A, b, rcond=None)[0]
