"""Official G1 wrist-to-X-Hand installation transform.

The hard retargeter solves the portable bare-G1 MJCF, but its end-effector
constraint is expressed at the frame that will become ``{side}_xhand_base``
after the official XHAND1 v1.3 subtree is mounted.  Keeping this transform in
one module prevents the optimizer, composition path, and renderer from using
different wrist conventions.
"""

from __future__ import annotations

import numpy as np

G1_XHAND_MOUNT_LOCAL_ROTATION = np.asarray(
    [
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

G1_XHAND_MOUNT_LOCAL_POSITION = {
    "left": np.asarray([0.0415, 0.003, 0.0], dtype=np.float64),
    "right": np.asarray([0.0415, -0.003, 0.0], dtype=np.float64),
}


def g1_wrist_to_xhand_transform(side: str) -> np.ndarray:
    """Return ``T_g1_wrist_xhand_base`` for the official installed hand."""

    if side not in G1_XHAND_MOUNT_LOCAL_POSITION:
        raise ValueError(f"Unknown side: {side!r}")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = G1_XHAND_MOUNT_LOCAL_ROTATION
    transform[:3, 3] = G1_XHAND_MOUNT_LOCAL_POSITION[side]
    return transform


def compose_robot_wrist_to_xhand(transforms: np.ndarray, side: str) -> np.ndarray:
    """Convert world G1-wrist poses to exact world X-Hand-base poses."""

    values = np.asarray(transforms, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (4, 4):
        raise ValueError(f"Expected transforms with shape (T, 4, 4), got {values.shape}")
    return values @ g1_wrist_to_xhand_transform(side)


def upgrade_hybrid_wrist_to_xhand(transforms: np.ndarray) -> np.ndarray:
    """Upgrade legacy ``X-Hand position + G1 wrist rotation`` transforms.

    Early side-path bundles stored the correct X-Hand base position but
    represented its orientation in the upstream G1 wrist frame.  The hard
    residual was mathematically equivalent, yet the saved diagnostic frame was
    ambiguous.  This conversion is lossless because only the fixed mount
    rotation was factored out.
    """

    values = np.asarray(transforms, dtype=np.float64).copy()
    values[:, :3, :3] = values[:, :3, :3] @ G1_XHAND_MOUNT_LOCAL_ROTATION
    return values
