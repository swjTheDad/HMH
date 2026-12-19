"""Typed data contracts shared across A3 hand retargeting modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class PalmarPadSpec:
    """Anatomical palmar surface pad site on an A3 OmniHand rigid body.

    Attributes:
        name: Canonical patch name from `PATCH_NAMES` (`len == 12`).
        patch_index: Integer index in `0..11`.
        body_id: MuJoCo body ID in `HandModel.model`.
        body_name: MuJoCo body name in `HandModel.model`.
        local_pos: `(3,)` pad point in body-local coordinates (meters), lying on the
            palmar collision boundary.
        local_normal: `(3,)` unit vector in body-local coordinates pointing OUTWARD
            from the palmar/pulp contact surface toward a grasped object.
        min_opp_cos: Target minimum alignment `-u_pad · n_obj >= min_opp_cos` when
            in contact (`u_pad · n_obj <= -min_opp_cos`).
    """

    name: str
    patch_index: int
    body_id: int
    body_name: str
    local_pos: np.ndarray
    local_normal: np.ndarray
    min_opp_cos: float


class ObjectSurfaceOracle(Protocol):
    """Exact distance, surface projection, and outward normal oracle in object frame."""

    def query_points(
        self, points_obj: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Query exact signed distance and surface geometry for `(N, 3)` points.

        Args:
            points_obj: `(N, 3)` float64 query positions in object local coordinates.

        Returns:
            signed_dist: `(N,)` float64 signed distances (`> 0` outside, `< 0` inside,
                `0` on surface).
            closest_pts: `(N, 3)` float64 closest points on the object surface.
            outward_normals: `(N, 3)` unit float64 normals pointing OUTWARD from the
                object at `closest_pts` (equals `∇signed_dist` outside the surface).
        """
        ...


@dataclass(frozen=True)
class HandSequenceEvidence:
    """Per-hand 12-patch contact and skeletal evidence over `T` frames in object frame."""

    side: str
    frames: np.ndarray  # (T,) int64
    fps: float
    object_qpos: np.ndarray  # (T, 7) float64 [tx, ty, tz, qw, qx, qy, qz]
    human_joints_obj: np.ndarray  # (T, 16, 3) float64
    human_tips_obj: np.ndarray  # (T, 5, 3) float64
    upstream_tip_anchors_obj: np.ndarray  # (T, 5, 3) float64
    upstream_tip_weights: np.ndarray  # (T, 5) float64
    patch_weights: np.ndarray  # (T, 12) float64 in [0, 1], zeroed in avoid phases
    patch_targets_obj: np.ndarray  # (T, 12, 3) float64 scale-adapted targets on surface
    patch_raw_targets_obj: np.ndarray  # (T, 12, 3) float64 unscaled human closest surface points
    patch_normals_obj: np.ndarray  # (T, 12, 3) float64 unit outward object normals
    phase_clearances_m: np.ndarray  # (T,) float64 required clearance in meters


@dataclass
class BimanualTrajectoryResult:
    """Solved bimanual trajectory and per-frame diagnostics ready for `hand_trajectory.npz`."""

    frames: np.ndarray  # (T,) int64
    fps: float
    object_qpos: np.ndarray  # (T, 7) float64
    left_qpos_world: np.ndarray  # (T, 23) float64
    right_qpos_world: np.ndarray  # (T, 23) float64
    left_qpos_local: np.ndarray  # (T, 23) float64
    right_qpos_local: np.ndarray  # (T, 23) float64
    left_joint_names: np.ndarray  # (16,) str
    right_joint_names: np.ndarray  # (16,) str
    left_active: np.ndarray  # (T,) bool
    right_active: np.ndarray  # (T,) bool
    left_contact_weights: np.ndarray  # (T, 5) float64 (distal 5 weights for downstream contract)
    right_contact_weights: np.ndarray  # (T, 5) float64
    left_patch_weights: np.ndarray  # (T, 12) float64
    right_patch_weights: np.ndarray  # (T, 12) float64
    keyframe_indices: np.ndarray  # (K,) int64
    frame_reports: list[dict[str, Any]]
    summary: dict[str, Any]
