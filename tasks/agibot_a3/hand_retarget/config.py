"""Immutable configuration and canonical anatomical constants for A3 hand retargeting."""

from __future__ import annotations

from dataclasses import dataclass

FINGER_NAMES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")

# Canonical 12 palmar contact regions per hand:
#   0..1  : Radial & ulnar distal palmar pads on `{left,right}_wrist_yaw_link`
#   2..6  : Proximal phalanx palmar pads (`thumb`..`pinky`)
#   7..11 : Distal phalanx / fingertip pads (`thumb`..`pinky`)
PATCH_NAMES: tuple[str, ...] = (
    "palm_radial",
    "palm_ulnar",
    "prox_thumb",
    "prox_index",
    "prox_middle",
    "prox_ring",
    "prox_pinky",
    "dist_thumb",
    "dist_index",
    "dist_middle",
    "dist_ring",
    "dist_pinky",
)
NUM_PATCHES: int = len(PATCH_NAMES)

PALM_PATCH_SLICE = slice(0, 2)
PROX_PATCH_SLICE = slice(2, 7)
DIST_PATCH_SLICE = slice(7, 12)


@dataclass(frozen=True)
class HandRetargetConfig:
    """Hyperparameters for 12-patch contact-aware keyframe-spline bimanual hand retargeting.

    All parameters are task-agnostic physical scales (meters / radians) shared identically
    across every object geometry and manipulation episode.
    """

    # --- 1. Human 12-patch contact extraction (`contact_evidence.py`) ---
    human_contact_full_dist_m: float = 0.004
    human_contact_zero_dist_m: float = 0.015
    palmar_skin_normal_min_cos: float = 0.45
    hand_joint_skin_radius_m: float = 0.032
    hand_scale_ratio: float = 1.18
    upstream_tip_blend: float = 0.70
    upstream_hand_gate_thresh: float = 0.22

    # --- 2. Geometric & contact objective scales (`objective.py`) ---
    surf_contact_sigma_m: float = 0.0080
    palm_anchor_sigma_m: float = 0.014
    prox_anchor_sigma_m: float = 0.016
    tip_pinch_sigma_m: float = 0.0065
    tip_wrap_sigma_m: float = 0.0090
    free_tip_sigma_m: float = 0.042
    palmar_normal_sigma: float = 0.20
    bone_dir_sigma: float = 0.30
    joint_curl_sigma: float = 0.30
    opposition_dir_sigma: float = 0.38
    finger_order_margin_m: float = 0.004
    finger_order_sigma_m: float = 0.003

    # --- 3. Wrist pose tracking & bounds ---
    wrist_pos_sigma_m: float = 0.080
    palm_rot_sigma_rad: float = 0.085
    wrist_pos_bound_m: float = 0.12
    palm_rot_bound_rad: float = 0.35

    # --- 4. Exact FCL non-penetration & bimanual collision barriers ---
    collision_pen_tol_m: float = 0.0003
    collision_sigma_m: float = 0.0009
    inter_hand_clearance_m: float = 0.0025
    inter_hand_active_dist_m: float = 0.10
    continuation_collision_scales: tuple[float, ...] = (1.0, 3.5, 10.0, 32.0)

    # --- 5. Temporal smoothness & keyframe-spline trajectory solve (`keyframes.py`) ---
    temporal_pos_sigma_m: float = 0.030
    temporal_rot_sigma_rad: float = 0.20
    temporal_joint_sigma_rad: float = 0.45
    keyframe_ratio: float = 0.16
    min_keyframe_stride: int = 2
    max_keyframe_stride: int = 10
    viterbi_top_k: int = 4
    viterbi_pos_weight: float = 40.0
    viterbi_rot_weight: float = 3.5
    viterbi_joint_weight: float = 1.2
    keyframe_max_nfev: int = 65
    polish_max_nfev: int = 28
