"""Typed data structures for A3 whole-body retargeting and 50 Hz reference export."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class WholeBodyIndexMap:
    """Name-introspected joint, DOF, and body indices for A3 `scene.mjb`."""

    pelvis_body_id: int
    foot_body_ids: dict[str, int]
    wrist_body_ids: dict[str, int]
    object_qpos_adr: int | None
    object_dof_adr: int | None

    opt_dofs: np.ndarray  # (35,) int: pelvis(6) + waist(3) + left_arm(7) + right_arm(7) + legs(12)
    leg_opt_cols: np.ndarray  # (12,) int indices inside `0..34`
    upper_opt_cols: np.ndarray  # (17,) int indices inside `0..34` (waist + both arms)

    hinge_opt_dofs: np.ndarray  # (29,) int dof addresses in `model`
    hinge_qpos_adrs: np.ndarray  # (29,) int qpos addresses in `model`
    hinge_names: tuple[str, ...]  # (29,) canonical robot joint names (without `robot/` prefix)
    hinge_lower: np.ndarray  # (29,) float64 mechanical lower limits + margin
    hinge_upper: np.ndarray  # (29,) float64 mechanical upper limits - margin
    hinge_vmax: np.ndarray  # (29,) float64 max rad/s from manifest

    neck_qpos_adrs: np.ndarray  # (2,) int qpos addresses locked to 0.0
    hand_qpos_adrs: dict[str, np.ndarray]  # side -> (16,) int qpos addresses
    hand_active_cols: dict[str, np.ndarray]  # side -> (10,) int indices inside `0..15`
    object_joint_qpos_adrs: np.ndarray = None  # (K,) int qpos addresses for articulated object joints
    object_joint_dof_adrs: np.ndarray = None  # (K,) int dof addresses for articulated object joints


@dataclass
class WholeBodySolveResult:
    """Solved 50 Hz whole-body + coupled-hand + object trajectory in `scene.mjb` coordinates."""

    qpos: np.ndarray  # (T, nq) float64
    fps: float
    frames: np.ndarray  # (T,) int64
    source_frame: np.ndarray  # (T,) float64
    original_source_frame: np.ndarray  # (T,) float64
    original_source_fps: float
    diagnostics: dict[str, Any]
