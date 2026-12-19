"""Immutable configuration for A3 50 Hz whole-body kinematic & scene-collision retargeting."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WholeBodyRetargetConfig:
    """Task-agnostic hyperparameters for stance-pinned, palm-anchored whole-body synthesis."""

    # Palmar grasp center in `{left,right}_wrist_yaw_link` local coordinates (meters):
    palm_center_local_left: tuple[float, float, float] = (0.115, -0.020, 0.0)
    palm_center_local_right: tuple[float, float, float] = (0.115, 0.020, 0.0)

    # End-effector & stance tracking weights:
    foot_pos_weight: float = 1600.0
    foot_rot_weight: float = 650.0
    palm_center_weight: float = 680.0
    wrist_pos_weight: float = 300.0
    wrist_rot_weight: float = 165.0
    com_xy_weight: float = 85.0

    # Support-polygon CoM projection & adaptive knee-flexion parameters:
    com_support_margin_m: float = 0.048
    com_projection_leg_sigma_m: float = 0.022
    com_stance_height_tol_m: float = 0.020
    com_swing_speed_lo_mps: float = 0.08
    com_swing_speed_span_mps: float = 0.12

    # Whole-body posture regularization toward grounded gait prior:
    pelvis_pos_prior_weight: float = 1.20
    pelvis_rot_prior_weight: float = 2.00
    waist_prior_weight: float = 0.85
    arm_prior_weight: float = 0.25
    leg_prior_weight: float = 0.85

    # Frame-to-frame velocity smoothness weights:
    pelvis_vel_weight: float = 2.80
    joint_vel_weight: float = 1.00

    # Scene, object, and self-collision safety margins (strictly < 2.0 mm validation gate):
    scene_collision_margin_m: float = 0.0014
    self_collision_margin_m: float = 0.0012
    collision_weight: float = 420.0

    # Mechanical joint & velocity safety factors:
    joint_limit_margin_rad: float = 2.0e-4
    joint_comfort_factor: float = 0.94
    joint_comfort_ramp_fraction: float = 0.02
    waist_comfort_weight: float = 22.0
    hinge_comfort_weight: float = 0.0
    velocity_limit_scale: float = 0.93
    pelvis_max_lift_above_prior_m: float = 0.025
    pelvis_max_xy_shift_m: float = 0.26

    # Damped Gauss-Newton / LM + temporal polish settings:
    max_gn_iters_initial: int = 30
    max_gn_iters_frame: int = 24
    lm_damping: float = 1.2e-2
    max_step_norm: float = 0.22
    temporal_smooth_sigma: float = 0.65
    polish_iters: int = 20
