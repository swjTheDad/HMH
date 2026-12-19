"""Gaussian-kernel tracking reward on world-frame bodies.

Mirrors ``mjlab.tasks.tracking.tracking_env_cfg.rewards``: each tracking term is
``weight * exp(-err_sq / std**2)``, plus the action-rate and joint-limit penalties;
body targets are re-anchored to the predicted root xy + yaw, matching
``MotionCommand.update_relative_body_poses`` and ``to_robot_heading``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_inv,
  quat_mul,
  yaw_quat,
)

from supermimic.tasks.a3.joint_groups import A3_ANKLE_BODIES, A3_WRIST_BODIES
from supermimic.utils.helpers import rotation_error_magnitude, small_matmul

SPARSE5_BODY_NAMES: tuple[str, ...] = (
  "pelvis",
  *A3_ANKLE_BODIES,
  *A3_WRIST_BODIES,
)

_POSTURAL_CHAIN = (
  "left_hip_roll_link",
  "left_knee_link",
  "right_hip_roll_link",
  "right_knee_link",
  "torso_link",
)
_UPPER_ARMS = (
  "left_shoulder_roll_link",
  "left_elbow_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
)
_BODY_PRIORS = {
  mode: {
    **dict.fromkeys(SPARSE5_BODY_NAMES, 1.0),
    **dict.fromkeys(_POSTURAL_CHAIN, postural_weight),
    **dict.fromkeys(_UPPER_ARMS, 0.1),
  }
  for mode, postural_weight in (("soft5", 0.2), ("upper_relax", 1.0))
}
WEIGHTED_TRACKING_MODES = tuple(_BODY_PRIORS)
TRACKING_MODES: tuple[str, ...] = ("dense", "sparse5", *WEIGHTED_TRACKING_MODES)
SMOOTH_MODES = ("none", "leg_rate", "leg_rate_stab", "leg_rate_stab_flat", "leg_rate_stab_strict")
STABILITY_SMOOTH_MODES = ("leg_rate_stab", "leg_rate_stab_flat", "leg_rate_stab_strict")
FOOT_TILT_SMOOTH_MODES = ("leg_rate_stab_flat", "leg_rate_stab_strict")
LEG_RATE_WEIGHT = -0.18
PELVIS_SLIP_WEIGHT = -1.0
FOOT_TILT_WEIGHT = 0.28
FOOT_TILT_SIN_SCALE = 0.14  # ~sin(8 deg)
STRICT_SOLE_SLIP_SCALE = 0.12  # matches Strict-Stable sole_slip <= 0.12 m/s gate
STRICT_SOLE_SLIP_WEIGHT = 0.65
STRICT_FOOT_TILT_SIN_SCALE = 0.105  # ~sin(6 deg), gives strong margin before 8 deg gate
STRICT_FOOT_TILT_WEIGHT = 0.55
STRICT_PELVIS_TILT_SCALE = 0.14  # ~8 deg, gives strong margin before 10 deg gate
STRICT_PELVIS_TILT_WEIGHT = 0.75
STRICT_PELVIS_POS_SCALE = 0.12  # 12 cm, gives strong margin before 15 cm gate
STRICT_PELVIS_POS_WEIGHT = 0.85
ANKLE_NAMES = A3_ANKLE_BODIES


def lower_action_ids(actuator_names: Sequence[str]) -> tuple[int, ...]:
  markers = ("_hip_", "_knee_", "_ankle_", "waist_")
  return tuple(i for i, name in enumerate(actuator_names) if any(m in name for m in markers))


def leg_rate_cost(action: torch.Tensor, prev_action: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
  delta = action.index_select(-1, ids) - prev_action.index_select(-1, ids)
  return delta.square().sum(-1)


def pelvis_slip_cost(
  rotations: torch.Tensor,
  lin_vel: torch.Tensor,
  ang_vel: torch.Tensor,
  ref_pelvis_quat: torch.Tensor,
  ref_pelvis_ang_vel: torch.Tensor,
  pelvis_id: int,
  ankle_ids: torch.Tensor,
  sole_offsets: torch.Tensor,
  stance: torch.Tensor,
  include_foot_tilt: bool = False,
  strict_stability: bool = False,
  pelvis_pos: torch.Tensor | None = None,
  ref_pelvis_pos: torch.Tensor | None = None,
) -> torch.Tensor:
  """Reference-relative pelvis stability, planted sole XY slip, and optional sole flatness / strict gates."""
  ref_pelvis_mat = matrix_from_quat(ref_pelvis_quat)
  roll_axis = rotations[..., pelvis_id, :, 0]
  ref_axis = ref_pelvis_mat[..., :, 0]
  roll_rate = (roll_axis * ang_vel[..., pelvis_id, :]).sum(-1)
  delta = roll_rate - (ref_axis * ref_pelvis_ang_vel).sum(-1)
  roll = (1 + (delta / 1.25).square()).sqrt() - 1

  ankle_rot = rotations.index_select(-3, ankle_ids)
  offset_w = (ankle_rot * sole_offsets.unsqueeze(-2)).sum(-1)
  sole_vel = lin_vel.index_select(-2, ankle_ids) + torch.linalg.cross(
    ang_vel.index_select(-2, ankle_ids), offset_w
  )
  stance_denom = stance.sum(-1).clamp_min(1.0)
  if strict_stability:
    slip = (1 + sole_vel[..., :2].square().sum(-1) / STRICT_SOLE_SLIP_SCALE**2).sqrt() - 1
    cost = 0.24 * roll + STRICT_SOLE_SLIP_WEIGHT * (stance * slip).sum(-1) / stance_denom
    # Stance foot flatness (aligned to <= 8 deg gate with 6 deg scale)
    tilt_sq = ankle_rot[..., 2, :2].square().sum(-1)
    foot_tilt = (1.0 + tilt_sq / (STRICT_FOOT_TILT_SIN_SCALE**2)).sqrt() - 1.0
    cost = cost + STRICT_FOOT_TILT_WEIGHT * (stance * foot_tilt).sum(-1) / stance_denom
    # Pelvis 3D tilt angle error vs reference: 2*(1 - cos(theta)) = 4*sin^2(theta/2) ~ theta^2 (C-inf at 0)
    up_sim = rotations[..., pelvis_id, :, 2]
    up_ref = ref_pelvis_mat[..., :, 2]
    pelv_tilt_sq = (2.0 * (1.0 - (up_sim * up_ref).sum(-1).clamp(-1.0, 1.0))).clamp_min(0.0)
    pelv_tilt = (1.0 + pelv_tilt_sq / (STRICT_PELVIS_TILT_SCALE**2)).sqrt() - 1.0
    cost = cost + STRICT_PELVIS_TILT_WEIGHT * pelv_tilt
    # Pelvis 3D position drift error vs reference (aligned to <= 15 cm gate with 12 cm scale)
    if pelvis_pos is not None and ref_pelvis_pos is not None:
      pos_err_sq = (pelvis_pos - ref_pelvis_pos).square().sum(-1)
      pelv_pos_cost = (1.0 + pos_err_sq / (STRICT_PELVIS_POS_SCALE**2)).sqrt() - 1.0
      cost = cost + STRICT_PELVIS_POS_WEIGHT * pelv_pos_cost
    return cost

  slip = (1 + sole_vel[..., :2].square().sum(-1) / 0.22**2).sqrt() - 1
  cost = 0.24 * roll + 0.48 * (stance * slip).sum(-1) / stance_denom
  if include_foot_tilt:
    # sin^2(sole_tilt_from_vertical) = R_20^2 + R_21^2 = 1 - R_22^2 (C-infinity smooth, zero when flat).
    tilt_sq = ankle_rot[..., 2, :2].square().sum(-1)
    foot_tilt = (1.0 + tilt_sq / (FOOT_TILT_SIN_SCALE**2)).sqrt() - 1.0
    cost = cost + FOOT_TILT_WEIGHT * (stance * foot_tilt).sum(-1) / stance_denom
  return cost


def build_tracking_body_weights(
  body_names: Sequence[str],
  mode: str = "dense",
  device: str | torch.device = "cpu",
  dtype: torch.dtype = torch.float32,
) -> torch.Tensor | None:
  """Normalized priors in command order. Dense uses the original mean."""
  if mode == "dense":
    return None
  if mode == "sparse5":
    priors = [float(name in SPARSE5_BODY_NAMES) for name in body_names]
  elif mode in _BODY_PRIORS:
    body_priors = _BODY_PRIORS[mode]
    try:
      priors = [body_priors[name] for name in body_names]
    except KeyError as e:
      raise ValueError(f"Unrecognized {mode} tracking body {e.args[0]!r}") from e
  else:
    raise ValueError(
      f"Unknown tracking mode {mode!r}, expected one of {TRACKING_MODES}"
    )
  total = math.fsum(priors)
  if total <= 0:
    raise ValueError(f"{mode} tracking weights must have positive sum")
  return torch.tensor([w / total for w in priors], device=device, dtype=dtype)


def mean_body_error(error: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
  if weights is None:
    return error.mean(-1)
  if weights.shape != error.shape[-1:]:
    raise ValueError(
      f"Expected one weight per body, got {weights.shape} for {error.shape}"
    )
  return (error * weights).sum(-1)


def body_angle_squared(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  """Squared geodesic angle on SO(3), including zero at perfect alignment."""
  rel = small_matmul(pred.transpose(-1, -2), target)
  skew = torch.stack(
    (
      rel[..., 2, 1] - rel[..., 1, 2],
      rel[..., 0, 2] - rel[..., 2, 0],
      rel[..., 1, 0] - rel[..., 0, 1],
    ),
    dim=-1,
  )
  # The skew vector has norm 2 sin(theta), and trace(R) - 1 = 2 cos(theta).
  return torch.atan2(
    skew.norm(dim=-1), rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1
  ).square()


def _reanchor_targets(
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  aux_state: torch.Tensor,
  *,
  use_quat: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Re-anchor target bodies to the predicted root xy + yaw in ``aux_state``.

  The frame keeps the target root's z and roll/pitch; velocities only rotate.
  """
  delta_pos = torch.cat([aux_state[..., :2], target_pos[..., 0, 2:3]], dim=-1)
  yaw = yaw_quat(quat_mul(aux_state[..., 3:7], quat_inv(target_quat[..., 0, :])))
  if use_quat:
    # Match mjlab's floating-point operations as well as its frame convention.
    body_yaw = yaw.unsqueeze(-2).expand_as(target_quat)
    return (
      delta_pos.unsqueeze(-2)
      + quat_apply(body_yaw, target_pos - target_pos[..., 0:1, :]),
      matrix_from_quat(quat_mul(body_yaw, target_quat)),
      quat_apply(body_yaw, target_lin_vel),
      quat_apply(body_yaw, target_ang_vel),
    )
  delta_mat = matrix_from_quat(yaw).unsqueeze(-3)

  def rotate(vec: torch.Tensor) -> torch.Tensor:
    return small_matmul(delta_mat, vec.unsqueeze(-1))[..., 0]

  tgt_pos = delta_pos.unsqueeze(-2) + rotate(target_pos - target_pos[..., 0:1, :])
  tgt_mat = small_matmul(delta_mat, matrix_from_quat(target_quat))
  return tgt_pos, tgt_mat, rotate(target_lin_vel), rotate(target_ang_vel)


def _tracking_terms(
  aux_state: torch.Tensor,
  pred_pos: torch.Tensor,
  pred_rot_mat: torch.Tensor,
  pred_lin_vel: torch.Tensor,
  pred_ang_vel: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  body_indices: torch.Tensor | None = None,
  body_weights: torch.Tensor | None = None,
) -> list[tuple[torch.Tensor, float, float]]:
  """Squared errors, coefficients and bandwidths of the six tracking kernels."""
  tgt_pos, tgt_mat, tgt_lin_vel, tgt_ang_vel = _reanchor_targets(
    target_pos,
    target_quat,
    target_lin_vel,
    target_ang_vel,
    aux_state,
    use_quat=body_weights is not None and body_indices is None,
  )

  if body_indices is not None:
    body_weights = None
    idx = body_indices.to(device=pred_pos.device)
    p_pos, t_pos = pred_pos.index_select(-2, idx), tgt_pos.index_select(-2, idx)
    p_rot, t_rot = pred_rot_mat.index_select(-3, idx), tgt_mat.index_select(-3, idx)
    p_lin, t_lin = pred_lin_vel.index_select(-2, idx), tgt_lin_vel.index_select(-2, idx)
    p_ang, t_ang = pred_ang_vel.index_select(-2, idx), tgt_ang_vel.index_select(-2, idx)
  else:
    p_pos, t_pos = pred_pos, tgt_pos
    p_rot, t_rot = pred_rot_mat, tgt_mat
    p_lin, t_lin = pred_lin_vel, tgt_lin_vel
    p_ang, t_ang = pred_ang_vel, tgt_ang_vel

  terms: list[tuple[torch.Tensor, float, float]] = [
    (torch.sum((pred_pos[..., 0, :] - target_pos[..., 0, :]) ** 2, dim=-1), 0.5, 0.3),
    (
      rotation_error_magnitude(
        pred_rot_mat[..., 0, :, :], matrix_from_quat(target_quat[..., 0, :])
      )
      ** 2,
      0.5,
      0.4,
    ),
    (mean_body_error(torch.sum((p_pos - t_pos) ** 2, dim=-1), body_weights), 1.0, 0.3),
    (
      mean_body_error(
        rotation_error_magnitude(p_rot, t_rot) ** 2
        if body_weights is None
        else body_angle_squared(p_rot, t_rot),
        body_weights,
      ),
      1.0,
      0.4,
    ),
    (mean_body_error(torch.sum((p_lin - t_lin) ** 2, dim=-1), body_weights), 1.0, 1.0),
    (mean_body_error(torch.sum((p_ang - t_ang) ** 2, dim=-1), body_weights), 1.0, 3.14),
  ]
  return terms


def tracking_reward(
  aux_state: torch.Tensor,
  pred_pos: torch.Tensor,
  pred_rot_mat: torch.Tensor,
  pred_lin_vel: torch.Tensor,
  pred_ang_vel: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  target_pos: torch.Tensor,
  target_quat: torch.Tensor,
  target_lin_vel: torch.Tensor,
  target_ang_vel: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  dt: float,
  body_indices: torch.Tensor | None = None,
  body_weights: torch.Tensor | None = None,
) -> torch.Tensor:
  """Gaussian-kernel reward matching the motion-tracking env.

  ``pred_*`` are the predicted bodies in the world frame and ``aux_state`` the
  predicted root pose the targets are re-anchored to. When ``body_indices`` is
  provided (e.g. ``sparse5`` mode), the 4 relative body-tracking kernels average
  strictly over those indexed links (taking precedence over body_weights to preserve
  sparse5 reduction order). Otherwise body_weights weights the squared errors
  inside each kernel. Both global anchor terms always use index 0.
  """
  terms = _tracking_terms(
    aux_state,
    pred_pos,
    pred_rot_mat,
    pred_lin_vel,
    pred_ang_vel,
    target_pos,
    target_quat,
    target_lin_vel,
    target_ang_vel,
    body_indices,
    body_weights,
  )
  reward = sum(w * torch.exp(-err / std**2) for err, w, std in terms)
  action_rate = torch.sum((action - last_action) ** 2, dim=-1)
  joint_pos, _ = joint_state.chunk(2, dim=-1)
  lo, hi = soft_joint_pos_limits.unbind(-1)
  joint_limit = ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(-1)
  return dt * (reward - 0.1 * action_rate - 2.0 * joint_limit)
