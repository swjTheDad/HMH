"""mjlab MDP terms of the A3 object world-model task.

Observation, reward and termination terms are thin wrappers around the pure
functions in :mod:`supermimic.utils.object_helpers`, which the differentiable world
model uses as well.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply

from supermimic.representations import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES
from supermimic.tasks.a3.assets import hinge_fk_torch
from supermimic.utils.object_helpers import (
  OBJECT_REWARD_TERMS,
  archived_object_boundary,
  contact_consistency,
  hand_object_grasp_reward,
  object_divergence,
  object_goal_content,
  object_tracking_errors,
)
from supermimic.utils.tracking_reward import (
  body_angle_squared,
  build_tracking_body_weights,
  leg_rate_cost,
  lower_action_ids,
  mean_body_error,
  pelvis_slip_cost,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from supermimic.tasks.a3.motion import ObjectMotionCommand


def _command(env: ManagerBasedRlEnv, name: str) -> ObjectMotionCommand:
  return cast("ObjectMotionCommand", env.command_manager.get_term(name))


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


def object_state(env: ManagerBasedRlEnv, object_name: str, body_name: str | None = None) -> torch.Tensor:
  """``[pos_w - env_origin, quat_w, lin_vel_w, ang_vel_w]`` of the object leaf (13)."""
  ent = env.scene[object_name]
  data = ent.data
  if ent.is_fixed_base and body_name and body_name in ent.body_names:
    bidx = ent.body_names.index(body_name)
    return torch.cat(
      [
        data.body_link_pos_w[:, bidx] - env.scene.env_origins,
        data.body_link_quat_w[:, bidx],
        data.body_link_lin_vel_w[:, bidx],
        data.body_link_ang_vel_w[:, bidx],
      ],
      dim=-1,
    )
  return torch.cat(
    [
      data.root_link_pos_w - env.scene.env_origins,
      data.root_link_quat_w,
      data.root_link_lin_vel_w,
      data.root_link_ang_vel_w,
    ],
    dim=-1,
  )


def hand_object_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Binary hand-object contact per native palm/distal slot (12)."""
  found = env.scene[sensor_name].data.found
  assert found is not None
  return (found > 0).float()


def objwm_goal_content(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
  """Goal content ``[joint window, object window (root-relative), contact phase]``."""
  command = _command(env, command_name)
  return object_goal_content(
    command.motion,
    command.time_steps,
    command.robot_anchor_pos_w - env.scene.env_origins,
    command.robot_anchor_quat_w,
    command.goal_joint_ids,
    NUM_GOAL_FRAMES,
    GOAL_FRAME_STRIDE,
  )


# ---------------------------------------------------------------------------
# Rewards
# ---------------------------------------------------------------------------


def smooth_leg_rate(env: ManagerBasedRlEnv) -> torch.Tensor:
  manager = env.action_manager
  ids = manager.get_term("joint_pos").lower_action_ids
  return leg_rate_cost(manager.action, manager.prev_action, ids)


def _integrated_bodies(env: ManagerBasedRlEnv, cmd: ObjectMotionCommand):
  robot = cmd.robot
  # RewardManager runs after integration but before mj_forward refreshes xquat
  # and cvel. Use integrated qpos/qvel without mutating other reward inputs.
  pose = env.sim.data.qpos[:, robot.indexing.free_joint_q_adr]
  twist = env.sim.data.qvel[:, robot.indexing.free_joint_v_adr]
  quat = pose[:, 3:7]
  return cmd.stability_fk(
    pose[:, :3], quat, robot.data.joint_pos, twist[:, :3],
    quat_apply(quat, twist[:, 3:]), robot.data.joint_vel,
  )


def hand_object_grasp(env: ManagerBasedRlEnv, command_name: str, std: float = 0.06) -> torch.Tensor:
  cmd = _command(env, command_name)
  hands = _integrated_bodies(env, cmd)[0][:, cmd.wrist_ids]
  if getattr(cmd, "_is_articulated_object", False) and getattr(cmd, "hinge_kinematics", None) is not None:
    hk = cmd.hinge_kinematics
    theta = env.sim.data.qpos[:, cmd.object.indexing.joint_q_adr]
    omega = env.sim.data.qvel[:, cmd.object.indexing.joint_v_adr]
    obj_pos, obj_quat, _, _ = hinge_fk_torch(
      theta, omega, hk["anchor_w"], hk["axis_w"], hk["p0_w"], hk["q0_wxyz"]
    )
    obj_pos = obj_pos + env.scene.env_origins
  else:
    pose = env.sim.data.qpos[:, cmd.object.indexing.free_joint_q_adr]
    obj_pos, obj_quat = pose[:, :3], pose[:, 3:]
  return hand_object_grasp_reward(
    hands, obj_pos, obj_quat, cmd.body_pos_w[:, cmd.wrist_ids],
    cmd.object_pos_w, cmd.object_quat_w, cmd.contact_phase, std,
  )


def smooth_pelvis_slip(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  cmd = _command(env, command_name)
  body_pos, body_quat, lin, ang = _integrated_bodies(env, cmd)
  strict = cmd.cfg.smooth_mode == "leg_rate_stab_strict"
  return pelvis_slip_cost(
    matrix_from_quat(body_quat), lin, ang, cmd.anchor_quat_w, cmd.anchor_ang_vel_w,
    cmd.motion_anchor_body_index, cmd.ankle_ids, cmd.sole_offsets, cmd.stance_phase,
    include_foot_tilt=(cmd.cfg.smooth_mode in ("leg_rate_stab_flat", "leg_rate_stab_strict")),
    strict_stability=strict,
    pelvis_pos=body_pos[:, cmd.motion_anchor_body_index, :] if strict else None,
    ref_pelvis_pos=cmd.anchor_pos_w if strict else None,
  )


def _body_kernel(
  env: ManagerBasedRlEnv, command: ObjectMotionCommand, tracking_mode: str,
  error: torch.Tensor, std: float,
) -> torch.Tensor:
  cache = getattr(env, "_tracking_body_weights", None)
  if cache is None:
    cache = env._tracking_body_weights = {}
  names = tuple(command.cfg.body_names)
  key = (tracking_mode, names, error.device, error.dtype)
  if key not in cache:
    cache[key] = build_tracking_body_weights(names, tracking_mode, error.device, error.dtype)
  return torch.exp(-mean_body_error(error, cache[key]) / std**2)


def weighted_body_position_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float, tracking_mode: str
) -> torch.Tensor:
  cmd = _command(env, command_name)
  error = (cmd.body_pos_relative_w - cmd.robot_body_pos_w).square().sum(-1)
  return _body_kernel(env, cmd, tracking_mode, error, std)


def weighted_body_orientation_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float, tracking_mode: str
) -> torch.Tensor:
  cmd = _command(env, command_name)
  error = body_angle_squared(
    matrix_from_quat(cmd.robot_body_quat_w), matrix_from_quat(cmd.body_quat_relative_w)
  )
  return _body_kernel(env, cmd, tracking_mode, error, std)


def weighted_body_linear_velocity_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float, tracking_mode: str
) -> torch.Tensor:
  cmd = _command(env, command_name)
  # mjlab rotates reference world velocities by the anchor yaw offset, with
  # no root-velocity subtraction. The soft5 WM uses the same quat_apply.
  error = (cmd.to_robot_heading(cmd.body_lin_vel_w) - cmd.robot_body_lin_vel_w).square().sum(-1)
  return _body_kernel(env, cmd, tracking_mode, error, std)


def weighted_body_angular_velocity_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float, tracking_mode: str
) -> torch.Tensor:
  cmd = _command(env, command_name)
  error = (cmd.to_robot_heading(cmd.body_ang_vel_w) - cmd.robot_body_ang_vel_w).square().sum(-1)
  return _body_kernel(env, cmd, tracking_mode, error, std)


def _object_errors(env: ManagerBasedRlEnv, command_name: str) -> dict[str, torch.Tensor]:
  command = _command(env, command_name)
  origins = env.scene.env_origins
  return object_tracking_errors(
    command.sim_object_pos_w - origins,
    command.sim_object_quat_w,
    command.sim_object_lin_vel_w,
    command.sim_object_ang_vel_w,
    command.robot_anchor_pos_w - origins,
    command.robot_anchor_quat_w,
    command.object_pos_w - origins,
    command.object_quat_w,
    command.object_lin_vel_w,
    command.object_ang_vel_w,
    command.anchor_pos_w - origins,
    command.anchor_quat_w,
  )


def object_tracking_exp(
  env: ManagerBasedRlEnv, command_name: str, term: str, std: float | None = None,
) -> torch.Tensor:
  """``exp(-err / std^2)`` of one object term; the weight is the RewardTermCfg's."""
  if std is None:
    _, std = OBJECT_REWARD_TERMS[term]
  return torch.exp(-_object_errors(env, command_name)[term] / std**2)


def room_pose_boundary_cost(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  return archived_object_boundary(_object_errors(env, command_name))


def hand_contact_consistency(
  env: ManagerBasedRlEnv, command_name: str, sensor_name: str
) -> torch.Tensor:
  """``1 - mean_hand |any_contact_hand - reference_phase_hand|``."""
  found = env.scene[sensor_name].data.found
  assert found is not None
  left, right = (found > 0).float().chunk(2, dim=-1)
  hand = torch.stack([left.amax(-1), right.amax(-1)], dim=-1)
  return contact_consistency(hand, _command(env, command_name).contact_phase)


# ---------------------------------------------------------------------------
# Terminations
# ---------------------------------------------------------------------------


def _divergence(env: ManagerBasedRlEnv, command_name: str):
  command = _command(env, command_name)
  return object_divergence(
    command.sim_object_pos_w, command.sim_object_quat_w,
    command.object_pos_w, command.object_quat_w,
  )


def object_position_divergence(
  env: ManagerBasedRlEnv, command_name: str, threshold: float
) -> torch.Tensor:
  return _divergence(env, command_name)[0] > threshold


def object_orientation_divergence(
  env: ManagerBasedRlEnv, command_name: str, threshold: float
) -> torch.Tensor:
  return _divergence(env, command_name)[1] > threshold


# ---------------------------------------------------------------------------
# Actions: residual joint targets around the reference
# ---------------------------------------------------------------------------


FLEXION_JOINT_SUFFIXES = (
  "thumb_mcp_joint",
  "index_pip_joint",
  "middle_pip_joint",
  "ring_pip_joint",
  "pinky_pip_joint",
)


class ReferenceResidualAction(JointPositionAction):
  """``target = reference(t) + grip(t) + scale * action``, clamped to joint limits.

  ``t`` is the motion command's current (pre-step) frame — the same frame the
  replay buffer stores as ``motion_time`` — so the world model rebuilds the exact
  processed command as ``action * scale + offset_table[motion_time]``.
  Body joints use 0.25 rad, active fingers 0.15 rad (the A3 hand_delta bound);
  the two neck joints are not policy-controlled and hold their native zero.

  ``grip(t)``: the retargeted fingers rest *on* the object surface (Stage A keeps
  hand-object penetration <= 0.8 mm), so a position target equal to the reference
  produces no squeezing force and a held object slips out under gravity (measured:
  the 1 kg mop leaves the hands within 0.5 s at zero residual). During each hand's
  reviewed contact phase the five flexion joints (thumb MCP, four PIPs) therefore get
  a feed-forward closure of ``grip_closure_rad`` toward flexion, ramped in/out over
  ``grip_ramp_frames`` frames. The residual policy can still trim it.
  """

  def __init__(self, cfg: ReferenceResidualActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    command = _command(env, cfg.command_name)
    names = list(command.motion.fk.joint_names)
    entity_names = self._entity.joint_names
    targets = [entity_names[i] for i in self._target_ids.tolist()]
    if command.cfg.smooth_mode != "none":
      self.lower_action_ids = torch.tensor(
        lower_action_ids(targets), dtype=torch.long, device=self.device
      )
    self._reference_columns = torch.tensor(
      [names.index(n) for n in targets], dtype=torch.long, device=self.device
    )
    # Feed-forward preload / grip closure table (num_frames, num_targets).
    # When Stage A provides SPIDER physics-verified `preload_offset` (smooth finger
    # compression + inward bilateral wrist/arm squeeze), use it directly; otherwise
    # fall back to the legacy 0.12 rad flexion heuristic.
    preload_src = getattr(command.motion, "preload_offset", None)
    limits = self._entity.data.joint_pos_limits[0, self._target_ids].cpu()
    closure = torch.zeros(len(targets))
    side = torch.zeros(len(targets), dtype=torch.long)
    for k, name in enumerate(targets):
      if name.endswith(FLEXION_JOINT_SUFFIXES) and name.startswith(("L_", "R_")):
        lo, hi = float(limits[k, 0]), float(limits[k, 1])
        closure[k] = 1.0 if abs(hi) >= abs(lo) else -1.0  # direction of flexion
        side[k] = 0 if name.startswith("L_") else 1
    if isinstance(preload_src, torch.Tensor):
      self._grip_table = preload_src[:, self._reference_columns].to(self.device)
      self.uses_spider_preload = True
    else:
      phase = command.motion.contact_phase.float().cpu()  # (T, 2)
      ramp = max(int(cfg.grip_ramp_frames), 1)
      kernel = torch.ones(1, 1, 2 * ramp + 1) / (2 * ramp + 1)
      ends = getattr(command.motion, "motion_ends", None)
      seg_ends = ends.cpu().tolist() if isinstance(ends, torch.Tensor) and ends.numel() > 0 else [len(phase)]
      seg_starts = [0, *seg_ends[:-1]]
      smooth_parts = [
        torch.nn.functional.conv1d(
          torch.nn.functional.pad(phase[lo:hi].T[:, None], (ramp, ramp), mode="replicate"),
          kernel,
        )[:, 0].T
        for lo, hi in zip(seg_starts, seg_ends, strict=True)
      ]
      smooth = torch.cat(smooth_parts, dim=0)  # (T, 2)
      grip = cfg.grip_closure_rad * closure[None] * smooth[:, side]
      self._grip_table = grip.to(self.device)
      self.uses_spider_preload = False
    self.grip_joint_names = [n for n, c in zip(targets, closure.tolist(), strict=True) if c]

  @property
  def reference_columns(self) -> torch.Tensor:
    return self._reference_columns

  def offset_table(self) -> torch.Tensor:
    """Per-frame absolute offset ``reference + grip`` (num_frames, num_targets)."""
    command = _command(self._env, self.cfg.command_name)
    return command.motion.joint_pos[:, self._reference_columns] + self._grip_table

  def reference(self) -> torch.Tensor:
    command = _command(self._env, self.cfg.command_name)
    t = command.time_steps
    return command.motion.joint_pos[t][:, self._reference_columns] + self._grip_table[t]

  def process_actions(self, actions: torch.Tensor):
    self._raw_actions[:] = actions
    target = self._raw_actions * self._scale + self.reference()
    limits = self._entity.data.joint_pos_limits[:, self._target_ids]
    self._processed_actions = torch.clamp(target, limits[..., 0], limits[..., 1])


@dataclass(kw_only=True)
class ReferenceResidualActionCfg(JointPositionActionCfg):
  command_name: str = "motion"
  grip_closure_rad: float = 0.12
  grip_ramp_frames: int = 5

  def build(self, env: ManagerBasedRlEnv) -> ReferenceResidualAction:
    return ReferenceResidualAction(self, env)
