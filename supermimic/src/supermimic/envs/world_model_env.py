"""Differentiable world model environment for motion tracking.

Replaces the physics simulator with a learned ``Dynamics`` + ``StateRepresentation``
while a reference motion clip supplies per-frame goals. The env holds state only
after ``reset()``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from supermimic.control_profile import apply_action_lpf
from supermimic.tasks.a3.joint_groups import a3_action_lpf_vector, action_filter_enabled
from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td
from supermimic.utils.object_helpers import object_divergence

if TYPE_CHECKING:
  from mjlab.rl import RslRlVecEnvWrapper

  from supermimic.models import Dynamics
  from supermimic.replay_buffer import ReplayBuffer
  from supermimic.representations import StateRepresentation


class WorldModelEnv:
  """Differentiable world model env for motion tracking.

  Observations hold the sensor ``history`` (B, history_length, sensor_dim), the
  privileged ``critic`` input and one ``goal_<name>`` per task. ``task_specs[0]``
  is the motion task, whose goal is the actor half of the motion target.
  """

  def __init__(
    self,
    dynamics: Dynamics,
    representation: StateRepresentation,
    env: RslRlVecEnvWrapper,
    task_specs: list[TaskSpec],
    history_length: int,
    termination_softness: float,
    action_offset_table: torch.Tensor | None = None,
    action_lpf_alpha: float = 1.0,
    action_lpf_profile: str = "uniform_body",
    mask_clip_end: bool = False,
  ) -> None:
    assert task_specs[0].name == "motion", "task_specs[0] must be the motion task"
    self.dynamics = dynamics
    self.representation = representation
    self.task_specs = task_specs
    self.history_length = history_length
    # Per-frame residual action offsets (reference joint targets), see Dynamics.
    self.action_offset_table = action_offset_table
    self._action_lpf_alpha: torch.Tensor | None = None
    self.mask_clip_end = mask_clip_end
    if action_filter_enabled(action_lpf_profile, action_lpf_alpha):
      manager = env.unwrapped.action_manager
      names = [
        name for term in manager.active_terms for name in manager.get_term(term).target_names
      ]
      if len(names) != env.num_actions:
        raise ValueError("Expected one controlled joint name per action")
      self._action_lpf_alpha = manager.action.new_tensor(
        a3_action_lpf_vector(names, action_lpf_profile, action_lpf_alpha)
      )

    # Analytic per-step reward ceiling: positive tracking-reward weights, dt-scaled.
    self.max_step_reward = env.unwrapped.step_dt * sum(
      term.weight for term in env.cfg.rewards.values() if term.weight > 0.0
    )

    # Reference-motion buffers.
    motion_cmd = env.unwrapped.command_manager.get_term("motion")
    self.motion = motion_cmd.motion
    self._anchor_index = motion_cmd.motion_anchor_body_index

    if termination_softness <= 0.0:
      raise ValueError(
        f"termination_softness must be positive, got {termination_softness}"
      )
    terms = env.cfg.terminations
    self._termination_softness = termination_softness
    self._anchor_pos_threshold = terms["anchor_pos"].params["threshold"]
    self._anchor_ori_threshold = terms["anchor_ori"].params["threshold"]

    # Object world model: reference object state drives the object reward and the
    # soft object-drop / pose-divergence termination mirroring the sim's rules.
    # Strict checks (class attribute + real tensor) so mocks never opt in.
    self.has_object = getattr(type(representation), "has_object", False) is True and (
      isinstance(getattr(self.motion, "object_pos_w", None), torch.Tensor)
    )
    self._object_pos_threshold = None
    self._object_ori_threshold = None
    if self.has_object:
      if "object_pos" in terms:
        self._object_pos_threshold = terms["object_pos"].params["threshold"]
      if "object_ori" in terms:
        self._object_ori_threshold = terms["object_ori"].params["threshold"]
    self.step_info: dict[str, torch.Tensor] = {}

  def reset(self, batch: TensorDict) -> TensorDict:
    """Reset state, goals and sensor history to ``batch``."""
    full_states = batch["state"]
    self.aux_state = self.representation.extract_aux_state(full_states).detach()
    self.rep_state = self.representation.represent(full_states).detach()
    self.joint_state = self.representation.joint_state(self.rep_state)
    # Applied residuals before per-joint scale, reference offset and joint limits.
    self.last_actions = batch["prev_action"].detach()
    self.sim_ctx = batch["sim_ctx"]
    self.motion_times = batch["motion_time"]
    if self.mask_clip_end:
      self._past_clip_end = torch.zeros_like(self.motion_times, dtype=torch.bool)
      self.last_step_valid = (~self._past_clip_end).float()
    self._update_goal()
    if self.history_length > 1:
      self._past_sensors = self._warmstart_past_sensors(batch)
    self._latest_sensor = self._synth_sensor()
    return self.get_observations()

  def apply_action_lpf(self, raw: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
    """Shared by collection, evaluation and differentiable imagination."""
    return apply_action_lpf(raw, previous, self._action_lpf_alpha)

  @property
  def past_clip_end(self) -> torch.Tensor:
    return self._past_clip_end

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
    """Advance one step. Termination and reward score the post-step state against
    the pre-step reference frame, as the simulator does before advancing the clip."""
    if self.mask_clip_end:
      self.last_step_valid = (~self._past_clip_end).float()
    applied = self.apply_action_lpf(actions, self.last_actions)
    if self.action_offset_table is None:
      self.aux_state, self.rep_state = self.dynamics(
        self.rep_state, applied, self.aux_state, self.sim_ctx
      )
    else:
      self.aux_state, self.rep_state = self.dynamics(
        self.rep_state,
        applied,
        self.aux_state,
        self.sim_ctx,
        self.action_offset_table[self.motion_times],
      )
    self.joint_state = self.representation.joint_state(self.rep_state)
    term_prob = self._compute_term_prob(
      self.aux_state,
      *self._ref_body_state[:2],
      ref_object=self._ref_object_state if self.has_object else None,
    )
    if self.has_object:
      parts = {}
      rewards = self.representation.compute_wm_reward_from_reference(
        self.rep_state,
        self.aux_state,
        self.joint_state,
        applied,
        self.last_actions,
        *self._ref_body_state,
        ref_object=self._ref_object_state,
        reward_parts=parts,
        stance_phase=(
          self.motion.stance_phase[self.motion_times]
          if self.representation.smooth_mode in ("leg_rate_stab", "leg_rate_stab_flat", "leg_rate_stab_strict") else None
        ),
      )
      self.step_info = {k: v.mean().detach() for k, v in parts.items()}
      if "hand_object_grasp" in self.step_info:
        self.step_info["wm_hand_object_grasp"] = self.step_info.pop("hand_object_grasp")
      self.step_info["term_prob"] = term_prob.mean().detach()
    else:
      rewards = self.representation.compute_wm_reward_from_reference(
        self.rep_state,
        self.aux_state,
        self.joint_state,
        applied,
        self.last_actions,
        *self._ref_body_state,
      )
    self.last_actions = applied

    self._compute_commands()

    if self.history_length > 1:
      self._past_sensors = torch.cat(
        [self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)], dim=1
      )
    self._latest_sensor = self._synth_sensor()

    return self.get_observations(), rewards, term_prob

  def _synth_sensor(self) -> torch.Tensor:
    """Synthesize the actor's sensor from the current WM state."""
    return self.representation.compute_actor_sensor(
      self.rep_state,
      self.sim_ctx,
      aux_state=self.aux_state,
      joint_state=self.joint_state,
      last_action=self.last_actions,
      include_last_action=self._action_lpf_alpha is not None,
      noisy=True,
    )

  def critic_observation(
    self, rep_state: torch.Tensor, wm_goal: torch.Tensor,
    sim_ctx: torch.Tensor, last_action: torch.Tensor,
  ) -> torch.Tensor:
    parts = [rep_state, wm_goal, sim_ctx]
    if self._action_lpf_alpha is not None:
      parts.append(last_action)
    return torch.cat(parts, dim=-1)

  def get_observations(self) -> TensorDict:
    history = self._latest_sensor.unsqueeze(1)
    if self.history_length > 1:
      history = torch.cat([self._past_sensors, history], dim=1)
    critic = self.critic_observation(self.rep_state, self._wm_goal_obs, self.sim_ctx, self.last_actions)
    return build_actor_obs_td(self._task_goal_obs, history, critic)

  def _compute_term_prob(
    self,
    aux_state: torch.Tensor,
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
    ref_object: tuple[torch.Tensor, ...] | None = None,
  ) -> torch.Tensor:
    """Soft termination from the real threshold rules.

    With an object world model, the object position / orientation divergence from
    the reference (the sim's ``object_pos`` / ``object_ori`` terminations: a drop,
    a knock-away or a toppled mop) joins the anchor rules, so BPTT gradients
    through the survival mask directly penalise losing the object.
    """
    anchor_pos_w = ref_body_pos_w[:, self._anchor_index]
    anchor_quat_w = ref_body_quat_w[:, self._anchor_index]
    root_pos, root_quat = aux_state[..., :3], aux_state[..., 3:7]
    height_error = (anchor_pos_w[..., 2] - root_pos[..., 2]).abs()
    # Gravity's z in a body frame is 2(x^2 + y^2) - 1 for a unit quaternion.
    ref_gravity_z = 2 * (anchor_quat_w[..., 1:3] ** 2).sum(-1) - 1.0
    root_gravity_z = 2 * (root_quat[..., 1:3] ** 2).sum(-1) - 1.0
    tilt_error = (ref_gravity_z - root_gravity_z).abs()
    normalized_error = torch.maximum(
      height_error / self._anchor_pos_threshold,
      tilt_error / self._anchor_ori_threshold,
    )
    if ref_object is not None:
      pos_error, ori_error = object_divergence(
        aux_state[..., 7:10], aux_state[..., 10:14], ref_object[0], ref_object[1]
      )
      if self._object_pos_threshold is not None:
        normalized_error = torch.maximum(
          normalized_error, pos_error / self._object_pos_threshold
        )
      if self._object_ori_threshold is not None:
        normalized_error = torch.maximum(
          normalized_error, ori_error / self._object_ori_threshold
        )
    return torch.sigmoid((normalized_error - 1.0) / self._termination_softness)

  def _compute_commands(self) -> None:
    """Advance the reference clip one frame (clamped at clip ends) and refresh."""
    next_motion_times = self.motion_times + 1
    # Membership in the sorted clip ends; torch.isin syncs the host on long lists.
    ends = self.motion.motion_ends
    pos = torch.searchsorted(ends, next_motion_times).clamp(max=ends.numel() - 1)
    at_end = ends[pos] == next_motion_times
    if self.mask_clip_end:
      self._past_clip_end = self._past_clip_end | at_end
    self.motion_times = torch.where(at_end, self.motion_times, next_motion_times)
    self._update_goal()

  def _update_goal(self) -> None:
    """Compute the reference body state at ``motion_times`` and rebuild goals."""
    self._ref_body_state = self.motion.body_state(self.motion_times)
    if self.has_object:
      self._ref_object_state = self.motion.object_state(self.motion_times)
    self._wm_goal_obs, actor_goal = self.representation.compute_wm_goal(
      self.motion, self.motion_times, self.aux_state
    )
    self._task_goal_obs = {"motion": actor_goal}
    for ts in self.task_specs[1:]:
      self._task_goal_obs[ts.name] = ts.extract_training_goal(
        self.motion, self.motion_times, self.aux_state
      )

  def _warmstart_past_sensors(self, batch: TensorDict) -> torch.Tensor:
    """Noise the sampled predecessor window; clamp-padded slots (before the
    episode start) share the oldest real frame's single noise realization, the
    way the real-sim ring's reset padding does."""
    noisy = self.representation.add_proprio_noise(batch["sensor_window"][:, :-1])
    pad = batch["pad_mask"][:, :-1]  # padding is a leading run (sample_causal)
    first_real = (~pad).int().argmax(dim=1)
    shared = noisy[torch.arange(len(noisy), device=noisy.device), first_real]
    return torch.where(pad.unsqueeze(-1), shared.unsqueeze(1), noisy)


def sample_start(
  buffer: ReplayBuffer, history_length: int, batch_size: int
) -> TensorDict:
  """Start states for :meth:`WorldModelEnv.reset`. With history_length > 1 each carries
  ``sensor_window``, the H frames ending at it, and ``pad_mask``, their padded slots."""
  if history_length == 1:
    return buffer.sample(1, batch_size).squeeze(1)
  window, padded = buffer.sample_causal(history_length, batch_size)
  return window[:, -1].set("sensor_window", window["actor_obs"]).set("pad_mask", padded)
