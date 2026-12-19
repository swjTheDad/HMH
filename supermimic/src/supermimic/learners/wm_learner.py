"""World model learner (supervised training)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from supermimic.learners.learner_utils import (
  CapturedUpdate,
  _optimize_step,
  build_optimizers,
  graph_state,
)

if TYPE_CHECKING:
  from supermimic.models import Dynamics
  from supermimic.representations import StateRepresentation


@dataclass
class WorldModelLearnerCfg:
  lr: float = 2e-4
  num_batches: int = 10
  batch_size: int = 2048
  horizon: int = 8

  # Loss Weights (Bryson's Rule) — integrated root pose, both representations
  nominal_error_root_pose_pos: float = 0.01
  nominal_error_root_pose_ori: float = 0.02

  # Loss Weights — gencoord representation
  nominal_error_joint_pos: float = 0.1
  nominal_error_joint_vel: float = 3.14

  # Loss Weights — maxcoord representation
  nominal_error_body_pos: float = 0.05
  nominal_error_body_rot: float = 0.1
  nominal_error_body_vel: float = 1.0
  nominal_error_body_avel: float = 3.14

  # Loss Weights — rigid object (gencoord_object / SuperMimic-ObjWM)
  nominal_error_obj_pos: float = 0.02
  nominal_error_obj_ori: float = 0.05
  nominal_error_obj_vel: float = 0.5
  nominal_error_obj_avel: float = 1.57
  contact_loss_weight: float = 1.0
  """Weight of the next-step hand-object contact BCE, added to the Bryson loss."""


class WorldModelLearner:
  """Trainer for World Model (Supervised)."""

  def __init__(
    self,
    dynamics: Dynamics,
    representation: StateRepresentation,
    cfg: WorldModelLearnerCfg,
    device: str = "cpu",
    action_offset_table: torch.Tensor | None = None,
    *, scheduled: bool = False,
  ) -> None:
    self.dynamics = dynamics
    self.representation = representation
    self.cfg = cfg
    self.device = device
    # (num_motion_frames, num_actions) per-frame action offsets for residual
    # control around a reference; indexed by the replay buffer's motion_time.
    self.action_offset_table = action_offset_table

    self._all_params = list(dynamics.parameters())
    self.optimizers = build_optimizers([dynamics], self.cfg.lr, device=self.device, scheduled=scheduled)

    # Bryson's rule: each named channel group is weighted 1 / nominal_error^2.
    self.loss_group_weights = {
      name: 1.0 / getattr(cfg, attr) ** 2
      for name, attr in representation.LOSS_WEIGHT_CONFIG.items()
    }
    # Non-MSE losses (e.g. contact BCE) the representation scores separately.
    self.extra_loss_weights = {
      name: float(getattr(cfg, attr))
      for name, attr in getattr(type(representation), "EXTRA_LOSS_CONFIG", {}).items()
    }

    self._compiled_rollout = torch.compile(self._rollout)
    self._compiled_compute_losses = torch.compile(self._compute_losses)
    self._compiled_represent = torch.compile(self.representation.represent)
    self._captured_update = CapturedUpdate(
      self._update_from,
      lambda: graph_state([dynamics, representation], self.optimizers),
    )

  def action_offsets(self, motion_times: torch.Tensor) -> torch.Tensor | None:
    """Per-sample action offsets at ``motion_times`` (None without a table)."""
    if self.action_offset_table is None:
      return None
    return self.action_offset_table[motion_times]

  def update_normalization(
    self,
    states: torch.Tensor,
    actions: torch.Tensor,
    motion_times: torch.Tensor | None = None,
  ) -> None:
    """Update the dynamics state/action normalizers from fresh collected data.

    ``actions`` are applied residuals from the replay buffer. The
    action normalizer sees proc (matching what ``forward`` feeds the MLP after
    ``Dynamics.proc``), including the per-frame residual offsets when a table is
    configured (``motion_times`` then required).
    """
    rep_states = self.representation.represent(states)
    rep_states_flat = rep_states.reshape(-1, rep_states.shape[-1])
    actions_flat = actions.reshape(-1, actions.shape[-1])
    offsets = None
    if self.action_offset_table is not None:
      if motion_times is None:
        raise ValueError("motion_times are required with an action offset table")
      offsets = self.action_offsets(motion_times.reshape(-1))

    # EmpiricalNormalization.update is a no-op in eval mode; toggle to train
    # for the updates and restore afterward.
    normalizers = self.dynamics.normalizers()
    for n in normalizers:
      n.train()

    self.dynamics.state_normalizer.update(rep_states_flat)
    self.dynamics.action_normalizer.update(self.dynamics.proc(actions_flat, offsets))

    for n in normalizers:
      n.eval()

  def update(self, data: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
    self.dynamics.train()
    for p in self._all_params:
      p.requires_grad_(True)
    keys = ["state", "action", "sim_ctx"]
    if self.action_offset_table is not None:
      keys.append("motion_time")
    batches = torch.stack([td.select(*keys) for td in data])
    return self._captured_update(batches)

  def _update_from(self, batches: TensorDict) -> dict[str, torch.Tensor]:
    stats = []

    for td in batches.unbind(0):
      full_states = td["state"]
      actions = td["action"]
      offsets = (
        self.action_offsets(td["motion_time"])
        if self.action_offset_table is not None
        else None
      )

      all_rep_states = self._compiled_represent(full_states)

      all_aux_states = self.representation.extract_aux_state(full_states)
      init_rep_state = all_rep_states[:, 0, :]
      init_aux = all_aux_states[:, 0, :]

      sim_ctx = td["sim_ctx"][:, 0]

      pred_rep_states, pred_aux_states = self._compiled_rollout(
        init_rep_state, actions, init_aux, sim_ctx, offsets
      )

      # 2. Vectorized Loss Calculation (always FP32, compiled for kernel fusion)
      loss_state, group_mse = self._compiled_compute_losses(
        pred_rep_states,
        pred_aux_states,
        all_rep_states[:, 1:],
        all_aux_states[:, 1:],
      )

      # 3. Backprop
      _optimize_step(self.optimizers, loss_state, self._all_params, max_norm=1.0)

      # 4. Logging
      stats.append(torch.cat([loss_state.unsqueeze(0), group_mse]).detach())

    names = ["state", *self.loss_group_weights, *self.extra_loss_weights]
    means = torch.stack(stats).mean(0)
    return {f"Loss/{name}": m for name, m in zip(names, means, strict=True)}

  def _rollout(
    self,
    init_rep_state: torch.Tensor,
    actions: torch.Tensor,
    init_aux: torch.Tensor,
    sim_ctx: torch.Tensor,
    action_offsets: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Autoregressive rollout over the window's actions.

    The prediction from the last action is never scored, so the rollout stops
    one step short. ``action_offsets`` (B, L, A) are per-step residual offsets.

    Returns:
      (pred_rep_states, pred_aux_states), stacked on dim 1.
    """
    rep_state, aux = init_rep_state, init_aux
    pred_rep_states: list[torch.Tensor] = []
    pred_aux_states: list[torch.Tensor] = []
    for k in range(actions.shape[1] - 1):
      if action_offsets is None:
        aux, rep_state = self.dynamics(rep_state, actions[:, k], aux, sim_ctx)
      else:
        aux, rep_state = self.dynamics(
          rep_state, actions[:, k], aux, sim_ctx, action_offsets[:, k]
        )
      pred_rep_states.append(rep_state)
      pred_aux_states.append(aux)
    return torch.stack(pred_rep_states, dim=1), torch.stack(pred_aux_states, dim=1)

  def _compute_losses(
    self,
    pred_rep_states: torch.Tensor,
    pred_aux_states: torch.Tensor,
    gt_rep_states: torch.Tensor,
    gt_aux_states: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    # Squared error per named channel group. Bryson's rule scales each group by
    # its weight; the state loss is the plain mean over every channel.
    loss_blocks = self.representation.loss_blocks
    pred_blocks = loss_blocks(pred_rep_states, pred_aux_states)
    gt_blocks = loss_blocks(gt_rep_states, gt_aux_states)
    sq_errs = {name: (pred_blocks[name] - gt_blocks[name]) ** 2 for name in pred_blocks}
    group_mse = torch.stack([sq.mean() for sq in sq_errs.values()])
    # Filled on the device: a captured update cannot copy from the host.
    widths = torch.stack(
      [group_mse.new_full((), sq.shape[-1]) for sq in sq_errs.values()]
    )
    weights = torch.stack(
      [group_mse.new_full((), self.loss_group_weights[name]) for name in sq_errs]
    )
    loss_state = (group_mse * weights * widths).sum() / widths.sum()
    if not self.extra_loss_weights:
      return loss_state, group_mse
    extras = self.representation.extra_losses(pred_rep_states, gt_rep_states)
    extra_values = torch.stack([extras[name] for name in self.extra_loss_weights])
    extra_weights = torch.stack(
      [group_mse.new_full((), w) for w in self.extra_loss_weights.values()]
    )
    loss = loss_state + (extra_values * extra_weights).sum()
    return loss, torch.cat([group_mse, extra_values])
