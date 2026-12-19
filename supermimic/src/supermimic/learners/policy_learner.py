"""Policy learners using a differentiable world model."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn as nn
from tensordict import TensorDict

from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.learners.learner_utils import (
  CapturedUpdate,
  _optimize_step,
  build_optimizers,
  graph_state,
)


@dataclass
class BpttPolicyLearnerCfg:
  lr: float = 2e-4
  num_batches: int = 1
  batch_size: int = 4096
  horizon: int = 32
  gamma: float = 1.0
  survival_masking: bool = True
  beta2: float = 0.95  # faster Adam EMA recovery after gradient spikes
  grad_clip_value: float = 0.1  # per-parameter gradient element clipping


@dataclass
class ActorCriticPolicyLearnerCfg(BpttPolicyLearnerCfg):
  gamma: float = 0.99
  lam: float = 0.95


def gae_returns(
  values: torch.Tensor,
  last_value: torch.Tensor,
  rewards: torch.Tensor,
  dones: torch.Tensor,
  gamma: float,
  lam: float,
  step_valid: torch.Tensor | None = None,
) -> torch.Tensor:
  """GAE returns ``A_t + V(s_t)`` of a time-major rollout. A soft done ``p_t``
  discounts the next state by ``(1 - p_t) * gamma``."""
  returns = torch.empty_like(values)
  advantage = 0.0
  next_value = last_value
  for t in reversed(range(values.shape[0])):
    not_done = 1.0 - dones[t]
    delta = rewards[t] + not_done * gamma * next_value - values[t]
    advantage = delta + not_done * gamma * lam * advantage
    if step_valid is not None:
      # An invalid successor has zero advantage, but its state value is
      # the time-limit bootstrap of the preceding valid transition.
      advantage = torch.where(step_valid[t].bool(), advantage, 0.0)
    returns[t] = advantage + values[t]
    next_value = values[t]
  return returns


class BpttPolicyLearner:
  """Policy Learner using direct Backpropagation Through Time (BPTT)."""

  def __init__(
    self,
    policy: nn.Module,
    wm_env: WorldModelEnv,
    cfg: BpttPolicyLearnerCfg,
    device: str = "cpu",
    *, scheduled: bool = False,
  ):
    self.actor = policy
    self.wm_env = wm_env
    self.cfg = cfg
    self.actor_params = list(self.actor.parameters())
    self.actor_optimizers = build_optimizers(
      [self.actor], self.cfg.lr, betas=(0.9, self.cfg.beta2), device=device, scheduled=scheduled
    )
    self._rollout_actor = (
      torch.compile(self.actor) if torch.device(device).type == "cuda" else self.actor
    )
    self._captured_update = CapturedUpdate(self._update_from, self._graph_state)

  def update(self, starts: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
    self.actor.train()
    for module in (self.wm_env.dynamics, self.wm_env.representation):
      module.eval()
      module.requires_grad_(False)
    return self._captured_update(torch.stack(list(starts)))

  def _update_from(self, starts: TensorDict) -> dict[str, torch.Tensor]:
    totals: dict[str, torch.Tensor] = {}
    for start in starts.unbind(0):
      for k, v in self._train_batch(start).items():
        totals[k] = totals[k] + v if k in totals else v
    n = starts.shape[0]
    reward = totals.pop("return") / self.cfg.horizon / n / self.wm_env.representation.dt
    return {"Policy/reward": reward} | {f"Policy/{k}": v / n for k, v in totals.items()}

  def _train_batch(self, start: TensorDict) -> dict[str, torch.Tensor]:
    """Imagine one rollout from ``start`` and take one actor step on its return."""
    cfg = self.cfg
    obs = self.wm_env.reset(start)
    ret, aux_loss, survival = 0.0, 0.0, 1.0
    rollout: list[TensorDict] = []
    mask_end = getattr(self.wm_env, "mask_clip_end", False) is True
    if mask_end:
      bootstrap_obs = obs["critic"]
      bootstrap_weight = torch.zeros_like(bootstrap_obs[..., 0])
    # Imagined per-term diagnostics (object/contact reward parts, termination).
    info_totals: dict[str, torch.Tensor] = {}
    for t in range(cfg.horizon):
      with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
        actions = self._rollout_actor(obs).float()
      next_obs, reward, term_prob = self.wm_env.step(actions)
      info = getattr(self.wm_env, "step_info", None)
      if isinstance(info, dict):
        for k, v in info.items():
          info_totals[k] = info_totals[k] + v if k in info_totals else v
      step = {"critic": obs["critic"], "reward": reward, "done": term_prob}
      if mask_end:
        valid = self.wm_env.last_step_valid
        step["valid"] = valid
        ret = ret + cfg.gamma**t * survival * valid * reward
      else:
        ret = ret + cfg.gamma**t * survival * reward
      rollout.append(TensorDict(step, batch_size=reward.shape).detach())
      step_aux = getattr(self.actor, "auxiliary_loss", lambda: 0.0)()
      aux_loss = aux_loss + (valid * step_aux if mask_end else step_aux)
      if cfg.survival_masking:
        survival = survival * (1 - term_prob)
      if mask_end:
        # Select exactly one successor per row: the first clip boundary or
        # the horizon, whichever arrives first. Evaluate the critic once.
        boundary = self.wm_env.past_clip_end | (t == cfg.horizon - 1)
        take = valid.bool() & boundary
        bootstrap_obs = torch.where(take.unsqueeze(-1), next_obs["critic"], bootstrap_obs)
        alive = survival if cfg.survival_masking else 1 - term_prob
        bootstrap_weight = torch.where(take, cfg.gamma**(t + 1) * alive, bootstrap_weight)
      obs = next_obs
    if mask_end:
      ret = ret + bootstrap_weight * self._bootstrap_value(bootstrap_obs)
    else:
      ret = ret + self._bootstrap(obs, survival, term_prob)
    loss = (-ret + aux_loss).mean()
    grad_norm = _optimize_step(
      self.actor_optimizers, loss, self.actor_params, 1.0, cfg.grad_clip_value
    )
    return {
      "return": ret.mean().detach(),
      "grad_norm": grad_norm,
      **self._fit_critic(rollout, obs),
      **getattr(self.actor, "auxiliary_stats", lambda: {})(),
      **{f"wm_{k.removeprefix('wm_')}": v / cfg.horizon for k, v in info_totals.items()},
    }

  def _bootstrap_value(self, critic_obs: torch.Tensor) -> torch.Tensor | float:
    return 0.0

  def _bootstrap(
    self, obs: TensorDict, survival: torch.Tensor, term_prob: torch.Tensor
  ) -> torch.Tensor | float:
    """Value of the rollout's last state, discounted into its return."""
    del obs, survival, term_prob
    return 0.0

  def _fit_critic(
    self, rollout: list[TensorDict], last_obs: TensorDict
  ) -> dict[str, torch.Tensor]:
    """Fit a critic to the rollout after the actor step."""
    del rollout, last_obs
    return {}

  def _graph_state(self) -> list[torch.Tensor]:
    """What the captured update reads that Python can rebind."""
    wm = self.wm_env
    modules = [self.actor, wm.dynamics, wm.representation]
    return graph_state(modules, self.actor_optimizers)


class ActorCriticPolicyLearner(BpttPolicyLearner):
  """Actor-critic variant that adds a critic bootstrap and GAE critic update."""

  def __init__(
    self,
    policy: nn.Module,
    critic: nn.Module,
    wm_env: WorldModelEnv,
    cfg: ActorCriticPolicyLearnerCfg,
    device: str = "cpu",
    *, scheduled: bool = False,
  ):
    super().__init__(policy, wm_env, cfg, device, scheduled=scheduled)
    self.critic = critic
    self.critic_optimizers = build_optimizers([critic], self.cfg.lr, device=device, scheduled=scheduled)
    self._v_max = self.wm_env.max_step_reward / (1 - self.cfg.gamma)

  def _bootstrap_value(self, critic_obs: torch.Tensor) -> torch.Tensor:
    self.critic.requires_grad_(False)
    return self.critic(critic_obs).clamp(max=self._v_max).squeeze(-1)

  def _bootstrap(
    self, obs: TensorDict, survival: torch.Tensor, term_prob: torch.Tensor
  ) -> torch.Tensor:
    value = self._bootstrap_value(obs["critic"])
    alive = survival if self.cfg.survival_masking else 1.0 - term_prob
    return self.cfg.gamma**self.cfg.horizon * value * alive

  def _fit_critic(
    self, rollout: list[TensorDict], last_obs: TensorDict
  ) -> dict[str, torch.Tensor]:
    steps = torch.stack(rollout)
    with torch.no_grad():
      values = self.critic(steps["critic"])
      last_value = self.critic(last_obs["critic"])
    valid = steps["valid"].unsqueeze(-1) if "valid" in steps.keys() else None
    returns = gae_returns(
      values,
      last_value,
      steps["reward"].unsqueeze(-1),
      steps["done"].unsqueeze(-1),
      self.cfg.gamma,
      self.cfg.lam,
      valid,
    ).clamp(max=self._v_max)
    obs, returns = steps["critic"].flatten(0, 1), returns.flatten(0, 1)
    if valid is None:
      perm = torch.randperm(len(returns) // 4 * 4, device=returns.device)
      batches = perm.view(4, -1)
    else:
      valid = valid.flatten(0, 1)
      perm = torch.randperm(len(returns), device=returns.device)
      batches = perm.tensor_split(min(4, len(returns)))
    self.critic.requires_grad_(True)
    losses = []
    for _ in range(5):
      for idx in batches:
        error = (returns[idx] - self.critic(obs[idx])).pow(2)
        loss = error.mean() if valid is None else (valid[idx] * error).sum() / valid[idx].sum().clamp_min(1)
        _optimize_step(
          self.critic_optimizers, loss, self.critic.parameters(), max_norm=1.0
        )
        losses.append(loss.detach())
    return {"value_function": torch.stack(losses).mean()}

  def _graph_state(self) -> list[torch.Tensor]:
    return super()._graph_state() + graph_state([self.critic], self.critic_optimizers)
