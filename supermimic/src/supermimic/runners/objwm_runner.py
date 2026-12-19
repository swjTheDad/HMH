"""SuperMimic runner with multi-GPU DDP support, wall-clock budget, checkpoints and JSONL metrics.

The training loop is SuperMimic's (real-sim collection -> world-model update ->
BPTT/actor-critic policy update through the world model). When launched under
``torchrun`` (``torch.distributed.is_initialized()``), each rank steps its own GPU
MuJoCo-Warp environment batch (e.g. 4 x 1024 = 4096 parallel envs). Parameters are
averaged after each learner round. Empirical normalizers and return-based reset
probabilities are synchronized periodically
in-place, and rank 0 writes ``metrics.jsonl`` and atomic checkpoints.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist
import wandb

from supermimic.envs.world_model_env import sample_start
from supermimic.learners.optim import HoldCosineSchedule, set_optimizers_lr
from supermimic.runners.supermimic_runner import Ratio, SuperMimicRunner


def _to_float(v):
  if isinstance(v, torch.Tensor):
    return float(v.detach().float().mean().item())
  if isinstance(v, (int, float)):
    return float(v)
  return v


def _is_dist() -> bool:
  return dist.is_initialized() and dist.get_world_size() > 1


class ObjWMRunner(SuperMimicRunner):
  ema_decay: float = 0.997

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.actor_ema = copy.deepcopy(self.policy_learner.actor).to(self.device).eval()
    self.actor_ema.requires_grad_(False)
    self.rank = dist.get_rank() if _is_dist() else 0
    self.world_size = dist.get_world_size() if _is_dist() else 1
    if _is_dist():
      self.broadcast_parameters(src=0)

  @torch.no_grad()
  def _update_actor_ema(self) -> None:
    decay = self.ema_decay
    for p_ema, p in zip(
      self.actor_ema.parameters(), self.policy_learner.actor.parameters(), strict=True
    ):
      p_ema.data.lerp_(p.data, 1.0 - decay)

  @torch.no_grad()
  def _sync_ema_buffers(self) -> None:
    for b_ema, b in zip(
      self.actor_ema.buffers(), self.policy_learner.actor.buffers(), strict=True
    ):
      b_ema.data.copy_(b.data)

  @torch.no_grad()
  def broadcast_parameters(self, src: int = 0) -> None:
    """Broadcast initial model weights & buffers from ``src`` so all ranks start identical."""
    if not _is_dist():
      return
    modules = [self._dynamics, self.policy_learner.actor, self.actor_ema]
    critic = getattr(self.policy_learner, "critic", None)
    if critic is not None:
      modules.append(critic)
    for mod in modules:
      for t in [*mod.parameters(), *mod.buffers()]:
        if t.is_cuda:
          dist.broadcast(t.data, src=src)

  @torch.no_grad()
  def sync_distributed_parameters(self) -> None:
    """In-place coalesced all_reduce of all model parameters outside CUDA graphs.

    Preserves every tensor's ``data_ptr()`` so ``CapturedUpdate`` graphs remain
    valid while keeping weights identical across DDP ranks after each update.
    """
    if not _is_dist():
      return
    modules = [self._dynamics, self._representation, self.policy_learner.actor]
    critic = getattr(self.policy_learner, "critic", None)
    if critic is not None:
      modules.append(critic)
    seen: set[int] = set()
    params: list[torch.Tensor] = []
    for mod in modules:
      for p in mod.parameters():
        if p.is_cuda and id(p) not in seen:
          seen.add(id(p))
          params.append(p)
    if not params:
      return
    flat = torch.cat([p.data.reshape(-1).float() for p in params])
    dist.all_reduce(flat, op=dist.ReduceOp.AVG)
    offset = 0
    for p in params:
      numel = p.numel()
      p.data.copy_(flat[offset : offset + numel].view_as(p.data).to(p.dtype))
      offset += numel

  def all_normalizers(self) -> list[torch.nn.Module]:
    norms = list(self._dynamics.normalizers())
    for mod in (*self.policy_learner.actor.modules(), *self.actor_ema.modules()):
      if hasattr(mod, "_mean") and hasattr(mod, "_var") and hasattr(mod, "_std") and mod not in norms:
        norms.append(mod)
    return norms

  @torch.no_grad()
  def sync_distributed_stats(self) -> None:
    """In-place sync of EmpiricalNormalization buffers & ReturnSampler across DDP ranks.

    All updates use ``copy_`` in-place so tensor data pointers captured by CUDA
    graphs never change.
    """
    if not _is_dist():
      return
    norms = list(self._dynamics.normalizers())
    for mod in self.policy_learner.actor.modules():
      if hasattr(mod, "_mean") and hasattr(mod, "_var") and hasattr(mod, "_std") and mod not in norms:
        norms.append(mod)
    for n in norms:
      mean_tmp = n._mean.detach().float().clone()
      var_tmp = n._var.detach().float().clone()
      dist.all_reduce(mean_tmp, op=dist.ReduceOp.AVG)
      dist.all_reduce(var_tmp, op=dist.ReduceOp.AVG)
      n._mean.copy_(mean_tmp.to(n._mean.dtype))
      n._var.copy_(var_tmp.to(n._var.dtype))
      eps = getattr(n, "eps", 1e-2)
      std = torch.sqrt(n._var.clamp_min(0.0) + eps)
      if hasattr(n, "_apply_std_floor"):
        std = n._apply_std_floor(std)
      n._std.copy_(std)
      cnt = getattr(n, "count", None)
      if isinstance(cnt, torch.Tensor) and cnt.is_cuda:
        cnt_tmp = cnt.detach().float().clone()
        dist.all_reduce(cnt_tmp, op=dist.ReduceOp.AVG)
        cnt.copy_(cnt_tmp.to(cnt.dtype))

    if self._sampler is not None:
      dist.all_reduce(self._sampler.value, op=dist.ReduceOp.AVG)
      dist.all_reduce(self._sampler.count, op=dist.ReduceOp.AVG)
      dist.all_reduce(self._sampler.effort, op=dist.ReduceOp.AVG)
      self.motion_cmd.set_sampling_distribution(self._sampler._distribution())
    self._sync_ema_buffers()

  def save_checkpoint(self, out_dir: Path, tag: str) -> Path | None:
    self._sync_ema_buffers()
    if self.rank != 0:
      return None
    target = out_dir / "checkpoints" / tag
    tmp = out_dir / "checkpoints" / f".{tag}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    torch.save(self._wm.bundle(), tmp / "world_model.pt")
    torch.save(self.policy_learner.actor.state_dict(), tmp / "actor.pt")
    torch.save(self.actor_ema.state_dict(), tmp / "actor_ema.pt")
    critic = getattr(self.policy_learner, "critic", None)
    if critic is not None:
      torch.save(critic.state_dict(), tmp / "critic.pt")
    shutil.rmtree(target, ignore_errors=True)
    os.replace(tmp, target)
    return target

  def run_budget(self, out_dir: Path, max_minutes: float, snapshot_every: int) -> None:
    if self.rank == 0:
      out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    original_log = wandb.log

    if self.rank == 0:
      wandb.init(
        project=self.cfg.wandb_project,
        name=self.cfg.run_name,
        mode=os.environ.get("WANDB_MODE", "disabled"),
        dir=str(out_dir),
      )
      original_log = wandb.log

      def mirrored_log(row, step=None, **kw):
        with metrics_path.open("a") as fh:
          fh.write(
            json.dumps(
              {
                "it": step,
                "time": time.time(),
                "world_size": self.world_size,
                **{k: _to_float(v) for k, v in row.items()},
              }
            )
            + "\n"
          )
        return original_log(row, step=step, **kw)

      wandb.log = mirrored_log

    self.env.reset()
    self._seed_sim_history()
    should_train = Ratio(
      self.env.num_envs
      / self.cfg.wm.num_batches
      / self.cfg.wm.batch_size
      / self.cfg.wm.horizon
      * self.cfg.replay_ratio
    )
    deadline = time.time() + max_minutes * 60.0
    stop_flag = torch.zeros(1, dtype=torch.int32, device=self.device)
    num_collected_steps, log_count = 0, 0
    start_time = time.time()
    wm_learn_time = policy_learn_time = 0.0
    wm_lr, policy_lr = self.cfg.wm.lr, self.cfg.policy.lr
    loss_dict = {"Train/wm_lr": wm_lr, "Train/policy_lr": policy_lr}
    if self.cfg.lr_schedule in ("hold_cosine", "policy_hold_cosine"):
      schedule_args = (self.cfg.max_iterations, self.cfg.lr_hold_frac, self.cfg.lr_min_ratio)
      wm_schedule = HoldCosineSchedule(wm_lr, *schedule_args) if self.cfg.lr_schedule == "hold_cosine" else None
      policy_schedule = HoldCosineSchedule(policy_lr, *schedule_args)
      policy_optimizers = [*self.policy_learner.actor_optimizers, *getattr(self.policy_learner, "critic_optimizers", ())]

    step = 0
    try:
      for step in range(self.cfg.max_iterations):
        num_collected_steps += self.step() * self.world_size
        for _ in range(should_train(step)):
          if self.replay_buffer.num_transitions < self.cfg.wm.horizon:
            continue
          data = (
            self.replay_buffer.sample(self.cfg.wm.horizon, self.cfg.wm.batch_size)
            for _ in range(self.cfg.wm.num_batches)
          )
          starts = (
            sample_start(
              self.replay_buffer, self.cfg.history_length, self.cfg.policy.batch_size
            )
            for _ in range(self.cfg.policy.num_batches)
          )
          if self.cfg.lr_schedule in ("hold_cosine", "policy_hold_cosine"):
            if wm_schedule is not None:
              wm_lr = wm_schedule(step)
              set_optimizers_lr(self.world_model_learner.optimizers, wm_lr)
            policy_lr = policy_schedule(step)
            set_optimizers_lr(policy_optimizers, policy_lr)
            loss_dict.update({"Train/wm_lr": wm_lr, "Train/policy_lr": policy_lr, "Train/lr_step": step})
          t0 = time.time()
          wm_logs = self.world_model_learner.update(data)
          wm_learn_time += time.time() - t0
          t0 = time.time()
          policy_logs = self.policy_learner.update(starts)
          self.sync_distributed_parameters()
          self._update_actor_ema()
          policy_learn_time += time.time() - t0
          loss_dict.update(wm_logs)
          loss_dict.update(policy_logs)

        if step % self.cfg.log_interval == 0:
          self.sync_distributed_stats()
          if self._sampler is not None:
            with torch.no_grad():
              dist_w = self._sampler._distribution()
              loss_dict["Reset/top1_bin_prob"] = dist_w.max()
              loss_dict["Reset/active_bins"] = (dist_w > 1e-5).float().sum()
          elapsed = time.time() - start_time
          if self.rank == 0:
            self.logger.log(
              it=log_count,
              total_it=self.cfg.max_iterations // self.cfg.log_interval,
              collect_time=elapsed - wm_learn_time - policy_learn_time,
              wm_learn_time=wm_learn_time,
              policy_learn_time=policy_learn_time,
              loss_dict=loss_dict,
              num_collected_steps=num_collected_steps,
            )
          log_count += 1
          start_time = time.time()
          wm_learn_time = policy_learn_time = 0.0
          num_collected_steps = 0

          if self.rank == 0 and time.time() > deadline:
            stop_flag.fill_(1)
          if _is_dist():
            dist.broadcast(stop_flag, src=0)
          if int(stop_flag.item()) != 0:
            if self.rank == 0:
              print(f"[INFO] Wall-clock budget of {max_minutes} min reached at step {step}")
            break

        if step > 0 and step % self.cfg.save_interval == 0:
          self.save_checkpoint(out_dir, "latest")
        if step > 0 and step % snapshot_every == 0:
          self.save_checkpoint(out_dir, f"step_{step:07d}")
    finally:
      self.sync_distributed_stats()
      if self.rank == 0:
        self.save_checkpoint(out_dir, "latest")
        if step > 0 and not (out_dir / "checkpoints" / f"step_{step:07d}").is_dir():
          self.save_checkpoint(out_dir, f"step_{step:07d}")
        (out_dir / "checkpoints" / "latest" / "info.json").write_text(
          json.dumps(
            {
              "env_steps_per_env": step,
              "world_size": self.world_size,
              "total_envs": self.env.num_envs * self.world_size,
              "time": time.time(),
            }
          )
          + "\n"
        )
        wandb.log = original_log
        self._cleanup()
      else:
        env_close_fn = getattr(self.env, "close", None)
        if env_close_fn:
          env_close_fn()
