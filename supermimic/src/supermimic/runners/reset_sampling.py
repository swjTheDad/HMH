"""Return-based RSI reset sampling.

The motion timeline is cut into the motion command's bins. ReturnSampler measures
V[b], the discounted return the policy earns from bin b on its own rollouts, and
turns it into the reset distribution: a uniform explore share, a softmax focus on
the bins with low return, and a keep share on the bins the focus has concentrated
on, so a hard motion that is learned keeps some practice.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ReturnSamplerCfg:
  gamma: float = 0.99
  """Discount of the measured return; sets v_max = max_step_reward / (1 - gamma)."""
  horizon: int = 20
  """Steps per update. Each env's last `horizon` steps turn into returns that
  bootstrap from V where the window ends."""
  memory: int = 256
  """Most samples a bin's V remembers: V is the exact mean of a bin's first
  `memory` samples; after that, earlier samples count as `memory` samples against
  each update's new ones, so V follows the current policy."""
  steepness: float = 25.0
  """Softmax gain on V / v_max."""
  explore: float = 0.5
  """Share of resets spread uniformly over all bins."""
  keep: float = 0.1
  """Share of resets on bins in proportion to the summed square of the focus each
  received: concentrated focus earns keep, focus spread thin earns almost none."""
  tail_share: float = 0.0
  """Per-clip probability reserved for the final fifth of eligible bins."""


class ReturnSampler:
  def __init__(
    self,
    cfg: ReturnSamplerCfg,
    bin_count: int,
    frame_count: int,
    num_envs: int,
    max_step_reward: float,
    device: str = "cpu",
    seg_min_frames: torch.Tensor | None = None,
    seg_ends: torch.Tensor | None = None,
  ) -> None:
    assert 0.0 < cfg.gamma < 1.0, f"gamma must be in (0, 1), got {cfg.gamma}"
    assert cfg.explore + cfg.keep < 1.0, "explore + keep must leave room for focus"
    if not 0 <= cfg.tail_share <= 0.44:
      raise ValueError("tail_share must be in [0, 0.44]")
    self.cfg = cfg
    self.bin_count = bin_count
    self.frame_count = frame_count
    self.device = device
    self.v_max = max_step_reward / (1.0 - cfg.gamma)
    # A bin reads v_max until it is first measured.
    self.value = torch.full((bin_count,), self.v_max, device=device)
    self.count = torch.zeros(bin_count, device=device)
    # Summed over the whole run, so float64 keeps the small per-bin terms exact.
    self.effort = torch.zeros(bin_count, dtype=torch.float64, device=device)
    shape = (num_envs, cfg.horizon)
    self._frames = torch.zeros(shape, dtype=torch.long, device=device)
    self._rewards = torch.zeros(shape, device=device)
    self._terminated = torch.zeros(shape, dtype=torch.bool, device=device)
    self._clip_end = torch.zeros(shape, dtype=torch.bool, device=device)
    self._timed_out = torch.zeros(shape, dtype=torch.bool, device=device)
    self._step = 0

    self._seg_ends: torch.Tensor | None = None
    self._clip_bins: list[torch.Tensor] = []
    self._clip_start_bins: list[int] = []
    if seg_ends is None and cfg.tail_share:
      seg_ends = torch.tensor([frame_count], device=device)
    if seg_ends is not None and (seg_ends.numel() > 1 or cfg.tail_share):
      ends = seg_ends.to(device=device, dtype=torch.long)
      starts = torch.cat([torch.zeros(1, dtype=torch.long, device=device), ends[:-1]])
      mins = (
        starts
        if seg_min_frames is None
        else seg_min_frames.to(device=device, dtype=torch.long)
      )
      self._seg_ends = ends
      # Assign each bin cleanly to one owning clip by bin midpoint frame so adjacent clips
      # never share boundary bins (eliminates cross-clip value/probability bleed).
      bin_mid_frames = ((torch.arange(bin_count, dtype=torch.float64, device=device) + 0.5) * frame_count / bin_count).long().clamp(max=frame_count - 1)
      bin_owner = torch.searchsorted(ends, bin_mid_frames, right=True).clamp(max=ends.numel() - 1)
      for c in range(ends.numel()):
        lo = int(mins[c].item())
        hi = max(lo, int(ends[c].item()) - 2)
        f_range = torch.arange(lo, hi + 1, dtype=torch.long, device=device)
        b_all = torch.unique(self._bins(f_range))
        b_owned = b_all[bin_owner[b_all] == c]
        b_unique = b_owned if b_owned.numel() > 0 else b_all
        self._clip_bins.append(b_unique)
        self._clip_start_bins.append(int(b_unique[0].item()))

  def _bins(self, frames: torch.Tensor) -> torch.Tensor:
    """Frame -> bin, as the motion command bins its adaptive-sampling failures."""
    return frames * self.bin_count // self.frame_count

  def record(
    self,
    frames: torch.Tensor,
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    clip_end: torch.Tensor,
    timed_out: torch.Tensor,
  ) -> torch.Tensor | None:
    """Buffer one env step: each env's frame before the step, its reward, and how
    its episode ended, if it did (a fall terminates; reaching the clip's last frame
    and a time-out truncate). Every `horizon` steps, update V and return the new
    reset distribution; otherwise None."""
    col = self._step
    self._frames[:, col] = frames
    self._rewards[:, col] = rewards
    self._terminated[:, col] = terminated
    self._clip_end[:, col] = clip_end
    self._timed_out[:, col] = timed_out
    self._step += 1
    if self._step < self.cfg.horizon:
      return None
    self._step = 0
    self._update()
    return self._distribution()

  def _dones(self) -> torch.Tensor:
    return self._terminated | self._clip_end | self._timed_out

  def _returns(self) -> torch.Tensor:
    """Discounted return of every buffered step, computed backwards like
    gae_returns with lambda 1. Where an episode ends, and at the buffer's last step,
    the return continues from the value of the state after the step: none after a
    fall; the mean of V after the clip's last frame, whose successor has no bin on
    the timeline; V at the next frame's bin after a time-out or the buffer's end."""
    gamma = self.cfg.gamma
    rewards = self._rewards
    if self._seg_ends is not None:
      clip_idx = torch.searchsorted(self._seg_ends, self._frames, right=True).clamp(
        max=self._seg_ends.numel() - 1
      )
      next_frames = torch.minimum(self._frames + 1, self._seg_ends[clip_idx] - 1)
      # Bootstrap clip-end from THIS clip's own mean bin value (not global cross-clip mean!)
      clip_means = torch.stack([self.value[b_c].mean() for b_c in self._clip_bins])
      clip_end_value = clip_means[clip_idx]
    else:
      next_frames = (self._frames + 1).clamp(max=self.frame_count - 1)
      clip_end_value = self.value.mean()
    next_value = torch.where(
      self._terminated,
      0.0,
      torch.where(
        self._clip_end, clip_end_value, self.value[self._bins(next_frames)]
      ),
    )
    dones = self._dones()
    returns = torch.empty_like(rewards)
    next_return = next_value[:, -1]
    for t in reversed(range(self.cfg.horizon)):
      next_return = torch.where(dones[:, t], next_value[:, t], next_return)
      returns[:, t] = rewards[:, t] + gamma * next_return
      next_return = returns[:, t]
    return returns

  def _update(self) -> None:
    """Fold the buffer into V. Each env's visits to one bin within one episode give
    one sample, their mean return; a bin's earlier samples count at most `memory`
    times."""
    returns = self._returns()
    dones = self._dones()
    num_envs, horizon = dones.shape
    episode = torch.cumsum(dones.long(), dim=1) - dones.long()
    envs = torch.arange(num_envs, device=dones.device).unsqueeze(1)
    key = (envs * horizon + episode) * self.bin_count + self._bins(self._frames)
    keys, inverse, visits = torch.unique(
      key.reshape(-1), return_inverse=True, return_counts=True
    )
    samples = torch.zeros(keys.numel(), device=returns.device)
    samples.scatter_add_(0, inverse, returns.reshape(-1))
    samples /= visits
    bins = keys % self.bin_count
    new = torch.zeros_like(self.count).scatter_add_(0, bins, torch.ones_like(samples))
    total = torch.zeros_like(self.value).scatter_add_(0, bins, samples)
    self.count = self.count.clamp(max=self.cfg.memory) + new
    self.value = torch.where(
      new > 0, self.value + (total - new * self.value) / self.count, self.value
    )

  def _distribution(self) -> torch.Tensor:
    if self._clip_bins:
      dist = torch.zeros(self.bin_count, dtype=self.value.dtype, device=self.value.device)
      share = 1.0 / len(self._clip_bins)
      steepness = self.cfg.steepness
      for b_c, b_start in zip(self._clip_bins, self._clip_start_bins, strict=True):
        dist[b_start] = dist[b_start] + share * 0.06
        dist[b_c] = dist[b_c] + share * ((0.44 - self.cfg.tail_share) / b_c.numel())
        if self.cfg.tail_share:
          tail = b_c[-((b_c.numel() + 4) // 5):]
          dist[tail] = dist[tail] + share * (self.cfg.tail_share / tail.numel())
        focus_c = torch.softmax(-steepness * self.value[b_c] / self.v_max, dim=0)
        dist[b_c] = dist[b_c] + share * 0.50 * focus_c
      self.effort += dist.double().square()
      return dist / dist.sum()
    cfg = self.cfg
    focus = torch.softmax(-cfg.steepness * self.value / self.v_max, dim=0)
    self.effort += focus.double().square()
    keep = (self.effort / self.effort.sum()).float()
    explore = cfg.explore / self.bin_count
    return explore + (1.0 - cfg.explore - cfg.keep) * focus + cfg.keep * keep
