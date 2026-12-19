"""Optimizer construction and learning rates for captured learner updates."""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz


class CapturableMuon(torch.optim.Muon):
  """PyTorch Muon with a persistent scalar learning rate on the parameter device."""

  def __init__(self, params, lr=1e-3, *, adjust_lr_fn="match_rms_adamw", **kwargs):
    super().__init__(params, lr=lr, adjust_lr_fn=adjust_lr_fn, **kwargs)
    for group in self.param_groups:
      group["lr"] = torch.as_tensor(group["lr"], device=group["params"][0].device).reshape(()).clone()

  @torch.no_grad()
  def step(self, closure=None):
    loss = None
    if closure is not None:
      with torch.enable_grad():
        loss = closure()
    for group in self.param_groups:
      params, grads, buffers = [], [], []
      self._init_group(group, params, grads, buffers)
      lr, momentum = group["lr"], group["momentum"]
      for p, grad, buf in zip(params, grads, buffers, strict=True):
        buf.lerp_(grad, 1 - momentum)
        update = grad.lerp(buf, momentum) if group["nesterov"] else buf
        update = _zeropower_via_newtonschulz(
          update, group["ns_coefficients"], group["ns_steps"], group["eps"]
        )
        scale = _adjust_lr(1.0, group["adjust_lr_fn"], p.shape)
        p.mul_(1 - lr * group["weight_decay"])
        p.add_(update.to(p.dtype) * (-lr * scale))
    return loss


@dataclass(frozen=True)
class HoldCosineSchedule:
  base_lr: float
  total_steps: int
  hold_frac: float = 0.30
  min_ratio: float = 0.20

  def __post_init__(self):
    if self.total_steps < 1 or not 0 <= self.hold_frac < 1 or not 0 <= self.min_ratio <= 1:
      raise ValueError("Expected total_steps >= 1, hold_frac in [0, 1), and min_ratio in [0, 1]")

  def __call__(self, step: int) -> float:
    progress = min(step / max(self.total_steps - 1, 1), 1.0)
    if progress <= self.hold_frac:
      return self.base_lr
    angle = math.pi * (progress - self.hold_frac) / (1 - self.hold_frac)
    return self.base_lr * (self.min_ratio + (1 - self.min_ratio) * (1 + math.cos(angle)) / 2)


def set_optimizers_lr(optimizers: Iterable[torch.optim.Optimizer], lr: float) -> None:
  """Update existing scalar tensors read by an eager or captured optimizer step."""
  for optimizer in optimizers:
    for group in optimizer.param_groups:
      group["lr"].fill_(lr)


def build_optimizers(
  modules: Sequence[nn.Module],
  lr: float,
  betas: tuple[float, float] = (0.9, 0.999),
  device: str = "cpu",
  *,
  scheduled: bool = False,
) -> list[torch.optim.Optimizer]:
  """Muon on the Linear weights between the first and the last Linear of each
  ``nn.Sequential`` in ``modules``, fused capturable Adam on the rest, both at
  ``lr``. Scheduled runs keep both learning rates in device memory."""
  hidden = [
    linear.weight
    for module in modules
    for seq in module.modules()
    if isinstance(seq, nn.Sequential)
    for linear in [m for m in seq if isinstance(m, nn.Linear)][1:-1]
  ]
  hidden_ids = {id(p) for p in hidden}
  rest = [p for m in modules for p in m.parameters() if id(p) not in hidden_ids]
  adam = torch.optim.Adam(
    rest, lr=torch.tensor(lr, device=device), betas=betas, fused=True, capturable=True
  )
  if not hidden:
    return [adam]
  muon = CapturableMuon if scheduled else torch.optim.Muon
  return [adam, muon(hidden, lr=lr, adjust_lr_fn="match_rms_adamw")]
