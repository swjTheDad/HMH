"""Robot-independent per-joint control parameters, resolved in caller-supplied order."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

import torch


@dataclass(frozen=True)
class JointGroupControl:
  tau_floor: float = 0.0
  lpf_alpha: float = 1.0


@dataclass(frozen=True)
class ControlProfile:
  name: str
  groups: dict[str, JointGroupControl]
  default: JointGroupControl = JointGroupControl()


def resolve_group_vector(
  joint_names: Iterable[str],
  group_of_joint: Callable[[str], str],
  profile: ControlProfile,
  attr: Literal["tau_floor", "lpf_alpha"],
) -> tuple[float, ...]:
  return tuple(
    getattr(profile.groups.get(group_of_joint(n), profile.default), attr) for n in joint_names
  )


def apply_pd_damping_floor(
  base_params: dict[str, dict[str, float]],
  group_of_joint: Callable[[str], str],
  profile: ControlProfile,
) -> dict[str, dict[str, float]]:
  floors = resolve_group_vector(base_params, group_of_joint, profile, "tau_floor")
  return {
    name: params | {"damping": max(params["damping"], params["stiffness"] * floor)}
    for (name, params), floor in zip(base_params.items(), floors, strict=True)
  }


def apply_action_lpf(
  raw: torch.Tensor, previous: torch.Tensor, alpha_vec: torch.Tensor | None
) -> torch.Tensor:
  if alpha_vec is None:
    return raw
  return torch.where(alpha_vec == 1, raw, previous + alpha_vec * (raw - previous))
