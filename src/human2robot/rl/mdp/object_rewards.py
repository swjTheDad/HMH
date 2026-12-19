from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from mjlab.utils.lab_api.math import quat_error_magnitude

from .commands import ObjectMotionCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _command(env: ManagerBasedRlEnv, command_name: str) -> ObjectMotionCommand:
    return cast(ObjectMotionCommand, env.command_manager.get_term(command_name))


def object_position_error_exp(env: ManagerBasedRlEnv, command_name: str, std: float) -> torch.Tensor:
    command = _command(env, command_name)
    squared_error = torch.sum(torch.square(command.object_pos_w - command.simulated_object_pos_w), dim=-1)
    return torch.exp(-squared_error / std**2)


def object_orientation_error_exp(env: ManagerBasedRlEnv, command_name: str, std: float) -> torch.Tensor:
    command = _command(env, command_name)
    error = quat_error_magnitude(command.object_quat_w, command.simulated_object_quat_w)
    return torch.exp(-torch.square(error) / std**2)


def object_linear_velocity_error_exp(env: ManagerBasedRlEnv, command_name: str, std: float) -> torch.Tensor:
    command = _command(env, command_name)
    squared_error = torch.sum(
        torch.square(command.object_lin_vel_w - command.simulated_object_lin_vel_w),
        dim=-1,
    )
    return torch.exp(-squared_error / std**2)


def object_angular_velocity_error_exp(env: ManagerBasedRlEnv, command_name: str, std: float) -> torch.Tensor:
    command = _command(env, command_name)
    squared_error = torch.sum(
        torch.square(command.object_ang_vel_w - command.simulated_object_ang_vel_w),
        dim=-1,
    )
    return torch.exp(-squared_error / std**2)
