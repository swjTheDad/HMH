from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from mjlab.utils.lab_api.math import (
    axis_angle_from_quat,
    matrix_from_quat,
    quat_apply_inverse,
    quat_inv,
    quat_mul,
    subtract_frame_transforms,
)

from .commands import ObjectMotionCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _command(env: ManagerBasedRlEnv, command_name: str) -> ObjectMotionCommand:
    return cast(ObjectMotionCommand, env.command_manager.get_term(command_name))


def object_target_position_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    command = _command(env, command_name)
    position, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.object_pos_w,
        command.object_quat_w,
    )
    return position


def object_target_orientation_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    command = _command(env, command_name)
    _, orientation = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.object_pos_w,
        command.object_quat_w,
    )
    matrix = matrix_from_quat(orientation)
    return matrix[..., :2].reshape(env.num_envs, -1)


def object_position_error_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    command = _command(env, command_name)
    error_w = command.object_pos_w - command.simulated_object_pos_w
    return quat_apply_inverse(command.robot_anchor_quat_w, error_w)


def object_orientation_error_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    command = _command(env, command_name)
    error_w = axis_angle_from_quat(quat_mul(command.object_quat_w, quat_inv(command.simulated_object_quat_w)))
    return quat_apply_inverse(command.robot_anchor_quat_w, error_w)


def object_linear_velocity_error_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    command = _command(env, command_name)
    error_w = command.object_lin_vel_w - command.simulated_object_lin_vel_w
    return quat_apply_inverse(command.robot_anchor_quat_w, error_w)


def object_angular_velocity_error_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    command = _command(env, command_name)
    error_w = command.object_ang_vel_w - command.simulated_object_ang_vel_w
    return quat_apply_inverse(command.robot_anchor_quat_w, error_w)
