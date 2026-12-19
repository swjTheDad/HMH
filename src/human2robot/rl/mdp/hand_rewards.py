from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import (
    quat_apply_inverse,
    quat_error_magnitude,
    quat_inv,
    quat_mul,
)

from human2robot.rl.mdp.commands import ObjectMotionCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _command(env: ManagerBasedRlEnv, command_name: str) -> ObjectMotionCommand:
    return cast(ObjectMotionCommand, env.command_manager.get_term(command_name))


def _body_indexes(command: ObjectMotionCommand, body_names: tuple[str, ...]) -> list[int]:
    return [command.cfg.body_names.index(name) for name in body_names]


def object_relative_body_position_error_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
    body_names: tuple[str, ...],
    active_only: bool = False,
) -> torch.Tensor:
    """Track selected body positions in the moving object's local frame.

    With ``active_only`` only the reference-active left/right wrist contributes.
    """
    command = _command(env, command_name)
    body_indexes = _body_indexes(command, body_names)
    reference_object_quat = command.object_quat_w[:, None, :].expand(-1, len(body_indexes), -1)
    simulated_object_quat = command.simulated_object_quat_w[:, None, :].expand(-1, len(body_indexes), -1)
    reference_relative = quat_apply_inverse(
        reference_object_quat,
        command.body_pos_w[:, body_indexes] - command.object_pos_w[:, None, :],
    )
    simulated_relative = quat_apply_inverse(
        simulated_object_quat,
        command.robot_body_pos_w[:, body_indexes] - command.simulated_object_pos_w[:, None, :],
    )
    squared_error = torch.sum(
        torch.square(reference_relative - simulated_relative),
        dim=-1,
    )
    if not active_only:
        return torch.exp(-squared_error.mean(dim=-1) / std**2)
    if len(body_indexes) != 2:
        raise ValueError("active_only wrist tracking expects left/right body entries")
    active = torch.stack((command.left_active, command.right_active), dim=-1)
    active_count = active.sum(dim=-1)
    active_error = (squared_error * active).sum(dim=-1) / active_count.clamp(min=1)
    score = torch.exp(-active_error / std**2)
    return torch.where(active_count > 0, score, torch.ones_like(score))


def object_relative_body_orientation_error_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
    body_names: tuple[str, ...],
    active_only: bool = False,
) -> torch.Tensor:
    """Track selected body orientations relative to the moving object.

    With ``active_only`` only the reference-active left/right wrist contributes.
    """
    command = _command(env, command_name)
    body_indexes = _body_indexes(command, body_names)
    reference_object_quat = command.object_quat_w[:, None, :].expand(-1, len(body_indexes), -1)
    simulated_object_quat = command.simulated_object_quat_w[:, None, :].expand(-1, len(body_indexes), -1)
    reference_relative = quat_mul(
        quat_inv(reference_object_quat),
        command.body_quat_w[:, body_indexes],
    )
    simulated_relative = quat_mul(
        quat_inv(simulated_object_quat),
        command.robot_body_quat_w[:, body_indexes],
    )
    squared_error = (
        quat_error_magnitude(
            reference_relative,
            simulated_relative,
        )
        ** 2
    )
    if not active_only:
        return torch.exp(-squared_error.mean(dim=-1) / std**2)
    if len(body_indexes) != 2:
        raise ValueError("active_only wrist tracking expects left/right body entries")
    active = torch.stack((command.left_active, command.right_active), dim=-1)
    active_count = active.sum(dim=-1)
    active_error = (squared_error * active).sum(dim=-1) / active_count.clamp(min=1)
    score = torch.exp(-active_error / std**2)
    return torch.where(active_count > 0, score, torch.ones_like(score))


def active_hand_object_relative_position_error_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
) -> torch.Tensor:
    command = _command(env, command_name)
    squared_error = torch.sum(
        torch.square(command.reference_hand_object_relative_pos - command.simulated_hand_object_relative_pos),
        dim=-1,
    )
    active = torch.stack((command.left_active, command.right_active), dim=-1)
    active_count = active.sum(dim=-1)
    active_error = (squared_error * active).sum(dim=-1) / active_count.clamp(min=1)
    score = torch.exp(-active_error / std**2)
    return torch.where(active_count > 0, score, torch.ones_like(score))


def active_hand_object_contact(
    env: ManagerBasedRlEnv,
    command_name: str,
    sensor_name: str,
) -> torch.Tensor:
    command = _command(env, command_name)
    sensor = env.scene[sensor_name]
    assert isinstance(sensor, ContactSensor)
    found = sensor.data.found
    if found is None:
        return torch.zeros(env.num_envs, device=env.device)
    contact = (found > 0).reshape(env.num_envs, 2, 6).any(dim=-1)
    active = torch.stack((command.left_active, command.right_active), dim=-1)
    active_count = active.sum(dim=-1)
    score = ((contact & active).sum(dim=-1) / active_count.clamp(min=1)).float()
    return torch.where(active_count > 0, score, torch.ones_like(score))
