from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from mjlab.utils.lab_api.math import quat_error_magnitude

from .commands import ObjectMotionCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def bad_object_position(env: ManagerBasedRlEnv, command_name: str, threshold: float) -> torch.Tensor:
    command = cast(ObjectMotionCommand, env.command_manager.get_term(command_name))
    return (
        torch.linalg.vector_norm(
            command.object_pos_w - command.simulated_object_pos_w,
            dim=-1,
        )
        > threshold
    )


def bad_object_orientation(env: ManagerBasedRlEnv, command_name: str, threshold: float) -> torch.Tensor:
    command = cast(ObjectMotionCommand, env.command_manager.get_term(command_name))
    return quat_error_magnitude(command.object_quat_w, command.simulated_object_quat_w) > threshold
