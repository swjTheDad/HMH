"""Wheelbarrow-specific bimanual handle contact rewards."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

from human2robot.rl.mdp.commands import ObjectMotionCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _command(env: ManagerBasedRlEnv, command_name: str) -> ObjectMotionCommand:
    return cast(ObjectMotionCommand, env.command_manager.get_term(command_name))


def wheelbarrow_handle_contact_topology(
    env: ManagerBasedRlEnv,
    command_name: str,
    sensor_name: str,
    left_handle_center_obj: tuple[float, float, float],
    right_handle_center_obj: tuple[float, float, float],
    handle_radius_m: float = 0.12,
) -> torch.Tensor:
    """Reward reference contact presence and contacts on the correct handle.

    Slots are ordered as palm, thumb, index, middle, ring, pinky for each hand.
    Unlike the kettle reward, no object-side normal convention is assumed; the
    wheelbarrow's two spatially separated handle regions are sufficient.
    """
    command = _command(env, command_name)
    sensor = env.scene[sensor_name]
    assert isinstance(sensor, ContactSensor)
    found = sensor.data.found
    contact_pos_w = sensor.data.pos
    if found is None or contact_pos_w is None:
        return torch.zeros(env.num_envs, device=env.device)

    actual_contact = found > 0
    target_contact = command.hand_contact_topology
    if actual_contact.shape != target_contact.shape:
        raise ValueError(
            "Wheelbarrow contact sensor and reference topology differ: "
            f"{actual_contact.shape} vs {target_contact.shape}"
        )
    presence = (actual_contact == target_contact).float().mean(dim=-1)

    object_quat = command.simulated_object_quat_w[:, None, :].expand(-1, actual_contact.shape[-1], -1)
    contact_pos_obj = quat_apply_inverse(
        object_quat,
        contact_pos_w - command.simulated_object_pos_w[:, None, :],
    )
    centers = torch.as_tensor(
        (left_handle_center_obj, right_handle_center_obj),
        dtype=contact_pos_obj.dtype,
        device=contact_pos_obj.device,
    )
    target_centers = torch.cat(
        (
            centers[0].expand(6, -1),
            centers[1].expand(6, -1),
        ),
        dim=0,
    )
    in_region = torch.sum(torch.square(contact_pos_obj - target_centers[None]), dim=-1) <= handle_radius_m**2
    target_count = target_contact.sum(dim=-1)
    region = torch.where(
        target_count > 0,
        (actual_contact & target_contact & in_region).float().sum(dim=-1) / target_count.clamp(min=1),
        torch.ones_like(target_count, dtype=torch.float32),
    )
    return 0.65 * presence + 0.35 * region


def bimanual_wheelbarrow_contact(
    env: ManagerBasedRlEnv,
    command_name: str,
    sensor_name: str,
) -> torch.Tensor:
    """Return one only when both reference-active hands contact the object."""
    command = _command(env, command_name)
    sensor = env.scene[sensor_name]
    assert isinstance(sensor, ContactSensor)
    found = sensor.data.found
    if found is None:
        return torch.zeros(env.num_envs, device=env.device)
    hand_contact = (found > 0).reshape(env.num_envs, 2, 6).any(dim=-1)
    active = torch.stack((command.left_active, command.right_active), dim=-1)
    required = torch.where(active, hand_contact, torch.ones_like(hand_contact))
    return required.all(dim=-1).float()
