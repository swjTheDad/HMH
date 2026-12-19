"""Passive-wheel tracking rewards."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

from .commands import ObjectMotionCommand as PhysicalWheelbarrowMotionCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def build_reference_swing_mask(
    reference_clearance_m: np.ndarray,
    *,
    enter_swing_clearance_m: float,
    exit_swing_clearance_m: float,
    debounce_frames: int,
) -> np.ndarray:
    """Build a stable, support-preserving swing-foot label sequence.

    The two thresholds form a Schmitt trigger, while ``debounce_frames`` rejects
    one-frame height noise.  If both ankles look airborne, only the higher one is
    labelled as swing so this auxiliary reward never asks the policy to hop.
    """
    clearance = np.asarray(reference_clearance_m, dtype=np.float64)
    if clearance.ndim != 2 or clearance.shape[1] != 2:
        raise ValueError(f"reference_clearance_m must have shape [motion_frame, 2], got {clearance.shape}")
    if not np.all(np.isfinite(clearance)):
        raise ValueError("reference_clearance_m contains non-finite values")
    if not 0.0 <= exit_swing_clearance_m < enter_swing_clearance_m:
        raise ValueError(
            "Swing hysteresis must satisfy 0 <= exit_swing_clearance_m < enter_swing_clearance_m"
        )
    if debounce_frames < 1:
        raise ValueError("debounce_frames must be at least one")

    frame_count, foot_count = clearance.shape
    raw_swing = np.zeros((frame_count, foot_count), dtype=bool)
    state = np.zeros(foot_count, dtype=bool)
    pending = state.copy()
    pending_count = np.zeros(foot_count, dtype=np.int64)
    for frame in range(frame_count):
        for foot in range(foot_count):
            requested = state[foot]
            if clearance[frame, foot] >= enter_swing_clearance_m:
                requested = True
            elif clearance[frame, foot] <= exit_swing_clearance_m:
                requested = False

            if requested == state[foot]:
                pending[foot] = state[foot]
                pending_count[foot] = 0
                continue
            if pending[foot] != requested:
                pending[foot] = requested
                pending_count[foot] = 1
            else:
                pending_count[foot] += 1
            if pending_count[foot] >= debounce_frames:
                state[foot] = requested
                pending_count[foot] = 0
        raw_swing[frame] = state

    projected = raw_swing.copy()
    previous_swing = -1
    for frame in range(frame_count):
        swing_feet = np.flatnonzero(projected[frame])
        if swing_feet.size > 1:
            heights = clearance[frame, swing_feet]
            maximum = np.max(heights)
            tied = swing_feet[np.isclose(heights, maximum, rtol=0.0, atol=1.0e-9)]
            keep = previous_swing if previous_swing in tied else int(tied[0])
            projected[frame] = False
            projected[frame, keep] = True
            previous_swing = keep
        elif swing_feet.size == 1:
            previous_swing = int(swing_feet[0])
    return projected


def _reference_swing_mask(
    command: PhysicalWheelbarrowMotionCommand,
    body_names: tuple[str, ...],
    *,
    floor_quantile: float,
    enter_swing_clearance_m: float,
    exit_swing_clearance_m: float,
    debounce_frames: int,
) -> torch.Tensor:
    if len(body_names) != 2:
        raise ValueError("Reference contact tracking requires exactly two foot bodies")
    if not 0.0 <= floor_quantile < 1.0:
        raise ValueError("floor_quantile must be in [0, 1)")
    missing = tuple(name for name in body_names if name not in command.cfg.body_names)
    if missing:
        raise ValueError(f"Reference motion is missing foot bodies: {missing}")
    body_indexes = tuple(command.cfg.body_names.index(name) for name in body_names)
    cache_key = (
        body_indexes,
        float(floor_quantile),
        float(enter_swing_clearance_m),
        float(exit_swing_clearance_m),
        int(debounce_frames),
    )
    cache = getattr(command, "_reference_swing_mask_cache", None)
    if cache is None:
        cache = {}
        command._reference_swing_mask_cache = cache
    if cache_key not in cache:
        motion_z = command.motion.body_pos_w[:, list(body_indexes), 2]
        if motion_z.ndim != 2 or motion_z.shape[1] != 2:
            raise RuntimeError(
                f"Reference foot heights must have shape [motion_frame, 2], got {tuple(motion_z.shape)}"
            )
        floor_z = torch.quantile(motion_z, floor_quantile, dim=0)
        clearance = (motion_z - floor_z).detach().cpu().numpy()
        swing_mask = build_reference_swing_mask(
            clearance,
            enter_swing_clearance_m=enter_swing_clearance_m,
            exit_swing_clearance_m=exit_swing_clearance_m,
            debounce_frames=debounce_frames,
        )
        cache[cache_key] = torch.as_tensor(
            swing_mask,
            dtype=torch.bool,
            device=motion_z.device,
        )
    return cache[cache_key][command.time_steps]


def _masked_fraction(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    numerator = torch.sum((value & mask).to(torch.float32))
    denominator = torch.clamp(torch.sum(mask), min=1)
    return numerator / denominator


def wheel_angular_velocity_error_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
) -> torch.Tensor:
    command = cast(
        PhysicalWheelbarrowMotionCommand,
        env.command_manager.get_term(command_name),
    )
    error = command.reference_wheel_angular_velocity - command.simulated_wheel_angular_velocity
    squared = torch.square(error / std)
    return torch.exp(-squared.mean(dim=-1)) if squared.ndim == 2 else torch.exp(-squared)


def reference_feet_position_error_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    horizontal_std: float,
    vertical_std: float,
    body_names: tuple[str, ...],
) -> torch.Tensor:
    """Track reference stance and swing feet without diluting them over the body.

    The motion command already expresses the reference bodies in the simulated
    torso's XY/yaw frame while retaining the reference world height.  A separate
    vertical scale makes missing a reference foot lift expensive even when the
    horizontal tracking error is larger.  Averaging the two per-foot kernels
    keeps either foot from hiding the other one's error.
    """
    if horizontal_std <= 0.0 or vertical_std <= 0.0:
        raise ValueError("Reference-feet standard deviations must be positive")

    command = cast(
        PhysicalWheelbarrowMotionCommand,
        env.command_manager.get_term(command_name),
    )
    missing = tuple(name for name in body_names if name not in command.cfg.body_names)
    if missing:
        raise ValueError(f"Reference motion is missing foot bodies: {missing}")
    body_indexes = [command.cfg.body_names.index(name) for name in body_names]
    position_error = command.body_pos_relative_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes]
    horizontal_error = torch.sum(torch.square(position_error[..., :2]), dim=-1)
    vertical_error = torch.square(position_error[..., 2])
    per_foot_reward = torch.exp(-horizontal_error / horizontal_std**2 - vertical_error / vertical_std**2)

    env.extras["log"]["Metrics/reference_feet_position_error_mean_m"] = torch.mean(
        torch.linalg.vector_norm(position_error, dim=-1)
    )
    env.extras["log"]["Metrics/reference_feet_height_error_mean_m"] = torch.mean(
        torch.abs(position_error[..., 2])
    )
    return torch.mean(per_foot_reward, dim=-1)


def reference_feet_contact_state_cost(
    env: ManagerBasedRlEnv,
    command_name: str,
    sensor_name: str,
    body_names: tuple[str, ...],
    floor_quantile: float,
    enter_swing_clearance_m: float,
    exit_swing_clearance_m: float,
    debounce_frames: int,
    minimum_air_time_s: float,
    minimum_contact_time_s: float,
    missed_swing_contact_cost: float,
    false_stance_air_cost: float,
    double_air_cost: float,
) -> torch.Tensor:
    """Penalize actual foot/ground contact that disagrees with the reference gait.

    This term complements continuous ankle-position tracking with a discrete
    physical signal. Reference swing labels are height-derived and constrained
    to keep one support foot. Actual labels come from MuJoCo terrain contacts,
    with short air/contact dwell thresholds to suppress contact chatter.
    """
    positive_values = {
        "minimum_air_time_s": minimum_air_time_s,
        "minimum_contact_time_s": minimum_contact_time_s,
        "missed_swing_contact_cost": missed_swing_contact_cost,
        "false_stance_air_cost": false_stance_air_cost,
        "double_air_cost": double_air_cost,
    }
    invalid = tuple(name for name, value in positive_values.items() if value <= 0.0)
    if invalid:
        raise ValueError(f"Reference-contact parameters must be positive: {invalid}")

    command = cast(
        PhysicalWheelbarrowMotionCommand,
        env.command_manager.get_term(command_name),
    )
    reference_swing = _reference_swing_mask(
        command,
        body_names,
        floor_quantile=floor_quantile,
        enter_swing_clearance_m=enter_swing_clearance_m,
        exit_swing_clearance_m=exit_swing_clearance_m,
        debounce_frames=debounce_frames,
    )

    contact_sensor: ContactSensor = env.scene[sensor_name]
    sensor_data = contact_sensor.data
    if (
        sensor_data.found is None
        or sensor_data.current_air_time is None
        or sensor_data.current_contact_time is None
    ):
        raise RuntimeError(f"Contact sensor '{sensor_name}' must expose found and track_air_time data")
    expected_shape = reference_swing.shape
    tensors = {
        "found": sensor_data.found,
        "current_air_time": sensor_data.current_air_time,
        "current_contact_time": sensor_data.current_contact_time,
    }
    for name, value in tensors.items():
        if value.shape != expected_shape:
            raise RuntimeError(
                f"Reference-contact {name} shape {tuple(value.shape)} does not match "
                f"reference feet {tuple(expected_shape)}"
            )

    actual_contact = sensor_data.found > 0
    stable_air = (~actual_contact) & (sensor_data.current_air_time >= minimum_air_time_s)
    stable_contact = actual_contact & (sensor_data.current_contact_time >= minimum_contact_time_s)
    missed_swing = reference_swing & stable_contact
    false_stance_air = (~reference_swing) & stable_air
    both_feet_air = torch.all(stable_air, dim=-1)
    cost = (
        missed_swing_contact_cost * torch.sum(missed_swing.to(torch.float32), dim=-1)
        + false_stance_air_cost * torch.sum(false_stance_air.to(torch.float32), dim=-1)
        + double_air_cost * both_feet_air.to(torch.float32)
    )

    stable_state = stable_air | stable_contact
    correct_state = (reference_swing & stable_air) | ((~reference_swing) & stable_contact)
    env.extras["log"]["Metrics/reference_swing_missed_contact_fraction"] = _masked_fraction(
        actual_contact, reference_swing
    )
    env.extras["log"]["Metrics/reference_stance_false_air_fraction"] = _masked_fraction(
        stable_air, (~reference_swing) & stable_state
    )
    env.extras["log"]["Metrics/reference_foot_contact_state_accuracy"] = _masked_fraction(
        correct_state, stable_state
    )
    env.extras["log"]["Metrics/both_feet_air_fraction"] = torch.mean(both_feet_air.to(torch.float32))
    return cost


def feet_slip(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize horizontal velocity at each foot's strongest ground contact."""
    asset: Entity = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene[sensor_name]
    assert contact_sensor.data.found is not None
    assert contact_sensor.data.pos is not None

    in_contact = contact_sensor.data.found > 0
    body_position_w = asset.data.body_link_pos_w[:, asset_cfg.body_ids]
    body_linear_velocity_w = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids]
    body_angular_velocity_w = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids]
    contact_offset_w = contact_sensor.data.pos - body_position_w
    contact_velocity_w = body_linear_velocity_w + torch.cross(
        body_angular_velocity_w, contact_offset_w, dim=-1
    )
    if contact_velocity_w.shape[:2] != in_contact.shape:
        raise RuntimeError(
            "Foot-slip sensor/body mismatch: "
            f"contact shape {tuple(in_contact.shape)} versus velocity shape "
            f"{tuple(contact_velocity_w.shape[:2])}"
        )

    speed_squared = torch.sum(torch.square(contact_velocity_w[..., :2]), dim=-1)
    cost = torch.sum(speed_squared * in_contact, dim=1)

    speed = torch.sqrt(speed_squared)
    contact_count = torch.sum(in_contact)
    mean_slip_speed = torch.sum(speed * in_contact) / torch.clamp(contact_count, min=1)
    env.extras["log"]["Metrics/foot_slip_velocity_mean_mps"] = mean_slip_speed
    return cost
