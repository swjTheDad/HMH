"""Named-joint reference tracking, independent of task and entity joint order."""

import math

import torch

from human2robot.rl.rewards import register_reward


@register_reward(
    "reference.joint_position",
    description="Track an explicit set of bounded joint angles at the current reference frame",
    unit="dimensionless",
)
def joint_position_tracking(env, command_name, joint_names, std, metric_prefix="joint_position"):
    """Return exp(-mean((q - q_ref)^2) / std^2), without weight or dt.

    Both command joint tensors use motion.joint_names ordering, which may differ
    from the robot's full joint ordering (including hands). Angles are in radians.
    This term targets bounded joints; it deliberately does not wrap across 2*pi.
    """
    if not math.isfinite(std) or std <= 0:
        raise ValueError("Joint tracking std must be positive and finite")
    names = tuple(joint_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("Specify a nonempty set of unique joint names")
    command = env.command_manager.get_term(command_name)
    reference = command.joint_pos
    actual = command.robot_joint_pos
    if reference.shape != actual.shape:
        raise ValueError("Command robot and reference joint columns must have the same ordering and shape")
    cache = getattr(command, "_joint_position_tracking_columns", None)
    if cache is None:
        cache = command._joint_position_tracking_columns = {}
    if names not in cache:
        available = tuple(str(name) for name in command.motion.joint_names)
        missing = set(names) - set(available)
        if missing:
            raise ValueError(f"Reference is missing tracked joints: {sorted(missing)}")
        cache[names] = torch.tensor(
            [available.index(name) for name in names], device=reference.device, dtype=torch.long
        )
    columns = cache[names]
    error = actual.index_select(1, columns) - reference.index_select(1, columns)
    mse = error.square().mean(-1)
    log = env.extras["log"]
    log[f"Metrics/{metric_prefix}_rmse_rad"] = mse.sqrt().mean()
    log[f"Metrics/{metric_prefix}_mae_rad"] = error.abs().mean()
    log[f"Metrics/{metric_prefix}_max_error_mean_rad"] = error.abs().amax(-1).mean()
    for i, name in enumerate(names):
        log[f"Metrics/{metric_prefix}/{name}_mae_rad"] = error[:, i].abs().mean()
    return torch.exp(-mse / std**2)
