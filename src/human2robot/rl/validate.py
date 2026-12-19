"""Check physical reset, layout isolation, hard limits, and finite reward signals."""

from pathlib import Path

import numpy as np

from human2robot.data.transforms import save_json


def validate_reference(task, motion, output, *, num_envs=8, steps=8):
    import torch
    from mjlab.envs import ManagerBasedRlEnv

    from .config import env_cfg

    cfg = env_cfg(task, motion, num_envs=num_envs)
    # Nonzero world spacing explicitly exercises coordinate offsets.
    cfg.scene.env_spacing = 5.0
    cfg.events = {k: v for k, v in cfg.events.items() if k == "reset_scene_to_default"}
    with np.load(motion) as data:
        fps = float(data["fps"].reshape(-1)[0])
        if abs(fps * cfg.sim.mujoco.timestep * cfg.decimation - 1) > 1e-5:
            raise ValueError("Reference rate must equal control rate")
    env = ManagerBasedRlEnv(cfg, "cuda:0")
    env.reset()
    c = env.command_manager.get_term("motion")
    if c.cfg.reset_joint_limit_mode != "hard":
        raise RuntimeError("Physical reset must use mechanical limits")
    joint_error = float((c.robot_joint_pos - c.joint_pos).abs().max())
    hand_error = float((c.robot.data.joint_pos[:, c.xhand_joint_ids] - c.xhand_joint_pos).abs().max())
    initial_samples = c.time_steps.cpu().tolist()
    positions = {}
    isolation = {}
    for item in task.environment:
        entity = env.scene[item.name]
        idx = entity.indexing.mocap_id
        before = env.sim.data.mocap_pos[:, idx].clone()
        expected = entity.data.default_root_state[:, :3] + env.scene.env_origins
        positions[item.name] = float((before - expected).abs().max())
        env.sim.data.mocap_pos[0, idx, 0] += 1.0
        isolation[item.name] = bool(torch.equal(env.sim.data.mocap_pos[1:, idx], before[1:]))
        env.sim.data.mocap_pos[:, idx] = before
    finite = True
    for _ in range(steps):
        _, reward, _, _, _ = env.step(
            torch.zeros((num_envs, env.action_manager.total_action_dim), device=env.device)
        )
        finite &= bool(torch.isfinite(reward).all())
    result = {
        "passed": joint_error < 1e-5
        and hand_error < 1e-5
        and max(positions.values(), default=0) < 5e-5
        and all(isolation.values())
        and finite,
        "num_envs": num_envs,
        "initial_samples": initial_samples,
        "body_reset_error_rad": joint_error,
        "hand_reset_error_rad": hand_error,
        "environment_position_error_m": positions,
        "independent_world_mocap_storage": isolation,
        "finite_rewards": finite,
        "scope": "Reset/observation/reward smoke test; not a guarantee of reference dynamic feasibility or learned task success.",
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "physical_validation.json", result)
    env.close()
    if not result["passed"]:
        raise RuntimeError("Physical validation failed: " + str(result))
    return result
