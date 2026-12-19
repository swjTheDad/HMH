"""Real contact signals; each return value has shape [num_envs]."""

import torch
from mjlab.envs.mdp.events import reset_scene_to_default


def reset_interaction_scene(env, env_ids):
    reset_scene_to_default(env, env_ids)
    if not hasattr(env, "_h2r_scene_reset_checked"):
        result = {}
        for name, entity in env.scene.entities.items():
            if not entity.is_mocap:
                continue
            expected = entity.data.default_root_state[:, :3] + env.scene.env_origins
            actual = env.sim.data.mocap_pos[:, entity.indexing.mocap_id]
            error = (actual - expected).abs().max().item()
            if error > 5e-5:
                raise RuntimeError(f"Per-world entity {name} reset error {error}")
            result[name] = error
        env._h2r_scene_reset_checked = result
        print("[H2R WORLD LAYOUT]", env.num_envs, result, flush=True)


def body_table_contact_cost(env, sensor_names):
    touching = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in sensor_names:
        touching |= (env.scene[name].data.found > 0).reshape(env.num_envs, -1).any(-1)
    cost = touching.float()
    env.extras["log"]["Metrics/body_table_contact_fraction"] = cost.mean()
    return cost


def object_below_reference(env, command_name, height_error=0.35):
    c = env.command_manager.get_term(command_name)
    return c.simulated_object_pos_w[:, 2] < c.object_pos_w[:, 2] - height_error


def task_phase(env, command_name):
    c = env.command_manager.get_term(command_name)
    end = getattr(c.motion, "phase_end_frame", c.motion.time_step_total - 1)
    phase = (c.time_steps.float() / max(end, 1)).clamp(max=1.0)
    return torch.stack((phase, c.left_active.float(), c.right_active.float()), dim=-1)


def contact_state(env, hand_sensor, goal_sensor=None):
    hands = (env.scene[hand_sensor].data.found > 0).float()
    goal = (
        (env.scene[goal_sensor].data.found > 0).float().reshape(env.num_envs, -1)
        if goal_sensor
        else torch.zeros((env.num_envs, 1), device=env.device)
    )
    return torch.cat((hands, goal), dim=-1)
