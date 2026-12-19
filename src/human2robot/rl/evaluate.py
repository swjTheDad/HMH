"""Measure first physical episodes before auto-reset; render actual simulation."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np

from human2robot.data.transforms import save_json


def evaluate(task, motion, checkpoint, output, *, num_envs=1, nominal=True):
    import mujoco
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.utils.lab_api.math import quat_error_magnitude
    from rsl_rl.runners import OnPolicyRunner

    from .config import env_cfg, rl_cfg

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cfg = env_cfg(task, motion, num_envs=num_envs)
    cfg.commands["motion"].sampling_mode = "start"
    if nominal:
        cfg.events = {k: v for k, v in cfg.events.items() if k == "reset_scene_to_default"}
        for group in cfg.observations.values():
            group.enable_corruption = False
    env = ManagerBasedRlEnv(cfg, "cuda:0")
    agent = rl_cfg(task)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = OnPolicyRunner(wrapper, asdict(agent), device="cuda:0")
    runner.load(str(checkpoint), load_optimizer=False, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")
    c = env.command_manager.get_term("motion")
    alive = np.ones(num_envs, bool)
    records = []
    original = env.reward_manager.compute

    def array(x):
        return x.detach().cpu().numpy().copy()

    def observe(dt):
        reward = original(dt)
        hands = env.scene["hand_" + task.object.name + "_contact"].data.found.reshape(num_envs, 12) > 0
        support = (
            (env.scene[task.object.name + "_end_table_contact"].data.found > 0).reshape(num_envs, -1).any(-1)
            if task.goal_support
            else torch.zeros(num_envs, device=env.device, dtype=torch.bool)
        )
        error = (c.simulated_object_pos_w - c.object_pos_w).norm(dim=-1)
        speed = c.simulated_object_lin_vel_w.norm(dim=-1)
        spin = c.simulated_object_ang_vel_w.norm(dim=-1)
        goal = (c.simulated_object_pos_w - (c.motion.object_pos_w[-1] + env.scene.env_origins)).norm(dim=-1)
        body = torch.zeros(num_envs, device=env.device, dtype=torch.bool)
        for item in task.environment:
            if item.protect_robot_body:
                body |= (
                    (env.scene[item.body_contact_sensor or f"body_{item.name}_contact"].data.found > 0)
                    .reshape(num_envs, -1)
                    .any(-1)
                )
        limits = task.evaluation
        stable = (
            support
            & (goal < limits.get("goal_error_m", 0.06))
            & (speed < limits.get("speed_m_s", 0.08))
            & (spin < limits.get("spin_rad_s", 0.3))
        )
        if limits.get("require_release", True):
            stable &= ~hands.any(-1)
        row = {
            "alive": alive.copy(),
            "done": array(env.reset_buf),
            "time_step": array(c.time_steps),
            "reward": array(reward),
            "object_error_m": array(error),
            "goal_error_m": array(goal),
            "object_rotation_error_rad": array(
                quat_error_magnitude(c.simulated_object_quat_w, c.object_quat_w)
            ),
            "speed_m_s": array(speed),
            "spin_rad_s": array(spin),
            "goal_support": array(support),
            "left_contact": array(hands[:, :6].any(-1)),
            "right_contact": array(hands[:, 6:].any(-1)),
            "body_environment_contact": array(body),
            "stable_placement_instant": array(stable),
            "qpos": array(env.sim.data.qpos[0]),
            "mocap_pos": array(env.sim.data.mocap_pos[0]),
            "mocap_quat": array(env.sim.data.mocap_quat[0]),
        }
        for name in env.termination_manager.active_terms:
            row["termination_" + name] = array(env.termination_manager.get_term(name))
        records.append(row)
        return reward

    env.reward_manager.compute = observe
    obs = wrapper.get_observations()
    with torch.inference_mode():
        for _ in range(c.motion.time_step_total + 2):
            obs, reward, done, _ = wrapper.step(policy(obs))
            if not torch.isfinite(reward).all():
                raise RuntimeError("Nonfinite rollout reward")
            alive &= ~array(done).astype(bool)
            if not alive.any():
                break
    data = {k: np.stack([row[k] for row in records]) for k in records[0]}
    valid = data["alive"]
    terminal = valid & data["done"]
    hold = int(np.ceil(task.evaluation.get("hold_s", 0.5) / env.step_dt))
    run = np.zeros(num_envs, int)
    best = run.copy()
    for active, stable in zip(valid, data["stable_placement_instant"]):
        run = np.where(active & stable, run + 1, 0)
        best = np.maximum(best, run)
    report = {
        "checkpoint": str(checkpoint),
        "motion_file": str(Path(motion).resolve()),
        "episodes": num_envs,
        "nominal": nominal,
        "control_dt_s": env.step_dt,
        "all_episodes_terminated": bool(not alive.any()),
        "mean_episode_seconds": float(valid.sum(0).mean() * env.step_dt),
        "mean_object_error_m": float(data["object_error_m"][valid].mean()),
        "final_object_error_m": data["object_error_m"][terminal].tolist(),
        "bilateral_contact_fraction": float((data["left_contact"] & data["right_contact"])[valid].mean()),
        "body_environment_contact_fraction": float(data["body_environment_contact"][valid].mean()),
        "sustained_placement_count": int((best >= hold).sum()),
        "required_hold_s": hold * env.step_dt,
        "termination_counts": {
            k[12:]: int((v & terminal).sum()) for k, v in data.items() if k.startswith("termination_")
        },
        "note": "Reference completion and table contact are reported separately from sustained physical placement.",
    }
    save_json(output / "metrics.json", report)
    np.savez_compressed(output / "rollout.npz", **data)
    mujoco.mj_saveModel(env.sim.mj_model, str(output / "scene.mjb"))
    # Only the first episode in world 0 belongs in the replay; no reset stitching.
    count = int(valid[:, 0].sum())
    np.savez_compressed(
        output / "policy_motion.npz",
        qpos=data["qpos"][:count],
        fps=1 / env.step_dt,
        frames=np.arange(count),
        mocap_pos=data["mocap_pos"][:count],
        mocap_quat=data["mocap_quat"][:count],
    )
    env.close()
    return report
