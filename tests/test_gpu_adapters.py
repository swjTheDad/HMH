"""Opt-in real CUDA tests; ordinary pytest runs never compete for training GPUs."""

import os
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        os.environ.get("H2R_RUN_GPU_TESTS") != "1",
        reason="Set H2R_RUN_GPU_TESTS=1 and select a free CUDA device",
    ),
]


def test_passive_wheel_object_and_non_tray_names(tray_task, tmp_path):
    import numpy as np
    import torch
    from mjlab.envs import ManagerBasedRlEnv

    from human2robot.data.contracts import ObjectSpec
    from human2robot.rl.config import env_cfg

    xml = tmp_path / "cart.xml"
    xml.write_text("""<mujoco><worldbody><body name="cart_body"><freejoint name="cart_root"/>
    <inertial pos="0 0 0" mass=".5" diaginertia=".01 .01 .01"/>
    <geom name="cart_collision" type="box" size=".2 .15 .02"/>
    <body name="wheel" pos="0 0 -.06"><joint name="wheel_joint" type="hinge" axis="0 1 0"/>
    <inertial pos="0 0 0" mass=".1" diaginertia=".001 .001 .001"/>
    <geom name="wheel_collision" type="sphere" size=".04"/></body></body></worldbody></mujoco>""")
    task = tray_task.model_copy(deep=True)
    task.environment = []
    task.goal_support = None
    task.object = ObjectSpec(
        name="cart",
        body="cart_body",
        free_joint="cart_root",
        xml=xml,
        mass_kg=0.6,
        articulated_joint_names=("wheel_joint",),
        wheel_joint_names=("wheel_joint",),
    )
    task.training.reward_changes = [
        {
            "name": "wheel_angular_velocity",
            "operation": "replace",
            "weight": 1.0,
            "reason": "Synthetic adapter test",
        }
    ]
    motion = dict(np.load(Path(os.environ.get("HMH_DATA_ROOT", "data")) / "tasks/tray_v1/baseline/motion_50hz.npz"))
    n = len(motion["joint_pos"])
    motion.update(
        object_joint_names=np.array(["wheel_joint"]),
        object_joint_pos=np.linspace(0, 1, n)[:, None],
        object_joint_vel=np.full((n, 1), 1 / 7),
    )
    file = tmp_path / "motion.npz"
    np.savez_compressed(file, **motion)
    cfg = env_cfg(task, file, num_envs=2)
    cfg.events = {k: v for k, v in cfg.events.items() if k == "reset_scene_to_default"}
    env = ManagerBasedRlEnv(cfg, "cuda:0")
    try:
        env.reset()
        c = env.command_manager.get_term("motion")
        assert c.reference_wheel_angular_velocity.shape == (2, 1)
        assert c.simulated_wheel_angular_velocity.shape == (2, 1)
        torch.testing.assert_close(
            c.simulated_wheel_angular_velocity, c.reference_wheel_angular_velocity, rtol=0, atol=1e-6
        )
        for _ in range(2):
            _, reward, _, _, _ = env.step(torch.zeros((2, 29), device="cuda:0"))
            assert torch.isfinite(reward).all()
    finally:
        env.close()


def test_joint_tracking_on_physical_reference_and_partial_reset(tray_task):
    import torch
    from mjlab.envs import ManagerBasedRlEnv

    from human2robot.rl.config import env_cfg
    from human2robot.rl.rewards import baseline, resolve_rewards

    task = tray_task.model_copy(deep=True)
    names = tuple(
        f"{side}_{joint}_joint"
        for side in ("left", "right")
        for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    )
    task.plugin_modules = ("human2robot.rl.mdp.joint_rewards",)
    task.training.reward_changes = [
        {
            "name": "lower_body_joint_position",
            "operation": "add",
            "function": "reference.joint_position",
            "weight": 4.0,
            "params": {"command_name": "motion", "joint_names": names, "std": 0.35},
            "reason": "Verify requested leg tracking against actual named reference joints",
        }
    ]
    terms, _ = resolve_rewards(task)
    assert {k: v for k, v in terms.items() if k != "lower_body_joint_position"} == baseline()
    cfg = env_cfg(task, str(Path(os.environ.get("HMH_DATA_ROOT", "data")) / "tasks/tray_v1/baseline/motion_50hz.npz"), num_envs=4)
    cfg.events = {k: v for k, v in cfg.events.items() if k == "reset_scene_to_default"}
    env = ManagerBasedRlEnv(cfg, "cuda:0")
    try:
        env.reset()
        command = env.command_manager.get_term("motion")
        term = env.reward_manager.get_term_cfg("lower_body_joint_position")

        def measure():
            return term.func(env, **term.params)

        torch.testing.assert_close(measure(), torch.ones(4, device=env.device))
        original = command.robot.data.joint_pos.clone()
        altered = original.clone()
        legs, _ = command.robot.find_joints(names, preserve_order=True)
        arm, _ = command.robot.find_joints(("left_elbow_joint",), preserve_order=True)
        altered[0, legs] += 0.35
        altered[1, arm] += 0.5
        command.robot.write_joint_position_to_sim(altered)
        expected = torch.ones(4, device=env.device)
        expected[0] = torch.exp(torch.tensor(-1.0, device=env.device))
        torch.testing.assert_close(measure(), expected, rtol=1e-5, atol=1e-6)
        sums_before = env.reward_manager._episode_sums["lower_body_joint_position"].clone()
        env.reward_manager.compute(env.step_dt)
        torch.testing.assert_close(
            env.reward_manager._episode_sums["lower_body_joint_position"] - sums_before,
            4.0 * expected * env.step_dt,
        )
        command.robot.write_joint_position_to_sim(original)
        before = command.robot.data.joint_pos[1:].clone()
        frames = command.time_steps[1:].clone()
        env._reset_idx(torch.tensor([0], device=env.device))
        torch.testing.assert_close(command.robot.data.joint_pos[1:], before, rtol=0, atol=0)
        torch.testing.assert_close(command.time_steps[1:], frames, rtol=0, atol=0)
        torch.testing.assert_close(measure(), torch.ones(4, device=env.device))
        for _ in range(4):
            env.step(torch.zeros((4, 29), device=env.device))
            value = measure()
            assert torch.isfinite(value).all() and ((value >= 0) & (value <= 1)).all()
    finally:
        env.close()


def test_waist_tracking_and_terminal_hold_on_physical_command(tray_task, tmp_path):
    import numpy as np
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.tracking.mdp.terminations import motion_complete

    from human2robot.data.reference_hold import append_terminal_hold
    from human2robot.rl.config import env_cfg
    from human2robot.rl.mdp.scene_signals import task_phase

    source = Path(os.environ.get("HMH_DATA_ROOT", "data")) / "runs/tray_joint_tracking_v1/reference/motion_50hz.npz"
    motion = append_terminal_hold(dict(np.load(source)), 1.0)
    output = tmp_path / "hold.npz"
    np.savez_compressed(output, **motion)
    task = tray_task.model_copy(deep=True)
    names = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
    task.plugin_modules = ("human2robot.rl.mdp.joint_rewards",)
    task.training.reward_changes = [
        {
            "name": "waist_joint_position",
            "operation": "add",
            "function": "reference.joint_position",
            "weight": 2.0,
            "params": {"command_name": "motion", "joint_names": names, "std": 0.25},
            "reason": "Check waist-only reward and 1s hold with real loaded physics state",
        }
    ]
    cfg = env_cfg(task, output, num_envs=4)
    cfg.events = {k: v for k, v in cfg.events.items() if k == "reset_scene_to_default"}
    env = ManagerBasedRlEnv(cfg, "cuda:0")
    try:
        env.reset()
        c = env.command_manager.get_term("motion")
        assert c.motion.time_step_total == 401 and c.motion.phase_end_frame == 350
        term = env.reward_manager.get_term_cfg("waist_joint_position")
        torch.testing.assert_close(term.func(env, **term.params), torch.ones(4, device=env.device))
        original = c.robot.data.joint_pos.clone()
        altered = original.clone()
        waist, _ = c.robot.find_joints(names, preserve_order=True)
        other, _ = c.robot.find_joints(("left_knee_joint", "left_elbow_joint"), preserve_order=True)
        altered[0, waist] += 0.25
        altered[1, other] += 0.25
        c.robot.write_joint_position_to_sim(altered)
        expected = torch.ones(4, device=env.device)
        expected[0] = torch.exp(torch.tensor(-1.0, device=env.device))
        torch.testing.assert_close(term.func(env, **term.params), expected, rtol=1e-5, atol=1e-6)
        previous = env.reward_manager._episode_sums["waist_joint_position"].clone()
        env.reward_manager.compute(env.step_dt)
        torch.testing.assert_close(
            env.reward_manager._episode_sums["waist_joint_position"] - previous,
            2.0 * expected * env.step_dt,
        )
        c.robot.write_joint_position_to_sim(original)
        # Exercise the actual command boundary without claiming dynamic success.
        c.time_steps[:] = torch.tensor([349, 350, 399, 400], device=env.device)
        c._update_command()
        assert c.time_steps.tolist() == [350, 351, 400, 400]
        assert motion_complete(env, "motion").tolist() == [False, False, True, True]
        torch.testing.assert_close(task_phase(env, "motion")[:, 0], torch.ones(4, device=env.device))
        for velocity in (
            c.joint_vel,
            c.body_lin_vel_w,
            c.body_ang_vel_w,
            c.object_lin_vel_w,
            c.object_ang_vel_w,
        ):
            assert torch.count_nonzero(velocity[1:]) == 0
        other_frames = c.time_steps[1:].clone()
        other_q = c.robot.data.joint_pos[1:].clone()
        env._reset_idx(torch.tensor([0], device=env.device))
        torch.testing.assert_close(c.time_steps[1:], other_frames, rtol=0, atol=0)
        torch.testing.assert_close(c.robot.data.joint_pos[1:], other_q, rtol=0, atol=0)
        env.reset()
        for _ in range(4):
            _, reward, _, _, _ = env.step(torch.zeros((4, 29), device=env.device))
            assert torch.isfinite(reward).all()
    finally:
        env.close()
