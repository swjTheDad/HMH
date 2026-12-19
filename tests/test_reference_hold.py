from types import SimpleNamespace

import numpy as np
import pytest

from human2robot.data.reference_hold import append_terminal_hold, phase_end_frame


def test_hold_preserves_motion_and_stops_targets_without_changing_metadata():
    # Metadata deliberately has the same leading size as the short trajectory.
    motion = {
        "fps": np.array([50.0]),
        "joint_names": np.array(["a", "b", "c"]),
        "joint_pos": np.arange(9, dtype=np.float32).reshape(3, 3),
        "joint_vel": np.ones((3, 3), dtype=np.float32),
        "body_pos_w": np.ones((3, 2, 3)),
        "body_quat_w": np.tile([1.0, 0.0, 0.0, 0.0], (3, 2, 1)),
        "body_lin_vel_w": np.full((3, 2, 3), 2.0),
        "body_ang_vel_w": np.full((3, 2, 3), 3.0),
        "object_pos_w": np.ones((3, 3)),
        "object_quat_w": np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
        "object_lin_vel_w": np.ones((3, 3)),
        "object_ang_vel_w": np.ones((3, 3)),
        "xhand_left_qpos": np.ones((3, 19)),
        "xhand_right_qpos": np.ones((3, 19)),
        "left_active": np.array([1, 1, 0]),
        "right_active": np.array([1, 1, 0]),
        "source_frame": np.array([0.0, 0.48, 0.96]),
        "object_joint_names": np.array(["wheel"]),
        "object_joint_pos": np.ones((3, 1)),
        "object_joint_vel": np.ones((3, 1)),
    }
    before = {k: v.copy() for k, v in motion.items()}
    out = append_terminal_hold(motion)
    assert len(out["joint_pos"]) == 53
    assert out["phase_end_frame"] == 2
    for k in motion:
        np.testing.assert_array_equal(motion[k], before[k])
        assert out[k].dtype == motion[k].dtype
        if k in ("fps", "joint_names", "object_joint_names"):
            np.testing.assert_array_equal(out[k], motion[k])
        else:
            np.testing.assert_array_equal(out[k][:3], motion[k])
    for key in (
        "joint_vel",
        "body_lin_vel_w",
        "body_ang_vel_w",
        "object_lin_vel_w",
        "object_ang_vel_w",
        "object_joint_vel",
    ):
        assert np.count_nonzero(out[key][3:]) == 0
    for key in (
        "joint_pos",
        "body_pos_w",
        "body_quat_w",
        "object_pos_w",
        "object_quat_w",
        "xhand_left_qpos",
        "xhand_right_qpos",
        "left_active",
        "right_active",
        "source_frame",
    ):
        np.testing.assert_array_equal(out[key][3:], np.repeat(motion[key][-1:], 50, axis=0))


@pytest.mark.parametrize("seconds", [0.0, -1.0, float("nan"), 0.01])
def test_hold_rejects_invalid_control_duration(seconds):
    with pytest.raises(ValueError):
        append_terminal_hold({"fps": np.array([50.0]), "joint_pos": np.zeros((3, 2))}, seconds)


@pytest.mark.parametrize("value", [-1, 401, 350.5, [1, 2]])
def test_rejects_invalid_phase_metadata(value):
    with pytest.raises(ValueError, match="phase_end_frame"):
        phase_end_frame({"phase_end_frame": value}, 401)


def test_phase_and_termination_cover_the_entire_hold():
    pytest.importorskip("mjlab")
    import torch
    from mjlab.tasks.tracking.mdp.terminations import motion_complete

    from human2robot.rl.mdp.scene_signals import task_phase

    c = SimpleNamespace(
        motion=SimpleNamespace(time_step_total=401, phase_end_frame=350),
        time_steps=torch.tensor([0, 175, 350, 351, 399, 400]),
        left_active=torch.zeros(6),
        right_active=torch.zeros(6),
    )
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: c))
    torch.testing.assert_close(task_phase(env, "motion")[:, 0], torch.tensor([0.0, 0.5, 1.0, 1.0, 1.0, 1.0]))
    assert motion_complete(env, "motion").tolist() == [False, False, False, False, False, True]
    # The unchanged, unpadded reference still behaves exactly as before.
    c.motion = SimpleNamespace(time_step_total=351)
    c.time_steps = torch.tensor([0, 70, 175, 280, 349, 350])
    torch.testing.assert_close(task_phase(env, "motion")[:, 0], c.time_steps.float() / 350)
