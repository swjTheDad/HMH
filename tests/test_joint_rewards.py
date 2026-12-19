from types import SimpleNamespace

import pytest

pytest.importorskip("mjlab")
import torch

from human2robot.rl.mdp.joint_rewards import joint_position_tracking


def make_env():
    # Shuffled columns and a large unselected arm error exercise name selection.
    command = SimpleNamespace(
        motion=SimpleNamespace(joint_names=("arm", "right_knee", "left_knee")),
        joint_pos=torch.tensor([[1.0, 0.2, 0.4], [2.0, 0.5, 0.6]]),
        robot_joint_pos=torch.tensor([[50.0, 0.2, 0.4], [80.0, 0.85, 0.95]]),
    )
    return SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: command), extras={"log": {}})


def test_joint_tracking_selects_names_and_current_frame_per_world():
    env = make_env()
    names = ("left_knee", "right_knee")
    result = joint_position_tracking(env, "motion", names, 0.35, "legs")
    torch.testing.assert_close(result, torch.tensor([1.0, torch.exp(torch.tensor(-1.0))]))
    torch.testing.assert_close(env.extras["log"]["Metrics/legs_rmse_rad"], torch.tensor(0.175))
    command = env.command_manager.get_term("motion")
    command.joint_pos = command.robot_joint_pos.clone()
    torch.testing.assert_close(joint_position_tracking(env, "motion", names, 0.35), torch.ones(2))


@pytest.mark.parametrize("std", [0.0, -1.0, float("nan"), float("inf")])
def test_joint_tracking_rejects_invalid_scale(std):
    with pytest.raises(ValueError, match="std"):
        joint_position_tracking(make_env(), "motion", ("left_knee",), std)


@pytest.mark.parametrize("names", [(), ("left_knee", "left_knee"), ("missing",)])
def test_joint_tracking_rejects_ambiguous_selection(names):
    with pytest.raises(ValueError):
        joint_position_tracking(make_env(), "motion", names, 0.35)


def test_bounded_joint_errors_do_not_wrap():
    env = make_env()
    command = env.command_manager.get_term("motion")
    command.robot_joint_pos[:, 2] = command.joint_pos[:, 2] + 2 * torch.pi
    assert (joint_position_tracking(env, "motion", ("left_knee",), 0.35) < 1e-10).all()
