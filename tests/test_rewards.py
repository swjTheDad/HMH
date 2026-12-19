from types import SimpleNamespace

import pytest

pytest.importorskip("mjlab")
import torch

from human2robot.rl.config import env_cfg
from human2robot.rl.rewards import baseline, phase_reward, resolve_rewards


def test_exact_reward_baseline_and_body_scope(tray_task):
    terms, edits = resolve_rewards(tray_task)
    assert terms == baseline() and edits == []
    assert len(terms) == 27 and sum(v["weight"] != 0 for v in terms.values()) == 26
    cfg = env_cfg(tray_task, "unused.npz", num_envs=4)
    protected = [
        s for s in cfg.scene.sensors if s.name in ("body_start_table_contact", "body_end_table_contact")
    ]
    assert len(protected) == 2
    for sensor in protected:
        assert tuple(sensor.primary.pattern) == ("pelvis", "waist_yaw_link", "waist_roll_link", "torso_link")
    assert cfg.commands["motion"].reset_joint_limit_mode == "hard"
    assert cfg.commands["motion"].sampling_mode == "front_biased"


def test_explicit_reward_edits_are_reported(tray_task):
    task = tray_task.model_copy(deep=True)
    task.training.reward_changes = [
        {"name": "foot_slip", "operation": "replace", "weight": -2, "reason": "test explicit edit"}
    ]
    terms, edits = resolve_rewards(task)
    assert terms["foot_slip"]["weight"] == -2 and edits[0]["before"]["weight"] == -1
    task.training.reward_changes[0].pop("reason")
    with pytest.raises(ValueError):
        resolve_rewards(task)


def test_phase_reward_masks_per_world():
    c = SimpleNamespace(time_steps=torch.tensor([0, 49, 50, 99, 100]))
    e = SimpleNamespace(
        command_manager=SimpleNamespace(get_term=lambda name: c), num_envs=5, device="cpu", step_dt=0.02
    )
    value = phase_reward(e, lambda e: torch.ones(5), {}, [(1, 2)])
    torch.testing.assert_close(value, torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0]))


def test_foot_slip_is_contact_point_velocity():
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    from human2robot.rl.mdp.feet_rewards import feet_slip

    body = SimpleNamespace(
        body_link_pos_w=torch.zeros((1, 2, 3)),
        body_link_lin_vel_w=torch.zeros((1, 2, 3)),
        body_link_ang_vel_w=torch.tensor([[[0.0, 0.0, 2.0], [0.0, 0.0, 50.0]]]),
    )
    sensor = SimpleNamespace(
        data=SimpleNamespace(
            found=torch.tensor([[1.0, 0.0]]), pos=torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
        )
    )
    e = SimpleNamespace(scene={"robot": SimpleNamespace(data=body), "feet": sensor}, extras={"log": {}})
    cfg = SceneEntityCfg("robot", body_ids=[0, 1])
    torch.testing.assert_close(feet_slip(e, "feet", cfg), torch.tensor([4.0]))


def test_topology_can_be_removed_for_a_different_contact_model(tray_task):
    task = tray_task.model_copy(deep=True)
    task.contact_regions = {}
    task.training.reward_changes = [
        {
            "name": "wheelbarrow_handle_contact_topology",
            "operation": "remove",
            "reason": "Use another reviewed contact model",
        }
    ]
    terms, _ = resolve_rewards(task)
    assert "wheelbarrow_handle_contact_topology" not in terms
