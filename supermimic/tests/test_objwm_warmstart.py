"""Tests for Stage B warm-start fidelity, EmpiricalNormalization count capping, and plant fingerprinting."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from supermimic.scripts.train_objwm_a3 import load_warmstart
from supermimic.tasks.a3.env_cfg import A3Clip


class _FakeNorm(nn.Module):
  def __init__(self, dim: int):
    super().__init__()
    self.eps = 1e-2
    self.register_buffer("_mean", torch.zeros(1, dim))
    self.register_buffer("_var", torch.ones(1, dim))
    self.register_buffer("_std", torch.ones(1, dim))
    self.register_buffer("count", torch.tensor(0, dtype=torch.long))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return (x - self._mean) / (self._std + self.eps)


class _FakeActor(nn.Module):
  def __init__(self, dim: int = 8):
    super().__init__()
    self.norm = _FakeNorm(dim)
    self.net = nn.Linear(dim, dim)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.net(self.norm(x))


class _FakeWM:
  def __init__(self, dim: int = 8):
    self.norm = _FakeNorm(dim)
    self.lin = nn.Linear(dim, dim)

  def bundle(self) -> dict:
    return {"norm": self.norm.state_dict(), "lin": self.lin.state_dict()}

  def load_bundle(self, b: dict) -> None:
    self.norm.load_state_dict(b["norm"])
    self.lin.load_state_dict(b["lin"])


def _make_fake_runner(seed: int = 0):
  torch.manual_seed(seed)
  wm = _FakeWM(8)
  actor = _FakeActor(8)
  actor_ema = copy.deepcopy(actor)
  critic = nn.Linear(8, 1)

  class _Runner:
    def __init__(self):
      self._wm = wm
      self._dynamics = SimpleNamespace(normalizers=lambda: [wm.norm])
      self.policy_learner = SimpleNamespace(actor=actor, critic=critic)
      self.actor_ema = actor_ema

    def all_normalizers(self):
      return [self._wm.norm, self.policy_learner.actor.norm, self.actor_ema.norm]

  return _Runner()


def test_warmstart_ema_parity_critic_modes_and_norm_cap(tmp_path: Path):
  parent = _make_fake_runner(seed=1)
  with torch.no_grad():
    parent._wm.norm._mean.fill_(1.25)
    parent._wm.norm._var.fill_(2.25)
    parent._wm.norm._std.fill_(1.5)
    parent._wm.norm.count.fill_(204_804_096)
    parent.actor_ema.norm._mean.fill_(-0.5)
    parent.actor_ema.norm._var.fill_(4.0)
    parent.actor_ema.norm._std.fill_(2.0)
    parent.actor_ema.norm.count.fill_(204_804_096)
    parent.actor_ema.net.weight.add_(0.5)  # Distinct from online actor

  run_dir = tmp_path / "parent_run"
  ckpt = run_dir / "checkpoints" / "step_0050000"
  ckpt.mkdir(parents=True)
  torch.save(parent._wm.bundle(), ckpt / "world_model.pt")
  torch.save(parent.policy_learner.actor.state_dict(), ckpt / "actor.pt")
  torch.save(parent.actor_ema.state_dict(), ckpt / "actor_ema.pt")
  torch.save(parent.policy_learner.critic.state_dict(), ckpt / "critic.pt")
  (run_dir / "train_config.json").write_text(json.dumps({
    "recipe": {"pd_mode": "body_finger_v2", "smooth_mode": "leg_rate_stab_flat", "action_lpf_profile": "body_finger_v2"},
    "plant_fingerprint": "fp_parent_1234",
  }))

  # 1. Default full + ema + keep critic + norm count cap preserves exact step-0 outputs
  child = _make_fake_runner(seed=99)
  x = torch.randn(4, 8)
  info = load_warmstart(
    child,
    ckpt,
    device="cpu",
    init_mode="full",
    actor_source="ema",
    init_critic="keep",
    norm_count_cap=100_000,
    child_recipe={"pd_mode": "body_finger_v2", "smooth_mode": "leg_rate_stab_flat", "action_lpf_profile": "body_finger_v2"},
    child_plant_fp="fp_parent_1234",
  )
  assert info["parent_recipe_checked"] and info["parent_plant_checked"]
  assert info["capped_normalizers"] == 3
  assert torch.allclose(child.policy_learner.actor(x), parent.actor_ema(x), atol=1e-6)
  assert torch.allclose(child.actor_ema(x), parent.actor_ema(x), atol=1e-6)
  assert torch.allclose(child.policy_learner.critic(x), parent.policy_learner.critic(x), atol=1e-6)
  assert int(child._wm.norm.count.item()) == 100_000

  # 2. Critic reset leaves critic untouched (different from parent)
  child_rc = _make_fake_runner(seed=123)
  orig_c = child_rc.policy_learner.critic.weight.detach().clone()
  load_warmstart(child_rc, ckpt, device="cpu", init_mode="full", actor_source="ema", init_critic="reset", allow_plant_mismatch=True)
  assert torch.equal(child_rc.policy_learner.critic.weight, orig_c)

  # 3. wm_only leaves actor untouched
  child_wm = _make_fake_runner(seed=321)
  orig_a = child_wm.policy_learner.actor.net.weight.detach().clone()
  load_warmstart(child_wm, ckpt, device="cpu", init_mode="wm_only", allow_plant_mismatch=True)
  assert torch.equal(child_wm.policy_learner.actor.net.weight, orig_a)
  assert torch.allclose(child_wm._wm.norm._mean, parent._wm.norm._mean)

  # 4. Plant mismatch & recipe mismatch fail loudly unless overridden
  with pytest.raises(ValueError, match="physical plant mismatch"):
    load_warmstart(child, ckpt, device="cpu", child_plant_fp="fp_different_9999")
  with pytest.raises(ValueError, match="recipe mismatch"):
    load_warmstart(child, ckpt, device="cpu", child_recipe={"pd_mode": "default"}, child_plant_fp="fp_parent_1234")


def test_suite_loader_rejects_equal_name_different_plant(tmp_path: Path):
  vis_a = tmp_path / "vis_a.obj"; vis_a.write_text("v 0 0 0\n")
  vis_b = tmp_path / "vis_b.obj"; vis_b.write_text("v 1 0 0\n")
  hull = tmp_path / "hull.obj"; hull.write_text("v 0 0 0\n")
  mat = tmp_path / "mat.json"; mat.write_text("{}")
  wall = tmp_path / "wall.xml"; wall.write_text("<mujoco/>")
  mot = tmp_path / "m.npz"; mot.write_bytes(b"0")

  def _clip(name: str, vis: Path, mass: float) -> Path:
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps({
      "episode": name,
      "family": "box",
      "motion_file": str(mot),
      "materials": str(mat),
      "frames": 100,
      "fps": 50.0,
      "initial_root_pose": [0, 0, 1, 1, 0, 0, 0],
      "initial_object_pose": [0, 0, 0.5, 1, 0, 0, 0],
      "initial_joint_pos": {},
      "object": {
        "name": "box", "body": "box", "free_joint": "box_free_joint",
        "visual_mesh": str(vis), "collision_meshes": [str(hull)],
        "mass_kg": mass, "friction": [0.55, 0.02, 0.002],
      },
      "environment": [{"name": "wall", "kind": "xml", "xml": str(wall), "position": [0, 0, 0], "yaw": 0.0}],
    }))
    return p

  c1 = _clip("c1", vis_a, 0.85)
  c2 = _clip("c2", vis_b, 0.85)  # Same object name & env name, different mesh bytes!
  suite = tmp_path / "suite.json"
  suite.write_text(json.dumps({"schema": "supermimic-objwm-a3-suite/v1", "suite": "bad", "clips": [str(c1), str(c2)]}))
  with pytest.raises(ValueError, match="physical plant mismatch"):
    A3Clip.load(suite)

  # Identical plant loads cleanly
  c3 = _clip("c3", vis_a, 0.85)
  suite_ok = tmp_path / "suite_ok.json"
  suite_ok.write_text(json.dumps({"schema": "supermimic-objwm-a3-suite/v1", "suite": "ok", "clips": [str(c1), str(c3)]}))
  loaded = A3Clip.load(suite_ok)
  assert len(loaded.clip_paths) == 2


def test_nested_recipe_mismatch_rejected():
  """Regression for GPT audit P1 #15: nested recipe.reward keys must be checked during warmstart."""
  import tempfile
  with tempfile.TemporaryDirectory() as td:
    tp = Path(td)
    parent = _make_fake_runner(seed=5)
    run_dir = tp / "parent"
    ckpt = run_dir / "checkpoints" / "step_0050000"
    ckpt.mkdir(parents=True)
    torch.save(parent._wm.bundle(), ckpt / "world_model.pt")
    torch.save(parent.actor_ema.state_dict(), ckpt / "actor_ema.pt")
    (run_dir / "train_config.json").write_text(json.dumps({
      "recipe": {"reward": {"tracking_mode": "v2_smooth", "smooth_mode": "leg_rate_stab_flat"}}
    }))
    child = _make_fake_runner(seed=6)
    with pytest.raises(ValueError, match="tracking_mode"):
      load_warmstart(
        child, ckpt, device="cpu",
        child_recipe={"reward": {"tracking_mode": "v1_dense", "smooth_mode": "leg_rate_stab_flat"}},
      )
