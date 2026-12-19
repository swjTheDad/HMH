"""Unit tests for SceneObjectGenCoordRepresentation (gencoord_object_scene) and static-scene contact detection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from supermimic.recipes import load_eval_args
from supermimic.representations import (
  ObjectGenCoordRepresentation,
  SceneObjectGenCoordRepresentation,
  create_representation,
)
from supermimic.scripts.train_objwm_a3 import build_runner_cfg
from supermimic.tasks.a3.assets import ObjectAsset
from supermimic.tasks.a3.env_cfg import A3Clip, clip_has_static_object_contact


def test_scene_representation_dimensions_and_bptt_gradient():
  num_joints = 10
  num_contacts = 12
  robot_full = 13 + 2 * num_joints
  full_dim = robot_full + 13 + num_contacts
  default_q = torch.zeros(num_joints)

  base = create_representation(
    "gencoord_object", full_dim, num_joints, 0.02, 4, default_q, "rep_state", num_contacts=num_contacts
  )
  scene = create_representation(
    "gencoord_object_scene", full_dim, num_joints, 0.02, 4, default_q, "rep_state", num_contacts=num_contacts
  )
  assert isinstance(base, ObjectGenCoordRepresentation)
  assert isinstance(scene, SceneObjectGenCoordRepresentation)
  assert scene.full_actor_goal is True
  assert scene.archived_room_pose is False
  assert scene.rep_state_dim == base.rep_state_dim + 18
  assert scene.prediction_dim == base.prediction_dim

  fs = torch.zeros(4, full_dim)
  fs[:, :3] = torch.tensor([[0.2, -0.4, 1.0], [0.5, 0.1, 0.9], [-0.3, 0.2, 1.0], [0.0, 0.0, 1.0]])
  fs[:, 3] = 1.0
  fs[:, robot_full : robot_full + 3] = torch.tensor([[0.4, -0.6, 0.56]] * 4)
  fs[:, robot_full + 3] = 1.0
  fs[:, -num_contacts:] = torch.tensor([[1.0, 0.0] * 6] * 4)

  rs = scene.represent(fs)
  aux = scene.extract_aux_state(fs)
  assert rs.shape == (4, scene.rep_state_dim)
  # Contact logits preserved at the tail
  logits = scene.contact_logits(rs)
  assert logits.shape == (4, num_contacts)
  assert torch.all(logits[:, 0::2] > 0) and torch.all(logits[:, 1::2] < 0)

  # Round-trip full state reconstruction
  recon = scene.reconstruct_full_state(aux, rs)
  assert torch.allclose(recon, fs, atol=1e-5)

  # World room pose changes with XY translation while base SE(2) representation stays identical
  fs_shifted = fs.clone()
  fs_shifted[:, 0] += 1.5
  fs_shifted[:, robot_full] += 1.5
  assert torch.allclose(base.represent(fs), base.represent(fs_shifted), atol=1e-5)
  assert not torch.allclose(scene.represent(fs), scene.represent(fs_shifted), atol=1e-5)

  # Gradients flow through apply_prediction -> aux_state -> room pose slice
  pred = torch.randn(4, scene.prediction_dim, requires_grad=True)
  naux, nrs = scene.apply_prediction(aux, rs, pred, 0.02)
  assert naux.shape == aux.shape and nrs.shape == rs.shape
  contact_start = scene.robot_rep_dim + 15
  room_slice = nrs[:, contact_start : contact_start + 18]
  room_slice.sum().backward()
  assert pred.grad is not None and torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0


def test_build_runner_cfg_and_load_eval_args_backcompat(tmp_path: Path):
  # Legacy train_config without representation or scene_pose defaults to gencoord_object
  legacy_dir = tmp_path / "legacy_run"
  legacy_dir.mkdir()
  (legacy_dir / "train_config.json").write_text(
    json.dumps({
      "args": {
        "clip": "clip.json",
        "buffer_size": 100,
        "log_interval": 10,
        "save_interval": 100,
        "termination_softness": 0.05,
        "dynamics_hidden": [64],
        "actor_hidden": [64],
        "wm_lr": 2e-4,
        "wm_batch_size": 32,
        "wm_horizon": 8,
        "wm_num_batches": 1,
        "contact_loss_weight": 1.0,
        "policy_lr": 2e-4,
        "policy_batch_size": 32,
        "policy_horizon": 16,
      },
      "runner": {"object_contacts": 12, "representation": "gencoord_object"},
    })
  )
  legacy_args = load_eval_args(legacy_dir)
  assert build_runner_cfg(legacy_args, "t").representation == "gencoord_object"

  # Scene-aware train_config restores gencoord_object_scene
  scene_dir = tmp_path / "scene_run"
  scene_dir.mkdir()
  doc = json.loads((legacy_dir / "train_config.json").read_text())
  doc["runner"]["representation"] = "gencoord_object_scene"
  (scene_dir / "train_config.json").write_text(json.dumps(doc))
  scene_args = load_eval_args(scene_dir)
  assert build_runner_cfg(scene_args, "t").representation == "gencoord_object_scene"

  # Explicit scene_pose='on' without representation field selects gencoord_object_scene
  ns = argparse.Namespace(**vars(legacy_args))
  delattr(ns, "representation")
  ns.scene_pose = "on"
  assert build_runner_cfg(ns, "t").representation == "gencoord_object_scene"


def test_clip_has_static_object_contact(tmp_path: Path):
  # Synthetic namespace without environment returns False safely
  assert clip_has_static_object_contact(SimpleNamespace(episode="x")) is False

  # Minimal cube mesh OBJ for object
  cube_obj = tmp_path / "cube.obj"
  verts = [
    (-0.05, -0.05, -0.05), (0.05, -0.05, -0.05), (0.05, 0.05, -0.05), (-0.05, 0.05, -0.05),
    (-0.05, -0.05, 0.05), (0.05, -0.05, 0.05), (0.05, 0.05, 0.05), (-0.05, 0.05, 0.05),
  ]
  faces = [
    (1, 2, 3), (1, 3, 4), (5, 6, 7), (5, 7, 8), (1, 2, 6), (1, 6, 5),
    (2, 3, 7), (2, 7, 6), (3, 4, 8), (3, 8, 7), (4, 1, 5), (4, 5, 8),
  ]
  cube_obj.write_text(
    "".join(f"v {x} {y} {z}\n" for x, y, z in verts)
    + "".join(f"f {a} {b} {c}\n" for a, b, c in faces)
  )

  # Static table box top surface at z = 0.50 m
  table_xml = tmp_path / "table.xml"
  table_xml.write_text(
    '<mujoco model="table"><worldbody><body name="table">'
    '<geom name="table_top" type="box" pos="0 0 0.48" size="0.3 0.3 0.02" contype="1" conaffinity="3"/>'
    "</body></worldbody></mujoco>"
  )

  def _make_clip(obj_z: float) -> A3Clip:
    mf = tmp_path / f"motion_{obj_z:.2f}.npz"
    np.savez(
      mf,
      object_pos_w=np.array([[0.0, 0.0, obj_z]] * 5, dtype=np.float32),
      object_quat_w=np.array([[1.0, 0.0, 0.0, 0.0]] * 5, dtype=np.float32),
    )
    return A3Clip(
      episode="test",
      family="test",
      motion_file=str(mf),
      object=ObjectAsset(
        name="obj",
        body="obj",
        free_joint="obj_free_joint",
        visual_mesh=str(cube_obj),
        collision_meshes=(str(cube_obj),),
        mass_kg=0.2,
        friction=(0.6, 0.02, 0.002),
      ),
      environment=({"name": "table", "xml": str(table_xml), "position": [0.0, 0.0, 0.0], "yaw": 0.0},),
      materials="",
      frames=5,
      fps=50.0,
      initial_root_pose=(0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0),
      initial_object_pose=(0.0, 0.0, obj_z, 1.0, 0.0, 0.0, 0.0),
      initial_joint_pos={},
    )

  # Cube bottom at z=0.50 (center z=0.55) rests directly on table top at z=0.50 -> True
  assert clip_has_static_object_contact(_make_clip(0.55)) is True
  # Cube far from table (center z=0.80, gap=0.25m) -> False
  assert clip_has_static_object_contact(_make_clip(0.80)) is False


def test_contact_logit_kl_minimum_at_target_and_normalizer_floor():
  from supermimic.models import Dynamics, _CudaGraphNormalization
  from supermimic.utils.object_helpers import CONTACT_LOGIT_TARGET

  num_joints, num_contacts = 10, 12
  full_dim = 13 + 2 * num_joints + 13 + num_contacts
  rep = create_representation(
    "gencoord_object_scene", full_dim, num_joints, 0.02, 4, torch.zeros(num_joints), "rep_state", num_contacts=num_contacts
  )
  # Ground-truth state with left-hand slots always 0 (-4.0) and right-hand slot 0 active (+4.0)
  fs = torch.zeros(4, full_dim)
  fs[:, 3] = 1.0
  fs[:, 13 + 2 * num_joints + 3] = 1.0
  fs[:, -num_contacts + 6] = 1.0
  gt_rs = rep.represent(fs)

  # Exact target (+/-4.0) achieves unique minimum loss = 0.0 with zero gradient
  pred_exact = gt_rs.clone().detach().requires_grad_(True)
  loss_exact = rep.extra_losses(pred_exact, gt_rs)["contact"]
  loss_exact.backward()
  assert loss_exact.item() < 1e-6
  assert pred_exact.grad[:, -num_contacts:].abs().max().item() < 1e-5

  # Overshooting to -5.9 (toward -6.0 limit) has strictly positive loss and pulls BACK toward -4.0
  pred_over = gt_rs.clone().detach()
  pred_over[:, -num_contacts : -num_contacts + 6] = -5.9
  pred_over.requires_grad_(True)
  loss_over = rep.extra_losses(pred_over, gt_rs)["contact"]
  loss_over.backward()
  assert loss_over.item() > 1e-4
  # Gradient w.r.t. pred=-5.9 is negative -> gradient descent RAISES -5.9 back toward -4.0!
  assert (pred_over.grad[:, -num_contacts : -num_contacts + 6] < 0).all()

  # _CudaGraphNormalization preserves in-place _std data pointer, non-persistent _min_std,
  # and floors constant contact channels to 0.5 * CONTACT_LOGIT_TARGET (2.0)
  dyn = Dynamics(
    rep, num_joints, sim_ctx_dim=4,
    action_scale=torch.ones(num_joints),
    action_offset=torch.zeros(num_joints),
    hidden_dims=(32,),
  )
  norm = dyn.state_normalizer
  assert "_min_std" not in norm.state_dict()
  ptr_before = norm._std.data_ptr()
  norm.train()
  # Feed constant -4.0 on all contact channels (zero empirical variance)
  x = torch.zeros(32, rep.rep_state_dim)
  x[:, -num_contacts:] = -CONTACT_LOGIT_TARGET
  norm.update(x)
  assert norm._std.data_ptr() == ptr_before
  assert torch.allclose(norm._std[0, -num_contacts:], torch.full((num_contacts,), 0.5 * CONTACT_LOGIT_TARGET))
  # Non-contact zero-var channels use sqrt(eps) = 0.10 (matching distributed sync)
  assert torch.allclose(norm._std[0, :-num_contacts], torch.full((rep.rep_state_dim - num_contacts,), 0.1))
  # Active channels with empirical std > floor keep their empirical std untouched
  x2 = torch.zeros(64, rep.rep_state_dim)
  x2[:32, -1] = CONTACT_LOGIT_TARGET
  x2[32:, -1] = -CONTACT_LOGIT_TARGET
  norm2 = _CudaGraphNormalization(rep.rep_state_dim)
  norm2.set_min_std(0.5 * CONTACT_LOGIT_TARGET, slice(-num_contacts, None))
  norm2.train()
  norm2.update(x2)
  assert norm2._std[0, -1].item() > 3.9
  assert abs(norm2._std[0, -2].item() - 0.5 * CONTACT_LOGIT_TARGET) < 1e-5


def test_project_post_release_ballistic_tail_reprojects_drop_and_skips_floor_rest():
  import mujoco as mj
  from pipeline.pack_joint_v3_clips import project_post_release_ballistic_tail

  # Minimal 5ms plant with floor, parked free-joint robot, and free-joint box
  xml = """
  <mujoco>
    <option timestep="0.005" gravity="0 0 -9.81"/>
    <worldbody>
      <geom type="plane" size="5 5 0.1"/>
      <body name="robot" pos="0 0 10"><freejoint name="robot/free_joint"/><geom type="sphere" size="0.05" mass="1"/></body>
      <body name="obj" pos="0 0 0.5"><freejoint name="obj/free_joint"/><geom type="box" size="0.04 0.04 0.10" mass="0.15"/></body>
    </worldbody>
  </mujoco>
  """
  m = mj.MjModel.from_xml_string(xml)
  meta = {
    "root_qadr": int(m.joint("robot/free_joint").qposadr[0]),
    "obj_qadr": int(m.joint("obj/free_joint").qposadr[0]),
    "obj_vadr": int(m.joint("obj/free_joint").dofadr[0]),
    "obj_joint_qadrs": [],
    "obj_joint_vadrs": [],
  }

  # Case 1: Floor-resting release (z_drop == 0) -> strict bit-identical no-op
  T = 30
  cp = np.zeros((T, 2), dtype=np.float32)
  cp[:10, 1] = 1.0
  rest_motion = {
    "contact_phase": cp,
    "object_pos_w": np.tile(np.array([0.0, 0.0, 0.10], dtype=np.float32), (T, 1)),
    "object_quat_w": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (T, 1)),
    "object_lin_vel_w": np.zeros((T, 3), dtype=np.float32),
    "object_ang_vel_w": np.zeros((T, 3), dtype=np.float32),
  }
  orig_pos = rest_motion["object_pos_w"].copy()
  info_rest = project_post_release_ballistic_tail(m, meta, rest_motion)
  assert info_rest["applied"] is False and info_rest["reason"] == "no_ballistic_drop"
  assert np.array_equal(rest_motion["object_pos_w"], orig_pos)

  # Case 2: Ballistic 40 cm drop with perturbed Stage A orientation -> re-projects to exact 5ms physics
  drop_motion = {
    "contact_phase": cp,
    "object_pos_w": np.tile(np.array([0.0, 0.0, 0.50], dtype=np.float32), (T, 1)),
    "object_quat_w": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (T, 1)),
    "object_lin_vel_w": np.zeros((T, 3), dtype=np.float32),
    "object_ang_vel_w": np.zeros((T, 3), dtype=np.float32),
  }
  # Give Stage A reference a 40 cm linear drop + 1.0 rad orientation drift on the floor
  for t in range(10, T):
    frac = min(1.0, (t - 10) / 14.0)
    drop_motion["object_pos_w"][t, 2] = 0.50 - 0.40 * frac
    if t >= 22:
      drop_motion["object_quat_w"][t] = np.array([np.cos(0.5), 0.0, np.sin(0.5), 0.0], dtype=np.float32)
  info_drop = project_post_release_ballistic_tail(m, meta, drop_motion)
  assert info_drop["applied"] is True and info_drop["start_frame"] == 10
  # Re-running on the already-projected motion is a no-op with ~0.000 drift
  info_re = project_post_release_ballistic_tail(m, meta, drop_motion)
  assert info_re["applied"] is False and info_re["reason"] == "already_matched"
  assert info_re["orig_max_dp_m"] < 1e-4 and info_re["orig_max_dr_rad"] < 1e-3


def test_apply_materials_object_support_solref_priority_isolation():
  import mujoco as mj
  from pathlib import Path
  from supermimic.tasks.a3.assets import apply_materials, load_materials

  def _minimal_spec():
    spec = mj.MjSpec()
    spec.worldbody.add_geom(name="terrain", type=mj.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1], contype=1, conaffinity=3)
    rb = spec.worldbody.add_body(name="robot")
    rb.add_geom(name="robot/left_foot0_collision", type=mj.mjtGeom.mjGEOM_BOX, size=[0.05, 0.03, 0.01], contype=1, conaffinity=3)
    rb.add_geom(name="robot/R_thumb_distal_collision", type=mj.mjtGeom.mjGEOM_SPHERE, size=[0.01], contype=1, conaffinity=3)
    rb.add_geom(name="robot/torso_collision", type=mj.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1], contype=1, conaffinity=3)
    ob = spec.worldbody.add_body(name="bottle")
    ob.add_geom(name="bottle/bottle_collision_000", type=mj.mjtGeom.mjGEOM_CYLINDER, size=[0.04, 0.1], contype=1, conaffinity=3)
    return spec

  # 1. Legacy box profile: zero priority changes, zero object solref overrides
  spec_box = _minimal_spec()
  mat_box = load_materials(Path(__file__).resolve().parents[2] / "configs/materials.spider_box_v1.json")
  assert mat_box.object_support_solref is None and mat_box.object_support_solimp is None
  apply_materials(spec_box, mat_box, "bottle", ())
  m_box = spec_box.compile()
  assert all(int(m_box.geom_priority[i]) == 0 for i in range(m_box.ngeom))

  # 2. Calibrated bottle profile: priority 2 (hand) > priority 1 (object) > priority 0 (foot/terrain)
  spec_bot = _minimal_spec()
  mat_bot = load_materials(Path(__file__).resolve().parents[2] / "configs/materials.spider_bottle_v1.json")
  assert mat_bot.object_support_solref == (0.020, 0.65)
  apply_materials(spec_bot, mat_bot, "bottle", ())
  m_bot = spec_bot.compile()
  gid = lambda name: mj.mj_name2id(m_bot, mj.mjtObj.mjOBJ_GEOM, name)
  assert m_bot.geom_priority[gid("terrain")] == 0
  assert m_bot.geom_priority[gid("robot/left_foot0_collision")] == 0
  assert m_bot.geom_priority[gid("bottle/bottle_collision_000")] == 1
  assert m_bot.geom_priority[gid("robot/R_thumb_distal_collision")] == 2
  assert np.allclose(m_bot.geom_solref[gid("bottle/bottle_collision_000")], [0.020, 0.65])
  assert np.allclose(m_bot.geom_solimp[gid("bottle/bottle_collision_000")], [0.90, 0.98, 0.002, 0.5, 2.0])
  assert np.allclose(m_bot.geom_solref[gid("robot/R_thumb_distal_collision")], [0.016, 1.0])
  assert np.allclose(m_bot.geom_solref[gid("robot/left_foot0_collision")], [0.02, 1.0])
  assert np.isclose(m_bot.geom_friction[gid("robot/R_thumb_distal_collision"), 0], 0.80)
  assert m_bot.geom_friction[gid("robot/R_thumb_distal_collision"), 1] >= 0.02

