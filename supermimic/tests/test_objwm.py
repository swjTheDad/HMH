"""Tests for the object- and contact-predicting world model (SuperMimic-ObjWM)."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import mujoco
import numpy as np
import pytest
import torch
from mjlab.managers.reward_manager import RewardManager
from mjlab.tasks.tracking import mdp as tracking_mdp
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_mul,
)
from tensordict import TensorDict

from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics
from supermimic.representations import (
  GOAL_REL_POS_DIM,
  ObjectGenCoordRepresentation,
  create_representation,
  extract_actor_goal,
)
from supermimic.tasks.a3 import assets
from supermimic.tasks.a3 import env_cfg as a3_cfg
from supermimic.tasks.a3 import mdp as a3_mdp
from supermimic.tasks.a3.motion import (
  ObjectMotionCommand,
  ObjectMotionLoader,
  kinematic_stance_phase,
)
from supermimic.utils.helpers import quat_integrate, rotation_error_magnitude
from supermimic.utils.object_helpers import (
  CONTACT_LOGIT_LIMIT,
  OBJECT_REL_DIM,
  object_goal_content,
  object_goal_dim,
  object_relative_state,
)
from supermimic.utils.tracking_reward import (
  SMOOTH_MODES,
  SPARSE5_BODY_NAMES,
  TRACKING_MODES,
  _reanchor_targets,
  _tracking_terms,
  build_tracking_body_weights,
  lower_action_ids,
  tracking_reward,
)
from tests.conftest import make_actor_specs, make_mock_command_env

NUM_JOINTS = 6
NUM_CONTACTS = 4
NUM_ACTIONS = 5
FULL_DIM = 13 + 2 * NUM_JOINTS + 13 + NUM_CONTACTS
RF = 13 + 2 * NUM_JOINTS  # robot part of the full state


def _gen(seed):
  return torch.Generator().manual_seed(seed)


def _unit_quats(*shape, seed=0):
  q = torch.randn(*shape, 4, generator=_gen(seed))
  return q / q.norm(dim=-1, keepdim=True)


def _rep() -> ObjectGenCoordRepresentation:
  rep = create_representation(
    "gencoord_object",
    FULL_DIM,
    NUM_ACTIONS,
    dt=0.02,
    decimation=4,
    default_joint_pos=torch.zeros(NUM_JOINTS),
    actor_obs_mode="rep_state",
    num_contacts=NUM_CONTACTS,
  )
  assert isinstance(rep, ObjectGenCoordRepresentation)
  return rep


def _full_states(*shape, seed=0) -> torch.Tensor:
  s = torch.randn(*shape, FULL_DIM, generator=_gen(seed)) * 0.5
  s[..., 3:7] = _unit_quats(*shape, seed=seed + 1)
  s[..., RF + 3 : RF + 7] = _unit_quats(*shape, seed=seed + 2)
  s[..., RF + 13 :] = (torch.rand(*shape, NUM_CONTACTS, generator=_gen(seed + 3)) > 0.5).float()
  return s


def _dynamics(rep, hidden=(32, 32)) -> Dynamics:
  return Dynamics(
    rep, NUM_ACTIONS, 1, torch.full((NUM_ACTIONS,), 0.25), torch.zeros(NUM_ACTIONS),
    hidden_dims=hidden,
  )  # fmt: skip


# ---------------------------------------------------------------------------
# Layout and state semantics
# ---------------------------------------------------------------------------


def test_dims_and_loss_config():
  rep = _rep()
  assert rep.full_state_dim == FULL_DIM
  assert rep.rep_state_dim == 10 + 2 * NUM_JOINTS + OBJECT_REL_DIM + NUM_CONTACTS
  assert rep.prediction_dim == 6 + NUM_JOINTS + 6 + NUM_CONTACTS
  full = _full_states(3)
  assert rep.represent(full).shape == (3, rep.rep_state_dim)
  assert rep.extract_aux_state(full).shape == (3, 14)
  fields = {f.name for f in dataclasses.fields(WorldModelLearnerCfg)}
  for name in ("obj_pos", "obj_ori", "obj_vel", "obj_avel"):
    assert rep.LOSS_WEIGHT_CONFIG[name] in fields
  assert set(rep.EXTRA_LOSS_CONFIG.values()) <= fields
  blocks = rep.loss_blocks(rep.represent(full), rep.extract_aux_state(full))
  assert set(blocks) == set(rep.LOSS_WEIGHT_CONFIG)


def test_plain_gencoord_is_unchanged():
  rep = create_representation(
    "gencoord", 13 + 2 * NUM_JOINTS, NUM_ACTIONS, 0.02, 4, torch.zeros(NUM_JOINTS), "rep_state"
  )
  assert rep.rep_state_dim == 10 + 2 * NUM_JOINTS
  assert not hasattr(type(rep), "EXTRA_LOSS_CONFIG")


def test_represent_reconstruct_roundtrip():
  rep = _rep()
  full = _full_states(8, seed=5)
  aux, rs = rep.extract_aux_state(full), rep.represent(full)
  back = rep.reconstruct_full_state(aux, rs)
  assert torch.allclose(back, full, atol=1e-5)
  # The object relative pose is the object expressed in the robot root frame.
  rel = object_relative_state(
    full[:, :3], full[:, 3:7], full[:, RF : RF + 3], full[:, RF + 3 : RF + 7],
    full[:, RF + 7 : RF + 10], full[:, RF + 10 : RF + 13],
  )  # fmt: skip
  a = rep.robot_rep_dim
  assert torch.allclose(rs[:, a : a + OBJECT_REL_DIM], rel, atol=1e-6)


def test_zero_prediction_moves_object_ballistically():
  rep = _rep()
  full = _full_states(6, seed=7)
  aux, rs = rep.extract_aux_state(full), rep.represent(full)
  pred = torch.zeros(6, rep.prediction_dim)
  next_aux, next_rs = rep.apply_prediction(aux, rs, pred, rep.dt)
  v_w, w_w = full[:, RF + 7 : RF + 10], full[:, RF + 10 : RF + 13]
  assert torch.allclose(next_aux[:, 7:10], full[:, RF : RF + 3] + v_w * rep.dt, atol=1e-6)
  expected_quat = quat_integrate(full[:, RF + 3 : RF + 7], w_w, rep.dt)
  assert torch.allclose(next_aux[:, 10:14], expected_quat, atol=1e-6)
  _, _, lin, ang = rep.object_world_state(next_aux, next_rs)
  assert torch.allclose(lin, v_w, atol=1e-5) and torch.allclose(ang, w_w, atol=1e-5)
  # rep_state is consistent with aux_state after the step.
  rel = object_relative_state(
    next_aux[:, :3], next_aux[:, 3:7], next_aux[:, 7:10], next_aux[:, 10:14], lin, ang
  )
  a = rep.robot_rep_dim
  assert torch.allclose(next_rs[:, a : a + OBJECT_REL_DIM], rel, atol=1e-5)


def test_object_acceleration_is_semi_implicit():
  rep = _rep()
  full = _full_states(4, seed=11)
  aux, rs = rep.extract_aux_state(full), rep.represent(full)
  pred = torch.zeros(4, rep.prediction_dim)
  dv = torch.tensor([0.3, -0.1, 0.2])
  pred[:, rep.robot_pred_dim : rep.robot_pred_dim + 3] = dv
  next_aux, next_rs = rep.apply_prediction(aux, rs, pred, rep.dt)
  root_quat = full[:, 3:7]
  dv_w = quat_apply(root_quat, dv.expand(4, 3))
  v_w = full[:, RF + 7 : RF + 10]
  c = rep.substep_coeff
  assert math.isclose(c, 5 / 8)
  assert torch.allclose(next_aux[:, 7:10], full[:, RF : RF + 3] + (v_w + c * dv_w) * rep.dt, atol=1e-6)
  _, _, lin, _ = rep.object_world_state(next_aux, next_rs)
  assert torch.allclose(lin, v_w + dv_w, atol=1e-5)


def test_contact_logits_bounded_and_bce_direction():
  rep = _rep()
  full = _full_states(5, seed=13)
  aux, rs = rep.extract_aux_state(full), rep.represent(full)
  pred = torch.zeros(5, rep.prediction_dim)
  pred[:, -NUM_CONTACTS:] = 100.0
  _, next_rs = rep.apply_prediction(aux, rs, pred, rep.dt)
  logits = rep.contact_logits(next_rs)
  assert (logits.abs() <= CONTACT_LOGIT_LIMIT).all()  # float32 saturates at L
  raw = torch.zeros(5, rep.prediction_dim, requires_grad=True)
  _, next_rs = rep.apply_prediction(aux, rs, raw, rep.dt)
  loss = rep.extra_losses(next_rs, rs)["contact"]
  loss.backward()
  target = (rep.contact_logits(rs) > 0).float()
  grad = raw.grad[:, -NUM_CONTACTS:]
  # Gradient descent raises logits where the sim reports contact, lowers elsewhere.
  assert torch.isfinite(loss) and ((-grad > 0) == (target > 0)).all()


# ---------------------------------------------------------------------------
# Differentiable rollout: object reward gradients reach the actions
# ---------------------------------------------------------------------------


def _reference(batch, seed=0):
  pos = torch.randn(batch, 3, generator=_gen(seed))
  quat = _unit_quats(batch, seed=seed + 1)
  lin = torch.randn(batch, 3, generator=_gen(seed + 2)) * 0.1
  ang = torch.randn(batch, 3, generator=_gen(seed + 3)) * 0.1
  phase = torch.tensor([[1.0, 0.0]]).repeat(batch, 1)
  body_pos = torch.randn(batch, 3, 3, generator=_gen(seed + 4))
  body_quat = _unit_quats(batch, 3, seed=seed + 5)
  return (pos, quat, lin, ang, phase), body_pos, body_quat


def test_object_reward_gradient_reaches_actions_through_rollout():
  torch.manual_seed(0)
  rep = _rep()
  dyn = _dynamics(rep)
  batch, horizon = 4, 6
  full = _full_states(batch, seed=17)
  aux, rs = rep.extract_aux_state(full), rep.represent(full)
  actions = torch.randn(batch, horizon, NUM_ACTIONS, generator=_gen(19)).requires_grad_(True)
  ref, body_pos, body_quat = _reference(batch)
  total = 0.0
  for k in range(horizon):
    aux, rs = dyn(rs, actions[:, k], aux, torch.zeros(batch, 1))
    reward, parts = rep.object_reward(rs, aux, body_pos, body_quat, ref)
    total = total + reward.sum()
  total.backward()
  grad = actions.grad
  assert grad is not None and torch.isfinite(grad).all()
  # Every step's action influences later object rewards, including the first.
  assert (grad.abs().sum(dim=(0, 2)) > 0).all()
  assert set(parts) >= {
    "object_pos",
    "object_ori",
    "object_ori_rel",
    "object_lin_vel",
    "contact_consistency",
  }
  assert "object_boundary" not in parts


def test_dynamics_proc_soft_clamps_joint_limits():
  rep = _rep()
  lo = torch.full((NUM_ACTIONS,), -0.4)
  hi = torch.full((NUM_ACTIONS,), 0.4)
  dyn = Dynamics(
    rep,
    NUM_ACTIONS,
    1,
    torch.full((NUM_ACTIONS,), 0.25),
    torch.zeros(NUM_ACTIONS),
    hidden_dims=(16, 16),
    action_limit_lo=lo,
    action_limit_hi=hi,
  )
  extreme = torch.tensor([[10.0] * NUM_ACTIONS, [-10.0] * NUM_ACTIONS], requires_grad=True)
  proc = dyn.proc(extreme)
  assert (proc[0] <= 0.4 + 1e-4).all() and (proc[0] > 0.39).all()
  assert (proc[1] >= -0.4 - 1e-4).all() and (proc[1] < -0.39).all()
  proc.sum().backward()
  assert torch.isfinite(extreme.grad).all()


def test_contact_consistency_term_has_gradient():
  rep = _rep()
  dyn = _dynamics(rep)
  full = _full_states(3, seed=23)
  aux, rs = rep.extract_aux_state(full), rep.represent(full)
  action = torch.zeros(3, NUM_ACTIONS, requires_grad=True)
  ref, body_pos, body_quat = _reference(3, seed=3)
  aux, rs = dyn(rs, action, aux, torch.zeros(3, 1))
  _, parts = rep.object_reward(rs, aux, body_pos, body_quat, ref)
  parts["contact_consistency"].sum().backward()
  assert torch.isfinite(action.grad).all() and action.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# Learner: object losses, contact BCE, residual offsets, NaN-free updates
# ---------------------------------------------------------------------------


def _learner(offset_frames=0):
  rep = _rep()
  dyn = _dynamics(rep)
  table = None
  if offset_frames:
    table = torch.randn(offset_frames, NUM_ACTIONS, generator=_gen(31)) * 0.3
  learner = WorldModelLearner(
    dyn, rep, WorldModelLearnerCfg(horizon=4, batch_size=8, num_batches=2),
    device="cpu", action_offset_table=table,
  )  # fmt: skip
  # CPU tests skip inductor compilation of the (identical) eager functions.
  learner._compiled_rollout = learner._rollout
  learner._compiled_compute_losses = learner._compute_losses
  learner._compiled_represent = rep.represent
  return learner, rep


def _batch(rep, batch=8, horizon=4, frames=20, seed=0):
  return TensorDict(
    {
      "state": _full_states(batch, horizon, seed=seed),
      "action": torch.randn(batch, horizon, NUM_ACTIONS, generator=_gen(seed + 9)),
      "sim_ctx": torch.zeros(batch, horizon, 1),
      "motion_time": torch.randint(0, frames, (batch, horizon), generator=_gen(seed + 8)),
    },
    batch_size=[batch, horizon],
  )


@pytest.mark.parametrize("offset_frames", [0, 20])
def test_learner_update_is_finite_and_logs_object_losses(offset_frames):
  learner, rep = _learner(offset_frames)
  batches = [_batch(rep, seed=s) for s in range(2)]
  learner.update_normalization(
    torch.cat([b["state"] for b in batches]),
    torch.cat([b["action"] for b in batches]),
    torch.cat([b["motion_time"] for b in batches]) if offset_frames else None,
  )
  for _ in range(3):
    logs = learner.update(_batch(rep, seed=s) for s in range(2))
  for key in ("Loss/state", "Loss/obj_pos", "Loss/obj_ori", "Loss/obj_vel", "Loss/obj_avel", "Loss/contact"):
    assert key in logs and torch.isfinite(logs[key]), key
  assert all(torch.isfinite(p).all() for p in learner.dynamics.parameters())


def test_offsets_change_the_dynamics_input():
  rep = _rep()
  dyn = _dynamics(rep)
  action = torch.randn(2, NUM_ACTIONS)
  offset = torch.randn(2, NUM_ACTIONS)
  assert torch.allclose(dyn.proc(action, offset), action * 0.25 + offset)
  assert torch.allclose(dyn.proc(action), action * 0.25)
  full = _full_states(2, seed=41)
  aux, rs = rep.extract_aux_state(full), rep.represent(full)
  a1 = dyn(rs, action, aux, torch.zeros(2, 1))[1]
  a2 = dyn(rs, action, aux, torch.zeros(2, 1), offset)[1]
  assert not torch.allclose(a1, a2)


def test_object_loss_uses_its_nominal():
  learner, rep = _learner()
  full = _full_states(1, 1, seed=43)
  rs, aux = rep.represent(full), rep.extract_aux_state(full)
  pred_aux = aux.clone()
  pred_aux[..., 7] += 0.02  # 2 cm object position error
  loss, stats = learner._compute_losses(rs, pred_aux, rs, aux)
  blocks = rep.loss_blocks(rs, aux)
  width = sum(b.shape[-1] for b in blocks.values())
  cfg = learner.cfg
  bce = rep.extra_losses(rs, rs)["contact"]
  expected = 0.02**2 / cfg.nominal_error_obj_pos**2 / width + cfg.contact_loss_weight * bce
  assert torch.isclose(loss, expected, rtol=1e-4)


# ---------------------------------------------------------------------------
# Soft object termination and goal layout
# ---------------------------------------------------------------------------


def test_soft_termination_penalises_object_divergence():
  rep = _rep()
  env = make_mock_command_env()
  env.cfg.terminations["object_pos"] = MagicMock(params={"threshold": 0.3})
  env.cfg.terminations["object_ori"] = MagicMock(params={"threshold": 1.0})
  motion = env.unwrapped.command_manager.get_term.return_value.motion
  motion.object_pos_w = torch.zeros(10, 3)
  wm = WorldModelEnv(
    dynamics=MagicMock(), representation=rep, env=env,
    task_specs=make_actor_specs(velocity=False), history_length=1,
    termination_softness=0.05,
  )  # fmt: skip
  assert wm.has_object
  batch = 3
  aux = torch.zeros(batch, 14)
  aux[:, 3] = 1.0
  aux[:, 10] = 1.0
  ref_body_pos = torch.zeros(batch, 14, 3)
  ref_body_quat = torch.tensor([1.0, 0, 0, 0]).repeat(batch, 14, 1)
  ref_obj = (
    torch.zeros(batch, 3), torch.tensor([1.0, 0, 0, 0]).repeat(batch, 1),
    torch.zeros(batch, 3), torch.zeros(batch, 3), torch.zeros(batch, 2),
  )  # fmt: skip
  near = wm._compute_term_prob(aux, ref_body_pos, ref_body_quat, ref_object=ref_obj)
  aux_far = aux.clone()
  aux_far[:, 7] = 0.6  # 2x the 0.3 m object threshold
  far = wm._compute_term_prob(aux_far, ref_body_pos, ref_body_quat, ref_object=ref_obj)
  flipped = aux.clone()
  flipped[:, 10:14] = torch.tensor([0.0, 1.0, 0.0, 0.0])  # 180 deg about x
  topple = wm._compute_term_prob(flipped, ref_body_pos, ref_body_quat, ref_object=ref_obj)
  assert (near < 1e-3).all() and (far > 0.99).all() and (topple > 0.99).all()
  # Differentiable: the probability's gradient points the object back to the goal.
  aux_mid = aux.clone()
  aux_mid[:, 7] = 0.3
  aux_mid.requires_grad_(True)
  wm._compute_term_prob(aux_mid, ref_body_pos, ref_body_quat, ref_object=ref_obj).sum().backward()
  assert (aux_mid.grad[:, 7] > 0).all()


def test_goal_content_layout_and_actor_view():
  frames, joints, goal_joints = 30, NUM_JOINTS, 4
  motion = SimpleNamespace(
    joint_pos=torch.randn(frames, joints),
    joint_vel=torch.randn(frames, joints),
    object_pos_w=torch.tensor([1.0, 0.0, 0.0]).repeat(frames, 1),
    object_quat_w=torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(frames, 1),
    contact_phase=torch.ones(frames, 2),
    motion_ends=torch.tensor([frames]),
  )
  times = torch.tensor([0, 5])
  root_pos = torch.zeros(2, 3)
  root_quat = torch.tensor([1.0, 0, 0, 0]).repeat(2, 1)
  ids = torch.tensor([0, 2, 3, 5])
  content = object_goal_content(motion, times, root_pos, root_quat, ids, 10, 5)
  assert content.shape == (2, object_goal_dim(goal_joints, 10))
  obj = content[:, 10 * 2 * goal_joints : 10 * (2 * goal_joints + 9)].reshape(2, 10, 9)
  assert torch.allclose(obj[..., :3], torch.tensor([1.0, 0, 0]).expand(2, 10, 3))
  assert torch.allclose(obj[..., 3:], torch.tensor([1.0, 0, 0, 1, 0, 0]).expand(2, 10, 6))
  # A yawed root sees the object rotated into its frame.
  yaw = torch.tensor([math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)]).repeat(2, 1)
  turned = object_goal_content(motion, times, root_pos, yaw, ids, 10, 5)
  obj_t = turned[:, 10 * 2 * goal_joints : 10 * (2 * goal_joints + 9)].reshape(2, 10, 9)
  assert torch.allclose(obj_t[0, 0, :3], torch.tensor([0.0, -1.0, 0.0]), atol=1e-6)
  # The actor drops only the anchor rel_pos dims: object and contact goals remain.
  wm_goal = torch.cat([content, torch.randn(2, GOAL_REL_POS_DIM), torch.randn(2, 60)], -1)
  actor = extract_actor_goal(wm_goal)
  assert torch.equal(actor[:, : content.shape[-1]], content)
  assert actor.shape[-1] == wm_goal.shape[-1] - GOAL_REL_POS_DIM


def test_quaternion_helpers_are_consistent():
  q = _unit_quats(5, seed=51)
  w = torch.randn(5, 3, generator=_gen(52))
  q1 = quat_integrate(q, w, 0.01)
  delta = quat_mul(q1, torch.cat([q[:, :1], -q[:, 1:]], -1))
  angle = 2 * torch.atan2(delta[:, 1:].norm(dim=-1), delta[:, 0].abs())
  assert torch.allclose(angle, (w * 0.01).norm(dim=-1), atol=1e-5)


# Robot tracking kernels and the configuration shared by simulation and WM.
_BODY_KERNELS = (
  ("motion_body_pos", tracking_mdp.motion_relative_body_position_error_exp,
   a3_mdp.weighted_body_position_error_exp, 0.3),
  ("motion_body_ori", tracking_mdp.motion_relative_body_orientation_error_exp,
   a3_mdp.weighted_body_orientation_error_exp, 0.4),
  ("motion_body_lin_vel", tracking_mdp.motion_relative_body_linear_velocity_error_exp,
   a3_mdp.weighted_body_linear_velocity_error_exp, 1.0),
  ("motion_body_ang_vel", tracking_mdp.motion_relative_body_angular_velocity_error_exp,
   a3_mdp.weighted_body_angular_velocity_error_exp, 3.14),
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tracking_weights_in_command_order(dtype):
  names = a3_cfg.A3_TRACKED_BODIES
  priors = (1, .2, .2, 1, .2, .2, 1, .2, .1, .1, 1, .1, .1, 1)
  expected = torch.tensor([w / 6.4 for w in priors], dtype=dtype)
  assert torch.equal(build_tracking_body_weights(names, "soft5", dtype=dtype), expected)
  assert torch.equal(build_tracking_body_weights(names[::-1], "soft5", dtype=dtype), expected.flip([0]))
  sparse = torch.tensor([.2 if w == 1 else 0 for w in priors], dtype=dtype)
  assert torch.equal(build_tracking_body_weights(names, "sparse5", dtype=dtype), sparse)
  assert build_tracking_body_weights(names) is None


@pytest.mark.parametrize(("names", "mode", "message"), [
  (("pelvis", "typo"), "soft5", "typo"),
  ((), "soft5", "positive sum"),
  (("torso_link",), "sparse5", "positive sum"),
  (("pelvis",), "typo", "Unknown tracking mode"),
])
def test_invalid_tracking_weights(names, mode, message):
  with pytest.raises(ValueError, match=message):
    build_tracking_body_weights(names, mode)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_upper_relax_weights_in_command_order(dtype):
  names = a3_cfg.A3_TRACKED_BODIES
  raw = (1, 1, 1, 1, 1, 1, 1, 1, .1, .1, 1, .1, .1, 1)
  weights = build_tracking_body_weights(names, "upper_relax", dtype=dtype)
  assert torch.equal(weights, torch.tensor([w / 10.4 for w in raw], dtype=dtype))
  assert torch.equal(weights * 10.4, torch.tensor(raw, dtype=dtype))
  # Summing the individually rounded fp64 ratios can round below one.
  torch.testing.assert_close(weights.sum(), weights.new_tensor(1.), rtol=0, atol=torch.finfo(dtype).eps)
  reversed_weights = build_tracking_body_weights(names[::-1], "upper_relax", dtype=dtype)
  assert torch.equal(reversed_weights, weights.flip([0]))


class _TrackingCommand(SimpleNamespace):
  # Exercise the installed frame transforms on differentiable tensors.
  yaw_offset_quat_w = MotionCommand.yaw_offset_quat_w
  update_relative_body_poses = MotionCommand.update_relative_body_poses
  to_robot_heading = MotionCommand.to_robot_heading


def _tracking_sample(dtype):
  gen = _gen(107)
  names = a3_cfg.A3_TRACKED_BODIES
  batch, bodies = 3, len(names)

  def rand(*shape):
    return torch.randn(shape, generator=gen, dtype=dtype)

  normalize = torch.nn.functional.normalize
  pos, quat = rand(batch, bodies, 3), normalize(rand(batch, bodies, 4), dim=-1)
  ref_lin, ref_ang = rand(batch, bodies, 3), rand(batch, bodies, 3)
  anchor_pos = (pos[:, 0] + 0.1 * rand(batch, 3)).requires_grad_()
  # Tilted anchors and a nonzero heading distinguish yaw of the relative
  # quaternion from a difference of Euler yaws and from full 3D rotation.
  delta = normalize(rand(batch, 4) * .1 + torch.tensor([1., .2, -.1, .5]), dim=-1)
  raw_anchor = quat_mul(delta, quat[:, 0]).requires_grad_()
  anchor_quat = normalize(raw_anchor, dim=-1)
  cmd = _TrackingCommand(
    cfg=SimpleNamespace(body_names=names), body_pos_w=pos, body_quat_w=quat,
    body_lin_vel_w=ref_lin, body_ang_vel_w=ref_ang, anchor_pos_w=pos[:, 0],
    anchor_quat_w=quat[:, 0], robot_anchor_pos_w=anchor_pos, robot_anchor_quat_w=anchor_quat,
  )
  cmd.update_relative_body_poses()
  pred_pos = (cmd.body_pos_relative_w.detach() + .13 * rand(batch, bodies, 3)).requires_grad_()
  raw_pred = (cmd.body_quat_relative_w.detach() + .15 * rand(batch, bodies, 4)).requires_grad_()
  pred_lin = (cmd.to_robot_heading(ref_lin).detach() + .4 * rand(batch, bodies, 3)).requires_grad_()
  pred_ang = (cmd.to_robot_heading(ref_ang).detach() + 1.2 * rand(batch, bodies, 3)).requires_grad_()
  cmd.robot_body_pos_w, cmd.robot_body_quat_w = pred_pos, normalize(raw_pred, dim=-1)
  cmd.robot_body_lin_vel_w, cmd.robot_body_ang_vel_w = pred_lin, pred_ang
  env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda name: cmd))
  aux = torch.cat((anchor_pos, anchor_quat), -1)
  predicted = (pred_pos, matrix_from_quat(cmd.robot_body_quat_w), pred_lin, pred_ang)
  leaves = ((pred_pos, raw_anchor, anchor_pos), (raw_pred, raw_anchor),
            (pred_lin, raw_anchor), (pred_ang, raw_anchor))
  return env, aux, predicted, (pos, quat, ref_lin, ref_ang), leaves


def _assert_kernel_parity(actual, expected, inputs):
  assert (actual - expected).abs().max() < 1e-6
  actual_grad = torch.autograd.grad(actual.sum(), inputs, retain_graph=True)
  expected_grad = torch.autograd.grad(expected.sum(), inputs, retain_graph=True)
  for grad, ref_grad in zip(actual_grad, expected_grad, strict=True):
    assert ref_grad.abs().max() > 0
    assert (grad - ref_grad).abs().max() < 1e-6


@pytest.mark.parametrize("mode", TRACKING_MODES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tracking_kernel_values_and_gradients(mode, dtype):
  env, aux, pred, ref, leaves = _tracking_sample(dtype)
  names = a3_cfg.A3_TRACKED_BODIES
  weights = build_tracking_body_weights(names, mode, dtype=dtype)
  idx = torch.tensor([names.index(n) for n in SPARSE5_BODY_NAMES]) if mode == "sparse5" else None
  terms = _tracking_terms(aux, *pred, *ref, idx, weights)
  kernels = []
  for (_, native, weighted, std), (error, coefficient, bandwidth), inputs in zip(
    _BODY_KERNELS, terms[2:], leaves, strict=True
  ):
    assert (coefficient, bandwidth) == (1., std)
    wm = torch.exp(-error / std**2)
    sim = weighted(env, "motion", std, tracking_mode=mode)
    # Legacy matrix re-anchoring and mjlab quaternion re-anchoring accumulate
    # different float32 rounding in the anchor derivative across bodies. Use
    # float64 for that mathematical comparison. Per-link derivatives and all
    # weighted-mode derivatives are also compared directly at training precision.
    if dtype == torch.float32 and mode in ("dense", "sparse5"):
      inputs = inputs[:1]
    _assert_kernel_parity(wm, sim, inputs)
    if mode in ("soft5", "upper_relax"):
      # Independent oracle: the weighted geometric mean of mjlab's single-link
      # Gaussian kernels equals exp(-sum_i w_i * err_i / std**2).
      single = torch.stack([native(env, "motion", std, (n,)) for n in names], dim=-1)
      oracle = (weights * single.log()).sum(-1).exp()
    else:
      oracle = native(env, "motion", std, SPARSE5_BODY_NAMES if idx is not None else None)
    _assert_kernel_parity(wm, oracle, inputs)
    kernels.append(sim)
  assert len(env._tracking_body_weights) == 1

  # Exercise the public reward, including both absolute anchors and penalties.
  cmd = env.command_manager.get_term("motion")
  roots = SimpleNamespace(anchor_pos_w=ref[0][:, 0], robot_anchor_pos_w=pred[0][:, 0],
                          anchor_quat_w=ref[1][:, 0], robot_anchor_quat_w=cmd.robot_body_quat_w[:, 0])
  anchors = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda name: roots))
  anchor_pos = tracking_mdp.motion_global_anchor_position_error_exp(anchors, "motion", .3)
  anchor_ori = tracking_mdp.motion_global_anchor_orientation_error_exp(anchors, "motion", .4)
  action = aux.new_ones((len(aux), 1))
  joint_state = torch.cat((1.25 * action, 0 * action), -1)
  reward = tracking_reward(aux, *pred, joint_state, action, 0 * action, *ref,
                           aux.new_tensor([[-1, 1]]), .02, idx, weights)
  expected = .5 * anchor_pos + .5 * anchor_ori + sum(kernels) - .1 - 2 * .25
  assert (reward / .02 - expected).abs().max() < 1e-6
  if mode == "upper_relax":
    all_inputs = (*leaves[0], leaves[1][0], leaves[2][0], leaves[3][0])
    _assert_kernel_parity(reward, .02 * expected, all_inputs)


def _config_clip():
  pose = (0, 0, 0, 1, 0, 0, 0)
  return SimpleNamespace(object=SimpleNamespace(name="box", body="box"), environment=(),
                         initial_object_pose=pose, initial_root_pose=pose, initial_joint_pos={},
                         motion_file="clip.npz", start_frame=0, clip_start_offsets=(0,),
                         max_clip_frames=10, fps=50)


@pytest.mark.parametrize("mode", TRACKING_MODES)
def test_tracking_config_and_representation_bind(mode, monkeypatch):
  # Config construction needs only joint names here, independent of vendor assets.
  monkeypatch.setattr(a3_cfg, "a3_controller_parameters", lambda pd_mode="default": {})
  clip = _config_clip()
  cfg = a3_cfg.a3_objwm_env_cfg(clip, tracking_mode=mode)
  names = cfg.commands["motion"].body_names
  command = SimpleNamespace(cfg=cfg.commands["motion"], motion=SimpleNamespace(fk=None))
  env = SimpleNamespace(cfg=cfg, command_manager=SimpleNamespace(get_term=lambda n: command),
                        scene={"robot": SimpleNamespace(data=SimpleNamespace(
                          soft_joint_pos_limits=torch.zeros(1, NUM_JOINTS, 2)))})
  for name, native, weighted, std in _BODY_KERNELS:
    term = cfg.rewards[name]
    assert term.func is (weighted if mode in ("soft5", "upper_relax") else native)
    params = {"command_name": "motion", "std": std}
    if mode in ("soft5", "upper_relax"):
      params["tracking_mode"] = mode
    if mode == "sparse5":
      params["body_names"] = SPARSE5_BODY_NAMES
    assert term.params == params
  rep = _rep()
  rep.bind(env, None)
  expected = build_tracking_body_weights(names, mode)
  if expected is None:
    assert rep._reward_body_weights is None
  else:
    assert torch.equal(rep._reward_body_weights, expected)
  if mode == "sparse5":
    assert rep._reward_body_indices.tolist() == [names.index(n) for n in SPARSE5_BODY_NAMES]
  else:
    assert rep._reward_body_indices is None
  cfg.rewards["motion_body_ang_vel"].params["body_names"] = ("pelvis",)
  with pytest.raises(ValueError, match="Mismatched"):
    rep.bind(env, None)


@pytest.mark.parametrize("mode", SMOOTH_MODES)
def test_cli_and_checkpoint_metadata(mode, tmp_path, monkeypatch):
  from supermimic.scripts import eval_objwm_a3 as evaluate
  from supermimic.scripts import train_objwm_a3 as train

  pd_mode = "damped_tau04" if mode != "none" else "default"
  alpha = .6 if mode != "none" else 1.0
  run_dir = tmp_path / "run"
  clip_path = tmp_path / "clip.json"
  clip_path.write_text("{}")
  clip = SimpleNamespace(episode="test", motion_file="clip.npz")
  monkeypatch.setattr(a3_cfg.A3Clip, "load", lambda path: clip)
  monkeypatch.setenv("WORLD_SIZE", "1")
  monkeypatch.setattr(train, "setup_device", lambda device: "cpu")
  train_cfg = MagicMock()
  monkeypatch.setattr(train, "a3_objwm_env_cfg", train_cfg)
  monkeypatch.setattr(train, "create_env", MagicMock())
  monkeypatch.setattr(train, "ObjWMRunner", MagicMock())
  monkeypatch.setattr(sys, "argv", ["train_objwm_a3", "--clip", str(clip_path),
                                   "--out", str(run_dir), "--tracking-mode", "upper_relax",
                                   *([] if mode == "none" else ["--smooth-mode", mode, "--pd-mode", pd_mode,
                                                                "--action-lpf-alpha", str(alpha)])])
  train.main()
  reward_defaults = dict(contact_consistency_weight=0.5, grasp_rel_weight=0.0, grasp_rel_std=0.06)
  train_cfg.assert_called_once_with(clip, play=False, tracking_mode="upper_relax", smooth_mode=mode, pd_mode=pd_mode, **reward_defaults)
  metadata = run_dir / "train_config.json"
  config = json.loads(metadata.read_text())
  assert evaluate.load_runner_args(run_dir).smooth_mode == config["args"]["smooth_mode"] == mode
  assert evaluate.load_runner_args(run_dir).pd_mode == pd_mode
  assert evaluate.load_runner_args(run_dir).action_lpf_alpha == config["runner"]["action_lpf_alpha"] == alpha
  assert config["args"]["tracking_mode"] == "upper_relax"
  assert evaluate.load_runner_args(run_dir).tracking_mode == "upper_relax"

  # Capture the effective mode before evaluation constructs the simulator.
  class ConfigCaptured(Exception):
    pass

  eval_cfg = MagicMock(side_effect=ConfigCaptured)
  monkeypatch.setattr(evaluate, "a3_objwm_env_cfg", eval_cfg)
  argv = ["eval_objwm_a3", "--run", str(run_dir), "--out", str(tmp_path / "eval")]
  monkeypatch.setattr(sys, "argv", argv)
  with pytest.raises(ConfigCaptured):
    evaluate.main()
  eval_cfg.assert_called_once_with(clip, play=True, tracking_mode="upper_relax", smooth_mode=mode, pd_mode=pd_mode, **reward_defaults)

  del config["recipe"]
  del config["args"]["action_lpf_profile"]
  del config["args"]["pd_mode"]
  del config["args"]["action_lpf_alpha"]
  del config["args"]["smooth_mode"]
  del config["args"]["tracking_mode"]
  metadata.write_text(json.dumps(config))
  assert evaluate.load_runner_args(run_dir).pd_mode == "default"
  assert evaluate.load_runner_args(run_dir).action_lpf_alpha == 1.0
  assert evaluate.load_runner_args(run_dir).smooth_mode == "none"
  assert evaluate.load_runner_args(run_dir).tracking_mode == "dense"
  eval_cfg.reset_mock()
  monkeypatch.setattr(sys, "argv", [*argv, "--tracking-mode", "upper_relax", "--smooth-mode", mode, "--pd-mode", pd_mode])
  with pytest.raises(ConfigCaptured):
    evaluate.main()
  eval_cfg.assert_called_once_with(clip, play=True, tracking_mode="upper_relax", smooth_mode=mode, pd_mode=pd_mode, **reward_defaults)


def test_body_orientation_at_alignment_and_inside_legacy_clamp():
  names = a3_cfg.A3_TRACKED_BODIES
  weights = build_tracking_body_weights(names, "soft5")
  angles = torch.tensor([0., 1e-4], requires_grad=True)
  zeros = torch.zeros_like(angles)
  q = torch.stack(((angles / 2).cos(), zeros, zeros, (angles / 2).sin()), -1)
  pred_quat = q[:, None].expand(-1, len(names), -1)
  target_q = torch.zeros_like(pred_quat)
  target_q[..., 0] = 1.
  xyz = torch.zeros(2, len(names), 3)
  aux = torch.cat((xyz[:, 0], target_q[:, 0]), -1)
  args = (aux, xyz, matrix_from_quat(pred_quat), xyz, xyz, xyz, target_q, xyz, xyz)
  cmd = SimpleNamespace(cfg=SimpleNamespace(body_names=names), body_quat_relative_w=target_q,
                        robot_body_quat_w=pred_quat)
  env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: cmd))
  sim = a3_mdp.weighted_body_orientation_error_exp(env, "motion", .4, "soft5")
  error, _, std = _tracking_terms(*args, body_weights=weights)[3]
  expected = torch.exp(-angles.square() / .4**2)
  _assert_kernel_parity(torch.exp(-error / std**2), expected, (angles,))
  _assert_kernel_parity(sim, expected, (angles,))

  # The old clamped acos produces a small positive error and zero gradient
  # in this interval. Preserve its exact result for both baseline modes.
  floor = torch.acos(torch.tensor(1 - 1e-7)).square()
  sparse_indices = torch.tensor([names.index(n) for n in SPARSE5_BODY_NAMES])
  for idx in (None, sparse_indices):
    error, _, std = _tracking_terms(*args, body_indices=idx)[3]
    assert torch.equal(torch.exp(-error / std**2), torch.exp(-floor / .4**2).expand_as(angles))
    assert torch.equal(torch.autograd.grad(error.sum(), angles, retain_graph=True)[0], zeros)


@pytest.mark.parametrize("mode", ["dense", "sparse5"])
def test_legacy_body_reductions_bit_identical(mode):
  env, aux, pred, ref, leaves = _tracking_sample(torch.float32)
  names = env.command_manager.get_term("motion").cfg.body_names
  weights = build_tracking_body_weights(names, mode)
  idx = torch.tensor([names.index(n) for n in SPARSE5_BODY_NAMES]) if mode == "sparse5" else None
  targets = _reanchor_targets(*ref, aux)
  terms = _tracking_terms(aux, *pred, *ref, idx, weights)[2:]
  for k, ((error, _, std), p, t, inputs) in enumerate(zip(terms, pred, targets, leaves, strict=True)):
    # The original WM selects links before computing distances and taking the mean.
    if idx is not None:
      p, t = p.index_select(1, idx), t.index_select(1, idx)
    per_link = rotation_error_magnitude(p, t).square() if k == 1 else (p - t).square().sum(-1)
    legacy = torch.exp(-per_link.mean(-1) / std**2)
    actual = torch.exp(-error / std**2)
    assert torch.equal(actual, legacy)
    for a, b in zip(torch.autograd.grad(actual.sum(), inputs, retain_graph=True),
                    torch.autograd.grad(legacy.sum(), inputs, retain_graph=True), strict=True):
      assert torch.equal(a, b)


_CLIPS_CANDIDATES = (
    *( [Path(os.environ["A3_CLIPS_DIR"])] if os.environ.get("A3_CLIPS_DIR") else [] ),
    Path(__file__).resolve().parents[2] / "clips",
    Path(os.environ.get("HMH_WORK_ROOT", "work")) / "clips",
)
_CLIPS = next((p for p in _CLIPS_CANDIDATES if (p / "t2_01" / "motion_objwm.npz").is_file()), _CLIPS_CANDIDATES[0])


def _require_clip(rel: str) -> Path:
  p = _CLIPS / rel
  if not p.is_file():
    pytest.skip(f"Generated clip fixture missing: {p}")
  return p


def test_lower_action_ids_and_sole_centers(monkeypatch):
  with np.load(_require_clip("t2_01/motion_objwm.npz")) as data:
    names = [n for n in data["actuated_joint_names"].tolist() if n not in assets.NECK_JOINTS]
  expected = [f"{side}_{joint}_joint" for side in ("left", "right")
              for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
  expected += ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
  assert len(names) == 49
  assert [names[i] for i in lower_action_ids(names)] == expected
  shuffled = names[1::2] + names[::2]
  assert lower_action_ids(shuffled) == tuple(i for i, n in enumerate(shuffled) if n in expected)

  # Asymmetric geometry detects swapping feet, using all spheres, or averaging Z.
  feet = {"left": {"support_points": [[.1, 0, 1], [.2, .04, 2]], "ankle_height": .08},
          "right": {"support_points": [[-.1, -.02, 3]], "ankle_height": .07}}
  monkeypatch.setattr(assets, "a3_manifest", lambda: {"feet": feet})
  np.testing.assert_allclose(assets.sole_center_offsets(), [[.15, .02, -.08], [-.1, -.02, -.07]],
                             rtol=0, atol=1e-16)


def test_stance_loader_mixed_clips(tmp_path):
  with np.load(_require_clip("t2_01/motion_objwm.npz")) as src:
    data = {k: src[k][:12] if src[k].ndim and len(src[k]) == len(src["joint_pos"])
            else src[k] for k in src.files if k != "stance_phase"}
  # Distinguish horizontal motion at floor height from stationary raised feet.
  feet = np.zeros((12, 2, 3))
  feet[3:9, 0, 2] = .1
  feet[5, 0, 2] = 0  # one-frame low spike within swing
  feet[4, 1, 2] = .1  # one-frame high spike within stance
  feet[8:, 1, 0] = np.arange(4) * .01
  expected = np.ones((12, 2))
  expected[3:9, 0] = 0
  expected[8:, 1] = 0
  np.testing.assert_array_equal(kinematic_stance_phase(feet, 50), expected)
  data.update(body_names=np.array(["right_ankle_roll_link", "left_ankle_roll_link"]),
              body_pos_w=feet[:, ::-1])
  paths = [str(tmp_path / f"{i}.npz") for i in range(3)]
  np.savez(paths[0], **data)
  np.savez(paths[1], **(data | {"body_pos_w": feet[:, ::-1] + 4.0}))
  supplied = np.tile([.25, .5], (12, 1))
  np.savez(paths[2], **(data | {"stance_phase": supplied}))
  loader = ObjectMotionLoader(paths, SimpleNamespace(joint_names=data["joint_names"].tolist()))
  np.testing.assert_array_equal(loader.stance_phase.numpy(), np.concatenate([expected, expected, supplied]))


@pytest.mark.parametrize("family", ["t2", "t3"])
def test_stance_on_stage_a_suite(family):
  paths = [str(_require_clip(f"{family}_{i:02}/motion_objwm.npz")) for i in range(1, 7)]
  with np.load(paths[0]) as first:
    fk = SimpleNamespace(joint_names=first["joint_names"].tolist())
  loader = ObjectMotionLoader(paths, fk)
  start = 0
  for path, end in zip(paths, loader.motion_ends.tolist(), strict=True):
    stance = loader.stance_phase[start:end].numpy()
    with np.load(path) as data:
      names = data["body_names"].tolist()
      feet = data["body_pos_w"][:, [names.index(side + "_ankle_roll_link") for side in ("left", "right")]]
      has_explicit = "stance_phase" in data.files
      explicit = data["stance_phase"] if has_explicit else None
    if has_explicit:
      np.testing.assert_allclose(stance, explicit, rtol=0, atol=1e-6)
      k_stance = kinematic_stance_phase(feet, 50)
    else:
      k_stance = stance
    z = feet[..., 2] - feet[..., 2].min(axis=0)
    speed = np.linalg.norm(np.gradient(feet[..., :2], axis=0) * 50, axis=-1)
    # Every sustained low/slow or elevated/fast run must have its correct kinematic phase.
    raw = (z <= .025) & (speed <= .15)
    consistent = (raw[:-2] == raw[1:-1]) & (raw[2:] == raw[1:-1])
    np.testing.assert_array_equal(k_stance[1:-1][consistent], raw[1:-1][consistent])
    assert np.all((stance.mean(0) > .55) & (stance.mean(0) <= 1.0)), path
    start = end


@pytest.mark.parametrize("tracking_mode", TRACKING_MODES)
def test_smooth_reward_config_is_additive(tracking_mode, monkeypatch):
  monkeypatch.setattr(a3_cfg, "a3_controller_parameters", lambda pd_mode="default": {})
  clip = _config_clip()
  legacy = a3_cfg.a3_objwm_env_cfg(clip, tracking_mode=tracking_mode).rewards
  for mode in SMOOTH_MODES:
    cfg = a3_cfg.a3_objwm_env_cfg(clip, tracking_mode=tracking_mode, smooth_mode=mode)
    assert cfg.commands["motion"].smooth_mode == mode
    assert {k: cfg.rewards[k] for k in legacy} == legacy
    assert cfg.rewards["action_rate_l2"].weight == -.1
    extra = {k: v.weight for k, v in cfg.rewards.items() if k not in legacy}
    expected = {} if mode == "none" else {"smooth_leg_rate": -.18}
    if mode in ("leg_rate_stab", "leg_rate_stab_flat", "leg_rate_stab_strict"):
      expected["smooth_pelvis_slip"] = -1.
    assert extra == expected
    assert cfg.scale_rewards_by_dt


def _rollout_fixture(mode, dtype, monkeypatch, alpha=1.0, *, grasp=False):
  # The miniature floating-base rig uses mjlab's real FK and reordered
  # action columns. Reverse the feet in the tracked body order to expose swaps.
  bodies = ("pelvis", "right_ankle_roll_link", "left_wrist_yaw_link", "left_ankle_roll_link")
  joints = ("right_ankle_roll_joint", "L_index_pip_joint", "left_ankle_roll_joint")
  if grasp:
    bodies = ("pelvis", "right_wrist_yaw_link", "left_wrist_yaw_link", "left_ankle_roll_link")
    joints = ("right_wrist_yaw_joint", "L_index_pip_joint", "left_ankle_roll_joint")
  links = "".join(
    f'<body name="{name}" pos=".05 {y} -.4"><joint name="{joint}" axis="0 1 0"/>'
    '<geom type="sphere" size=".04"/></body>'
    for name, joint, y in zip(bodies[1:], joints, [-.2, .3, .2], strict=True)
  )
  model = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><body name="pelvis"><freejoint/><geom type="sphere" size=".1"/>'
    + links + '</body></worldbody></mujoco>'
  )
  fk = ForwardKinematics(model, torch.arange(1, 5), torch.arange(7, 10), torch.arange(4), dtype=dtype)
  monkeypatch.setattr(a3_cfg, "a3_controller_parameters", lambda pd_mode="default": dict.fromkeys(joints, {"stiffness": 1., "damping": .1}))
  monkeypatch.setattr(a3_cfg, "A3_TRACKED_BODIES", bodies)
  cfg = a3_cfg.a3_objwm_env_cfg(_config_clip(), smooth_mode=mode,
                                **({"grasp_rel_weight": 1.5, "contact_consistency_weight": 1.0} if grasp else {}))
  rep = create_representation("gencoord_object", 34, 3, .02, 4, torch.zeros(3, dtype=dtype),
                              "rep_state", num_contacts=2)
  gen = _gen(310)
  def rand(*shape):
    return torch.randn(shape, dtype=dtype, generator=gen)

  # Two independent four-frame clips with distinct reference angular velocities.
  motion = ObjectMotionLoader.__new__(ObjectMotionLoader)
  motion.fk = fk
  motion.motion_ends = torch.tensor([4, 8])
  motion.root_pos_w, motion.root_lin_vel_w, motion.root_ang_vel_w = rand(8, 3), rand(8, 3), rand(8, 3)
  motion.root_quat_w = torch.nn.functional.normalize(rand(8, 4))
  motion.joint_pos, motion.joint_vel = rand(8, 3), rand(8, 3)
  motion.preload_offset = torch.zeros_like(motion.joint_pos)
  motion.object_pos_w, motion.object_lin_vel_w, motion.object_ang_vel_w = rand(8, 3), rand(8, 3), rand(8, 3)
  motion.object_quat_w = torch.nn.functional.normalize(rand(8, 4))
  motion.contact_phase = torch.ones(8, 2, dtype=dtype)
  motion.stance_phase = torch.tensor([[1, 0], [0, 1], [1, 1], [0, 0],
                                     [0, 0], [.25, .5], [0, 1], [1, 0]], dtype=dtype)
  cmd = ObjectMotionCommand.__new__(ObjectMotionCommand)
  cmd.cfg, cmd.motion, cmd.motion_anchor_body_index = cfg.commands["motion"], motion, 0
  cmd._env = SimpleNamespace(scene=SimpleNamespace(env_origins=torch.zeros(4, 3, dtype=dtype)))
  cmd.stability_fk, cmd.ankle_ids = fk, torch.tensor([3, 1])
  if grasp:
    cmd.wrist_ids = (2, 1)
  cmd.sole_offsets = torch.tensor([[.03, .01, -.07], [.02, -.01, -.08]], dtype=dtype)
  limits = torch.tensor([[-2., 2.]] * 3, dtype=dtype)
  cmd.robot = SimpleNamespace(data=SimpleNamespace(soft_joint_pos_limits=limits[None],
                                                   joint_pos_limits=limits[None]),
                              joint_names=joints,
                              find_joints_by_actuator_names=lambda names: ([1, 2, 0], [joints[i] for i in (1, 2, 0)]),
                              indexing=SimpleNamespace(free_joint_q_adr=slice(0, 7),
                                                       free_joint_v_adr=slice(0, 6)))
  env = SimpleNamespace(cfg=cfg, device="cpu", num_envs=4, step_dt=.02, scene={"robot": cmd.robot},
                        command_manager=SimpleNamespace(get_term=lambda name: cmd),
                        sim=SimpleNamespace(data=SimpleNamespace()))
  term = cfg.actions["joint_pos"].build(env)
  env.num_actions = term.action_dim
  env.action_manager = SimpleNamespace(get_term=lambda name: term, active_terms=["joint_pos"],
                                       action=torch.zeros(4, 3, dtype=dtype))
  rep.bind(env, None)
  # Deterministic differentiable acceleration from raw policy actions.
  def advance(state, action, aux, ctx):
    pred = torch.nn.functional.pad(torch.cat([action, action, action], -1), (0, rep.prediction_dim - 9))
    return rep.apply_prediction(aux, state, pred, rep.dt)

  env.unwrapped = env
  wm = WorldModelEnv(advance, rep, env, make_actor_specs(velocity=False), 1, .05, action_lpf_alpha=alpha,
                     action_lpf_profile="group_v2" if grasp else "uniform_body", mask_clip_end=grasp)
  start = rand(4, rep.full_state_dim)
  start[:, 3:7] = torch.nn.functional.normalize(start[:, 3:7])
  start[:, 22:26] = torch.nn.functional.normalize(start[:, 22:26])
  batch = TensorDict({"state": start, "prev_action": rand(4, 3), "motion_time": torch.tensor([0, 2, 4, 5]),
                      "sim_ctx": rand(4, 1)}, batch_size=[4])
  return wm, env, cmd, batch


def _independent_stability(cmd, pose, twist, *, include_foot_tilt: bool = False, strict_stability: bool = False):
  pos, quat, lin, ang = cmd.motion.fk(
    pose[:, :3], pose[:, 3:], cmd.robot.data.joint_pos, twist[:, :3],
    quat_apply(pose[:, 3:], twist[:, 3:]), cmd.robot.data.joint_vel,
  )
  roll = quat_apply_inverse(quat[:, 0], ang[:, 0])[:, 0]
  ref = quat_apply_inverse(cmd.anchor_quat_w, cmd.anchor_ang_vel_w)[:, 0]
  cost = .24 * (torch.hypot(torch.ones_like(roll), (roll - ref) / 1.25) - 1)
  denom = cmd.stance_phase.sum(-1).clamp_min(1)
  ez = torch.zeros_like(lin[:, 0]); ez[:, 2] = 1.0
  slip_scale = 0.12 if strict_stability else 0.22
  slip_weight = 0.65 if strict_stability else 0.48
  foot_scale = 0.105 if strict_stability else 0.14
  foot_weight = 0.55 if strict_stability else 0.28
  for side, body in enumerate((3, 1)):
    offset = quat_apply(quat[:, body], cmd.sole_offsets[side].expand_as(lin[:, body]))
    sole = lin[:, body] + torch.linalg.cross(ang[:, body], offset)
    slip = torch.hypot(torch.ones_like(roll), sole[:, :2].norm(dim=-1) / slip_scale) - 1
    cost = cost + slip_weight * slip * cmd.stance_phase[:, side] / denom
    if include_foot_tilt or strict_stability:
      up_w = quat_apply(quat[:, body], ez)
      tilt = (1.0 + up_w[:, :2].square().sum(-1) / (foot_scale ** 2)).sqrt() - 1.0
      cost = cost + foot_weight * tilt * cmd.stance_phase[:, side] / denom
  if strict_stability:
    up_sim = quat_apply(quat[:, 0], ez)
    up_ref = quat_apply(cmd.anchor_quat_w, ez)
    pelv_tilt_sq = (2.0 * (1.0 - (up_sim * up_ref).sum(-1).clamp(-1.0, 1.0))).clamp_min(0.0)
    cost = cost + 0.75 * ((1.0 + pelv_tilt_sq / (0.14 ** 2)).sqrt() - 1.0)
    pos_err_sq = (pos[:, 0] - cmd.anchor_pos_w).square().sum(-1)
    cost = cost + 0.85 * ((1.0 + pos_err_sq / (0.12 ** 2)).sqrt() - 1.0)
  return cost


@pytest.mark.parametrize(("mode", "alpha"), [(m, 1.) for m in SMOOTH_MODES] + [("leg_rate_stab", .6)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_smooth_rollout_reward_and_gradient_parity(mode, alpha, dtype, monkeypatch):
  wm, env, cmd, batch = _rollout_fixture(mode, dtype, monkeypatch, alpha)
  rep, motion = wm.representation, wm.motion
  atol = 1e-5 if dtype == torch.float32 else 1e-10
  terms = {k: v for k, v in env.cfg.rewards.items() if k.startswith("smooth_")}
  gen = _gen(701)
  for starts in ([0, 2, 4, 5], [6, 1, 3, 4]):
    batch["motion_time"] = torch.tensor(starts)
    wm.reset(batch)
    previous = batch["prev_action"]
    for step in range(3):
      frames = torch.minimum(batch["motion_time"] + step, torch.tensor([3 if t < 4 else 7 for t in starts]))
      cmd.time_steps = frames
      ref = motion.body_state(frames)
      cmd._body_pos_w, cmd._body_quat_w, _, cmd._body_ang_vel_w = ref
      raw = torch.randn(4, 3, dtype=dtype, generator=gen, requires_grad=True)
      _, reward, _ = wm.step(raw)
      action = raw if alpha == 1 else torch.cat(
        [raw[:, :1], previous[:, 1:] + alpha * (raw[:, 1:] - previous[:, 1:])], dim=-1
      )
      assert torch.equal(wm.last_actions, action)

      # Present the post-integration generalized state at the sim reward entry point.
      aux, state = wm.aux_state, wm.rep_state
      pose = aux[:, :7]
      twist = torch.cat([quat_apply(pose[:, 3:], state[:, 4:7]), state[:, 7:10]], -1)
      env.sim.data.qpos, env.sim.data.qvel = pose, twist
      cmd.robot.data.joint_pos, cmd.robot.data.joint_vel = wm.joint_state.chunk(2, -1)
      env.action_manager.action, env.action_manager.prev_action = action, previous
      # The original WM expression includes both V1 robot and object rewards.
      robot = tracking_reward(aux, *rep.world_frame_bodies(aux, state), wm.joint_state,
                              action, previous, *ref, rep._soft_joint_pos_limits, rep.dt)
      obj, _ = rep.object_reward(state, aux, *ref[:2], motion.object_state(frames))
      legacy = robot + rep.dt * obj
      if mode == "none":
        assert torch.equal(reward, legacy)
      else:
        sim = sum(term.func(env, **term.params) * term.weight * rep.dt for term in terms.values())
        oracle = -.18 * rep.dt * (action[:, 1:] - previous[:, 1:]).square().sum(-1)
        if mode in ("leg_rate_stab", "leg_rate_stab_flat", "leg_rate_stab_strict"):
          oracle = oracle - rep.dt * _independent_stability(
            cmd, pose, twist,
            include_foot_tilt=(mode in ("leg_rate_stab_flat", "leg_rate_stab_strict")),
            strict_stability=(mode == "leg_rate_stab_strict"),
          )
        for expected in (sim, oracle):
          torch.testing.assert_close(reward - legacy, expected, atol=atol, rtol=0)
          inputs = (raw,)
          if step:
            inputs += (previous_raw,)
          if mode in ("leg_rate_stab", "leg_rate_stab_flat", "leg_rate_stab_strict"):
            inputs += (aux, state)
          actual_grad = torch.autograd.grad((reward - legacy).sum(), inputs, retain_graph=True)
          expected_grad = torch.autograd.grad(expected.sum(), inputs, retain_graph=True)
          for actual, target in zip(actual_grad, expected_grad, strict=True):
            torch.testing.assert_close(actual, target, atol=atol, rtol=0)
        if dtype == torch.float32:
          # mjlab allocates a float32 accumulation buffer even for float64 term inputs.
          managed = RewardManager(terms, env).compute(rep.dt)
          torch.testing.assert_close(managed, sim, atol=atol, rtol=0)
      previous = action
      previous_raw = raw
