"""A3 plant gains and applied-action parity through collection and imagination."""

import pytest
import torch
from mjlab.managers.action_manager import ActionManager
from tensordict import TensorDict

from supermimic.learners.learner_utils import CapturedUpdate
from supermimic.models import Dynamics
from supermimic.runners import supermimic_runner
from supermimic.runners.objwm_runner import ObjWMRunner
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, WorldModel
from supermimic.tasks.a3 import assets
from supermimic.utils.helpers import extract_action_scale_offset
from tests.conftest import make_mock_sim_context
from tests.test_objwm import _rollout_fixture


def test_damping_floor_preserves_native_parameters(tmp_path, monkeypatch):
  # Cover both sides of the floor, including a neck joint and both finger prefixes.
  inertias = {"left_knee_joint": .001, "head_yaw_joint": .002, "waist_roll_joint": 1.,
              "L_index_pip_joint": .001, "R_thumb_mcp_joint": .001}
  bodies = "".join(
    f'<body><joint name="{name}"/><inertial pos="0 0 0" mass="1" diaginertia="{i} {i} {i}"/></body>'
    for name, i in inertias.items()
  )
  actuators = "".join(f'<motor joint="{name}"/>' for name in inertias)
  path = tmp_path / "robot.xml"
  path.write_text(f"<mujoco><worldbody>{bodies}</worldbody><actuator>{actuators}</actuator></mujoco>")
  limits = {name: {"effort": 100.} for name in inertias}
  monkeypatch.setattr(assets, "a3_manifest", lambda: {"joint_limits": limits})
  legacy = assets.a3_controller_parameters(str(path))
  damped = assets.a3_controller_parameters(str(path), pd_mode="damped_tau04")
  assert assets.a3_controller_parameters(str(path), pd_mode="default") == legacy
  assert tuple(legacy) == tuple(damped) == tuple(inertias)
  changed = set()
  for name, old in legacy.items():
    kd = old["damping"]
    if not assets.is_finger_joint(name):
      kd = max(kd, .04 * old["stiffness"])
    assert damped[name] == old | {"damping": kd}
    if kd != old["damping"]:
      changed.add(name)
  assert changed == {"left_knee_joint", "head_yaw_joint"}
  assert assets.a3_controller_parameters(str(path), pd_mode="damped_tau04") is damped
  with pytest.raises(ValueError, match="pd_mode"):
    assets.a3_controller_parameters(str(path), pd_mode="unknown")


@pytest.mark.parametrize("alpha", [0., -.5, 1.01, float("nan"), float("inf")])
def test_invalid_filter_coefficient(alpha, monkeypatch):
  with pytest.raises(ValueError, match="action_lpf_alpha"):
    _rollout_fixture("none", torch.float32, monkeypatch, alpha)


def _runner(alpha, monkeypatch, profile="uniform_body"):
  rig, env, cmd, start = _rollout_fixture("leg_rate_stab", torch.float32, monkeypatch)
  rep = rig.representation
  env.action_manager = ActionManager(env.cfg.actions, env)
  env.max_episode_length = 8
  cmd.time_steps = start["motion_time"].clone()
  term = env.action_manager.get_term("joint_pos")
  assert term.target_names == ["L_index_pip_joint", "left_ankle_roll_joint", "right_ankle_roll_joint"]
  goals, _ = rep.compute_wm_goal(cmd.motion, cmd.time_steps, rep.extract_aux_state(start["state"]))
  scale, offset = extract_action_scale_offset(env)
  dyn = Dynamics(rep, 3, 1, scale, offset, (16,))
  wm = WorldModel(rep, dyn, make_mock_sim_context(), goals.shape[-1], 3, term.offset_table())
  monkeypatch.setattr(supermimic_runner, "build_world_model", lambda *args: wm)
  cfg = SuperMimicRunnerCfg(actor_hidden_dims=(16,), critic_hidden_dims=(8,), buffer_size=4,
                            sampling_mode="uniform", action_lpf_alpha=alpha, action_lpf_profile=profile)
  cfg.policy.horizon = 3
  return ObjWMRunner(env, cfg, "test", device="cpu"), start


@pytest.mark.parametrize(("alpha", "profile"), [(1., "uniform_body"), (.6, "uniform_body"), (1., "group_v2")])
def test_applied_actions_in_replay_observations_and_normalizers(alpha, profile, monkeypatch, tmp_path):
  runner, start = _runner(alpha, monkeypatch, profile)
  filtered = alpha < 1 or profile == "group_v2"
  env, manager, wm = runner.env, runner.action_manager, runner.wm_env
  rep, actor = wm.representation, runner.policy_learner.actor
  expected_actions = []
  old = torch.zeros_like(start["prev_action"])
  detached_history = []
  reset_ids = torch.tensor([0, 2])

  def step(applied):
    manager.process_action(applied)
    assert torch.equal(manager.prev_action, old)
    assert torch.equal(manager.action, expected_actions[-1])
    assert torch.equal(manager.get_term("joint_pos").raw_action, expected_actions[-1])
    dones = torch.zeros(env.num_envs, dtype=torch.bool)
    if len(expected_actions) == 2:
      dones[reset_ids] = True
      manager.reset(reset_ids)
      for history in (manager.action, manager.prev_action, manager.prev_prev_action):
        assert torch.count_nonzero(history[reset_ids]) == 0
    return {}, torch.zeros(env.num_envs), dones, {}

  env.step = step
  observed = []
  wm.dynamics.register_forward_pre_hook(lambda _, args: observed.append(args[1]))
  gen = torch.Generator().manual_seed(17)
  for t in range(3):
    previous = manager.action.clone()
    assert torch.equal(previous, old)
    raw = torch.randn(env.num_envs, 3, generator=gen)
    # Expose cancellation if a finger goes through prev + (raw - prev).
    raw[:, 0] = (1., 1e-10, -.4)[t]
    applied = raw.clone()
    if profile == "group_v2":
      applied = old + raw.new_tensor([.80, .60, .60]) * (raw - old)
    elif alpha < 1:
      applied[:, 1:] = old[:, 1:] + alpha * (raw[:, 1:] - old[:, 1:])
    else:
      assert wm.apply_action_lpf(raw, previous) is raw
    expected_actions.append(applied)
    ctx, state = start["sim_ctx"], start["state"]
    rep_state, aux = rep.represent(state), rep.extract_aux_state(state)
    sim_obs = runner._build_sim_obs_td(rep_state, aux, None, runner.motion_cmd.time_steps, ctx, previous)
    runner._step_and_store(raw, state, sim_obs, {"sim_ctx": ctx})
    transition = runner.replay_buffer._storage[:, t].contiguous()
    assert torch.equal(transition["prev_action"], previous)
    assert torch.equal(transition["action"], applied)
    obs = wm.reset(transition)
    wm_goal, _ = rep.compute_wm_goal(runner.motion, transition["motion_time"], aux)
    critic_parts = [rep_state, wm_goal, ctx]
    if filtered:
      critic_parts.append(previous)
    torch.testing.assert_close(obs["critic"], torch.cat(critic_parts, -1), atol=1e-6, rtol=1e-5)
    sensor = torch.cat((rep_state, previous), -1) if filtered else rep_state
    torch.testing.assert_close(obs["history"][:, 0], sensor, atol=1e-6, rtol=1e-5)
    for key in sim_obs.keys():
      torch.testing.assert_close(sim_obs[key], obs[key], atol=1e-6, rtol=1e-5)
    assert ("critic" in sim_obs.keys()) == filtered
    assert actor(obs).shape == runner.actor_ema(obs).shape == raw.shape
    assert runner.policy_learner.critic(obs["critic"]).shape == (env.num_envs, 1)
    next_obs, _, _ = wm.step(raw)
    assert torch.equal(observed[-1], applied)
    assert torch.equal(wm.last_actions, applied)
    if filtered:
      for x in (next_obs["history"][:, 0], next_obs["critic"]):
        assert torch.equal(x[:, -3:], applied)
    detached_history.append(transition)
    old = applied.clone()
    if t == 1:
      old[reset_ids] = 0

  runner._flush_normalization()
  proc = torch.cat([wm.dynamics.proc(tr["action"], wm.action_offset_table[tr["motion_time"]])
                    for tr in detached_history])
  torch.testing.assert_close(wm.dynamics.action_normalizer._mean.flatten(), proc.mean(0))
  stats = runner.policy_learner.update([detached_history[-1]])
  assert all(torch.isfinite(v).all() for v in stats.values())
  runner._update_actor_ema()
  ckpt = runner.save_checkpoint(tmp_path, "test")
  restored, _ = _runner(alpha, monkeypatch, profile)
  for name, module in (("actor", restored.policy_learner.actor), ("actor_ema", restored.actor_ema),
                       ("critic", restored.policy_learner.critic)):
    module.load_state_dict(torch.load(ckpt / f"{name}.pt"))
  assert torch.equal(restored.actor_ema(obs), runner.actor_ema(obs))


def test_filter_memory_gradient_through_three_imagined_steps(monkeypatch):
  wm, _, _, start = _rollout_fixture("leg_rate_stab", torch.float64, monkeypatch, .6)
  wm.reset(start)
  raw = [torch.randn_like(start["prev_action"]).requires_grad_() for _ in range(3)]
  for command in raw:
    obs, _, _ = wm.step(command)
  for memory in (wm.last_actions, obs["history"][:, 0, -3:], obs["critic"][:, -3:]):
    grads = torch.autograd.grad(memory.sum(), raw, retain_graph=True)
    for k, grad in enumerate(reversed(grads)):
      expected = torch.full_like(grad, .6 * .4**k)
      expected[:, 0] = float(k == 0)
      torch.testing.assert_close(grad, expected, rtol=1e-14, atol=0)


def test_compiled_filter_with_changing_capture_inputs(monkeypatch):
  device = "cuda" if torch.cuda.is_available() else "cpu"
  wm, _, _, _ = _rollout_fixture("leg_rate_stab", torch.float32, monkeypatch, .6)
  wm._action_lpf_alpha = wm._action_lpf_alpha.to(device)
  filtered = torch.compile(wm.apply_action_lpf, fullgraph=True, options={"emulate_precision_casts": True})

  def rollout(td):
    first = td["first"].detach().requires_grad_()
    u = filtered(td["second"], filtered(first, td["prev"]))
    return {"action": u, "gradient": torch.autograd.grad(u.sum(), first)[0]}

  update = CapturedUpdate(rollout, lambda: [wm._action_lpf_alpha], warmup=2)
  for _ in range(5):
    inputs = TensorDict({k: torch.randn(4, 3, device=device) for k in ("prev", "first", "second")}, [4])
    u1 = wm.apply_action_lpf(inputs["first"], inputs["prev"])
    expected = wm.apply_action_lpf(inputs["second"], u1)
    result = update(inputs)
    assert torch.equal(result["action"], expected)
    torch.testing.assert_close(result["gradient"], expected.new_tensor([0., .24, .24]).expand_as(expected))
  if device == "cuda":
    assert update._graph is not None


def test_scene_spec_fn_sets_free_body_qpos0_poses():
  """Free-floating robot/object bodies start at their reference poses in qpos0 for MJWarp sizing."""
  from pathlib import Path
  from types import SimpleNamespace

  import mujoco
  import numpy as np

  from supermimic.tasks.a3.env_cfg import _scene_spec_fn

  spec = mujoco.MjSpec()
  spec.worldbody.add_geom(name="terrain", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, 0.1])
  rob = spec.worldbody.add_body(name="robot/pelvis")
  rob.add_freejoint(name="robot/root")
  rob.add_geom(name="robot/pelvis_col", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1])
  rob.add_geom(name="robot/left_foot0_collision", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.02], pos=[0, 0, -0.5])
  rob.add_geom(name="robot/L_palm_col", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.04, 0.04, 0.02], pos=[0.2, 0.2, 0.1])
  obj = spec.worldbody.add_body(name="chair/chair")
  obj.add_freejoint(name="chair/free")
  obj.add_geom(name="chair/chair_col", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2, 0.2, 0.4])
  fixed = spec.worldbody.add_body(name="cabinet/base", pos=[3.0, 0.0, 1.5])
  fixed.add_geom(name="cabinet/wall", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 1.0, 1.0])

  fake_clip = SimpleNamespace(
    object=SimpleNamespace(name="chair", body="chair"),
    environment=({"name": "cabinet"},),
    materials=Path(__file__).resolve().parents[2] / "configs/materials.indoor_v1.json",
    initial_root_pose=np.array([-0.5, 0.2, 1.05, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
    initial_object_pose=np.array([0.4, -0.2, 0.45, 0.0, 0.0, 0.0, 1.0], dtype=np.float64),
  )
  _scene_spec_fn(spec, fake_clip)
  model = spec.compile()
  j_rob = model.joint("robot/root").qposadr[0]
  j_obj = model.joint("chair/free").qposadr[0]
  np.testing.assert_allclose(model.qpos0[j_rob : j_rob + 7], fake_clip.initial_root_pose)
  np.testing.assert_allclose(model.qpos0[j_obj : j_obj + 7], fake_clip.initial_object_pose)
  # Ensure object is not buried underground at qpos0 (zero floor contact overflow).
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  assert data.ncon == 0

