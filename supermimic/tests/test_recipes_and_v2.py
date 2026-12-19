"""Universal control, reward, rollout boundaries and captured optimizer contracts."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from mjlab.utils.lab_api.math import quat_apply
from tensordict import TensorDict
from torch import nn

from supermimic.control_profile import resolve_group_vector
from supermimic.learners import policy_learner as policy
from supermimic.learners.optim import (
  CapturableMuon,
  HoldCosineSchedule,
  build_optimizers,
  set_optimizers_lr,
)
from supermimic.recipes import (
  RECIPES,
  add_recipe_flags,
  load_eval_args,
  resolve_train_args,
)
from supermimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from supermimic.tasks.a3.assets import a3_controller_parameters
from supermimic.tasks.a3.joint_groups import BODY_FINGER_V2, GROUP_V2, a3_joint_group
from supermimic.utils.object_helpers import hand_object_grasp_reward
from tests.test_objwm import _rollout_fixture


def test_all_native_actuators_and_group_floors():
  native = a3_controller_parameters()
  v2 = a3_controller_parameters(pd_mode="group_v2")
  groups = tuple(map(a3_joint_group, native))
  assert Counter(groups) == {"locomotion": 15, "arms": 14, "fingers": 20, "neck": 2}
  assert tuple(v2) == tuple(native)
  floors = {"locomotion": 0.04, "arms": 0.0, "fingers": 0.025, "neck": 0.04}
  alphas = {"locomotion": 0.6, "arms": 0.85, "fingers": 0.8, "neck": 1.0}
  assert resolve_group_vector(native, a3_joint_group, GROUP_V2, "lpf_alpha") == tuple(
    alphas[g] for g in groups
  )
  for (name, p), group in zip(native.items(), groups, strict=True):
    assert v2[name] == p | {"damping": max(p["damping"], p["stiffness"] * floors[group])}
  bf = a3_controller_parameters(pd_mode="body_finger_v2")
  bf_floors = {"locomotion": 0.04, "arms": 0.04, "fingers": 0.025, "neck": 0.04}
  bf_alphas = {"locomotion": 0.6, "arms": 0.6, "fingers": 0.8, "neck": 1.0}
  assert resolve_group_vector(native, a3_joint_group, BODY_FINGER_V2, "lpf_alpha") == tuple(
    bf_alphas[g] for g in groups
  )
  for (name, p), group in zip(native.items(), groups, strict=True):
    assert bf[name] == p | {"damping": max(p["damping"], p["stiffness"] * bf_floors[group])}
  with pytest.raises(ValueError):
    a3_joint_group("unmapped_joint")


@pytest.mark.parametrize("name", RECIPES)
def test_recipe_round_trip_and_overrides(name, tmp_path):
  parser = argparse.ArgumentParser()
  add_recipe_flags(parser)
  args, recipe = resolve_train_args(parser.parse_args(["--recipe", name]))
  assert recipe == RECIPES[name]
  path = tmp_path / "train_config.json"
  path.write_text(json.dumps({"args": vars(args), "recipe": asdict(recipe)}))
  restored = load_eval_args(tmp_path)
  assert all(getattr(restored, k) == v for k, v in recipe.flat_args().items())
  overrides = [
    "--max-iterations",
    "7",
    "--replay-ratio=16",
    "--no-mask-clip-end",
    "--grasp-rel-std",
    ".12",
    "--action-lpf-alpha",
    ".55",
  ]
  args, recipe = resolve_train_args(parser.parse_args([*overrides, "--recipe", name]))
  loaded = load_eval_args(tmp_path, parser.parse_args(overrides))
  assert all(getattr(loaded, k) == v for k, v in vars(args).items())
  assert (args.max_iterations, args.replay_ratio, args.mask_clip_end, args.grasp_rel_std) == (
    7,
    16,
    False,
    0.12,
  )
  assert (args.action_lpf_profile, args.action_lpf_alpha) == ("uniform_body", 0.55)


def test_historical_configs(tmp_path):
  parser = argparse.ArgumentParser()
  add_recipe_flags(parser)
  args, _ = resolve_train_args(parser.parse_args([]))
  assert args.max_iterations == 1000000 and args.recipe is None
  for extra in (
    {},
    {"pd_mode": "damped_tau04", "action_lpf_alpha": 0.6, "smooth_mode": "leg_rate_stab"},
  ):
    saved = {"args": {"actor_hidden": "[16, 8]", "dynamics_hidden": ["8"], **extra}}
    (tmp_path / "train_config.json").write_text(json.dumps(saved))
    loaded = load_eval_args(tmp_path)
    recipe = RECIPES["universal_v1" if extra else "v1_legacy"]
    assert all(getattr(loaded, k) == v for k, v in recipe.flat_args().items())
    assert loaded.actor_hidden == [16, 8] and loaded.dynamics_hidden == [8]


def test_grasp_kernel_math_rotations_and_inactive_gradients():
  ref = torch.tensor([[0.1, 0.2, 0.3], [-0.2, 0.1, 0.3]], dtype=torch.float64)
  offsets = ref + torch.tensor([[0.06, 0.0, 0.0], [0.0, 0.03, 0.0]], dtype=ref.dtype)
  rot = ref.new_tensor([0.5, 0.5, 0.5, 0.5]).expand(2, 4)
  center = ref.new_tensor([1.0, 2.0, 3.0])
  hands = (center + quat_apply(rot, offsets)).expand(2, 2, 2, 3).clone().requires_grad_()
  phase = ref.new_tensor([[[0, 0.5], [0.51, 0]], [[0, 1], [1, 1]]])
  reward = hand_object_grasp_reward(
    hands, center, rot[0], ref, center * 0, ref.new_tensor([1, 0, 0, 0]), phase
  )
  left, right = torch.exp(ref.new_tensor([-1.0, -0.25]))
  torch.testing.assert_close(reward, ref.new_tensor([[0.0, left], [right, (left + right) / 2]]))
  (grad,) = torch.autograd.grad(reward.sum(), hands)
  assert (grad[phase <= 0.5] == 0).all() and (grad[phase > 0.5].norm(dim=-1) > 0).all()


def test_sim_wm_grasp_and_action_order(monkeypatch):
  wm, env, cmd, batch = _rollout_fixture("none", torch.float64, monkeypatch, grasp=True)
  rep = wm.representation
  alphas = batch["state"].new_tensor([0.8, 0.6, 0.85])
  assert torch.equal(wm._action_lpf_alpha, alphas)
  previous = batch["prev_action"]
  raw = torch.randn_like(previous, requires_grad=True)
  sim_applied = wm.apply_action_lpf(raw, previous)
  assert torch.equal(sim_applied, previous + alphas * (raw - previous))
  frames = batch["motion_time"]
  cmd.time_steps = frames
  phase = raw.new_tensor([[1, 0], [0, 1], [1, 1], [0, 0]])
  cmd.motion.contact_phase[frames] = phase
  ref = cmd.motion.body_state(frames)
  # Construct non-saturated errors near the reference grasp in each world.
  batch["state"][:, :7] = torch.cat([cmd.motion.root_pos_w[frames], cmd.motion.root_quat_w[frames]], -1)
  batch["state"][:, 7:10] = cmd.motion.joint_pos[frames]
  batch["state"][:, 10:19] = 0
  batch["state"][:, 19:22] = cmd.motion.object_pos_w[frames] + 0.02
  batch["state"][:, 22:26] = cmd.motion.object_quat_w[frames]
  batch["state"][:, 26:32] = 0
  wm.reset(batch)
  _, reward, _ = wm.step(raw)
  assert torch.equal(wm.last_actions, sim_applied)
  aux, state = wm.aux_state, wm.rep_state
  env.sim.data.qpos = aux
  env.sim.data.qvel = torch.cat([quat_apply(aux[:, 3:7], state[:, 4:7]), state[:, 7:10]], -1)
  cmd.robot.data.joint_pos, cmd.robot.data.joint_vel = wm.joint_state.chunk(2, -1)
  cmd.object = SimpleNamespace(indexing=SimpleNamespace(free_joint_q_adr=slice(7, 14)))
  cmd._env = SimpleNamespace(scene=SimpleNamespace(env_origins=torch.zeros_like(aux[:, :3])))
  cmd._body_pos_w = ref[0]
  term = env.cfg.rewards["hand_object_grasp"]
  sim_part = term.func(env, **term.params) * term.weight
  assert sim_part[-1] == 0 and (sim_part[:-1] > 0).all()
  torch.testing.assert_close(wm.step_info["wm_hand_object_grasp"], sim_part.mean())
  assert rep.contact_consistency_weight == env.cfg.rewards["contact_consistency"].weight == 1.0
  rep.grasp_rel_weight = 0
  baseline = rep.compute_wm_reward_from_reference(
    state, aux, wm.joint_state, sim_applied, previous, *ref, ref_object=cmd.motion.object_state(frames)
  )
  torch.testing.assert_close(reward - baseline, rep.dt * sim_part)
  grads = torch.autograd.grad((reward - baseline).sum(), raw)[0]
  assert torch.isfinite(grads).all() and grads[:-1].abs().max() > 0
  torch.testing.assert_close(grads[-1], torch.zeros_like(grads[-1]), atol=1e-15, rtol=0)


@pytest.mark.parametrize("ends,mins", [([100], [20]), ([50, 100], [0, 61])])
def test_exact_tail_bin_probabilities(ends, mins):
  sampler = ReturnSampler(
    ReturnSamplerCfg(tail_share=0.06),
    20,
    100,
    1,
    1.0,
    seg_ends=torch.tensor(ends),
    seg_min_frames=torch.tensor(mins),
  )
  sampler.value.copy_(torch.linspace(0, sampler.v_max, 20))
  expected = torch.zeros(20)
  for lo, end in zip(mins, ends, strict=True):
    bins = torch.arange(lo // 5, (end - 2) // 5 + 1)
    tail = bins[-((len(bins) + 4) // 5) :]
    expected[bins[0]] += 0.06
    expected[bins] += 0.38 / len(bins) + 0.5 * torch.softmax(
      -25 * sampler.value[bins] / sampler.v_max, 0
    )
    expected[tail] += 0.06 / len(tail)
  weights = sampler._distribution()
  torch.testing.assert_close(weights, expected / len(ends))
  assert weights.sum().item() == pytest.approx(1.0)


def test_final_frame_scored_once_in_each_clip(monkeypatch):
  wm, _, _, batch = _rollout_fixture("none", torch.float32, monkeypatch, grasp=True)
  batch["motion_time"] = torch.tensor([0, 3, 5, 7])
  wm.reset(batch)
  for t in range(5):
    remaining = torch.tensor([4, 1, 3, 1])
    wm.step(batch["prev_action"])
    assert torch.equal(wm.last_step_valid, (remaining > t).float())
    assert torch.equal(wm.past_clip_end, remaining <= t + 1)
    assert torch.equal(
      wm.motion_times, torch.minimum(batch["motion_time"] + t + 1, torch.tensor([3, 3, 7, 7]))
    )
  wm.reset(batch)
  assert not wm.past_clip_end.any()


@pytest.mark.parametrize("with_critic", [False, True])
def test_boundary_return_bootstrap_gradient_and_critic_loss(with_critic, monkeypatch):
  class Env:
    mask_clip_end = True
    max_step_reward = 100.0
    dynamics = nn.Identity()
    representation = nn.Identity()

    def obs(self):
      return TensorDict({"critic": torch.full((4, 1), float(self.t))}, [4])

    def reset(self, start):
      self.t = 0
      return self.obs()

    def step(self, actions):
      t = self.t
      self.last_step_valid = torch.full((4,), float(t < 2))
      self.past_clip_end = torch.full((4,), t >= 1)
      self.t += 1
      return (
        self.obs(),
        actions[:, 0] + (2.0, 3.0, 80.0, 90.0)[t],
        torch.full((4,), (0.25, 0.5, 0.75, 0.9)[t]),
      )

  class Actor(nn.Module):
    def __init__(self):
      super().__init__()
      self.w = nn.Parameter(torch.zeros(4))

    def forward(self, obs):
      return self.w[obs["critic"].long()]

  env, actor = Env(), Actor()
  gamma = 0.5
  if with_critic:
    critic = nn.Linear(1, 1, bias=False)
    critic.weight.data.fill_(1)
    learner = policy.ActorCriticPolicyLearner(
      actor, critic, env, policy.ActorCriticPolicyLearnerCfg(gamma=gamma, lam=1, horizon=4)
    )
  else:
    learner = policy.BpttPolicyLearner(actor, env, policy.BpttPolicyLearnerCfg(gamma=gamma, horizon=4))

  def backward(optimizers, loss, *args, **kwargs):
    loss.backward()
    return torch.tensor(0.0)

  monkeypatch.setattr(policy, "_optimize_step", backward)
  monkeypatch.setattr(torch, "randperm", lambda n, device: torch.arange(n, device=device))
  stats = learner._train_batch(TensorDict({}, [4]))
  r1 = 3 + gamma * 0.5 * 2 * with_critic
  r0 = 2 + gamma * 0.75 * r1
  assert stats["return"].item() == r0
  torch.testing.assert_close(actor.w.grad, torch.tensor([-1.0, -gamma * 0.75, 0.0, 0.0]))
  if with_critic:
    # One four-row minibatch per step; the final two losses are exactly zero.
    assert stats["value_function"].item() == pytest.approx((r0**2 + (r1 - 1) ** 2) / 4)


def test_hold_cosine_and_capturable_muon_parity():
  scheduler = HoldCosineSchedule(0.001, 101)
  assert scheduler(0) == scheduler(30) == 0.001
  assert scheduler(65) == pytest.approx(0.0006)
  assert scheduler(100) == pytest.approx(0.0002)
  device = "cuda" if torch.cuda.is_available() else "cpu"
  net = nn.Sequential(nn.Linear(5, 9), nn.Linear(9, 5), nn.Linear(5, 2)).to(device)
  adam, muon = build_optimizers([net], scheduler(0), device=device, scheduled=True)
  assert isinstance(muon, CapturableMuon)
  p = net[1].weight
  ref = nn.Parameter(p.detach().clone())
  stock = torch.optim.Muon([ref], adjust_lr_fn="match_rms_adamw")
  addresses = [o.param_groups[0]["lr"].data_ptr() for o in (adam, muon)]
  gen = torch.Generator(device=device).manual_seed(55)
  for step in (0, 65, 100):
    lr = scheduler(step)
    set_optimizers_lr((adam, muon), lr)
    for ptr, opt in zip(addresses, (adam, muon), strict=True):
      lr_t = opt.param_groups[0]["lr"]
      assert lr_t.ndim == 0 and lr_t.data_ptr() == ptr and lr_t.item() == pytest.approx(lr)
    stock.param_groups[0]["lr"] = lr
    ref.grad = p.grad = torch.randn(p.shape, generator=gen, device=device)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
      muon.step()
    assert "aten::item" not in {event.key for event in trace.key_averages()}
    stock.step()
    torch.testing.assert_close(p, ref, atol=1e-6, rtol=0)
    assert torch.equal(muon.state[p]["momentum_buffer"], stock.state[ref]["momentum_buffer"])


def test_lr_changes_after_capture_match_eager_adam_and_muon():
  from supermimic.learners.learner_utils import CapturedUpdate, graph_state

  device = "cuda" if torch.cuda.is_available() else "cpu"

  def network():
    return nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 8), nn.Linear(8, 2)).to(device)

  net, ref = network(), network()
  ref.load_state_dict(net.state_dict())
  opts = build_optimizers([net], 1e-3, device=device, scheduled=True)
  stock_adam, stock_muon = build_optimizers([ref], 1e-3, device=device)

  def update(td):
    for p in net.parameters():
      p.grad = torch.ones_like(p) * td["factor"]
    for opt in opts:
      opt.step()
    return {}

  captured = CapturedUpdate(update, lambda: graph_state([net], opts), warmup=2)
  for i, lr in enumerate([0.001, 0.001, 0.001, 0.0002, 0.0004]):
    set_optimizers_lr(opts, lr)
    factor = torch.tensor(1.0 - 0.4 * i, device=device)
    captured(TensorDict({"factor": factor}, []))
    for p in ref.parameters():
      p.grad = torch.ones_like(p) * factor
    set_optimizers_lr([stock_adam], lr)
    stock_muon.param_groups[0]["lr"] = lr
    stock_adam.step()
    stock_muon.step()
    for p, expected in zip(net.parameters(), ref.parameters(), strict=True):
      torch.testing.assert_close(p, expected, atol=1e-6, rtol=0)
  if device == "cuda":
    assert captured._graph is not None


@pytest.mark.parametrize("family", ["box", "mop"])
def test_archived_bundles_load_strictly(family):
  from pathlib import Path

  from supermimic.models import Dynamics, build_mlp
  from supermimic.representations import create_representation
  from supermimic.runners.supermimic_runner import WorldModel, build_actor
  from supermimic.scripts.train_objwm_a3 import build_runner_cfg
  from supermimic.sim_context import SimContext

  archive = Path(__file__).resolve().parents[2] / "runs_v5_aborted_se2_broken" / f"{family}_6clip_v5"
  if not archive.exists():
    pytest.skip("Optional historical checkpoints are not installed")
  args = load_eval_args(archive)
  cfg = build_runner_cfg(args, "archive")
  assert cfg.object_contacts == 24 and cfg.max_iterations == 1000000
  # Run-log dimensions: 63 joints, 49 policy actions, 67 DR columns,
  # 10 reference frames. Meta tensors allow checking every snapshot in CI.
  with torch.device("meta"):
    rep = create_representation(
      cfg.representation, 176, 49, 0.02, 4, torch.zeros(63), cfg.actor_obs, cfg.object_contacts
    )
    dynamics = Dynamics(rep, 49, 67, torch.ones(1, 49), torch.zeros(1, 49), cfg.dynamics_hidden_dims)
    context = SimContext([], [(-1.0, 1.0)] * 67)
    wm = WorldModel(rep, dynamics, context, 1180, 49)
    actor = build_actor(cfg, wm, "meta")
    critic = build_mlp(rep.rep_state_dim + wm.num_goals + 67, cfg.critic_hidden_dims, 1)
  snapshots = sorted((archive / "checkpoints").iterdir())
  assert snapshots
  for path in snapshots:

    def load(name, folder=path):
      return torch.load(folder / f"{name}.pt", map_location="meta", mmap=True)

    wm.load_bundle(load("world_model"))
    actor.load_state_dict(load("actor"), strict=True)
    actor.load_state_dict(load("actor_ema"), strict=True)
    critic.load_state_dict(load("critic"), strict=True)


def test_v2_step_compiles_with_mixed_clip_boundaries(monkeypatch):
  torch._dynamo.reset()
  eager, _, _, batch = _rollout_fixture("none", torch.float32, monkeypatch, grasp=True)
  compiled, _, _, _ = _rollout_fixture("none", torch.float32, monkeypatch, grasp=True)
  # Trace the real step (FK, reward diagnostics, filter and boundary state) as
  # one graph even on CPU; the optimizer test exercises CUDAGraph on GPU.
  step = torch.compile(compiled.step, fullgraph=True, backend="eager")
  for starts in ([0, 3, 5, 6], [3, 2, 4, 7]):
    batch["motion_time"] = torch.tensor(starts)
    eager.reset(batch)
    compiled.reset(batch)
    for _ in range(2):
      raw = torch.randn_like(batch["prev_action"])
      obs, reward, done = step(raw)
      expected, expected_reward, expected_done = eager.step(raw)
      torch.testing.assert_close(obs["critic"], expected["critic"])
      torch.testing.assert_close(reward, expected_reward)
      torch.testing.assert_close(done, expected_done)
      assert torch.equal(compiled.last_step_valid, eager.last_step_valid)
      assert torch.equal(compiled.past_clip_end, eager.past_clip_end)
