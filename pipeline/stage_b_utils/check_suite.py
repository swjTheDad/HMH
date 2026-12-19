"""Check real Warp transitions and action gradients in the native suite WorldModelEnv."""

import argparse
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import torch
from campaign_paths import CLIPS, RUNS, SUITES, fingerprint, read_json, write_json
from mjlab.sim.sim import Simulation
from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model
from supermimic.scripts.train_utils import create_env
from supermimic.tasks.a3.assets import NUM_OBJECT_CONTACT_SLOTS
from supermimic.tasks.a3.env_cfg import A3Clip, a3_objwm_env_cfg
from tensordict import TensorDict


def check(family, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("The GPU preflight requires a CUDA device visible to PyTorch")
    torch.manual_seed(0)
    np.random.seed(0)
    episodes = SUITES[family]
    starts, global_frames, cursor = [], [], 0
    for ep in episodes:
        doc = read_json(CLIPS / ep / "clip.json")
        f, n = doc["start_frame"], doc["frames"]
        starts.append([f, (f+n-4)//2])
        global_frames.extend([cursor + t for t in starts[-1]])
        cursor += n
    suite_file = CLIPS / (family + "_6clip_v5.json")
    if not suite_file.is_file():
        suite_file = CLIPS / (family + "_6clip_v4.json")
    cfg = a3_objwm_env_cfg(A3Clip.load(suite_file), play=True)
    cfg.seed = 0
    nenv = len(global_frames)
    # The installed Warp CPU graph recorder cannot capture a strided copy in its
    # sparse inertia factorization. Eager Warp runs the same CPU physics kernels.
    capture = patch.object(Simulation, "_can_capture_graphs", return_value=False) if device == "cpu" else nullcontext()
    with capture:
        wrapped = create_env(cfg, nenv, device)
    try:
        base = wrapped.unwrapped
        if device.startswith("cuda"):
            assert base.sim.wp_device.is_cuda and base.sim.use_cuda_graph
        sm_cfg = SuperMimicRunnerCfg(representation="gencoord_object", actor_obs="rep_state",
                                     object_contacts=NUM_OBJECT_CONTACT_SLOTS, buffer_size=4, history_length=1)
        wm = build_world_model(sm_cfg, wrapped, device)
        assert wm.action_offset_table.shape == (cursor, wrapped.num_actions)
        specs = [s for s in build_actor(sm_cfg, wm, device).task_specs if s.name == "motion"]
        imagined = WorldModelEnv(wm.dynamics, wm.representation, wrapped, specs, 1,
                                 sm_cfg.termination_softness, wm.action_offset_table)
        cmd = base.command_manager.get_term("motion")
        ids = torch.arange(nenv, device=device)
        for i, frame in enumerate(global_frames):
            cmd.reset_to_frame(ids[i:i+1], frame)
        base.sim.forward()
        wanted = torch.tensor(global_frames, device=device)
        assert torch.equal(wanted, cmd.time_steps)
        assert torch.allclose(cmd.sim_object_pos_w, cmd.object_pos_w, atol=2e-5)
        state = wrapped.get_observations()["full_state"].clone()
        assert torch.isfinite(state).all()
        action = torch.zeros((nenv, wm.num_actions), device=device)
        context = wm.sim_context.read(base).detach()
        imagined.reset(TensorDict({"state": state, "prev_action": action,
                                   "sim_ctx": context, "motion_time": wanted}, batch_size=[nenv]))
        action = action.requires_grad_()
        loss = torch.zeros((), device=device)
        for _ in range(3):
            obs, rew, term = imagined.step(action)
            assert all(torch.isfinite(x).all() for x in
                       (*obs.values(), rew, term, imagined.aux_state, imagined.rep_state))
            loss = loss + rew.sum() + .01 * term.sum()
        grad, = torch.autograd.grad(loss, action)
        assert torch.isfinite(grad).all() and torch.all(grad.norm(dim=-1) > 0)
        writes = cmd.object_write_count.clone()
        with torch.no_grad():
            obs, real_reward, dones, _ = wrapped.step(action.detach())
        assert torch.isfinite(real_reward).all() and all(torch.isfinite(x).all() for x in obs.values())
        backend = "cuda" if device.startswith("cuda") else "cpu"
        docs = {}
        for i, ep in enumerate(episodes):
            sl = slice(2*i, 2*i+2)
            docs[ep] = {
                "frames_in_clip": starts[i], "finite": True,
                "real_step_rewards": real_reward[sl].tolist(),
                "real_step_dones": dones[sl].tolist(),
                "reset_writes_after_real_step": (cmd.object_write_count - writes)[sl].tolist(),
                "imagined_rewards_step3": rew[sl].detach().tolist(),
                "imagined_action_gradient_norm": grad[sl].norm(dim=-1).tolist(),
            }
        write_json(RUNS / ("preflight_" + backend) / (family + ".json"), {
            "suite": family, "schema": "supermimic-objwm-a3-suite/v1",
            "backend": str(base.sim.wp_device), "graph_capture": bool(base.sim.use_cuda_graph),
            "input_fingerprint": fingerprint(family),
            "physics_steps": 1, "imagined_steps": 3, "finite": True, "episodes": docs,
        })
    finally:
        wrapped.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("family", choices=SUITES)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    check(args.family, args.device)
