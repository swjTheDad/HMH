"""MuJoCo-Warp integration check of the SuperMimic-ObjWM-A3 environment.

* builds A3 + rigid object + scene obstacles for ``--num-envs`` worlds on the GPU,
* checks dimensions, joint/action ordering, libccd strip, materials, sim context,
* resets every world to a reference frame and compares sim vs reference
  (robot root/joints, object pose) — this exercises the object write-on-reset path,
* rolls the whole clip out with **zero residual actions** (= PD tracking of the
  reference, no learned policy) in real physics from frame 0, with no object
  writes after the reset, and reports tracking/object metrics per phase,
* measures environment throughput.

Usage: python -m supermimic.scripts.smoke_objwm_env --clip CLIP.json --out OUT.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import quat_error_magnitude

from supermimic.sim_context import SimContext
from supermimic.tasks.a3.assets import (
  LIBCCD_STRIP_RECORD,
  NECK_JOINTS,
  a3_manifest,
)
from supermimic.tasks.a3.env_cfg import A3Clip, a3_objwm_env_cfg


def build(clip: A3Clip, num_envs: int, play: bool, device: str):
  cfg = a3_objwm_env_cfg(clip, play=play)
  cfg.scene.num_envs = num_envs
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  return RslRlVecEnvWrapper(env)


def mimic_error(env, robot) -> float:
  names = list(robot.joint_names)
  q = robot.data.joint_pos
  worst = 0.0
  for name, rule in a3_manifest()["mimic"].items():
    a, b = names.index(name), names.index(rule["joint"])
    err = (q[:, a] - float(rule.get("multiplier", 1)) * q[:, b]).abs().max().item()
    worst = max(worst, err)
  return worst


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--clip", required=True, type=Path)
  p.add_argument("--out", required=True, type=Path)
  p.add_argument("--num-envs", type=int, default=64)
  p.add_argument("--throughput-envs", type=int, default=512)
  p.add_argument("--device", default="cuda:0")
  a = p.parse_args()
  clip = A3Clip.load(a.clip)
  report: dict = {"clip": str(a.clip), "episode": clip.episode}

  # ---------------- structure + reset fidelity (play cfg: start at frame 0)
  wrapped = build(clip, a.num_envs, play=True, device=a.device)
  env = wrapped.unwrapped
  obs, _ = wrapped.reset()
  robot = env.scene["robot"]
  obj = env.scene[clip.object.name]
  command = env.command_manager.get_term("motion")
  model = env.sim.mj_model
  report["structure"] = {
    "num_envs": env.num_envs,
    "nq": model.nq,
    "nv": model.nv,
    "nu": model.nu,
    "neq": model.neq,
    "equality_types": sorted({int(t) for t in model.eq_type}),
    "robot_joints": len(robot.joint_names),
    "actions": wrapped.num_actions,
    "full_state_dim": int(obs["full_state"].shape[-1]),
    "goal_dim": int(obs["goal"].shape[-1]),
    "actor_dim": int(obs["actor"].shape[-1]),
    "motion_frames": int(command.motion.time_step_total),
    "joint_order_matches_motion": list(robot.joint_names) == list(command.motion.fk.joint_names),
    "object_mass_kg": float(model.body_mass[obj.indexing.body_ids[0].item()]),
    "disableflags": int(model.opt.disableflags),
    "nativeccd_disabled_bit_set": bool(
      model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    ),
    "libccd_strip": dict(LIBCCD_STRIP_RECORD),
    "timestep": float(model.opt.timestep),
    "decimation": env.cfg.decimation,
    "step_dt": env.step_dt,
    "contact_sensor_slots": int(env.scene["hand_object_contact"].data.found.shape[-1]),
  }
  ctx = SimContext.from_env(env)
  report["structure"]["sim_context"] = {
    "specs": [s.name for s in ctx.specs],
    "dim": ctx.output_dim,
    "mean": ctx.mean.tolist(),
    "scale": ctx.scale.tolist(),
  }
  # Per-group material friction actually compiled.
  groups: dict[str, list[float]] = {}
  for g in range(model.ngeom):
    if not (model.geom_contype[g] or model.geom_conaffinity[g]):
      continue
    groups.setdefault(model.geom(g).name.split("/")[0], []).append(float(model.geom_friction[g, 0]))
  report["structure"]["friction_by_entity"] = {
    k: sorted(set(round(x, 3) for x in v)) for k, v in groups.items()
  }
  report["structure"]["explicit_material_pairs"] = int(model.npair)

  # Reset worlds to spread frames, then compare sim vs reference.
  frames = torch.linspace(0, command.motion.time_step_total - 2, env.num_envs).long()
  ids = torch.arange(env.num_envs, device=env.device)
  for i in range(env.num_envs):
    command.reset_to_frame(ids[i : i + 1], int(frames[i]))
  env.sim.forward()
  fr = frames.to(env.device)
  m = command.motion
  root_err = (robot.data.root_link_pos_w - env.scene.env_origins - m.root_pos_w[fr]).norm(dim=-1)
  joint_err = (robot.data.joint_pos - m.joint_pos[fr]).abs().amax(-1)
  obj_err = (obj.data.root_link_pos_w - env.scene.env_origins - m.object_pos_w[fr]).norm(dim=-1)
  obj_rot = quat_error_magnitude(obj.data.root_link_quat_w, m.object_quat_w[fr])
  report["reset_fidelity"] = {
    "root_pos_err_max_m": root_err.max().item(),
    "joint_err_max_rad": joint_err.max().item(),
    "object_pos_err_max_m": obj_err.max().item(),
    "object_rot_err_max_rad": obj_rot.max().item(),
    "note": "joint error includes the soft-limit clip of the reference at reset",
  }
  wrapped.close()
  a.out.parent.mkdir(parents=True, exist_ok=True)
  a.out.write_text(json.dumps(report, indent=2) + "\n")

  # ---------------- zero-residual physics rollout from frame 0
  wrapped = build(clip, a.num_envs, play=True, device=a.device)
  env = wrapped.unwrapped
  wrapped.reset()
  robot = env.scene["robot"]
  obj = env.scene[clip.object.name]
  command = env.command_manager.get_term("motion")
  writes_after_reset = command.object_write_count.clone()
  names = list(robot.joint_names)
  neck = [names.index(n) for n in NECK_JOINTS]
  T = int(command.motion.time_step_total)
  alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  first_done = torch.full((env.num_envs,), T, device=env.device)
  rows = []
  actions = torch.zeros(env.num_envs, wrapped.num_actions, device=env.device)
  for step in range(T - 1):
    t = command.time_steps.clone()
    _, _, dones, _ = wrapped.step(actions)
    term = env.termination_manager
    hit = dones.bool() & alive
    first_done = torch.where(hit, torch.full_like(first_done, step + 1), first_done)
    alive &= ~dones.bool()
    met = command.metrics
    rows.append(
      {
        "step": step,
        "frame": int(t[0]),
        "alive": float(alive.float().mean()),
        "anchor_pos": float(met["error_anchor_pos"].mean()),
        "body_pos": float(met["error_body_pos"].mean()),
        "joint_pos": float(met["error_joint_pos"].mean()),
        "object_pos": float(met["error_object_pos"].mean()),
        "object_rot": float(met["error_object_rot"].mean()),
        "neck_abs_max": float(robot.data.joint_pos[:, neck].abs().max()),
        "mimic_err": mimic_error(env, robot),
        "contacts": float(
          (env.scene["hand_object_contact"].data.found > 0).float().sum(-1).mean()
        ),
        "terms": {k: float(term.get_term(k).float().mean()) for k in term.active_terms},
      }
    )
  extra_writes = (command.object_write_count - writes_after_reset).tolist()
  report["zero_residual_rollout"] = {
    "steps": T - 1,
    "survived_full_clip_fraction": float((first_done >= T - 1).float().mean()),
    "mean_first_termination_step": float(first_done.float().mean()),
    "object_writes_during_episode": extra_writes[:4],
    "per_step_sample": rows[:: max(1, len(rows) // 25)],
    "max_neck_abs_rad": max(r["neck_abs_max"] for r in rows),
    "max_mimic_err_rad": max(r["mimic_err"] for r in rows),
  }
  wrapped.close()
  a.out.write_text(json.dumps(report, indent=2) + "\n")

  # ---------------- throughput (training cfg)
  wrapped = build(clip, a.throughput_envs, play=False, device=a.device)
  wrapped.reset()
  acts = torch.zeros(wrapped.num_envs, wrapped.num_actions, device=a.device)
  for _ in range(5):
    wrapped.step(acts)
  torch.cuda.synchronize()
  t0 = time.time()
  n = 50
  for _ in range(n):
    wrapped.step(acts + 0.05 * torch.randn_like(acts))
  torch.cuda.synchronize()
  dt = time.time() - t0
  report["throughput"] = {
    "num_envs": wrapped.num_envs,
    "env_steps_per_s": wrapped.num_envs * n / dt,
    "seconds_per_vector_step": dt / n,
    "gpu_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
  }
  wrapped.close()
  a.out.parent.mkdir(parents=True, exist_ok=True)
  a.out.write_text(json.dumps(report, indent=2) + "\n")
  print(json.dumps({k: v for k, v in report.items() if k != "zero_residual_rollout"}, indent=1))
  z = report["zero_residual_rollout"]
  print(json.dumps({k: v for k, v in z.items() if k != "per_step_sample"}))


if __name__ == "__main__":
  main()
