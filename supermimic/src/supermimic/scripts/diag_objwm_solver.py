"""Diagnose passive-finger mimic equality tracking vs MuJoCo-Warp solver settings.

Zero-residual rollout (PD on the reference) from frame 0 in N worlds for each solver
configuration; reports per-pair mimic error, survival and step time.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from supermimic.tasks.a3.assets import a3_manifest
from supermimic.tasks.a3.env_cfg import A3Clip, a3_objwm_env_cfg


def run(clip, solver, iterations, ls_iterations, num_envs, steps, device, soft_limit=None):
  cfg = a3_objwm_env_cfg(clip, play=True)
  cfg.scene.num_envs = num_envs
  cfg.sim.mujoco.solver = solver
  cfg.sim.mujoco.iterations = iterations
  cfg.sim.mujoco.ls_iterations = ls_iterations
  if soft_limit is not None:
    cfg.scene.entities["robot"].articulation.soft_joint_pos_limit_factor = soft_limit
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
  wrapped = env
  env = wrapped.unwrapped
  wrapped.reset()
  robot = env.scene["robot"]
  names = list(robot.joint_names)
  pairs = [
    (n, names.index(n), names.index(r["joint"]), float(r.get("multiplier", 1)))
    for n, r in a3_manifest()["mimic"].items()
  ]
  model = env.sim.mj_model
  eq = {
    "eq_solref": model.eq_solref.tolist()[:2],
    "eq_solimp": model.eq_solimp.tolist()[:1],
    "eq_active0": model.eq_active0.tolist(),
    "eq_data_row0": model.eq_data[0].tolist()[:6],
  }
  worst = {n: 0.0 for n, *_ in pairs}
  first_done = torch.full((env.num_envs,), steps, device=env.device)
  alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  zero = torch.zeros(env.num_envs, wrapped.num_actions, device=env.device)
  series = []
  torch.cuda.synchronize()
  t0 = time.time()
  for step in range(steps):
    _, _, dones, _ = wrapped.step(zero)
    q = robot.data.joint_pos
    errs = {}
    for n, a, b, k in pairs:
      e = ((q[:, a] - k * q[:, b]).abs() * alive).max().item()
      worst[n] = max(worst[n], e)
      errs[n] = e
    hit = dones.bool() & alive
    first_done = torch.where(hit, torch.full_like(first_done, step + 1), first_done)
    alive &= ~dones.bool()
    if step % 5 == 0:
      series.append((step, round(max(errs.values()), 4), float(alive.float().mean())))
    if not alive.any():
      break
  torch.cuda.synchronize()
  dt = (time.time() - t0) / (step + 1)
  wrapped.close()
  return {
    "solver": solver,
    "iterations": iterations,
    "ls_iterations": ls_iterations,
    "soft_limit": soft_limit,
    "equality": eq,
    "mimic_err_max_per_pair_alive": worst,
    "mimic_err_max_alive": max(worst.values()),
    "mean_first_termination_step": float(first_done.float().mean()),
    "series": series,
    "sec_per_step": dt,
  }


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--clip", required=True, type=Path)
  p.add_argument("--out", required=True, type=Path)
  p.add_argument("--num-envs", type=int, default=32)
  p.add_argument("--steps", type=int, default=80)
  a = p.parse_args()
  clip = A3Clip.load(a.clip)
  results = []
  for solver, it, ls, soft in (
    ("newton", 10, 20, None),
    ("newton", 50, 50, None),
    ("cg", 100, 50, None),
    ("newton", 50, 50, 1.0),
  ):
    r = run(clip, solver, it, ls, a.num_envs, a.steps, "cuda:0", soft)
    results.append(r)
    print(json.dumps({k: v for k, v in r.items() if k not in ("series", "equality")}), flush=True)
    a.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
  main()
