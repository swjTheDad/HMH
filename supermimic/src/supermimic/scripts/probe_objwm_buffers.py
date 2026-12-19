"""Measure per-world contact / constraint-row usage of the ObjWM env (for nconmax/njmax)."""
import argparse, json
from pathlib import Path
import numpy as np, torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from supermimic.tasks.a3.env_cfg import A3Clip, a3_objwm_env_cfg

p = argparse.ArgumentParser(); p.add_argument("--clip", required=True); p.add_argument("--num-envs", type=int, default=64)
p.add_argument("--noise", type=float, default=0.3); a = p.parse_args()
clip = A3Clip.load(a.clip)
cfg = a3_objwm_env_cfg(clip, play=False); cfg.scene.num_envs = a.num_envs
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0")); env.reset()
d = env.unwrapped.sim.data
print("data attrs:", [k for k in dir(d) if "con" in k.lower() or "efc" in k.lower()][:40])
peak_nefc, peak_ncon, series = 0, 0, []
for step in range(400):
    act = a.noise * torch.randn(env.num_envs, env.num_actions, device="cuda:0")
    env.step(act)
    nefc = d.nefc.max().item() if hasattr(d, "nefc") else -1
    ncon = None
    for name in ("ncon_world", "ncon", "nacon"):
        if hasattr(d, name):
            v = getattr(d, name); ncon = (v.max().item() if v.numel() > 1 else v.item() / env.num_envs, name); break
    peak_nefc = max(peak_nefc, nefc)
    if ncon: peak_ncon = max(peak_ncon, ncon[0])
    if step % 50 == 0: series.append((step, nefc, ncon))
out = {"clip": clip.episode, "num_envs": env.num_envs, "peak_nefc_per_world": peak_nefc, "peak_ncon": peak_ncon, "series": series,
       "configured": {"nconmax": cfg.sim.nconmax, "njmax": cfg.sim.njmax}}
print(json.dumps(out))
