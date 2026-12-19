"""How stable is reference-state initialisation? Reset worlds across the clip, step with
zero residuals, and report object / anchor divergence after k steps per start frame."""
import argparse, json
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from supermimic.tasks.a3.env_cfg import A3Clip, a3_objwm_env_cfg

p = argparse.ArgumentParser(); p.add_argument("--clip", required=True); p.add_argument("--num-envs", type=int, default=48)
a = p.parse_args()
clip = A3Clip.load(a.clip)
cfg = a3_objwm_env_cfg(clip, play=True)
for t in ("anchor_pos", "anchor_ori", "object_pos", "object_ori"):
    cfg.terminations.pop(t, None)
cfg.scene.num_envs = a.num_envs
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0")); env.reset()
base = env.unwrapped; cmd = base.command_manager.get_term("motion")
T = cmd.motion.time_step_total
frames = torch.linspace(0, T - 30, a.num_envs).long()
ids = torch.arange(a.num_envs, device=base.device)
for i in range(a.num_envs):
    cmd.reset_to_frame(ids[i:i + 1], int(frames[i]))
base.sim.forward()
found0 = (base.scene["hand_object_contact"].data.found > 0).sum(-1).cpu()
zero = torch.zeros(a.num_envs, env.num_actions, device=base.device)
rec = {}
for k in range(1, 26):
    env.step(zero)
    if k in (1, 3, 5, 10, 25):
        m = cmd.metrics
        rec[k] = {"obj": m["error_object_pos"].cpu().tolist(), "objrot": m["error_object_rot"].cpu().tolist(),
                  "anchor": m["error_anchor_pos"].cpu().tolist()}
phase = cmd.motion.contact_phase[frames.to(base.device)].cpu()
rows = []
for i in range(a.num_envs):
    rows.append({"frame": int(frames[i]), "phase": phase[i].tolist(), "contacts_at_reset": int(found0[i]),
                 **{f"obj_k{k}": round(v["obj"][i], 3) for k, v in rec.items()},
                 **{f"rot_k{k}": round(v["objrot"][i], 2) for k, v in rec.items() if k in (5, 25)},
                 "anchor_k25": round(rec[25]["anchor"][i], 3)})
print("RSIJSON " + json.dumps(rows))
