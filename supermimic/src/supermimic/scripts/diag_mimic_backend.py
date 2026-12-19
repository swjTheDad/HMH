"""Is the passive-finger equality enforced? CPU MuJoCo vs raw MuJoCo-Warp vs mjlab.

Uses the exact compiled scene model of the ObjWM env, the reference frame-0 state and
constant position targets (= zero residual), and reports the max mimic error over
``--steps`` physics steps for: CPU mujoco, raw mujoco_warp (no mjlab), and CPU mujoco
with the equality block disabled (what free passive joints would do).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from supermimic.tasks.a3.assets import a3_manifest
from supermimic.tasks.a3.env_cfg import A3Clip, a3_objwm_env_cfg


def mimic_pairs(model):
  out = []
  for name, rule in a3_manifest()["mimic"].items():
    a = model.joint("robot/" + name).qposadr[0]
    b = model.joint("robot/" + rule["joint"]).qposadr[0]
    out.append((name, a, b, float(rule.get("multiplier", 1))))
  return out


def err(qpos, pairs):
  return float(max(abs(qpos[a] - k * qpos[b]) for _, a, b, k in pairs))


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--clip", required=True, type=Path)
  p.add_argument("--out", required=True, type=Path)
  p.add_argument("--steps", type=int, default=200)
  a = p.parse_args()
  clip = A3Clip.load(a.clip)
  cfg = a3_objwm_env_cfg(clip, play=True)
  cfg.scene.num_envs = 1
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"))
  env.reset()
  base = env.unwrapped
  model = base.sim.mj_model
  qpos0 = base.sim.data.qpos[0].cpu().numpy().astype(np.float64)
  qvel0 = np.zeros(model.nv)
  # Position targets = current joint positions of each actuated joint.
  ctrl = np.zeros(model.nu)
  for i in range(model.nu):
    j = model.actuator_trnid[i, 0]
    ctrl[i] = qpos0[model.jnt_qposadr[j]]
  pairs = mimic_pairs(model)
  report = {
    "nu": model.nu,
    "neq": model.neq,
    "eq_type": model.eq_type.tolist(),
    "eq_obj1": [model.joint(int(i)).name for i in model.eq_obj1id],
    "eq_data": model.eq_data[:, :5].tolist(),
    "actuator_gain0": model.actuator_gainprm[:, 0].tolist()[:5],
    "actuator_bias": model.actuator_biasprm[:, :3].tolist()[:3],
    "dof_damping_fingers": [],
    "opt": {
      "timestep": model.opt.timestep,
      "solver": int(model.opt.solver),
      "iterations": model.opt.iterations,
      "disableflags": int(model.opt.disableflags),
      "enableflags": int(model.opt.enableflags),
    },
  }
  for name, a_, b_, k in pairs[:3]:
    j = model.joint("robot/" + name)
    report["dof_damping_fingers"].append(
      {"joint": name, "damping": float(model.dof_damping[j.dofadr[0]]),
       "armature": float(model.dof_armature[j.dofadr[0]]),
       "M_diag": None}
    )

  def cpu_run(disable_eq=False):
    mm = model
    saved = int(mm.opt.disableflags)
    if disable_eq:
      mm.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_EQUALITY)
    d = mujoco.MjData(mm)
    d.qpos[:] = qpos0
    d.qvel[:] = qvel0
    d.ctrl[:] = ctrl
    worst, series = 0.0, []
    for s in range(a.steps):
      mujoco.mj_step(mm, d)
      e = err(d.qpos, pairs)
      worst = max(worst, e)
      if s % 20 == 0:
        series.append(round(e, 5))
    mm.opt.disableflags = saved
    return {"max": worst, "series": series, "ncon_last": int(d.ncon), "nefc_last": int(d.nefc)}

  report["cpu_mujoco"] = cpu_run()
  report["cpu_mujoco_no_equality"] = cpu_run(disable_eq=True)

  wp.init()
  with wp.ScopedDevice("cuda:0"):
    gm = mjw.put_model(model)
    d = mujoco.MjData(model)
    d.qpos[:] = qpos0
    d.ctrl[:] = ctrl
    mujoco.mj_forward(model, d)
    gd = mjw.put_data(model, d, nworld=1, nconmax=512, njmax=3000)
    worst, series = 0.0, []
    for s in range(a.steps):
      mjw.step(gm, gd)
      if s % 20 == 0 or s == a.steps - 1:
        q = gd.qpos.numpy()[0]
        e = err(q, pairs)
        worst = max(worst, e)
        series.append(round(e, 5))
    report["raw_mujoco_warp"] = {"max_sampled": worst, "series": series}
  a.out.write_text(json.dumps(report, indent=2) + "\n")
  print(json.dumps({k: report[k] for k in ("cpu_mujoco", "cpu_mujoco_no_equality", "raw_mujoco_warp", "opt")}))
  print(json.dumps({k: report[k] for k in ("eq_type", "eq_obj1", "eq_data", "dof_damping_fingers")}))


if __name__ == "__main__":
  main()
