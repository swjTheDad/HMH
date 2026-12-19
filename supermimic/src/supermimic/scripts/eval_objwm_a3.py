"""Closed-loop evaluation of a trained SuperMimic-ObjWM-A3 policy in real MuJoCo-Warp.

* Every world starts at reference frame 0 (one reset = the only object write) and
  runs the whole clip under the learned policy in real physics. Episode-ending
  terminations are disabled so nothing is ever re-written mid-clip; the same rules
  (anchor height/tilt, object position/orientation divergence) are evaluated every
  step as *failure flags*. ``success`` = the clip is completed without a flag, which
  equals the strict terminating evaluation up to the first failure.
  ``object_writes_during_episode`` audits that no object state was written after
  the initial reset.
* Metrics: robot tracking (anchor/body/joint), 6D object tracking, hand-object
  contact consistency vs the reference phase, passive-finger mimic error — per
  frame and aggregated over grasp / free frames.
* World-model accuracy: k-step open-loop predictions of the learned dynamics from
  the recorded real states/actions vs the real physics (object pose, root, joints,
  contacts).
* Video: physics replay (left) vs the Stage A kinematic reference (right).

Usage:
  python -m supermimic.scripts.eval_objwm_a3 --run runs/stage_b/train/t2_02 \
    --out runs/stage_b/eval/t2_02 --num-envs 16
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.tracking import mdp as tracking_mdp
from PIL import Image, ImageDraw

from supermimic.recipes import add_recipe_flags, env_kwargs, load_eval_args
from supermimic.runners.objwm_runner import ObjWMRunner
from supermimic.scripts.train_objwm_a3 import build_runner_cfg
from supermimic.tasks.a3 import mdp as a3_mdp
from supermimic.tasks.a3.assets import a3_manifest
from supermimic.tasks.a3.env_cfg import (
  HAND_CONTACT_SENSOR,
  OBJECT_ORI_TERMINATION_RAD,
  OBJECT_POS_TERMINATION_M,
  A3Clip,
  a3_objwm_env_cfg,
)

os.environ.setdefault("MUJOCO_GL", "egl")
FAILURE_TERMS = ("anchor_pos", "anchor_ori", "object_pos", "object_ori")


load_runner_args = load_eval_args


def failure_flags(env) -> dict[str, torch.Tensor]:
  return {
    "anchor_pos": tracking_mdp.bad_anchor_pos_z_only(env, "motion", 0.25),
    "anchor_ori": tracking_mdp.bad_anchor_ori(env, SceneEntityCfg("robot"), "motion", 0.8),
    "object_pos": a3_mdp.object_position_divergence(env, "motion", OBJECT_POS_TERMINATION_M),
    "object_ori": a3_mdp.object_orientation_divergence(env, "motion", OBJECT_ORI_TERMINATION_RAD),
  }


def mimic_error(robot) -> torch.Tensor:
  names = list(robot.joint_names)
  q = robot.data.joint_pos
  errs = [
    (q[:, names.index(n)] - float(r.get("multiplier", 1)) * q[:, names.index(r["joint"])]).abs()
    for n, r in a3_manifest()["mimic"].items()
  ]
  return torch.stack(errs, -1).amax(-1)


@torch.no_grad()
def wm_accuracy(runner, full_states, actions, motion_times, sim_ctx, horizons=(1, 4, 8)):
  """k-step open-loop WM predictions vs recorded real physics (env-major tensors)."""
  rep, dyn = runner._representation, runner._dynamics
  table = runner._wm.action_offset_table
  E, T, _ = full_states.shape
  out = {}
  K = max(horizons)
  starts = torch.arange(0, T - K - 1)
  rs = rep.represent(full_states[:, starts])  # (E, S, D)
  aux = rep.extract_aux_state(full_states[:, starts])
  ctx = sim_ctx[:, None].expand(E, len(starts), sim_ctx.shape[-1])
  for k in range(1, K + 1):
    a = actions[:, starts + k - 1]
    off = None if table is None else table[motion_times[:, starts + k - 1]]
    flat = lambda x: x.reshape(E * len(starts), -1)  # noqa: E731
    aux_f, rs_f = dyn(flat(rs), flat(a), flat(aux), flat(ctx), None if off is None else flat(off))
    aux, rs = aux_f.reshape(E, len(starts), -1), rs_f.reshape(E, len(starts), -1)
    if k in horizons:
      gt = full_states[:, starts + k]
      gt_aux, gt_rs = rep.extract_aux_state(gt), rep.represent(gt)
      jp = rep.joint_state(rs)[..., : rep.num_joints]
      gjp = rep.joint_state(gt_rs)[..., : rep.num_joints]
      pc = rep.contact_logits(rs) > 0
      gc = rep.contact_logits(gt_rs) > 0
      out[f"k{k}"] = {
        "object_pos_err_m": float((aux[..., 7:10] - gt_aux[..., 7:10]).norm(dim=-1).mean()),
        "root_pos_err_m": float((aux[..., :3] - gt_aux[..., :3]).norm(dim=-1).mean()),
        "joint_pos_rmse_rad": float((jp - gjp).pow(2).mean().sqrt()),
        "contact_accuracy": float((pc == gc).float().mean()),
        "contact_positive_recall": float(((pc & gc).sum() / gc.sum().clamp(min=1))),
      }
  return out


def render_video(env, clip: A3Clip, qpos_seq: np.ndarray, ref_qpos: np.ndarray, info, path: Path, fps: float,
                 physics_label: str = "PHYSICS replay (learned policy)"):
  model = env.sim.mj_model
  data = mujoco.MjData(model)
  ref = mujoco.MjData(model)
  w, h = 640, 480
  renderer = mujoco.Renderer(model, h, w)
  option = mujoco.MjvOption()
  frames = []
  for t in range(len(qpos_seq)):
    tiles = []
    for d, q, label in ((data, qpos_seq[t], physics_label),
                        (ref, ref_qpos[t], "REFERENCE (Stage A, kinematic)")):
      d.qpos[:] = q
      mujoco.mj_forward(model, d)
      cam = mujoco.MjvCamera()
      root = q[:3]
      cam.lookat[:] = [root[0], root[1], max(root[2] - 0.25, 0.4)]
      cam.distance, cam.azimuth, cam.elevation = 3.2, 135.0, -18.0
      renderer.update_scene(d, cam, option)
      img = Image.fromarray(renderer.render())
      draw = ImageDraw.Draw(img)
      draw.rectangle([0, 0, w, 22], fill=(0, 0, 0))
      draw.text((6, 5), f"{label}  step={t:04d} clip_frame={int(info['frame'][t]):04d} t={t / fps:.2f}s",
                fill=(255, 255, 255))
      tiles.append(img)
    canvas = Image.new("RGB", (2 * w, h + 40), (20, 20, 20))
    canvas.paste(tiles[0], (0, 0))
    canvas.paste(tiles[1], (w, 0))
    ImageDraw.Draw(canvas).text(
      (8, h + 6),
      f"{clip.episode}  obj_err={info['object_pos'][t] * 100:.1f}cm  obj_rot={np.degrees(info['object_rot'][t]):.0f}deg"
      f"  contacts L/R={info['contact_left'][t]:.0f}/{info['contact_right'][t]:.0f}"
      f"  ref phase L/R={info['phase_left'][t]:.0f}/{info['phase_right'][t]:.0f}"
      f"  {'FLAG:' + info['flag'][t] if info['flag'][t] else ''}",
      fill=(255, 255, 0) if info["flag"][t] else (220, 220, 220),
    )
    frames.append(np.asarray(canvas))
  renderer.close()
  imageio.mimwrite(path, frames, fps=fps, quality=8, macro_block_size=8)


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--run", required=True, type=Path)
  p.add_argument("--clip", default=None, type=Path,
                 help="Evaluate on a specific single clip.json (required when --run trained on a suite)")
  p.add_argument("--checkpoint", default="latest")
  add_recipe_flags(p)
  p.add_argument("--out", required=True, type=Path)
  p.add_argument("--num-envs", type=int, default=16)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--no-video", action="store_true")
  p.add_argument("--policy", choices=("learned", "learned_ema", "zero"), default="learned",
                 help="zero = replay the reference (+ contact-phase grip closure) through the PD "
                      "actuators with zero residual actions: the no-learning baseline")
  p.add_argument("--seed", type=int, default=None,
                 help="environment seed (domain-randomisation draws); default: random, recorded in metrics")
  p.add_argument("--video-env", type=int, default=-1,
                 help="world rendered in the video (-1 = selected by --video-mode)")
  p.add_argument("--video-mode", choices=("median", "best_success"), default="best_success",
                 help="best_success = best-tracking 100%% successful world (fallback: median); median = median first-failure world")
  a = p.parse_args()

  run_args = load_eval_args(a.run, a)
  clip_target = a.clip if a.clip is not None else Path(run_args.clip)
  clip = A3Clip.load(clip_target)
  if isinstance(clip.motion_file, list):
    raise ValueError(f"{clip_target} is a multi-clip suite; pass --clip <episode/clip.json> to evaluate one episode")
  settings = env_kwargs(run_args)
  env_cfg = a3_objwm_env_cfg(clip, play=True, **settings)
  # Failure rules are evaluated as per-step flags with their real thresholds (see
  # failure_flags); the env's copies get unreachable thresholds so an episode is
  # never reset (and the object never re-written) mid-clip.
  for name in FAILURE_TERMS:
    env_cfg.terminations[name].params["threshold"] = 1e6
  env_cfg.scene.num_envs = a.num_envs
  if a.seed is not None:
    env_cfg.seed = a.seed
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=a.device))
  base = env.unwrapped
  runner_cfg = build_runner_cfg(run_args, f"eval_{clip.episode}")
  runner_cfg.buffer_size = 4
  runner_cfg.sampling_mode = "start"
  runner = ObjWMRunner(env=env, cfg=runner_cfg, task_id=f"eval-{clip.episode}", device=a.device)
  ckpt = a.run / "checkpoints" / a.checkpoint
  runner._wm.load_bundle(torch.load(ckpt / "world_model.pt", map_location=a.device))
  actor_file = ckpt / ("actor_ema.pt" if a.policy == "learned_ema" else "actor.pt")
  runner.policy_learner.actor.load_state_dict(torch.load(actor_file, map_location=a.device))
  actor = runner.policy_learner.actor.eval()
  runner._dynamics.eval()

  env.reset()
  command = base.command_manager.get_term("motion")
  robot = base.scene["robot"]
  sensor = base.scene[HAND_CONTACT_SENSOR]
  writes0 = command.object_write_count.clone()
  T = int(command.motion.time_step_total)
  E = base.num_envs
  rec = {k: [] for k in (
    "frame", "anchor_pos", "body_pos", "joint_pos", "object_pos", "object_rot", "object_lin_vel",
    "object_ang_vel", "contact_left", "contact_right", "phase_left", "phase_right", "mimic",
  )}
  flags = {k: [] for k in FAILURE_TERMS}
  qpos_all, sim_obj_pos_all, sim_obj_quat_all, full_states, actions_all, times_all = [], [], [], [], [], []
  qpos_init = base.sim.data.qpos.cpu().numpy().copy()
  sim_ctx = runner._sim_context.read(base)
  # Stop two frames before the clip end so the motion_end reset (which re-initialises
  # the episode) never happens inside the evaluated window. Episodes may start after
  # frame 0 (mop clips start at first hand contact).
  frame0 = int(command.time_steps[0].item())
  steps = T - 3 - frame0
  with torch.inference_mode():
    for step in range(steps):
      obs = env.get_observations()
      full = obs["full_state"].to(a.device)
      motion_times = command.time_steps.clone()
      rep_state = runner._representation.represent(full)
      aux_state = runner._representation.extract_aux_state(full)
      prev_action = base.action_manager.action.clone()
      actor_td = runner._build_sim_obs_td(rep_state, aux_state, obs["actor"], motion_times, sim_ctx, prev_action)
      actions = actor(actor_td)
      if a.policy == "zero":
        actions = torch.zeros_like(actions)
      applied = runner.wm_env.apply_action_lpf(actions, prev_action)
      full_states.append(full.clone())
      actions_all.append(applied.clone())
      times_all.append(motion_times.clone())
      env.step(applied)
      met = command.metrics
      found = (sensor.data.found > 0).float()
      left, right = found.chunk(2, -1)
      phase = command.motion.contact_phase[motion_times]
      for k, v in (
        ("frame", motion_times.float()), ("anchor_pos", met["error_anchor_pos"]),
        ("body_pos", met["error_body_pos"]), ("joint_pos", met["error_joint_pos"]),
        ("object_pos", met["error_object_pos"]), ("object_rot", met["error_object_rot"]),
        ("object_lin_vel", met["error_object_lin_vel"]), ("object_ang_vel", met["error_object_ang_vel"]),
        ("contact_left", left.amax(-1)), ("contact_right", right.amax(-1)),
        ("phase_left", phase[:, 0]), ("phase_right", phase[:, 1]), ("mimic", mimic_error(robot)),
      ):
        rec[k].append(v.float().cpu())
      for k, v in failure_flags(base).items():
        flags[k].append(v.cpu())
      qpos_all.append(base.sim.data.qpos.cpu().numpy().copy())
      sim_obj_pos_all.append((command.sim_object_pos_w - base.scene.env_origins).cpu().numpy().copy())
      sim_obj_quat_all.append(command.sim_object_quat_w.cpu().numpy().copy())
  R = {k: torch.stack(v, 1).numpy() for k, v in rec.items()}  # (E, T-1)
  F = {k: torch.stack(v, 1).numpy() for k, v in flags.items()}
  any_flag = np.any(np.stack(list(F.values())), axis=0)  # (E, T-1)
  first_fail = np.where(any_flag.any(1), any_flag.argmax(1), steps)
  success = ~any_flag.any(1)
  writes = (command.object_write_count - writes0).cpu().numpy()
  grasp = (R["phase_left"] + R["phase_right"]) > 0
  alive = np.arange(steps)[None] < first_fail[:, None]

  def agg(key, mask):
    v = R[key][mask]
    return {"mean": float(v.mean()) if v.size else None, "p95": float(np.percentile(v, 95)) if v.size else None}

  contact_match = 1.0 - 0.5 * (
    np.abs(R["contact_left"] - R["phase_left"]) + np.abs(R["contact_right"] - R["phase_right"])
  )
  R["contact_consistency"] = contact_match
  qpos_all = np.asarray(qpos_all)  # (steps, E, nq)
  succ_worlds = np.where(success)[0]
  if succ_worlds.size > 0:
    ref_rq = command.motion.root_quat_w.cpu().numpy()
    r_adr_q = robot.indexing.free_joint_q_adr.cpu().numpy()

    def _gz(q):
      qn = q / np.linalg.norm(q, axis=-1, keepdims=True)
      return -(1.0 - 2.0 * (qn[..., 1] ** 2 + qn[..., 2] ** 2))

    cand_rows = []
    for w in succ_worlds:
      qw = qpos_all[:, w]
      fr_w = np.minimum(R["frame"][w].astype(int) + 1, T - 1)
      r_aori = float(np.abs(_gz(qw[:, r_adr_q[3:7]]) - _gz(ref_rq[fr_w])).max()) / 0.80
      r_apos = float(R["anchor_pos"][w].max()) / 0.25
      r_opos = float(R["object_pos"][w].max()) / OBJECT_POS_TERMINATION_M
      r_orot = float(R["object_rot"][w].max()) / OBJECT_ORI_TERMINATION_RAD
      worst_r = max(r_apos, r_aori, r_opos, r_orot)
      t_score = (
        float(R["object_pos"][w].mean())
        + 0.15 * float(R["object_rot"][w].mean())
        + 0.50 * float(R["body_pos"][w].mean())
        + 0.10 * float(R["object_pos"][w, -1])
        + 0.05 * worst_r
      )
      cand_rows.append((int(w), worst_r, t_score))
    safe_rows = [c for c in cand_rows if c[1] <= 0.80]
    active_rows = safe_rows if safe_rows else cand_rows
    best_succ_env = min(active_rows, key=lambda c: c[2])[0]
  else:
    best_succ_env = None
  if a.video_env >= 0:
    vi = a.video_env
  elif a.video_mode == "best_success" and best_succ_env is not None:
    vi = best_succ_env
  else:
    vi = int(np.argsort(first_fail, kind="stable")[E // 2])
  summary = {
    "episode": clip.episode,
    "policy": a.policy,
    "checkpoint": str(ckpt),
    "env_seed": base.cfg.seed,
    "video_env": vi,
    "video_mode": a.video_mode,
    "best_success_env": best_succ_env,
    "first_failure_step_per_env": first_fail.tolist(),
    "num_envs": E,
    **settings,
    "action_lpf_profile": run_args.action_lpf_profile,
    "action_lpf_alpha": run_args.action_lpf_alpha,
    "clip_frames": T,
    "success_rate": float(success.mean()),
    "mean_first_failure_frame": float(first_fail.mean()),
    "evaluated_steps": steps,
    "start_frame": int(R["frame"][0, 0]),
    "completion_fraction_mean": float((first_fail / steps).mean()),
    "failure_causes": {k: int(F[k].any(1).sum()) for k in FAILURE_TERMS},
    "first_failure_causes": {
      k: int(sum(bool(F[k][w, first_fail[w]]) for w in range(E) if first_fail[w] < steps))
      for k in FAILURE_TERMS
    },
    "object_writes_during_episode": writes.tolist(),
    "no_object_teleport": bool((writes == 0).all()),
    "metrics_until_failure": {
      k: {"all": agg(k, alive), "grasp": agg(k, alive & grasp), "free": agg(k, alive & ~grasp)}
      for k in ("anchor_pos", "body_pos", "joint_pos", "object_pos", "object_rot",
                "object_lin_vel", "object_ang_vel", "contact_consistency", "mimic")
    },
    "metrics_full_clip": {
      k: agg(k, np.ones_like(alive)) for k in ("anchor_pos", "body_pos", "object_pos", "object_rot",
                                               "contact_consistency")
    },
    "final_object_pos_err_m": {"mean": float(R["object_pos"][:, -1].mean()),
                               "min": float(R["object_pos"][:, -1].min())},
  }
  fs = torch.stack(full_states, 1)
  acts = torch.stack(actions_all, 1)
  tms = torch.stack(times_all, 1)
  if a.policy in ("learned", "learned_ema"):
    summary["world_model_open_loop"] = wm_accuracy(runner, fs, acts, tms, sim_ctx)
  a.out.mkdir(parents=True, exist_ok=True)
  (a.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
  np.savez_compressed(
    a.out / "rollout.npz",
    qpos_init=qpos_init, qpos_env0=qpos_all[:, 0], qpos_all=qpos_all,
    sim_object_pos_w=np.asarray(sim_obj_pos_all, dtype=np.float32),
    sim_object_quat_w=np.asarray(sim_obj_quat_all, dtype=np.float32),
    **{f"{k}": v for k, v in R.items()},
    **{f"flag_{k}": v for k, v in F.items()}, first_fail=first_fail, success=success,
  )
  print(json.dumps({k: v for k, v in summary.items() if k not in ("metrics_until_failure",)}, indent=1))

  if not a.no_video:
    # Reference qpos in the same model (robot root + 63 joints + object pose).
    model = base.sim.mj_model
    motion = command.motion
    ref_q = np.tile(qpos_all[0, vi], (steps, 1))
    r_adr = robot.indexing.free_joint_q_adr.cpu().numpy()
    j_adr = robot.indexing.joint_q_adr.cpu().numpy()
    obj = base.scene[clip.object.name]
    # Recorded physics states are post-step: align them with reference frame t+1.
    fr = np.minimum(R["frame"][vi].astype(int) + 1, T - 1)
    ref_q[:, r_adr[:3]] = motion.root_pos_w[fr].cpu().numpy()
    ref_q[:, r_adr[3:7]] = motion.root_quat_w[fr].cpu().numpy()
    ref_q[:, j_adr] = motion.joint_pos[fr].cpu().numpy()
    if obj.is_fixed_base and obj.is_articulated:
      oj_adr = obj.indexing.joint_q_adr.cpu().numpy()
      if motion.object_joint_pos is not None:
        ref_q[:, oj_adr] = motion.object_joint_pos[fr].cpu().numpy()
    else:
      o_adr = obj.indexing.free_joint_q_adr.cpu().numpy()
      ref_q[:, o_adr[:3]] = motion.object_pos_w[fr].cpu().numpy()
      ref_q[:, o_adr[3:7]] = motion.object_quat_w[fr].cpu().numpy()
    labels = [""] * steps
    for t in range(steps):
      hit = [k for k in FAILURE_TERMS if F[k][vi, t]]
      labels[t] = ",".join(hit)
    info = {k: R[k][vi] for k in ("frame", "object_pos", "object_rot", "contact_left", "contact_right",
                                 "phase_left", "phase_right")}
    info["flag"] = labels
    tag = (
      "learned EMA policy"
      if a.policy == "learned_ema"
      else ("learned policy" if a.policy == "learned" else "zero residual = reference+grip replay")
    )
    render_video(base, clip, qpos_all[:, vi], ref_q, info, a.out / f"{clip.episode}_physics_vs_reference.mp4",
                 fps=float(motion.fps), physics_label=f"PHYSICS ({tag}) world {vi}")
    del model
  env.close()


if __name__ == "__main__":
  main()
