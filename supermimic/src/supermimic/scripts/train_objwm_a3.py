"""Train SuperMimic-ObjWM-A3 on one Stage A clip or a multi-clip suite (1 GPU or multi-GPU DDP via torchrun).

World model (robot + object + contact prediction) and policy are trained jointly by
:class:`supermimic.runners.objwm_runner.ObjWMRunner`; the policy is optimised by
BPTT / actor-critic *through the learned world model* (no model-free PPO).

Examples:
  # Single clip, single GPU:
  WANDB_MODE=disabled python -m supermimic.scripts.train_objwm_a3 \
    --clip data/objwm/t2_02/clip.json --out runs/stage_b/train/t2_02 --minutes 180

  # 6-clip suite, 4-GPU DDP (4 x 1024 = 4096 parallel envs):
  WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
    -m supermimic.scripts.train_objwm_a3 \
    --clips data/objwm_shared/t2_01/clip.json ... data/objwm_shared/t2_06/clip.json \
    --suite-name box_6clip --out runs/stage_b_joint/box_6clip --minutes 180 --num-envs 1024
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
from supermimic.learners.wm_learner import WorldModelLearnerCfg
from supermimic.recipes import add_recipe_flags, env_kwargs, resolve_train_args
from supermimic.runners.objwm_runner import ObjWMRunner
from supermimic.runners.reset_sampling import ReturnSamplerCfg
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.tasks.a3.assets import NUM_HAND_CONTACT_SLOTS
from supermimic.tasks.a3.env_cfg import A3Clip, a3_objwm_env_cfg, clip_has_static_object_contact


def build_runner_cfg(a: argparse.Namespace, run_name: str) -> SuperMimicRunnerCfg:
  if not hasattr(a, "action_lpf_profile"):
    a, _ = resolve_train_args(a)
  contacts = getattr(a, "object_contacts", NUM_HAND_CONTACT_SLOTS)
  rep_name = getattr(a, "representation", None)
  if not rep_name:
    if contacts == 24:
      rep_name = "gencoord_object_room_pose"
    elif getattr(a, "scene_pose", "off") == "on":
      rep_name = "gencoord_object_scene"
    else:
      rep_name = "gencoord_object"
  return SuperMimicRunnerCfg(
    run_name=run_name,
    representation=rep_name,
    object_contacts=contacts,
    actor_obs="rep_state",
    history_length=1,
    action_lpf_alpha=getattr(a, "action_lpf_alpha", 1.0),
    action_lpf_profile=a.action_lpf_profile,
    lr_schedule=a.lr_schedule,
    lr_hold_frac=a.lr_hold_frac,
    lr_min_ratio=a.lr_min_ratio,
    max_iterations=a.max_iterations,
    mask_clip_end=a.mask_clip_end,
    return_sampler=ReturnSamplerCfg(tail_share=a.tail_sample_share),
    buffer_size=a.buffer_size,
    log_interval=a.log_interval,
    save_interval=a.save_interval,
    replay_ratio=a.replay_ratio,
    termination_softness=a.termination_softness,
    dynamics_hidden_dims=tuple(a.dynamics_hidden),
    actor_hidden_dims=tuple(a.actor_hidden),
    wm=WorldModelLearnerCfg(
      lr=a.wm_lr,
      batch_size=a.wm_batch_size,
      horizon=a.wm_horizon,
      num_batches=a.wm_num_batches,
      contact_loss_weight=a.contact_loss_weight,
    ),
    policy=ActorCriticPolicyLearnerCfg(
      lr=a.policy_lr,
      batch_size=a.policy_batch_size,
      horizon=a.policy_horizon,
    ),
    slot_mix={"motion": 1.0, "velocity": 0.0},
    sampling_mode=getattr(a, "sampling_mode", "return"),
  )


def load_warmstart(
  runner: ObjWMRunner,
  init_from: Path,
  *,
  device: str,
  init_mode: str = "full",
  actor_source: str = "ema",
  init_critic: str = "keep",
  norm_count_cap: float | None = None,
  child_recipe: dict | None = None,
  child_plant_fp: str | None = None,
  allow_plant_mismatch: bool = False,
) -> dict:
  """Load verified parent weights into a child runner with strict compatibility checks.

  - `init_mode='wm_only'` loads only `world_model.pt` (leaving actor/EMA/critic fresh).
  - `init_mode='full'` loads WM + actor + EMA (both initialized from `actor_ema.pt` when
    `actor_source='ema'` so child step 0 matches deployed parent EMA!) + optional critic.
  - `norm_count_cap` optionally caps inherited `EmpiricalNormalization.count` in place while
    preserving exact initial `_mean/_var/_std` (zero step-0 output drift).
  """
  ckpt_dir = Path(init_from).resolve()
  if not ckpt_dir.is_dir():
    raise FileNotFoundError(f"Warm-start checkpoint directory not found: {ckpt_dir}")

  # Check parent train_config.json for recipe & physical plant compatibility when discoverable
  parent_cfg_path = ckpt_dir.parent.parent / "train_config.json"
  parent_recipe_checked = False
  parent_plant_checked = False
  if parent_cfg_path.is_file() and not allow_plant_mismatch:
    p_cfg = json.loads(parent_cfg_path.read_text())
    p_rec = p_cfg.get("recipe") or {}
    if child_recipe and p_rec:
      def _rec_val(rec: dict, key: str):
        if key in rec:
          return rec[key]
        rew = rec.get("reward")
        if isinstance(rew, dict) and key in rew:
          return rew[key]
        return None
      for key in ("pd_mode", "smooth_mode", "action_lpf_profile", "tracking_mode", "object_contacts"):
        pv = _rec_val(p_rec, key)
        cv = _rec_val(child_recipe, key)
        if pv is not None and cv is not None and pv != cv:
          raise ValueError(
            f"Warm-start recipe mismatch on {key!r}: parent={pv!r} vs child={cv!r} "
            f"(pass --allow-plant-mismatch to override)"
          )
      parent_recipe_checked = True
    p_fp = p_cfg.get("plant_fingerprint")
    if child_plant_fp and p_fp:
      if p_fp != child_plant_fp:
        raise ValueError(
          f"Warm-start physical plant mismatch: parent={p_fp[:12]} vs child={child_plant_fp[:12]} "
          f"(pass --allow-plant-mismatch to override)"
        )
      parent_plant_checked = True

  loaded: list[str] = []
  wm_file = ckpt_dir / "world_model.pt"
  if not wm_file.is_file():
    raise FileNotFoundError(f"Missing required {wm_file}")
  runner._wm.load_bundle(torch.load(wm_file, map_location=device))
  loaded.append("world_model")

  resolved_actor_file = None
  if init_mode == "full":
    ema_file = ckpt_dir / "actor_ema.pt"
    online_file = ckpt_dir / "actor.pt"
    if actor_source == "ema" and ema_file.is_file():
      actor_sd = torch.load(ema_file, map_location=device)
      resolved_actor_file = str(ema_file)
      runner.policy_learner.actor.load_state_dict(actor_sd)
      runner.actor_ema.load_state_dict(actor_sd)
      loaded.extend(["actor(from_ema)", "actor_ema"])
    else:
      if not online_file.is_file():
        raise FileNotFoundError(f"Missing required {online_file}")
      actor_sd = torch.load(online_file, map_location=device)
      resolved_actor_file = str(online_file)
      runner.policy_learner.actor.load_state_dict(actor_sd)
      runner.actor_ema.load_state_dict(
        torch.load(ema_file, map_location=device) if ema_file.is_file() else actor_sd
      )
      loaded.extend(["actor(from_online)", "actor_ema"])

    critic = getattr(runner.policy_learner, "critic", None)
    critic_file = ckpt_dir / "critic.pt"
    if init_critic == "keep" and critic is not None:
      if not critic_file.is_file():
        raise FileNotFoundError(f"Requested --init-critic keep, but {critic_file} is missing")
      critic.load_state_dict(torch.load(critic_file, map_location=device))
      loaded.append("critic")

  capped_norms = 0
  if norm_count_cap is not None:
    if norm_count_cap < 0:
      raise ValueError(f"--warmstart-norm-count-cap must be >= 0, got {norm_count_cap}")
    with torch.no_grad():
      for n in runner.all_normalizers():
        cnt = getattr(n, "count", None)
        if isinstance(cnt, torch.Tensor) and float(cnt.item()) > norm_count_cap:
          cnt.fill_(int(norm_count_cap) if not cnt.is_floating_point() else float(norm_count_cap))
          capped_norms += 1

  return {
    "init_from": str(ckpt_dir),
    "init_mode": init_mode,
    "actor_source": actor_source,
    "resolved_actor_file": resolved_actor_file,
    "init_critic": init_critic,
    "loaded_components": loaded,
    "norm_count_cap": norm_count_cap,
    "capped_normalizers": capped_norms,
    "parent_recipe_checked": parent_recipe_checked,
    "parent_plant_checked": parent_plant_checked,
  }


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--clip", default=None, type=Path, help="Single clip.json or suite.json")
  p.add_argument("--clips", nargs="+", type=Path, default=None, help="Multiple clip.json files to train jointly")
  p.add_argument("--suite-name", default=None, help="Suite identifier when --clips is used")
  p.add_argument("--out", required=True, type=Path)
  p.add_argument("--minutes", type=float, default=60.0)
  p.add_argument("--num-envs", type=int, default=1024)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--device", default=None)
  p.add_argument("--buffer-size", type=int, default=1200)
  p.add_argument("--log-interval", type=int, default=50)
  p.add_argument("--save-interval", type=int, default=500)
  p.add_argument("--snapshot-every", type=int, default=5000)
  p.add_argument("--termination-softness", type=float, default=0.05)
  p.add_argument("--dynamics-hidden", type=int, nargs="+", default=[2048, 2048, 2048])
  p.add_argument("--actor-hidden", type=int, nargs="+", default=[2048, 1024, 512, 256])
  p.add_argument("--wm-lr", type=float, default=2e-4)
  p.add_argument("--wm-batch-size", type=int, default=2048)
  p.add_argument("--wm-horizon", type=int, default=8)
  p.add_argument("--wm-num-batches", type=int, default=10)
  p.add_argument("--contact-loss-weight", type=float, default=1.0)
  p.add_argument("--policy-lr", type=float, default=2e-4)
  p.add_argument("--policy-batch-size", type=int, default=2048)
  p.add_argument("--policy-horizon", type=int, default=32)
  p.add_argument("--init-from", type=Path, default=None,
                 help="Warm start: checkpoint dir with world_model.pt / actor.pt / actor_ema.pt / critic.pt")
  p.add_argument("--init-mode", choices=("full", "wm_only"), default="full",
                 help="Warm start components: 'full' (WM + actor + optional critic) or 'wm_only'")
  p.add_argument("--init-actor-source", choices=("ema", "online"), default="ema",
                 help="Which parent actor weights initialize child online+EMA actor ('ema' preserves deployed parent)")
  p.add_argument("--init-critic", choices=("keep", "reset"), default="keep",
                 help="Whether to load parent critic.pt or reset critic fresh on warm start")
  p.add_argument("--warmstart-norm-count-cap", type=float, default=None,
                 help="Optional cap on inherited EmpiricalNormalization.count (preserves initial _mean/_var/_std)")
  p.add_argument("--allow-plant-mismatch", action="store_true",
                 help="Bypass parent/child recipe & plant fingerprint verification on warm start")
  p.add_argument("--sampling-mode", choices=("return", "uniform", "adaptive", "start"), default="return",
                 help="Reset bin sampling mode ('uniform' keeps balanced coverage across multi-clip suites)")
  p.add_argument("--scene-pose", choices=("auto", "on", "off"), default="auto",
                 help="Include world room pose in rep_state & actor goal ('auto' enables when object contacts non-floor static scene geometry)")
  add_recipe_flags(p)
  a, recipe = resolve_train_args(p.parse_args())

  if (a.clip is None) == (a.clips is None):
    raise ValueError("Pass exactly one of --clip or --clips")

  world_size = int(os.environ.get("WORLD_SIZE", "1"))
  use_ddp = world_size > 1
  if use_ddp:
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"
    dist.init_process_group("nccl", device_id=torch.device(device))
  else:
    rank = 0
    device = setup_device(a.device)

  try:
    if a.clips is not None:
      suite_path = a.out / "suite.json"
      if rank == 0:
        a.out.mkdir(parents=True, exist_ok=True)
        suite_doc = {
          "schema": "supermimic-objwm-a3-suite/v1",
          "suite": a.suite_name or f"suite_{len(a.clips)}clips",
          "clips": [str(cp.resolve()) for cp in a.clips],
        }
        suite_path.write_text(json.dumps(suite_doc, indent=2) + "\n")
      if use_ddp:
        dist.barrier()
      clip_path = suite_path
      a.clip = suite_path
    else:
      clip_path = a.clip

    # Distinct env/sampling seeds per rank so DDP ranks collect independent trajectories.
    env_seed = a.seed + rank * 1009
    random.seed(env_seed)
    np.random.seed(env_seed)
    torch.manual_seed(env_seed)

    clip = A3Clip.load(clip_path)
    scene_pose_mode = getattr(a, "scene_pose", "auto")
    if scene_pose_mode == "auto":
      a.scene_pose = "on" if clip_has_static_object_contact(clip) else "off"
    env_cfg = a3_objwm_env_cfg(clip, play=False, **env_kwargs(a))
    env_cfg.seed = env_seed
    env_cfg.commands["motion"].sampling_mode = (
      "external" if a.sampling_mode == "return" else a.sampling_mode
    )
    run_name = f"objwm_a3_{clip.episode}"
    runner_cfg = build_runner_cfg(a, run_name)
    if rank == 0:
      a.out.mkdir(parents=True, exist_ok=True)
      (a.out / "train_config.json").write_text(
        json.dumps(
          {
            "recipe": asdict(recipe),
            "args": {
              k: ([str(x) for x in v] if isinstance(v, list) else (str(v) if isinstance(v, Path) else v))
              for k, v in vars(a).items()
            },
            "world_size": world_size,
            "total_envs": a.num_envs * world_size,
            "runner": asdict(runner_cfg),
            "clip": json.loads(clip_path.read_text()),
          },
          indent=2,
          default=str,
        )
        + "\n"
      )
    env = create_env(env_cfg, a.num_envs, device)
    runner = ObjWMRunner(
      env=env,
      cfg=runner_cfg,
      task_id=f"SuperMimic-ObjWM-A3-{clip.episode}",
      registry_name=None,
      device=device,
    )
    plant_fp = clip.plant_fingerprint() if hasattr(clip, "plant_fingerprint") else None
    if a.init_from is not None:
      ws_info = load_warmstart(
        runner,
        a.init_from,
        device=device,
        init_mode=a.init_mode,
        actor_source=a.init_actor_source,
        init_critic=a.init_critic,
        norm_count_cap=a.warmstart_norm_count_cap,
        child_recipe=asdict(recipe),
        child_plant_fp=plant_fp,
        allow_plant_mismatch=a.allow_plant_mismatch,
      )
      if use_ddp:
        runner.broadcast_parameters(src=0)
      if rank == 0:
        cfg_p = a.out / "train_config.json"
        if cfg_p.is_file():
          doc = json.loads(cfg_p.read_text())
          doc["plant_fingerprint"] = plant_fp
          doc["warmstart"] = ws_info
          cfg_p.write_text(json.dumps(doc, indent=2, default=str) + "\n")
        print(f"[INFO] Warm-started from {a.init_from}: {ws_info}")
    elif rank == 0:
      cfg_p = a.out / "train_config.json"
      if cfg_p.is_file():
        doc = json.loads(cfg_p.read_text())
        doc["plant_fingerprint"] = plant_fp
        cfg_p.write_text(json.dumps(doc, indent=2, default=str) + "\n")
    runner.run_budget(a.out, a.minutes, a.snapshot_every)
  finally:
    if use_ddp and dist.is_initialized():
      dist.barrier()
      dist.destroy_process_group()


if __name__ == "__main__":
  main()
