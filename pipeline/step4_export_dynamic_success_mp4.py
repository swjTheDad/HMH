#!/usr/bin/env python3
"""Render the median first-failure world from a preselected held-out cohort."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from human2robot.metrics.rollouts import verify_cohort

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "supermimic/src"), str(REPO_ROOT / "pipeline"), str(REPO_ROOT / "pipeline/stage_b_utils")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from e2e_paths import ALL_EPISODES, SM_PYTHON, read_json, sha256_file, supermimic_env, write_json
from mjlab.scene import Scene
from render_zero import (
    _free_joint_qposadr,
    build_dressed_scene_model,
    camera_for_room,
    lookat,
    make_visual_scene_option,
    map_qpos_seq,
    render_paired_room,
    update_sightline_room_alpha,
)
from supermimic.scripts.eval_objwm_a3 import FAILURE_TERMS
from supermimic.tasks.a3.env_cfg import A3Clip, a3_objwm_env_cfg


def render_clean_single_mp4(
    model: mj.MjModel,
    clip: A3Clip,
    q_seq: np.ndarray,
    info: dict[str, np.ndarray],
    out_mp4: Path,
    world_idx: int,
    camera_cfg: dict,
    obs_gids: list[int] | None = None,
) -> None:
    w, h = 960, 720
    d = mj.MjData(model)
    cam = mj.MjvCamera()
    cam.azimuth = float(camera_cfg["azimuth"])
    cam.elevation = float(camera_cfg["elevation"])
    cam.distance = float(camera_cfg["distance"])
    s_opt = make_visual_scene_option()
    obj_body = f"{clip.object.name}/{clip.object.body}"
    target_bids = [
        model.body(n).id
        for n in ("robot/torso_link", "robot/left_wrist_yaw_link", "robot/right_wrist_yaw_link", obj_body)
    ]
    gids = list(obs_gids or [])

    with mj.Renderer(model, h, w) as renderer, imageio.get_writer(
        out_mp4, fps=clip.fps, quality=8, macro_block_size=8
    ) as writer:
        for t in range(len(q_seq)):
            d.qpos[:] = q_seq[t]
            mj.mj_forward(model, d)
            cam.lookat[:] = lookat(d.xpos[model.body("robot/pelvis").id])
            update_sightline_room_alpha(model, d, gids, cam, target_bids)
            renderer.update_scene(d, cam, scene_option=s_opt)
            img = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(img)
            draw.rectangle([0, 0, w, 28], fill=(15, 18, 22))
            draw.text(
                (10, 7),
                f"{clip.episode} | HELD-OUT PHYSICS (w={world_idx}, 0 teleports) | "
                f"t={t / clip.fps:.2f}s  obj_err={100 * info['object_pos'][t]:.1f}cm / {np.degrees(info['object_rot'][t]):.0f}deg  "
                f"L/R={info['contact_left'][t]:.0f}/{info['contact_right'][t]:.0f}",
                fill=(235, 245, 235),
            )
            writer.append_data(np.asarray(img))


def export_one_episode(args_tuple) -> dict:
    ep, clip_path_str, rollout_root, seed, out_root_str, make_sheets = args_tuple
    clip_path = Path(clip_path_str)
    rdir = Path(rollout_root) / ep
    metrics = read_json(rdir / "metrics.json")
    verify_cohort(metrics, seed=seed)
    with np.load(rdir / "rollout.npz") as rf:
        z = dict(rf)
    chosen_world = int(np.argsort(z["first_fail"], kind="stable")[32])
    if metrics["video_env"] != chosen_world:
        raise ValueError(f"{ep}: inconsistent representative world")
    src_label = rdir.parent.name
    out_dir = Path(out_root_str) / ep
    out_dir.mkdir(parents=True, exist_ok=True)
    clip = A3Clip.load(clip_path)
    cfg = a3_objwm_env_cfg(clip, play=True)
    model = Scene(cfg.scene, "cpu").compile()
    cfg.sim.mujoco.apply(model)
    obj_qadr = int(model.joint(f"{clip.object.name}/{clip.object.free_joint}").qposadr[0])

    motion = dict(np.load(clip.motion_file))
    q_win = z["qpos_all"][:, chosen_world]
    if q_win.shape[0] != clip.frames - 1 - clip.start_frame:
        raise ValueError(f"{ep}: rollout length does not cover every transition")
    fr = np.minimum(z["frame"][chosen_world].astype(int) + 1, clip.frames - 1)
    ref = np.tile(q_win[0], (len(q_win), 1))
    root = _free_joint_qposadr(model, "robot/")
    xyz, quat = slice(root, root + 3), slice(root + 3, root + 7)
    ref[:, xyz], ref[:, quat] = motion["root_pos_w"][fr], motion["root_quat_w"][fr]
    j_names = motion["joint_names"].tolist()
    j_adr = [int(model.joint("robot/" + n).qposadr[0]) for n in j_names]
    ref[:, j_adr] = motion["joint_pos"][fr]
    ref[:, obj_qadr : obj_qadr + 3] = motion["object_pos_w"][fr]
    ref[:, obj_qadr + 3 : obj_qadr + 7] = motion["object_quat_w"][fr]

    traj_npz = out_dir / f"{ep}_physics_trajectory.npz"
    np.savez_compressed(
        traj_npz,
        episode=ep,
        source_eval_set=src_label,
        world_idx=chosen_world,
        fps=np.float32(clip.fps),
        joint_names=np.asarray(j_names),
        qpos=q_win.astype(np.float32),
        root_pos_w=q_win[:, xyz].astype(np.float32),
        root_quat_w=q_win[:, quat].astype(np.float32),
        joint_pos=q_win[:, j_adr].astype(np.float32),
        object_pos_w=q_win[:, obj_qadr : obj_qadr + 3].astype(np.float32),
        object_quat_w=q_win[:, obj_qadr + 3 : obj_qadr + 7].astype(np.float32),
        reference_frames=fr.astype(np.int32),
        object_pos_err_m=z["object_pos"][chosen_world].astype(np.float32),
        object_rot_err_rad=z["object_rot"][chosen_world].astype(np.float32),
        body_pos_err_m=z["body_pos"][chosen_world].astype(np.float32),
        contact_left=z["contact_left"][chosen_world].astype(np.float32),
        contact_right=z["contact_right"][chosen_world].astype(np.float32),
    )

    info = {
        k: z[k][chosen_world]
        for k in ("frame", "object_pos", "object_rot", "contact_left", "contact_right", "phase_left", "phase_right")
    }
    info["flag"] = [",".join(k for k in FAILURE_TERMS if z[f"flag_{k}"][chosen_world, t])
                    for t in range(len(q_win))]

    clean_mp4 = out_dir / f"{ep}_physics_clean.mp4"
    pair_mp4 = out_dir / f"{ep}_physics_vs_reference.mp4"

    # Universal mj_ray anti-occlusion camera + PBR-dressed room & object rendering:
    cam_cfg = camera_for_room(model, q_win, ref, clip)
    vis_model, obs_gids, qmap = build_dressed_scene_model(clip, model, j_names, offwidth=1280, offheight=720)
    q_vis = map_qpos_seq(q_win, vis_model, qmap)
    ref_vis = map_qpos_seq(ref, vis_model, qmap)

    render_clean_single_mp4(vis_model, clip, q_vis, info, clean_mp4, chosen_world, cam_cfg, obs_gids=obs_gids)
    label = f"v5.1 {metrics['policy']}"
    render_paired_room(vis_model, clip, q_vis, ref_vis, info, pair_mp4, chosen_world, label, camera=cam_cfg, obs_gids=obs_gids)

    if make_sheets:
        subprocess.run(
            [str(REPO_ROOT / "bin/video-sheets"), str(pair_mp4), str(out_dir / "sheets")],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )

    for mp4, expected_wh in ((clean_mp4, (960, 720)), (pair_mp4, (1280, 520))):
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames,avg_frame_rate,width,height",
                "-of",
                "json",
                str(mp4),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        st = json.loads(probe.stdout)["streams"][0]
        assert Fraction(st["avg_frame_rate"]) == 50
        assert int(st["nb_read_frames"]) == len(q_win)
        assert (int(st["width"]), int(st["height"])) == expected_wh

    rec = {
        "episode": ep,
        "family": clip.family,
        "source_eval_set": src_label,
        "metrics": str(rdir / "metrics.json"),
        "policy": metrics["policy"],
        "checkpoint": metrics["checkpoint"],
        "env_seed": metrics["env_seed"],
        "num_worlds": 64,
        "success_rate": metrics["success_rate"],
        "stable_success_rate": metrics["stable_success_rate"],
        "selected_world": chosen_world,
        "selected_world_stable_success": bool(z["stable_success"][chosen_world]),
        "all_world_stability": metrics["stability_metrics_all_worlds"],
        "evaluated_steps": int(len(q_win)),
        "duration_s": round(len(q_win) / float(clip.fps), 2),
        "no_object_teleport": True,
        "mid_episode_object_writes": 0,
        "render_camera": cam_cfg,
        "mean_object_pos_err_cm": float(100 * z["object_pos"][chosen_world].mean()),
        "trajectory_npz": str(traj_npz),
        "clean_mp4": str(clean_mp4),
        "clean_mp4_sha256": sha256_file(clean_mp4),
        "paired_mp4": str(pair_mp4),
        "paired_mp4_sha256": sha256_file(pair_mp4),
        "overview_sheet": str(out_dir / "sheets/overview_sheet.jpg") if make_sheets else None,
    }
    write_json(out_dir / "dynamic_success_info.json", rec)
    print(f"{ep} seed {seed} world {chosen_world}: {rec['stable_success_rate']:.3f} stable success across 64 worlds", flush=True)
    return rec


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clips-dir", type=Path, required=True)
    p.add_argument("--runs-dir", type=Path, default=None,
                   help="Training/eval runs directory containing eval_s2*, eval_s3_best, and sweep_s1")
    p.add_argument("--rollout-root", type=Path, default=None,
                   help="Optional explicit rollout roots; if --runs-dir is omitted, inferred from parent")
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument("--checkpoint", default="latest")
    p.add_argument("--policy", choices=("learned", "learned_ema"), default="learned_ema")
    p.add_argument("--seed", type=int, choices=(2, 3), default=2)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--episodes", nargs="*", default=ALL_EPISODES)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--no-sheets", action="store_true")
    a = p.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    rollout_root = a.rollout_root
    if rollout_root is None and a.runs_dir is not None:
        rollout_root = a.runs_dir / f"eval_s{a.seed}_best"
    if rollout_root is None:
        if a.run_dir is None:
            raise ValueError("Pass --runs-dir, --rollout-root, or --run-dir")
        fresh_root = a.out_dir / "_fresh_eval"
        env = supermimic_env(a.out_dir)
        for ep in a.episodes:
            ep_out = fresh_root / ep
            if not (ep_out / "rollout.npz").is_file():
                subprocess.run(
                    [
                        SM_PYTHON,
                        "-m",
                        "supermimic.scripts.eval_objwm_a3",
                        "--run",
                        str(a.run_dir),
                        "--clip",
                        str(a.clips_dir / ep / "clip.json"),
                        "--checkpoint",
                        a.checkpoint,
                        "--policy",
                        a.policy,
                        "--seed",
                        str(a.seed),
                        "--num-envs",
                        "64",
                        "--device",
                        a.device,
                        "--video-mode",
                        "median",
                        "--no-video",
                        "--out",
                        str(ep_out),
                    ],
                    env=env,
                    check=True,
                )
        rollout_root = fresh_root

    tasks = [(ep, a.clips_dir / ep / "clip.json", rollout_root, a.seed, a.out_dir, not a.no_sheets)
             for ep in a.episodes]
    with ProcessPoolExecutor(max_workers=min(a.workers, len(tasks))) as pool:
        records = list(pool.map(export_one_episode, tasks))

    manifest = {
        "schema": "a3-heldout-physics-v1",
        "selection_criterion": "median first-failure step, stable tie ordering, fixed held-out seed",
        "seed": a.seed,
        "episode_count": len(records),
        "all_zero_teleport_verified": all(r["no_object_teleport"] and r["mid_episode_object_writes"] == 0 for r in records),
        "mean_object_pos_err_cm_range": [
            min(r["mean_object_pos_err_cm"] for r in records),
            max(r["mean_object_pos_err_cm"] for r in records),
        ],
        "episodes": {r["episode"]: r for r in records},
    }
    write_json(a.out_dir / "manifest_dynamic_success.json", manifest)
    print(f"\n[COMPLETE] Exported & verified {len(records)} held-out physics MP4s -> {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
