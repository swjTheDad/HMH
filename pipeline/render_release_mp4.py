#!/usr/bin/env python3
"""Manifest-driven front-view 50 fps MP4 renderer for any cluster release (`dataset.json`).

Zero import-time filesystem side effects. Consumes each episode's locked strict-stable world
trajectory (`strict_trajectory_npz` or held-out `s2`/`s3` rollout), aligns Stage A V3 reference
cleanly to post-step `frame + 1`, selects an unobstructed geometry-aware front camera inside the
frozen PBR room, and concatenates all clips into one MP4.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "supermimic" / "src"))

from mjlab.scene import Scene  # noqa: E402
from supermimic.tasks.a3.env_cfg import A3Clip, a3_objwm_env_cfg  # noqa: E402

FONT_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"


def _quat_forward_xy(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)], axis=-1)


def _build_ref_qpos(clip: A3Clip, frames_idx: np.ndarray, nq: int, model: mujoco.MjModel | None = None) -> np.ndarray:
    m = np.load(clip.motion_file)
    idx = np.clip(np.rint(frames_idx).astype(np.int64), 0, len(m["joint_pos"]) - 1)
    T = len(idx)
    ref = np.zeros((T, nq), dtype=np.float64)
    if model is not None:
        ref[:] = model.qpos0[None, :]
    ref[:, 0:3] = m["root_pos_w"][idx]
    ref[:, 3:7] = m["root_quat_w"][idx]
    nj = m["joint_pos"].shape[1]
    ref[:, 7 : 7 + nj] = m["joint_pos"][idx]
    if clip.object.free_joint is None and clip.object.articulated_joint_names and "object_joint_pos" in m.files:
        if model is not None:
            adrs = [int(model.joint(f"{clip.object.name}/{jn}").qposadr[0]) for jn in clip.object.articulated_joint_names]
            ref[:, adrs] = m["object_joint_pos"][idx]
        elif nq >= 7 + nj + len(clip.object.articulated_joint_names):
            k = len(clip.object.articulated_joint_names)
            ref[:, 7 + nj : 7 + nj + k] = m["object_joint_pos"][idx]
    elif nq >= 7 + nj + 7:
        ref[:, 7 + nj : 7 + nj + 3] = m["object_pos_w"][idx]
        ref[:, 7 + nj + 3 : 7 + nj + 7] = m["object_quat_w"][idx]
    return ref


def _choose_front_camera(model: mujoco.MjModel, qref: np.ndarray, obj_name: str = "") -> tuple[float, float, float]:
    data = mujoco.MjData(model)
    geomgroup = np.ones(6, dtype=np.uint8)
    fwd = _quat_forward_xy(qref[:, 3:7])
    mean_f = fwd.mean(axis=0)
    if np.linalg.norm(mean_f) < 1e-4:
        mean_f = fwd[0]
    yaw_deg = float(np.degrees(np.arctan2(mean_f[1], mean_f[0])))
    ideal_az = (yaw_deg + 180.0) % 360.0

    # Identify dynamic (robot + manipulated object) geoms vs static room/furniture occluders.
    obj_prefix = f"{obj_name}/" if obj_name else ""
    dynamic_geoms: set[int] = set()
    for gid in range(model.ngeom):
        gn = model.geom(gid).name or ""
        if gn.startswith("robot/") or (obj_prefix and gn.startswith(obj_prefix)):
            dynamic_geoms.add(gid)

    sample_ts = np.linspace(0, len(qref) - 1, 7, dtype=int)
    best_score = -1e9
    best_cam = (ideal_az, 2.7, -14.0)
    deltas = (
        0.0, 15.0, -15.0, 25.0, -25.0, 35.0, -35.0, 45.0, -45.0,
        60.0, -60.0, 75.0, -75.0, 90.0, -90.0, 105.0, -105.0,
        120.0, -120.0, 135.0, -135.0, 150.0, -150.0, 165.0, -165.0, 180.0,
    )
    for delta in deltas:
        az = (ideal_az + delta) % 360.0
        az_rad, el_rad = np.radians(az), np.radians(-14.0)
        dir_to_cam = np.array([
            -np.cos(el_rad) * np.cos(az_rad),
            -np.cos(el_rad) * np.sin(az_rad),
            -np.sin(el_rad),
        ], dtype=np.float64)
        # Conical frustum rays (center + +/-8 deg horizontal + vertical) from lookat so corridor
        # side walls near the robot don't shrink distance, while cabinet edges in front of the camera are rejected.
        ray_dirs = (
            dir_to_cam,
            np.array([-np.cos(el_rad) * np.cos(az_rad + np.radians(8.0)), -np.cos(el_rad) * np.sin(az_rad + np.radians(8.0)), -np.sin(el_rad)], dtype=np.float64),
            np.array([-np.cos(el_rad) * np.cos(az_rad - np.radians(8.0)), -np.cos(el_rad) * np.sin(az_rad - np.radians(8.0)), -np.sin(el_rad)], dtype=np.float64),
            np.array([-np.cos(el_rad + np.radians(6.0)) * np.cos(az_rad), -np.cos(el_rad + np.radians(6.0)) * np.sin(az_rad), -np.sin(el_rad + np.radians(6.0))], dtype=np.float64),
        )
        min_clear = 99.0
        for t in sample_ts:
            data.qpos[:] = qref[t, : model.nq]
            mujoco.mj_forward(model, data)
            root = qref[t, :3]
            lookat = np.array([root[0], root[1], max(root[2] - 0.15, 0.55)], dtype=np.float64)
            for rdir in ray_dirs:
                # Step ray past dynamic robot/object geoms to find the FIRST static room/wall/cabinet hit.
                traveled = 0.25
                clear = 6.0
                for _ in range(6):
                    origin = lookat + traveled * rdir
                    geomid = np.array([-1], dtype=np.int32)
                    hit_dist = mujoco.mj_ray(model, data, origin, rdir, geomgroup, 1, -1, geomid)
                    if hit_dist < 0 or geomid[0] < 0:
                        break
                    if int(geomid[0]) not in dynamic_geoms:
                        clear = traveled + float(hit_dist)
                        break
                    traveled += float(hit_dist) + 0.04
                    if traveled >= 6.0:
                        break
                min_clear = min(min_clear, clear)

        safe_dist = min(2.85, max(1.65, min_clear - 0.30))
        usable = min(min_clear - 0.30, 2.85)
        score = 3.5 * min(usable, 2.75) - 0.018 * abs(delta)
        if usable < 2.10:
            score -= 15.0 * (2.10 - usable)
        if score > best_score:
            best_score = score
            best_cam = (az, safe_dist, -14.0)
    return best_cam


def _load_episode_trajectory(ep: str, row: dict) -> tuple[np.ndarray, np.ndarray, str]:
    ev = row.get("eval_evidence") or {}
    if ev.get("strict_trajectory_npz") and Path(ev["strict_trajectory_npz"]).is_file():
        z = np.load(ev["strict_trajectory_npz"])
        qsim = np.asarray(z["qpos_all"], dtype=np.float64)
        frames = np.asarray(z["frames"], dtype=np.int64) + 1
        seed = int(z["seed"]) if "seed" in z.files else 2
        wid = int(z["world_id"]) if "world_id" in z.files else 0
        return qsim, frames, f"s{seed}/w{wid:02d}"

    for s_key in ("s2", "s3"):
        mp = ev.get(f"{s_key}_metrics")
        rp = ev.get(f"{s_key}_rollout")
        if mp and rp and Path(mp).is_file() and Path(rp).is_file():
            m = json.loads(Path(mp).read_text())
            wid = m.get("best_success_env")
            if wid is not None:
                r = np.load(rp)
                T = r["object_pos"].shape[1]
                qsim = np.asarray(r["qpos_all"][:T, int(wid)], dtype=np.float64)
                frames = (
                    np.asarray(r["frame"][int(wid), :T], dtype=np.int64) + 1
                    if "frame" in r.files
                    else np.arange(T, dtype=np.int64) + 1
                )
                return qsim, frames, f"{s_key}/w{int(wid):02d}"
    raise ValueError(f"{ep}: no passing trajectory found in eval_evidence")


def render_release(dataset_json: Path, out_mp4: Path, *, width: int = 640, height: int = 480, fps: int = 50) -> Path:
    ds = json.loads(dataset_json.read_text())
    episodes = ds["episodes"]
    out_mp4 = out_mp4.resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_mp4.with_suffix(".rendering.mp4")

    f_title = ImageFont.truetype(FONT_BOLD, 18) if Path(FONT_BOLD).is_file() else ImageFont.load_default()
    f_sub = ImageFont.truetype(FONT_MONO, 14) if Path(FONT_MONO).is_file() else ImageFont.load_default()

    bar_h = 44
    frame_w = width * 2
    frame_h = height + bar_h
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{frame_w}x{frame_h}", "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total_frames = 0
    try:
        ep_items = sorted(episodes.items())
        for idx, (ep, row) in enumerate(ep_items, 1):
            clip = A3Clip.load(row["clip_json"])
            env_cfg = a3_objwm_env_cfg(clip, play=True)
            scene = Scene(env_cfg.scene, device="cpu")
            model = scene.compile()
            data = mujoco.MjData(model)
            renderer = mujoco.Renderer(model, height=height, width=width)

            qsim, ref_frames, w_tag = _load_episode_trajectory(ep, row)
            qref = _build_ref_qpos(clip, ref_frames, model.nq, model=model)
            az, dist, el = _choose_front_camera(model, qref, obj_name=clip.object.name)
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.azimuth = az
            cam.distance = dist
            cam.elevation = el

            T = len(qsim)
            batch_tag = row.get("batch_id", "b0000")
            ckpt_tag = (row.get("producer") or {}).get("checkpoint", "")
            for t in range(T):
                root = qref[t, :3]
                cam.lookat[:] = [root[0], root[1], max(root[2] - 0.15, 0.55)]

                data.qpos[:] = qref[t, : model.nq]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=cam)
                im_ref = renderer.render()

                data.qpos[:] = qsim[t, : model.nq]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=cam)
                im_sim = renderer.render()

                canvas = Image.new("RGB", (frame_w, frame_h), (18, 20, 26))
                canvas.paste(Image.fromarray(im_ref), (0, bar_h))
                canvas.paste(Image.fromarray(im_sim), (width, bar_h))
                draw = ImageDraw.Draw(canvas)
                draw.text(
                    (14, 11),
                    f"[{idx:02d}/{len(ep_items):02d}] {ep} ({batch_tag})  |  LEFT: Stage A V3 Ref   |   RIGHT: Closed-Loop Physics ({w_tag}, {ckpt_tag})",
                    fill=(240, 244, 248),
                    font=f_title,
                )
                draw.text((frame_w - 135, 14), f"f {t+1:03d}/{T:03d}", fill=(160, 220, 255), font=f_sub)
                proc.stdin.write(np.asarray(canvas, dtype=np.uint8).tobytes())
                total_frames += 1
            renderer.close()
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed rendering {tmp_mp4}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    if not tmp_mp4.is_file() or tmp_mp4.stat().st_size == 0:
        raise RuntimeError(f"Rendered MP4 missing or empty: {tmp_mp4}")
    os.replace(tmp_mp4, out_mp4)
    print(f"[RENDER RELEASE OK] {len(episodes)} clips, {total_frames} frames @ {fps}fps -> {out_mp4}", flush=True)
    return out_mp4


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-json", type=Path, required=True)
    p.add_argument("--out-mp4", type=Path, required=True)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=50)
    a = p.parse_args()
    render_release(a.dataset_json.resolve(), a.out_mp4.resolve(), width=a.width, height=a.height, fps=a.fps)


if __name__ == "__main__":
    main()
