#!/usr/bin/env python3
"""Render the complete 20-clip concatenated FRONT-VIEW MP4 (Stage A V3 Ref | Joint V3 Physics)
covering ALL 4 real-world task suites:
  - T1 Box (6):            t2_01 .. t2_06
  - T2 Mop (6):            t3_01 .. t3_06
  - T3 Case Corridor (4):  c1_01, c1_03, c1_05, c1_07
  - T4 Case Neon (4):      c1_02, c1_04, c1_06, c1_08

Reads exact selected checkpoints and held-out s2+s3 clip SR directly from the 4 suite 6-axis JSON reports.
Supports --preview-only (4x5 camera audit grid) and full 50 fps MP4 rendering.
"""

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
WORK_ROOT = Path(os.environ.get("HMH_WORK_ROOT", os.environ.get("A3_E2E_WORK_ROOT", str(WORKSPACE / "work"))))
EV = Path(os.environ.get("HMH_EVAL_DIR", str(WORK_ROOT / "eval_v3")))
OUT_ROOT = Path(os.environ.get("HMH_RENDER_OUT", str(WORK_ROOT / "renders")))
FIG_ROOT = OUT_ROOT / "figures"
FIG_ROOT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(WORKSPACE / "supermimic" / "src"))
from supermimic.tasks.a3.env_cfg import A3Clip, a3_objwm_env_cfg
from mjlab.scene import Scene

FONT_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"

SUITE_ORDER = [
    ("t2", "T1 Box (6)", [f"t2_0{i}" for i in range(1, 7)]),
    ("t3", "T2 Mop (6)", [f"t3_0{i}" for i in range(1, 7)]),
    ("c1_sol", "T3 Case Corridor (4)", ["c1_01", "c1_03", "c1_05", "c1_07"]),
    ("c1_neon", "T4 Case Neon (4)", ["c1_02", "c1_04", "c1_06", "c1_08"]),
]

# Verified unobstructed front / front-3/4 camera angles; clips omitted use choose_front_camera()
CAM_OVERRIDES: dict[str, tuple[float, float, float]] = {
    "t2_01": (150.0, 2.75, -14.0),
    "t2_02": (140.0, 2.75, -14.0),
    "t2_03": (142.0, 2.75, -14.0),
    "t2_04": (142.0, 2.75, -14.0),
    "t2_05": (142.0, 2.75, -14.0),
    "t2_06": (145.0, 2.75, -14.0),
    "t3_01": (190.0, 2.85, -14.0),
    "t3_02": (150.0, 2.85, -14.0),
    "t3_03": (150.0, 2.85, -14.0),
    "t3_04": (150.0, 2.85, -14.0),
    "t3_05": (150.0, 2.85, -14.0),
    "t3_06": (150.0, 2.85, -14.0),
    "c1_01": (143.0, 2.75, -14.0),
    "c1_03": (143.0, 2.75, -14.0),
    "c1_05": (143.0, 2.75, -14.0),
    "c1_07": (143.0, 2.75, -14.0),
    "c1_02": (143.0, 2.75, -14.0),
    "c1_04": (143.0, 2.75, -14.0),
    "c1_06": (143.0, 2.75, -14.0),
    "c1_08": (143.0, 2.75, -14.0),
}


def quat_forward_xy(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    fx = 1.0 - 2.0 * (y * y + z * z)
    fy = 2.0 * (x * y + w * z)
    return np.stack([fx, fy], axis=-1)


def build_ref_qpos(clip: A3Clip, frames_idx: np.ndarray, nq: int) -> np.ndarray:
    m = np.load(clip.motion_file)
    idx = np.clip(np.rint(frames_idx).astype(np.int64), 0, len(m["joint_pos"]) - 1)
    T = len(idx)
    ref = np.zeros((T, nq), dtype=np.float64)
    ref[:, 0:3] = m["root_pos_w"][idx]
    ref[:, 3:7] = m["root_quat_w"][idx]
    nj = m["joint_pos"].shape[1]
    ref[:, 7 : 7 + nj] = m["joint_pos"][idx]
    if nq >= 7 + nj + 7:
        ref[:, 7 + nj : 7 + nj + 3] = m["object_pos_w"][idx]
        ref[:, 7 + nj + 3 : 7 + nj + 7] = m["object_quat_w"][idx]
    return ref


def choose_front_camera(model: mujoco.MjModel, qref: np.ndarray) -> tuple[float, float, float]:
    data = mujoco.MjData(model)
    geomgroup = np.ones(6, dtype=np.uint8)
    fwd = quat_forward_xy(qref[:, 3:7])
    mean_f = fwd.mean(axis=0)
    if np.linalg.norm(mean_f) < 1e-4:
        mean_f = fwd[0]
    yaw_deg = float(np.degrees(np.arctan2(mean_f[1], mean_f[0])))
    ideal_az = (yaw_deg + 180.0) % 360.0

    sample_ts = np.linspace(0, len(qref) - 1, 5, dtype=int)
    best_score = -1e9
    best_cam = (ideal_az, 2.7, -14.0)
    for delta in (0.0, 15.0, -15.0, 25.0, -25.0, 35.0, -35.0, 45.0, -45.0, 60.0, -60.0):
        az = (ideal_az + delta) % 360.0
        az_rad = np.radians(az)
        el_deg = -14.0
        el_rad = np.radians(el_deg)
        dir_to_cam = np.array([
            -np.cos(el_rad) * np.cos(az_rad),
            -np.cos(el_rad) * np.sin(az_rad),
            -np.sin(el_rad),
        ], dtype=np.float64)
        min_clear = 99.0
        for t in sample_ts:
            data.qpos[:] = qref[t, : model.nq]
            mujoco.mj_forward(model, data)
            root = qref[t, :3]
            lookat = np.array([root[0], root[1], max(root[2] - 0.15, 0.55)], dtype=np.float64)
            origin = lookat + 0.35 * dir_to_cam
            geomid = np.array([-1], dtype=np.int32)
            hit_dist = mujoco.mj_ray(model, data, origin, dir_to_cam, geomgroup, 1, -1, geomid)
            if hit_dist > 0 and geomid[0] >= 0 and model.geom_bodyid[geomid[0]] == 0:
                clear = 0.35 + float(hit_dist)
            elif hit_dist > 0 and geomid[0] >= 0:
                origin2 = origin + (float(hit_dist) + 0.05) * dir_to_cam
                geomid2 = np.array([-1], dtype=np.int32)
                hit2 = mujoco.mj_ray(model, data, origin2, dir_to_cam, geomgroup, 1, -1, geomid2)
                clear = (0.35 + float(hit_dist) + 0.05 + float(hit2)) if (hit2 > 0 and geomid2[0] >= 0 and model.geom_bodyid[geomid2[0]] == 0) else 6.0
            else:
                clear = 6.0
            min_clear = min(min_clear, clear)

        safe_dist = min(2.9, max(1.65, min_clear - 0.35))
        usable = min(min_clear - 0.35, 2.9)
        score = 3.0 * min(usable, 2.7) - 0.035 * abs(delta)
        if usable < 1.85:
            score -= 10.0 * (1.85 - usable)
        if score > best_score:
            best_score = score
            best_cam = (az, safe_dist, el_deg)

    return best_cam


def load_clip_bundle(ep: str, arm: str, ckpt: str):
    """Load held-out s2 (fallback to s3 if s2 had zero passing worlds) and report true s2+s3 SR."""
    d2 = EV / ckpt / "learned_ema" / "s2" / arm / ep
    d3 = EV / ckpt / "learned_ema" / "s3" / arm / ep
    m2 = json.loads((d2 / "metrics.json").read_text())
    m3 = json.loads((d3 / "metrics.json").read_text()) if (d3 / "metrics.json").exists() else m2
    true_sr = 0.5 * (float(m2["success_rate"]) + float(m3["success_rate"]))

    chosen_dir, chosen_seed, m = d2, "s2", m2
    if m2.get("best_success_env") is None and m3.get("best_success_env") is not None:
        chosen_dir, chosen_seed, m = d3, "s3", m3

    r = np.load(chosen_dir / "rollout.npz")
    best_w = m.get("best_success_env")
    if best_w is not None:
        w_id = int(best_w)
        passed = True
    else:
        w_id = int(np.argmax(r["first_fail"]))
        passed = False
    return m, r, w_id, passed, chosen_seed, true_sr


def make_section_card(section_title: str, subtitle: str, W: int, H: int, f_big, f_med) -> np.ndarray:
    img = Image.new("RGB", (W, H), (15, 23, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W, 6], fill=(16, 185, 129))
    draw.rectangle([0, H - 6, W, H], fill=(16, 185, 129))
    tw = draw.textlength(section_title, font=f_big)
    draw.text(((W - tw) / 2, H // 2 - 48), section_title, fill=(248, 250, 252), font=f_big)
    sw = draw.textlength(subtitle, font=f_med)
    draw.text(((W - sw) / 2, H // 2 + 12), subtitle, fill=(148, 163, 184), font=f_med)
    return np.asarray(img, dtype=np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--report-dir", type=Path, default=WORKSPACE / "runs" / "eval_v3" / "reports_v31")
    p.add_argument("--report-tag", default="v31", help="Report filename infix, e.g. v31 or v3")
    p.add_argument("--label-prefix", default="Joint V3.1", help="Banner version label")
    p.add_argument("--arms-json", type=Path, default=None, help="Optional JSON mapping suite -> {arm, ckpt, tag}")
    p.add_argument("--cam-json", type=Path, default=None, help="Optional JSON mapping ep -> [az, dist, el]")
    p.add_argument("--preview-only", action="store_true")
    p.add_argument("--out-mp4", type=Path, default=OUT_ROOT / "joint_v31_20clips_front_view.mp4")
    p.add_argument("--out-grid", type=Path, default=FIG_ROOT / "joint_v31_20clips_camera_audit.jpg")
    args = p.parse_args()

    cam_overrides = dict(CAM_OVERRIDES)
    if args.cam_json and args.cam_json.exists():
        for k, v in json.loads(args.cam_json.read_text()).items():
            cam_overrides[k] = tuple(float(x) for x in v)

    suite_meta = {}
    if args.arms_json and args.arms_json.exists():
        suite_meta = json.loads(args.arms_json.read_text())
    else:
        for suite, _, _ in SUITE_ORDER:
            rp = args.report_dir / f"{suite}_{args.report_tag}_6axis.json"
            rep = json.loads(rp.read_text())
            best_arm = max(
                rep["arms"].items(),
                key=lambda kv: (kv[1]["sr"], kv[1]["safe_sr"], kv[1].get("stable_sr", 0.0)),
            )[0]
            ckpt = rep["selected_ckpt"][best_arm]
            step_k = int(ckpt.split("_")[-1]) / 1000.0
            suite_meta[suite] = {"arm": best_arm, "ckpt": ckpt, "tag": f"{args.label_prefix} {step_k:.1f}k"}

    f_title = ImageFont.truetype(FONT_BOLD, 20)
    f_mono = ImageFont.truetype(FONT_MONO, 15)
    f_big = ImageFont.truetype(FONT_BOLD, 34)
    f_med = ImageFont.truetype(FONT_BOLD, 18)

    pw, ph = 640, 480
    top_h = 56
    bot_h = 8
    W, H = 2 * pw, top_h + ph + bot_h

    specs = []
    for suite, section, eps in SUITE_ORDER:
        meta = suite_meta[suite]
        for ep in eps:
            specs.append((ep, section, WORKSPACE / "clips" / ep / "clip.json", meta["arm"], meta["ckpt"], meta["tag"]))

    clip_records = []
    total_frames = 0
    for ep, section, clip_json, arm, ckpt, tag in specs:
        m, r, w_id, passed, chosen_seed, true_sr = load_clip_bundle(ep, arm, ckpt)
        T = int(r["qpos_all"].shape[0])
        total_frames += T
        clip_records.append((ep, section, clip_json, arm, ckpt, tag, m, r, w_id, passed, chosen_seed, true_sr, T))

    preview_tiles = []
    writer = None
    if not args.preview_only:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", "50",
            "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "19",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(args.out_mp4),
        ]
        writer = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    prev_section = None
    global_frame = 0
    n_total = len(clip_records)
    for idx, (ep, section, clip_json, arm, ckpt, tag, m, r, w_id, passed, chosen_seed, true_sr, T) in enumerate(clip_records, 1):
        clip = A3Clip.load(str(clip_json))
        cfg = a3_objwm_env_cfg(clip, play=True)
        cfg.scene.num_envs = 1
        scene = Scene(cfg.scene, device="cpu")
        model = scene.compile()

        qphys = r["qpos_all"][:, w_id, :]
        fidx = r["frame"][w_id, :T]
        qref = build_ref_qpos(clip, fidx, model.nq)

        if ep in cam_overrides:
            az, dist, el = cam_overrides[ep]
        else:
            az, dist, el = choose_front_camera(model, qref)
        sr_pct = true_sr * 100.0
        ff_step = int(r["first_fail"][w_id])
        fps = float(clip.fps)
        print(
            f"[{idx:02d}/{n_total}] {ep} ({tag}, {chosen_seed}/w{w_id}, {'PASS' if passed else f'FAIL@{ff_step}'}, s2+s3 SR={sr_pct:4.1f}%) "
            f"| cam az={az:5.1f} dist={dist:.2f} el={el:.1f}",
            flush=True,
        )

        if args.preview_only:
            r_prev = mujoco.Renderer(model, 270, 360)
            d_prev = mujoco.MjData(model)
            t_mid = min(T // 2, max(10, ff_step - 5)) if not passed else T // 2
            d_prev.qpos[:] = qphys[t_mid, : model.nq]
            mujoco.mj_forward(model, d_prev)
            cam = mujoco.MjvCamera()
            root = qref[t_mid, :3]
            cam.lookat[:] = [root[0], root[1], max(root[2] - 0.18, 0.45)]
            cam.azimuth, cam.distance, cam.elevation = az, dist, el
            r_prev.update_scene(d_prev, cam)
            im = Image.fromarray(r_prev.render())
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, 360, 26], fill=(15, 23, 42))
            dr.text((6, 5), f"{idx:02d} {ep} az={az:.0f} d={dist:.1f} SR={sr_pct:.0f}% {'PASS' if passed else 'FAIL'}", fill=(248, 250, 252))
            preview_tiles.append(im)
            r_prev.close()
            continue

        if section != prev_section:
            prev_section = section
            sub_map = {
                "T1 Box (6)": f"{args.label_prefix} (Stage A V3 + universal_v3)  ·  Corridor Carton Manipulation (t2_01 – t2_06)",
                "T2 Mop (6)": f"{args.label_prefix} (Stage A V3 + universal_v3)  ·  Household Sponge Mop Sweeping (t3_01 – t3_06)",
                "T3 Case Corridor (4)": f"{args.label_prefix} (Stage A V3 + universal_v3)  ·  Corridor Handled Case (c1_01/03/05/07)",
                "T4 Case Neon (4)": f"{args.label_prefix} (Stage A V3 + universal_v3)  ·  Neon Room Handled Case (c1_02/04/06/08)",
            }
            card = make_section_card(section, sub_map[section], W, H, f_big, f_med)
            card_bytes = card.tobytes()
            for _ in range(35):
                writer.stdin.write(card_bytes)

        renderer = mujoco.Renderer(model, ph, pw)
        d_ref, d_p = mujoco.MjData(model), mujoco.MjData(model)
        lookats = qref[:, :3].copy()
        lookats[:, 2] = np.maximum(lookats[:, 2] - 0.18, 0.45)
        smooth_la = lookats.copy()
        for t in range(1, T):
            smooth_la[t] = 0.88 * smooth_la[t - 1] + 0.12 * lookats[t]

        status_col = (16, 185, 129) if passed else (239, 68, 68)
        status_txt = f"PASS (s2+s3 SR {sr_pct:.0f}%)" if passed else f"FAIL @ {ff_step/fps:.2f}s (SR {sr_pct:.0f}%)"

        for t in range(T):
            cam = mujoco.MjvCamera()
            cam.lookat[:] = smooth_la[t]
            cam.azimuth, cam.distance, cam.elevation = az, dist, el

            d_ref.qpos[:] = qref[t, : model.nq]
            mujoco.mj_forward(model, d_ref)
            renderer.update_scene(d_ref, cam)
            im_ref = Image.fromarray(renderer.render())

            d_p.qpos[:] = qphys[t, : model.nq]
            mujoco.mj_forward(model, d_p)
            renderer.update_scene(d_p, cam)
            im_phys = Image.fromarray(renderer.render())

            canvas = Image.new("RGB", (W, H), (15, 23, 42))
            canvas.paste(im_ref, (0, top_h))
            canvas.paste(im_phys, (pw, top_h))
            draw = ImageDraw.Draw(canvas)

            draw.text((14, 7), f"CLIP {idx:02d}/{n_total}  {ep}  ·  {section}", fill=(248, 250, 252), font=f_title)
            pill_w = int(draw.textlength(status_txt, font=f_mono)) + 16
            draw.rounded_rectangle([410, 7, 410 + pill_w, 30], radius=5, fill=status_col)
            draw.text((418, 10), status_txt, fill=(255, 255, 255), font=f_mono)

            cL, cR = int(r["contact_left"][w_id, t] > 0.5), int(r["contact_right"][w_id, t] > 0.5)
            pL, pR = int(r["phase_left"][w_id, t] > 0.5), int(r["phase_right"][w_id, t] > 0.5)
            o_cm = r["object_pos"][w_id, t] * 100.0
            o_deg = np.degrees(r["object_rot"][w_id, t])
            met_txt = f"t={t/fps:4.2f}s  obj={o_cm:4.1f}cm/{o_deg:4.1f}deg  c={cL}/{cR} (ref {pL}/{pR})"
            mw = draw.textlength(met_txt, font=f_mono)
            draw.text((W - 14 - mw, 10), met_txt, fill=(203, 213, 225), font=f_mono)

            draw.rectangle([0, 34, pw - 1, top_h], fill=(22, 33, 54))
            draw.rectangle([pw + 1, 34, W, top_h], fill=(22, 33, 54))
            draw.rectangle([0, 34, pw - 1, 37], fill=(245, 158, 11))
            draw.rectangle([pw + 1, 34, W, 37], fill=(16, 185, 129))
            draw.text((14, 38), "1. STAGE A V3 REFERENCE  (Whole-Body Retarget)", fill=(248, 250, 252), font=f_mono)
            draw.text((pw + 14, 38), f"2. {args.label_prefix.upper()} PHYSICS  ({tag} · {chosen_seed}/w{w_id} · Zero Teleport)", fill=(248, 250, 252), font=f_mono)
            draw.rectangle([pw - 1, 34, pw + 1, top_h + ph], fill=(30, 41, 59))

            global_frame += 1
            prog_w = int(W * global_frame / max(1, total_frames))
            draw.rectangle([0, top_h + ph + 2, prog_w, H - 1], fill=(16, 185, 129))

            writer.stdin.write(np.asarray(canvas, dtype=np.uint8).tobytes())

        renderer.close()

    if args.preview_only:
        rows, cols = 5, 4
        grid = Image.new("RGB", (cols * 360, rows * 270), (15, 23, 42))
        for i, tile in enumerate(preview_tiles):
            grid.paste(tile, ((i % cols) * 360, (i // cols) * 270))
        grid.save(args.out_grid, quality=92)
        print(f"PREVIEW GRID SAVED -> {args.out_grid}", flush=True)
    else:
        writer.stdin.close()
        rc = writer.wait()
        assert rc == 0, f"ffmpeg exited with {rc}"
        print(f"DONE 20-CLIP FRONT-VIEW MP4 -> {args.out_mp4} ({global_frame} rollout frames)", flush=True)


if __name__ == "__main__":
    main()
