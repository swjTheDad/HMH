#!/usr/bin/env python3
"""Quantitative + visual audit of Stage A 50 Hz references across episodes."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

WS = Path(__file__).resolve().parents[1]
for p in (str(WS), str(WS / "pipeline"), str(WS / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco
import numpy as np
from e2e_paths import ALL_EPISODES
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from tasks.agibot_a3.assets import load_a3_model
from tasks.shared_trajectory.collision import ConvexOracle


def audit_episode(stage_a_root: Path, ep: str, render_dir: Path | None = None) -> dict:
    ep_dir = stage_a_root / ep
    ref_dir = ep_dir / "reference_50hz"
    sel = json.loads((ep_dir / "selected.json").read_text()) if (ep_dir / "selected.json").is_file() else {}
    val = json.loads((ref_dir / "validation.json").read_text())
    b50_aud = json.loads((ep_dir / "body_50hz" / "numerical_audit.json").read_text())
    pol_cfg = json.loads((ep_dir / "body_50hz" / "backend" / "scene_policy.json").read_text())

    model = load_a3_model(ref_dir / "scene.mjb")
    data = mujoco.MjData(model)
    rr = dict(np.load(ref_dir / "robot_reference.npz"))
    mot = dict(np.load(ref_dir / "motion_50hz.npz"))
    qpos = np.asarray(rr["qpos"], dtype=np.float64)
    fps = float(np.asarray(mot["fps"]).reshape(-1)[0])
    n = len(qpos)

    j_names = [str(x) for x in mot["joint_names"]]
    j_pos = np.asarray(mot["joint_pos"], dtype=np.float64)
    wr_idx = j_names.index("waist_roll_joint")
    wy_idx = j_names.index("waist_yaw_joint")
    wp_idx = j_names.index("waist_pitch_joint")
    leg_cols = [i for i, nm in enumerate(j_names) if any(tok in nm for tok in ("hip_", "knee_", "ankle_"))]

    bodies = [str(x) for x in mot["body_names"]]
    pel_i = bodies.index("pelvis")
    tor_i = bodies.index("torso_link")
    la_i = bodies.index("left_ankle_roll_link")
    ra_i = bodies.index("right_ankle_roll_link")

    b_pos = np.asarray(mot["body_pos_w"], dtype=np.float64)
    b_quat = np.asarray(mot["body_quat_w"], dtype=np.float64)
    stance = np.asarray(mot["stance_phase"], dtype=np.float64) if "stance_phase" in mot else np.ones((n, 2))

    r_pel = Rotation.from_quat(b_quat[:, pel_i], scalar_first=True).as_matrix()
    r_tor = Rotation.from_quat(b_quat[:, tor_i], scalar_first=True).as_matrix()
    tor_tilt_deg = np.rad2deg(np.arccos(np.clip(r_tor[:, 2, 2], -1.0, 1.0)))
    pel_tilt_deg = np.rad2deg(np.arccos(np.clip(r_pel[:, 2, 2], -1.0, 1.0)))
    pel_roll_deg = np.rad2deg(np.arctan2(r_pel[:, 2, 1], np.hypot(r_pel[:, 2, 0], r_pel[:, 2, 2])))

    # Step width projected onto pelvis local left axis (+y):
    ank_diff = b_pos[:, la_i, :2] - b_pos[:, ra_i, :2]
    pel_left_xy = r_pel[:, :2, 1]
    pel_left_xy = pel_left_xy / np.maximum(np.linalg.norm(pel_left_xy, axis=1, keepdims=True), 1e-8)
    sw = np.sum(ank_diff * pel_left_xy, axis=1)

    # Stance slip speed & stance foot tilt P95:
    la_vel = np.linalg.norm(np.diff(b_pos[:, la_i, :2], axis=0) * fps, axis=1)
    ra_vel = np.linalg.norm(np.diff(b_pos[:, ra_i, :2], axis=0) * fps, axis=1)
    s_l = (stance[:-1, 0] > 0.5) & (stance[1:, 0] > 0.5)
    s_r = (stance[:-1, 1] > 0.5) & (stance[1:, 1] > 0.5)
    slips = np.r_[la_vel[s_l], ra_vel[s_r]]
    slip_mean_cm_s = float(np.mean(slips) * 100.0) if len(slips) else 0.0

    r_la = Rotation.from_quat(b_quat[:, la_i], scalar_first=True).as_matrix()
    r_ra = Rotation.from_quat(b_quat[:, ra_i], scalar_first=True).as_matrix()
    t_la = np.rad2deg(np.arccos(np.clip(r_la[:, 2, 2], -1.0, 1.0)))
    t_ra = np.rad2deg(np.arccos(np.clip(r_ra[:, 2, 2], -1.0, 1.0)))
    st_tilts = np.r_[t_la[stance[:, 0] > 0.5], t_ra[stance[:, 1] > 0.5]]
    foot_tilt_p95_deg = float(np.percentile(st_tilts, 95)) if len(st_tilts) else 0.0

    # Leg joint jerk RMS:
    leg_q = j_pos[:, leg_cols]
    leg_jerk = np.diff(leg_q, n=3, axis=0) * (fps**3) if n >= 4 else np.zeros((1, len(leg_cols)))
    leg_jerk_rms = float(np.sqrt(np.mean(leg_jerk**2)))

    # ConvexOracle exact minimum lower-body-to-object clearance across ALL frames:
    obj_reg = next((r for r in pol_cfg["task"]["regions"] if r["id"] == "object"), None)
    obj_bodies = set(obj_reg.get("bodies", [])) if obj_reg else set()
    obj_geoms = [
        g
        for g in range(model.ngeom)
        if model.body(int(model.geom_bodyid[g])).name in obj_bodies
        and (model.geom_contype[g] or model.geom_conaffinity[g])
    ]
    lb_tokens = ("pelvis", "hip_", "knee_", "ankle_")
    lb_geoms = [
        g
        for g in range(model.ngeom)
        if (model.body(int(model.geom_bodyid[g])).name or "").startswith("robot/")
        and any(tok in (model.body(int(model.geom_bodyid[g])).name or "") for tok in lb_tokens)
        and (model.geom_contype[g] or model.geom_conaffinity[g])
    ]
    pairs = [(a, b) for a in lb_geoms for b in obj_geoms]
    oracle = ConvexOracle(model, pairs)
    min_lb_obj_m = float("inf")
    worst_pair_name = ""
    worst_t = 0
    for t in range(n):
        data.qpos[:] = qpos[t]
        mujoco.mj_kinematics(model, data)
        oracle.update(data)
        for a, b in pairs:
            dist, _ = oracle.distance(a, b)
            if dist < min_lb_obj_m:
                min_lb_obj_m = dist
                worst_pair_name = f"{model.body(int(model.geom_bodyid[a])).name}<->{model.body(int(model.geom_bodyid[b])).name}"
                worst_t = t

    if render_dir is not None:
        render_dir.mkdir(parents=True, exist_ok=True)
        # Render 8 keyframes in two views (side-oblique & front-45) on a crisp contact sheet:
        sel_frames = sorted(
            set(np.linspace(0, n - 1, 7, dtype=int).tolist() + [int(np.argmax(tor_tilt_deg)), worst_t])
        )[:8]
        renderer = mujoco.Renderer(model, height=360, width=480)
        imgs = []
        for idx_f in sel_frames:
            data.qpos[:] = qpos[idx_f]
            mujoco.mj_forward(model, data)
            p_focus = b_pos[idx_f, pel_i]
            row_imgs = []
            for azim, dist in ((120.0, 2.2), (35.0, 2.2)):
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = [p_focus[0], p_focus[1], 0.72]
                cam.distance = dist
                cam.azimuth = azim
                cam.elevation = -14.0
                renderer.update_scene(data, camera=cam)
                im = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(im)
                draw.text(
                    (8, 8),
                    f"{ep} f={idx_f} tilt={tor_tilt_deg[idx_f]:.1f} sw={sw[idx_f]:.2f} az={int(azim)}",
                    fill=(255, 255, 0),
                )
                row_imgs.append(im)
            pair_im = Image.new("RGB", (960, 360))
            pair_im.paste(row_imgs[0], (0, 0))
            pair_im.paste(row_imgs[1], (480, 0))
            imgs.append(pair_im)
        renderer.close()
        sheet = Image.new("RGB", (960 * 2, 360 * ((len(imgs) + 1) // 2)))
        for k, pim in enumerate(imgs):
            sheet.paste(pim, ((k % 2) * 960, (k // 2) * 360))
        sheet.save(render_dir / f"{ep}_stage_a_sheet.png")

    # Exact signed environment penetration & median ZMP margin matching 3-way EMR evaluator:
    env_bodies = set()
    for r in pol_cfg["task"]["regions"]:
        if r["id"] not in ("object", "robot"):
            env_bodies.update(r.get("bodies", []))
    env_geoms = [
        g
        for g in range(model.ngeom)
        if (
            not (model.body(int(model.geom_bodyid[g])).name or "").startswith("robot/")
            and (
                (model.body(int(model.geom_bodyid[g])).name or "") in env_bodies
                or (
                    (model.body(int(model.geom_bodyid[g])).name or "") not in obj_bodies
                    and model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE
                )
            )
        )
        and (model.geom_contype[g] or model.geom_conaffinity[g])
    ]
    robot_geoms = [
        g
        for g in range(model.ngeom)
        if (model.body(int(model.geom_bodyid[g])).name or "").startswith("robot/")
        and (model.geom_contype[g] or model.geom_conaffinity[g])
    ]
    env_pen_max_m = 0.0
    lb_obj_pen_max_m = 0.0
    robot_bids = [
        b for b in range(1, model.nbody)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("robot/")
    ]
    robot_masses = np.array([model.body_mass[b] for b in robot_bids], dtype=np.float64)
    total_mass = float(robot_masses.sum())
    la_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot/left_ankle_roll_link")
    ra_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot/right_ankle_roll_link")
    l_sole_g = [g for g in range(model.ngeom) if model.geom_bodyid[g] == la_bid and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    r_sole_g = [g for g in range(model.ngeom) if model.geom_bodyid[g] == ra_bid and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    sole_rad = float(model.geom_size[l_sole_g[0], 0]) if l_sole_g else 0.015
    com_pos = np.empty((n, 3), dtype=np.float64)
    l_sole_min_z = np.empty(n, dtype=np.float64)
    r_sole_min_z = np.empty(n, dtype=np.float64)
    l_pts_all, r_pts_all = [], []
    env_set, obj_set, lb_set, rob_set = set(env_geoms), set(obj_geoms), set(lb_geoms), set(robot_geoms)
    for t in range(n):
        data.qpos[:] = qpos[t]
        mujoco.mj_forward(model, data)
        com_pos[t] = (robot_masses[:, None] * data.xipos[robot_bids]).sum(axis=0) / total_mass
        if l_sole_g:
            lp = np.array([data.geom_xpos[g] - np.array([0.0, 0.0, model.geom_size[g, 0]]) for g in l_sole_g], dtype=np.float64)
            l_sole_min_z[t] = float(lp[:, 2].min())
            l_pts_all.append(lp[:, :2])
        else:
            l_sole_min_z[t] = float(b_pos[t, la_i, 2])
            l_pts_all.append(b_pos[t : t + 1, la_i, :2])
        if r_sole_g:
            rp = np.array([data.geom_xpos[g] - np.array([0.0, 0.0, model.geom_size[g, 0]]) for g in r_sole_g], dtype=np.float64)
            r_sole_min_z[t] = float(rp[:, 2].min())
            r_pts_all.append(rp[:, :2])
        else:
            r_sole_min_z[t] = float(b_pos[t, ra_i, 2])
            r_pts_all.append(b_pos[t : t + 1, ra_i, :2])
        for ci in range(int(data.ncon)):
            con = data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            pen = max(0.0, -float(con.dist))
            if pen <= 0.0:
                continue
            if g1 in rob_set and g2 in rob_set:
                continue
            if (g1 in rob_set and g2 in env_set) or (g2 in rob_set and g1 in env_set):
                if pen > env_pen_max_m:
                    env_pen_max_m = pen
            elif (g1 in lb_set and g2 in obj_set) or (g2 in lb_set and g1 in obj_set):
                if pen > lb_obj_pen_max_m:
                    lb_obj_pen_max_m = pen

    # Dynamic ZMP margin median across frames (exact match with EMR 3-way evaluator):
    from scipy.spatial import ConvexHull
    com_acc = np.zeros_like(com_pos)
    if n >= 3:
        com_acc[1:-1] = (com_pos[:-2] - 2.0 * com_pos[1:-1] + com_pos[2:]) * (fps**2)
        com_acc[0], com_acc[-1] = com_acc[1], com_acc[-2]
    eff_g = np.maximum(9.81 + com_acc[:, 2:3], 1.0)
    zmp_xy = com_pos[:, :2] - (np.maximum(com_pos[:, 2:3], 0.1) / eff_g) * com_acc[:, :2]
    zmp_margins = []
    for t in range(n):
        pts = []
        if (l_sole_min_z[t] <= 0.025) or (stance[t, 0] > 0.5):
            pts.append(l_pts_all[t])
        if (r_sole_min_z[t] <= 0.025) or (stance[t, 1] > 0.5):
            pts.append(r_pts_all[t])
        if not pts:
            pts = [l_pts_all[t], r_pts_all[t]]
        poly = np.vstack(pts)
        if len(poly) >= 3:
            try:
                hull = ConvexHull(poly)
                verts = poly[hull.vertices]
                eq = hull.equations
                sd = -(eq[:, :2] @ zmp_xy[t] + eq[:, 2])
                if np.all(sd >= 0.0):
                    zmp_margins.append(float(sd.min()) + sole_rad)
                else:
                    md = float("inf")
                    for vi in range(len(verts)):
                        a_v, b_v = verts[vi], verts[(vi + 1) % len(verts)]
                        ab = b_v - a_v
                        u_v = float(np.clip(((zmp_xy[t] - a_v) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0))
                        md = min(md, float(np.linalg.norm(zmp_xy[t] - (a_v + u_v * ab))))
                    zmp_margins.append(-md + sole_rad)
            except Exception:
                pass
    zmp_med_mm = float(np.median(zmp_margins) * 1000.0) if zmp_margins else 0.0

    row = {
        "episode": ep,
        "frames": n,
        "kin_ok": bool(val["kinematic_scene_passed"]),
        "body_num_ok": bool(b50_aud.get("body_numerical_passed", False)),
        "smoke_ok": bool(sel.get("smoke_finite", False)),
        "scene_viol_mm": round(float(val["scene_violation_max_m"]) * 1000.0, 2),
        "env_pen_mm": round(env_pen_max_m * 1000.0, 2),
        "lb_obj_pen_mm": round(lb_obj_pen_max_m * 1000.0, 2),
        "self_pen_mm": round(float(val["native_self_penetration_max_m"]) * 1000.0, 2),
        "min_lb_obj_mm": round(float(min_lb_obj_m) * 1000.0, 2) if np.isfinite(min_lb_obj_m) else 999.0,
        "worst_lb_pair": worst_pair_name,
        "zmp_min_mm": round(float(b50_aud.get("zmp_approximation_margin_min_m", 0.0)) * 1000.0, 2),
        "zmp_med_mm": round(zmp_med_mm, 1),
        "sw_min_m": round(float(sw.min()), 3),
        "sw_med_m": round(float(np.median(sw)), 3),
        "wR_max_deg": round(float(np.rad2deg(np.abs(j_pos[:, wr_idx]).max())), 1),
        "wY_max_deg": round(float(np.rad2deg(np.abs(j_pos[:, wy_idx]).max())), 1),
        "wP_min_deg": round(float(np.rad2deg(j_pos[:, wp_idx].min())), 1),
        "wP_max_deg": round(float(np.rad2deg(j_pos[:, wp_idx].max())), 1),
        "tor_max_deg": round(float(tor_tilt_deg.max()), 1),
        "pel_max_deg": round(float(pel_tilt_deg.max()), 1),
        "pelR_max_deg": round(float(np.abs(pel_roll_deg).max()), 1),
        "slip_cm_s": round(slip_mean_cm_s, 3),
        "foot_tilt_p95_deg": round(foot_tilt_p95_deg, 2),
        "leg_jerk_rms": round(leg_jerk_rms, 1),
    }
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage-a-root", type=Path, default=WS / "runs" / "stage_a_loco_v1")
    p.add_argument("--episodes", nargs="*", default=list(ALL_EPISODES))
    p.add_argument("--render-dir", type=Path, default=None)
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args()

    rows = []
    hdr = f"{'ep':6s} kin b50 smk {'envP':>4s} {'lbP':>4s} {'zmpM':>5s} {'zmp':>5s} {'swMin':>5s} {'pelR':>5s} {'wR':>4s} {'torM':>5s} {'slip':>5s} {'fTlt':>4s} {'jerk':>6s}"
    print(hdr, flush=True)
    for ep in args.episodes:
        r = audit_episode(args.stage_a_root, ep, render_dir=args.render_dir)
        rows.append(r)
        print(
            f"{r['episode']:6s}  {int(r['kin_ok'])}   {int(r['body_num_ok'])}   {int(r['smoke_ok'])}  "
            f"{r['env_pen_mm']:4.1f} {r['lb_obj_pen_mm']:4.1f} {r['zmp_med_mm']:5.1f} {r['zmp_min_mm']:5.1f} "
            f"{r['sw_min_m']:5.3f} {r['pelR_max_deg']:5.1f} {r['wR_max_deg']:4.1f} {r['tor_max_deg']:5.1f} "
            f"{r['slip_cm_s']:5.2f} {r['foot_tilt_p95_deg']:4.2f} {r['leg_jerk_rms']:6.1f}",
            flush=True,
        )
    if rows:
        print("-" * len(hdr), flush=True)
        print(
            f"{'MEAN':6s} {sum(r['kin_ok'] for r in rows):2d}  {sum(r['body_num_ok'] for r in rows):2d}  {sum(r['smoke_ok'] for r in rows):2d}  "
            f"{np.mean([r['env_pen_mm'] for r in rows]):4.1f} {np.mean([r['lb_obj_pen_mm'] for r in rows]):4.1f} "
            f"{np.mean([r['zmp_med_mm'] for r in rows]):5.1f} {np.mean([r['zmp_min_mm'] for r in rows]):5.1f} "
            f"{np.mean([r['sw_min_m'] for r in rows]):5.3f} {np.mean([r['pelR_max_deg'] for r in rows]):5.1f} "
            f"{np.mean([r['wR_max_deg'] for r in rows]):4.1f} {np.mean([r['tor_max_deg'] for r in rows]):5.1f} "
            f"{np.mean([r['slip_cm_s'] for r in rows]):5.2f} {np.mean([r['foot_tilt_p95_deg'] for r in rows]):4.2f} "
            f"{np.mean([r['leg_jerk_rms'] for r in rows]):6.1f}",
            flush=True,
        )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
