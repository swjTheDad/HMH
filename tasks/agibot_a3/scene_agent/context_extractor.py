"""Extract clean video background plates, camera projections, and 3D occupancy/contact constraints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .textures import project_metric_points_to_image


def _box_signed_dist(pts: np.ndarray, center: np.ndarray, rot: np.ndarray, half: np.ndarray) -> np.ndarray:
    rel = (pts - center) @ rot
    q = np.abs(rel) - half
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(np.max(q, axis=-1), 0.0)


def _extract_episode_camera_and_clean_plate(
    ep_dir: Path,
    clean_plates_dir: Path,
    sample_frames_dir: Path,
    obj_verts_local: np.ndarray,
) -> dict[str, Any]:
    ep = ep_dir.name
    task = json.loads((ep_dir / "task.json").read_text())
    prov_path = ep_dir / "input_provenance.json"
    prov = json.loads(prov_path.read_text()) if prov_path.is_file() else {}

    src_video = task["inputs"].get("source_video")
    cap = cv2.VideoCapture(str(src_video)) if src_video and Path(src_video).is_file() else None
    if cap is None or not cap.isOpened():
        fallback_vid = ep_dir / "upstream_v2" / "result.mp4"
        cap = cv2.VideoCapture(str(fallback_vid)) if fallback_vid.is_file() else None

    w_vid = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if cap is not None else 1280
    h_vid = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if cap is not None else 720
    total_vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap is not None else 0

    # Resolve metric <-> source camera calibration:
    cam_meta: dict[str, Any] | None = None
    if "registration_manifest" in prov and "shared_room_frame" in prov:
        reg = json.loads(Path(prov["registration_manifest"]).read_text())
        room = json.loads(Path(prov["shared_room_frame"]).read_text())
        s_room = float(room["s_room"])
        r_room = np.asarray(room["R_room"], dtype=np.float64)
        t_room = np.asarray(room["t_room"], dtype=np.float64)
        s_reg = float(reg["source_to_task_scale"])
        t_reg = np.asarray(reg["source_to_task_rigid"], dtype=np.float64)
        scale = s_room * s_reg
        rot = r_room @ t_reg[:3, :3]
        trans = s_room * (r_room @ t_reg[:3, 3]) + t_room

        trim_start = int(prov.get("trim", {}).get("start_frame", 0))
        cam_npz = np.load(reg["cameras"])
        f_idx = min(trim_start, len(cam_npz["K"]) - 1)
        k_raw = np.asarray(cam_npz["K"][f_idx], dtype=np.float64)
        c2w = np.asarray(cam_npz["c2w"][f_idx], dtype=np.float64)
        base_w = max(2.0 * float(k_raw[0, 2]), 1.0)
        base_h = max(2.0 * float(k_raw[1, 2]), 1.0)
        sx, sy = w_vid / base_w, h_vid / base_h
        k_px = np.array(
            [[k_raw[0, 0] * sx, 0.0, k_raw[0, 2] * sx], [0.0, k_raw[1, 1] * sy, k_raw[1, 2] * sy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        cam_pos_metric = scale * (rot @ c2w[:3, 3]) + trans
        cam_right_metric = rot @ c2w[:3, 0]
        cam_fwd_metric = rot @ c2w[:3, 2]
        cam_up_metric = -(rot @ c2w[:3, 1])
        cam_meta = {
            "image_width": w_vid,
            "image_height": h_vid,
            "K_pixel": k_px.tolist(),
            "fovy_deg": float(2.0 * np.degrees(np.arctan(0.5 * h_vid / k_px[1, 1]))),
            "c2w_source": c2w.tolist(),
            "meters_per_source_unit": scale,
            "rotation_src_to_metric": rot.tolist(),
            "translation_src_to_metric": trans.tolist(),
            "cam_pos_metric": cam_pos_metric.tolist(),
            "cam_right_metric": cam_right_metric.tolist(),
            "cam_forward_metric": cam_fwd_metric.tolist(),
            "cam_up_metric": cam_up_metric.tolist(),
        }

    hm = np.load(ep_dir / "input" / "human_mesh.npz")
    verts_seq = np.asarray(hm["vertices"], dtype=np.float64)
    obj_qpos = np.asarray(np.load(ep_dir / "input" / "object.npz")["qpos"], dtype=np.float64)
    trim_start = int(prov.get("trim", {}).get("start_frame", 0))

    clean_plates_dir.mkdir(parents=True, exist_ok=True)
    sample_frames_dir.mkdir(parents=True, exist_ok=True)
    clean_path = clean_plates_dir / f"{ep}_clean.png"
    mid_path = sample_frames_dir / f"{ep}_mid.png"

    if cap is not None and total_vid_frames > 0:
        n_ep = len(verts_seq)
        sample_local = np.unique(np.linspace(0, n_ep - 1, min(28, n_ep), dtype=int))
        raw_frames: list[np.ndarray] = []
        fg_masks: list[np.ndarray] = []
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))

        for loc_i in sample_local:
            vid_i = min(trim_start + int(loc_i), total_vid_frames - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, vid_i)
            ok, bgr = cap.read()
            if not ok:
                continue
            raw_frames.append(bgr)
            mask = np.zeros((h_vid, w_vid), dtype=np.uint8)
            if cam_meta is not None:
                # Project human + object vertices to mask out moving foreground & floor cast shadows:
                r_o = Rotation.from_quat(obj_qpos[loc_i, 3:7], scalar_first=True).as_matrix()
                pts_o = obj_verts_local @ r_o.T + obj_qpos[loc_i, :3]
                for pts_3d in (verts_seq[loc_i, ::3], pts_o):
                    uv, z = project_metric_points_to_image(pts_3d, cam_meta)
                    vis = z > 0.1
                    if np.count_nonzero(vis) >= 4:
                        pts_px = np.clip(uv[vis], [-500, -500], [w_vid + 500, h_vid + 500]).astype(np.int32)
                        hull = cv2.convexHull(pts_px)
                        cv2.fillConvexPoly(mask, hull, 255)
                mask = cv2.dilate(mask, kernel, iterations=1)
            fg_masks.append(mask > 0)

        # Also check pre-trim frame 0 if human hadn't walked in yet!
        if trim_start > 5:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok0, bgr0 = cap.read()
            if ok0:
                mask0 = np.zeros((h_vid, w_vid), dtype=bool)
                if cam_meta is not None:
                    # Mask only the stationary object at frame 0 if we want pure room background:
                    r_o0 = Rotation.from_quat(obj_qpos[0, 3:7], scalar_first=True).as_matrix()
                    pts_o0 = obj_verts_local @ r_o0.T + obj_qpos[0, :3]
                    uv0, z0 = project_metric_points_to_image(pts_o0, cam_meta)
                    if np.count_nonzero(z0 > 0.1) >= 4:
                        m_u8 = np.zeros((h_vid, w_vid), dtype=np.uint8)
                        cv2.fillConvexPoly(m_u8, cv2.convexHull(uv0[z0 > 0.1].astype(np.int32)), 255)
                        mask0 = cv2.dilate(m_u8, kernel, iterations=1) > 0
                raw_frames.insert(0, bgr0)
                fg_masks.insert(0, mask0)

        mid_vid = min(trim_start + n_ep // 2, total_vid_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid_vid)
        ok_m, bgr_mid = cap.read()
        cap.release()

        if raw_frames:
            stack = np.stack(raw_frames, axis=0)  # (K, H, W, 3)
            fg = np.stack(fg_masks, axis=0)  # (K, H, W)
            full_med = np.median(stack, axis=0).astype(np.uint8)
            masked = stack.astype(np.float32)
            masked[fg] = np.nan
            with np.errstate(all="ignore"):
                clean_med = np.nanmedian(masked, axis=0)
            nan_hole = np.any(np.isnan(clean_med), axis=-1)
            clean_bgr = np.where(np.isnan(clean_med), full_med, clean_med).astype(np.uint8)
            if np.any(nan_hole) and not np.all(nan_hole):
                hole_u8 = cv2.dilate(
                    nan_hole.astype(np.uint8) * 255,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
                    iterations=1,
                )
                clean_bgr = cv2.inpaint(clean_bgr, hole_u8, inpaintRadius=16.0, flags=cv2.INPAINT_TELEA)
            cv2.imwrite(str(clean_path), clean_bgr)
            cv2.imwrite(str(mid_path), bgr_mid if ok_m else raw_frames[len(raw_frames) // 2])

    return {
        "episode": ep,
        "frames": int(len(verts_seq)),
        "fps": float(task["fps"]),
        "clean_plate": str(clean_path) if clean_path.is_file() else None,
        "mid_frame": str(mid_path) if mid_path.is_file() else None,
        "camera": cam_meta,
    }


def extract_scene_context(
    episode_dirs: list[Path],
    output_dir: Path,
) -> dict[str, Any]:
    """Build a complete, self-contained `SceneAgentContext` folder for `1..N` task episodes."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    episode_dirs = [Path(p).resolve() for p in episode_dirs]

    first_task = json.loads((episode_dirs[0] / "task.json").read_text())
    obj_mesh = trimesh.load(first_task["object"]["visual_mesh"], force="mesh", process=False)
    v_obj_all = np.asarray(obj_mesh.vertices, dtype=np.float64)
    if len(v_obj_all) > 800:
        v_obj = v_obj_all[np.random.default_rng(0).choice(len(v_obj_all), 800, replace=False)]
    else:
        v_obj = v_obj_all

    episodes_meta: dict[str, Any] = {}
    all_pelvis: list[np.ndarray] = []
    all_human_sub: list[np.ndarray] = []
    all_grasp_wrists: list[np.ndarray] = []
    per_ep_trajs: dict[str, dict[str, np.ndarray]] = {}

    for ep_dir in episode_dirs:
        ep = ep_dir.name
        info = _extract_episode_camera_and_clean_plate(
            ep_dir, output_dir / "clean_plates", output_dir / "sample_frames", v_obj
        )
        hm = np.asarray(np.load(ep_dir / "input" / "human_mesh.npz")["vertices"], dtype=np.float64)
        hj = np.asarray(np.load(ep_dir / "input" / "human.npz")["human_joints"], dtype=np.float64)
        hh = np.load(ep_dir / "input" / "human_hands.npz")
        ct = np.load(ep_dir / "input" / "contacts.npz")
        oq = np.asarray(np.load(ep_dir / "input" / "object.npz")["qpos"], dtype=np.float64)

        lw_act = ct["left_weights"].sum(axis=1) > 0.05
        rw_act = ct["right_weights"].sum(axis=1) > 0.05
        l_wrist = np.asarray(hh["left_joints_world"][:, 0], dtype=np.float64)
        r_wrist = np.asarray(hh["right_joints_world"][:, 0], dtype=np.float64)
        if np.any(lw_act):
            all_grasp_wrists.append(l_wrist[lw_act])
        if np.any(rw_act):
            all_grasp_wrists.append(r_wrist[rw_act])

        all_pelvis.append(hj[:, 0])
        all_human_sub.append(hm[:, ::18].reshape(-1, 3))
        rots = Rotation.from_quat(oq[:, 3:7], scalar_first=True).as_matrix()
        pts_obj_seq = np.einsum("tij,vj->tvi", rots, v_obj) + oq[:, None, :3]

        per_ep_trajs[ep] = {
            "human_sub": hm[:, ::8],
            "hands_verts": np.concatenate([hh["left_vertices_world"][:, ::3], hh["right_vertices_world"][:, ::3]], axis=1),
            "l_wrist": l_wrist,
            "r_wrist": r_wrist,
            "lw_act": lw_act,
            "rw_act": rw_act,
            "obj_pts": pts_obj_seq,
            "obj_qpos": oq,
            "pelvis": hj[:, 0],
        }
        info["contact_frames"] = {
            "left_active_count": int(np.sum(lw_act)),
            "right_active_count": int(np.sum(rw_act)),
            "first_contact_frame": int(
                min(
                    np.flatnonzero(lw_act)[0] if np.any(lw_act) else len(oq),
                    np.flatnonzero(rw_act)[0] if np.any(rw_act) else len(oq),
                )
            ),
            "last_contact_frame": int(
                max(
                    np.flatnonzero(lw_act)[-1] if np.any(lw_act) else 0,
                    np.flatnonzero(rw_act)[-1] if np.any(rw_act) else 0,
                )
            ),
        }
        episodes_meta[ep] = info

    room_center_xy = np.concatenate(all_pelvis, axis=0).mean(axis=0)
    human_cloud = np.concatenate(all_human_sub, axis=0)
    wrist_cloud = np.concatenate(all_grasp_wrists, axis=0) if all_grasp_wrists else np.empty((0, 3))

    # Parse initial obstacle planes from task["environment"] XMLs:
    initial_surfaces: list[dict[str, Any]] = []
    for env_item in first_task.get("environment", ()):
        ename = env_item["name"]
        xml_p = Path(env_item["xml"])
        pos_base = np.asarray(env_item.get("position", [0.0, 0.0, 0.0]), dtype=np.float64)
        import mujoco as mj
        m_env = mj.MjModel.from_xml_path(str(xml_p))
        d_env = mj.MjData(m_env)
        mj.mj_forward(m_env, d_env)
        for g in range(m_env.ngeom):
            if m_env.geom_type[g] != mj.mjtGeom.mjGEOM_BOX:
                continue
            g_pos = pos_base + d_env.geom_xpos[g]
            g_rot = d_env.geom_xmat[g].reshape(3, 3).copy()
            g_half = m_env.geom_size[g].copy()
            thin_axis = int(np.argmin(g_half))
            normal = g_rot[:, thin_axis].copy()
            if float((room_center_xy - g_pos) @ normal) < 0.0:
                normal = -normal
            # Construct clean right-handed `(u_horiz, v_up, normal)` frame:
            up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(float(up @ normal)) > 0.95:
                up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            v_ax = up - float(up @ normal) * normal
            v_ax /= np.linalg.norm(v_ax)
            u_ax = np.cross(v_ax, normal)
            u_ax /= np.linalg.norm(u_ax)

            corners_local = np.array(
                [[sx * g_half[0], sy * g_half[1], sz * g_half[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
            )
            corners_w = corners_local @ g_rot.T + g_pos
            u_span = float(np.ptp((corners_w - g_pos) @ u_ax))
            v_span = float(np.ptp((corners_w - g_pos) @ v_ax))
            thickness = float(2.0 * g_half[thin_axis])

            # Note: legacy `prepare_a3_12_shared.py` centered the box on the fitted plane `g_pos`,
            # so `g_pos` IS the original fitted plane center (while `g_pos + 0.5*thickness*normal` protruded inward!).
            plane_center = g_pos.copy()

            # Compute lateral bin occupancy along `u_ax` (every 0.25 m) so the agent sees recessed doors vs pillars!
            rel_h = np.column_stack([(human_cloud - plane_center) @ u_ax, (human_cloud - plane_center) @ v_ax, (human_cloud - plane_center) @ normal])
            in_panel_hv = (np.abs(rel_h[:, 0]) <= 0.5 * u_span + 0.15) & (np.abs(rel_h[:, 1]) <= 0.5 * v_span + 0.15)
            bins_profile = []
            u_edges = np.linspace(-0.5 * u_span, 0.5 * u_span, max(5, int(round(u_span / 0.30)) + 1))
            for b_i in range(len(u_edges) - 1):
                u0, u1 = float(u_edges[b_i]), float(u_edges[b_i + 1])
                m_b = in_panel_hv & (rel_h[:, 0] >= u0) & (rel_h[:, 0] < u1)
                min_h_n = float(rel_h[m_b, 2].min()) if np.any(m_b) else None
                min_w_n = None
                if len(wrist_cloud):
                    rw = np.column_stack([(wrist_cloud - plane_center) @ u_ax, (wrist_cloud - plane_center) @ v_ax, (wrist_cloud - plane_center) @ normal])
                    mw = (rw[:, 0] >= u0) & (rw[:, 0] < u1) & (np.abs(rw[:, 1]) <= 0.5 * v_span + 0.15)
                    if np.any(mw):
                        min_w_n = float(rw[mw, 2].min())
                bins_profile.append(
                    {
                        "u_range_m": [round(u0, 3), round(u1, 3)],
                        "min_human_skin_normal_m": round(min_h_n, 4) if min_h_n is not None else None,
                        "min_active_wrist_center_normal_m": round(min_w_n, 4) if min_w_n is not None else None,
                    }
                )

            # Check object rest/lean proximity at frame 0 and final frame across episodes:
            lean_evidence = []
            for ep, tr in per_ep_trajs.items():
                for tag, f_i in (("start_f0", 0), ("end_f_last", len(tr["obj_pts"]) - 1)):
                    po = tr["obj_pts"][f_i]
                    ro = np.column_stack([(po - plane_center) @ u_ax, (po - plane_center) @ v_ax, (po - plane_center) @ normal])
                    inside_uv = (np.abs(ro[:, 0]) <= 0.5 * u_span + 0.08) & (np.abs(ro[:, 1]) <= 0.5 * v_span + 0.08)
                    if np.any(inside_uv):
                        k_min = int(np.argmin(np.abs(ro[inside_uv, 2])))
                        pt_best = po[inside_uv][k_min]
                        rb = ro[inside_uv][k_min]
                        if abs(float(rb[2])) < 0.28:
                            lean_evidence.append(
                                {
                                    "episode": ep,
                                    "when": tag,
                                    "point_world_m": [round(float(x), 4) for x in pt_best],
                                    "u_m": round(float(rb[0]), 4),
                                    "v_m": round(float(rb[1]), 4),
                                    "normal_coord_from_fitted_plane_m": round(float(rb[2]), 4),
                                }
                            )

            initial_surfaces.append(
                {
                    "entity_name": ename,
                    "geom_name": m_env.geom(g).name or ename,
                    "fitted_plane_center_m": [round(float(x), 5) for x in plane_center],
                    "room_normal": [round(float(x), 6) for x in normal],
                    "tangent_u_horiz": [round(float(x), 6) for x in u_ax],
                    "tangent_v_up": [round(float(x), 6) for x in v_ax],
                    "width_m": round(u_span, 4),
                    "height_m": round(v_span, 4),
                    "legacy_thickness_m": round(thickness, 4),
                    "lateral_occupancy_bins": bins_profile,
                    "object_rest_or_lean_points": lean_evidence,
                }
            )

    # Save overview boards (`clean_plates_overview.jpg` + `blueprint_views.png`):
    plate_tiles = []
    for ep, info in episodes_meta.items():
        if info["clean_plate"] and Path(info["clean_plate"]).is_file():
            im = cv2.imread(info["clean_plate"])
            im = cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA)
            # Overlay initial fitted surface wireframes in yellow:
            if info["camera"] is not None:
                for surf in initial_surfaces:
                    pc = np.asarray(surf["fitted_plane_center_m"])
                    ua = np.asarray(surf["tangent_u_horiz"]) * (0.5 * surf["width_m"])
                    va = np.asarray(surf["tangent_v_up"]) * (0.5 * surf["height_m"])
                    quad = np.array([pc - ua - va, pc + ua - va, pc + ua + va, pc - ua + va, pc - ua - va])
                    uv, z = project_metric_points_to_image(quad, info["camera"])
                    if np.all(z > 0.1):
                        pts_i = uv.astype(np.int32) * np.array([640.0 / info["camera"]["image_width"], 360.0 / info["camera"]["image_height"]])
                        cv2.polylines(im, [pts_i.astype(np.int32)], False, (0, 220, 255), 2, cv2.LINE_AA)
                        c_px = pts_i[:-1].mean(axis=0).astype(int)
                        cv2.putText(im, surf["entity_name"], (int(np.clip(c_px[0] - 35, 8, 560)), int(np.clip(c_px[1], 24, 345))), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2, cv2.LINE_AA)
            cv2.rectangle(im, (0, 0), (260, 30), (20, 20, 20), -1)
            cv2.putText(im, f"{ep} clean plate + init planes", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            plate_tiles.append(im)
    if plate_tiles:
        cols = min(3, len(plate_tiles))
        rows = int(np.ceil(len(plate_tiles) / cols))
        while len(plate_tiles) < rows * cols:
            plate_tiles.append(np.zeros_like(plate_tiles[0]))
        grid = np.vstack([np.hstack(plate_tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
        cv2.imwrite(str(output_dir / "clean_plates_overview.jpg"), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # Render metric top-down XY blueprint:
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 7.5), dpi=150)
    ax.scatter(human_cloud[::5, 0], human_cloud[::5, 1], s=1.5, alpha=0.18, c="#1f77b4", label="6-clip human occupancy")
    if len(wrist_cloud):
        ax.scatter(wrist_cloud[:, 0], wrist_cloud[:, 1], s=6, alpha=0.45, c="#ff7f0e", label="Active grasp wrists")
    for ep, tr in per_ep_trajs.items():
        ax.plot(tr["obj_qpos"][:, 0], tr["obj_qpos"][:, 1], lw=1.2, alpha=0.75, label=f"{ep} obj path")
        ax.scatter([tr["obj_qpos"][0, 0]], [tr["obj_qpos"][0, 1]], marker="o", s=35, c="green")
        ax.scatter([tr["obj_qpos"][-1, 0]], [tr["obj_qpos"][-1, 1]], marker="x", s=45, c="red")
    for surf in initial_surfaces:
        pc = np.asarray(surf["fitted_plane_center_m"])
        ua = np.asarray(surf["tangent_u_horiz"]) * (0.5 * surf["width_m"])
        nm = np.asarray(surf["room_normal"])
        p1, p2 = pc - ua, pc + ua
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], "k--", lw=2.2)
        ax.arrow(pc[0], pc[1], 0.18 * nm[0], 0.18 * nm[1], head_width=0.04, color="crimson")
        ax.text(pc[0], pc[1], f" {surf['entity_name']}", fontsize=9, fontweight="bold", color="crimson")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.set_xlabel("World X [m]")
    ax.set_ylabel("World Y [m]")
    ax.set_title("Top-Down Metric Room Blueprint (Dashed = Initial Planes, Arrow = Room Normal)")
    ax.legend(loc="best", fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir / "blueprint_topdown.png")
    plt.close(fig)

    summary = {
        "schema": "a3-scene-agent-context/v1",
        "object_name": first_task["object"]["name"],
        "object_body": first_task["object"].get("body", first_task["object"]["name"]),
        "object_free_joint": first_task["object"].get("free_joint"),
        "object_xml": str(first_task["object"]["xml"]) if first_task["object"].get("xml") else None,
        "object_articulated_joint_names": list(first_task["object"].get("articulated_joint_names") or []),
        "object_visual_mesh": str(first_task["object"]["visual_mesh"]),
        "object_collision_meshes": [str(p) for p in first_task["object"]["collision_meshes"]],
        "object_mass_kg": float(first_task["object"]["mass_kg"]),
        "episode_dirs": [str(p) for p in episode_dirs],
        "room_human_bounds_min_m": [round(float(x), 4) for x in human_cloud.min(axis=0)],
        "room_human_bounds_max_m": [round(float(x), 4) for x in human_cloud.max(axis=0)],
        "room_center_xy_m": [round(float(x), 4) for x in room_center_xy],
        "initial_surfaces": initial_surfaces,
        "episodes": episodes_meta,
    }
    (output_dir / "scene_constraints.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    res = extract_scene_context(args.episode_dirs, args.out_dir)
    print(
        f"[SCENE-CONTEXT OK] {len(res['episodes'])} episodes, "
        f"{len(res['initial_surfaces'])} initial surfaces -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
