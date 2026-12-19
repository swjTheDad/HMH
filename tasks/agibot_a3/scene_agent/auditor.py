"""Objective 4-gate physics, clearance, Warp compatibility, and visual reprojection auditor."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from human2robot.data.contracts import EnvironmentSpec, ObjectSpec
from human2robot.scene.builder import environment_spec as h2r_env_spec
from human2robot.scene.builder import object_spec as h2r_obj_spec

from ..assets import OUTPUT
from .compiler import dress_scene_spec
from .textures import project_metric_points_to_image


def _resolve_rl_python(repo_root: Path) -> str:
    rl_py = os.environ.get("SM_PYTHON") or os.environ.get("A3_RL_PYTHON")
    if rl_py:
        return rl_py
    for cand_py in (
        repo_root / "bin/py-supermimic",
        repo_root.parent / "envs/supermimic/bin/python",
        repo_root / ".venv-rl/bin/python",
        repo_root.parent / "human2robot/.venv-rl/bin/python",
    ):
        if cand_py.is_file():
            return str(cand_py)
    return sys.executable


def _check_stage_b_environment_specs(
    env_list: list[dict[str, Any]],
    repo_root: Path,
    rl_py: str,
) -> tuple[bool, str | None]:
    """Validate Stage B ``supermimic.tasks.a3.assets.environment_spec`` inside the RL interpreter."""
    payload = json.dumps([{"xml": str(e["xml"]), "name": str(e["name"])} for e in env_list])
    check_code = (
        "import json, sys; "
        "from supermimic.tasks.a3.assets import environment_spec; "
        "[environment_spec(e['xml'], e['name']).compile() for e in json.loads(sys.argv[1])]"
    )
    env_sub = {
        **dict(os.environ),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": f"{repo_root / 'supermimic/src'}:{repo_root}:{repo_root / 'src'}",
    }
    proc = subprocess.run(
        [rl_py, "-c", check_code, payload],
        cwd=str(repo_root),
        env=env_sub,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        return True, None
    err = (proc.stderr or proc.stdout or f"returncode={proc.returncode}").strip()
    return False, err.splitlines()[-1] if err else f"returncode={proc.returncode}"


def _box_sd(pts: np.ndarray, center: np.ndarray, rot: np.ndarray, half: np.ndarray) -> np.ndarray:
    rel = (pts - center) @ rot
    q = np.abs(rel) - half
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(np.max(q, axis=-1), 0.0)


def _box_wireframe_edges(center: np.ndarray, rot: np.ndarray, half: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    signs = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        dtype=np.float64,
    )
    verts = (signs * half) @ rot.T + center
    idx_pairs = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    return [(verts[i], verts[j]) for i, j in idx_pairs]


def _geom_sample_points_world(
    model: mujoco.MjModel, data: mujoco.MjData, gid: int
) -> np.ndarray:
    """Return representative world-space surface points for a visual-only MuJoCo geom."""
    gtype = int(model.geom_type[gid])
    pos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
    rot = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
    size = np.asarray(model.geom_size[gid], dtype=np.float64)
    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        grid = np.array(
            [
                [sx, sy, sz]
                for sx in (-1.0, 0.0, 1.0)
                for sy in (-1.0, 0.0, 1.0)
                for sz in (-1.0, 1.0)
            ],
            dtype=np.float64,
        )
        return (grid * size[None, :]) @ rot.T + pos[None, :]
    if gtype in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
        half_len = float(size[1])
        zs = np.linspace(-half_len, half_len, 7, dtype=np.float64)
        local = np.column_stack([np.zeros_like(zs), np.zeros_like(zs), zs])
        return local @ rot.T + pos[None, :]
    if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(model.geom_dataid[gid])
        if mid < 0:
            return np.zeros((0, 3), dtype=np.float64)
        adr = int(model.mesh_vertadr[mid])
        nvert = int(model.mesh_vertnum[mid])
        if nvert <= 0:
            return np.zeros((0, 3), dtype=np.float64)
        verts = np.asarray(model.mesh_vert[adr : adr + nvert], dtype=np.float64)
        stride = max(1, len(verts) // 64)
        return verts[::stride] @ rot.T + pos[None, :]
    return np.zeros((0, 3), dtype=np.float64)


def check_uncovered_visual_obstacles(
    env_list: list[dict[str, Any]],
    col_boxes: list[dict[str, Any]],
    human_points_world: np.ndarray,
    *,
    coverage_tol_m: float = 0.018,
    max_visual_penetration_m: float = 0.005,
    min_uncovered_frac: float = 0.35,
    min_span_m: float = 0.05,
    floor_z_max_m: float = 0.03,
) -> list[dict[str, Any]]:
    """Detect workspace-adjacent visual-only geoms lacking backing collision geometry.

    Prevents ghost furniture/obstacles (e.g., setting a chair backrest or shelf panel to
    ``role="visual"`` to bypass Gate 1 clearance) without penalizing distant background trim
    or surface veneers backed by collision boxes. Flags any unbacked visual geom penetrated
    by the human mesh/hands deeper than ``max_visual_penetration_m``.
    """
    h_pts = np.asarray(human_points_world, dtype=np.float64).reshape(-1, 3)
    if len(h_pts) == 0:
        return []
    col_parsed = [
        (
            np.asarray(cb["center"], dtype=np.float64),
            np.asarray(cb["rot"], dtype=np.float64),
            np.asarray(cb["half_size"], dtype=np.float64),
        )
        for cb in col_boxes
    ]
    findings: list[dict[str, Any]] = []
    for entry in env_list:
        xml_path = entry.get("xml")
        if not xml_path or not Path(xml_path).is_file():
            continue
        m_e = mujoco.MjModel.from_xml_path(str(xml_path))
        d_e = mujoco.MjData(m_e)
        mujoco.mj_forward(m_e, d_e)
        for g in range(m_e.ngeom):
            if m_e.geom_contype[g] != 0 or m_e.geom_conaffinity[g] != 0:
                continue
            pts = _geom_sample_points_world(m_e, d_e, g)
            if len(pts) == 0:
                continue
            if float(pts[:, 2].max()) <= floor_z_max_m:
                continue
            if float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) < min_span_m:
                continue
            if col_parsed:
                min_sd_col = np.min(
                    np.stack([_box_sd(pts, c, r, h) for c, r, h in col_parsed], axis=0),
                    axis=0,
                )
            else:
                min_sd_col = np.full(len(pts), np.inf, dtype=np.float64)
            uncov = min_sd_col > coverage_tol_m
            uncov_frac = float(uncov.mean())
            if uncov_frac < min_uncovered_frac:
                continue
            u_pts = pts[uncov]
            pad = max(0.03, float(m_e.geom_size[g, 0]) + 0.02)
            lo = u_pts.min(axis=0) - pad
            hi = u_pts.max(axis=0) + pad
            in_box = np.all((h_pts >= lo) & (h_pts <= hi), axis=1)
            if not np.any(in_box):
                continue
            cand = h_pts[in_box]
            gtype = int(m_e.geom_type[g])
            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                c_g = np.asarray(d_e.geom_xpos[g], dtype=np.float64)
                r_g = np.asarray(d_e.geom_xmat[g], dtype=np.float64).reshape(3, 3)
                h_g = np.asarray(m_e.geom_size[g], dtype=np.float64)
                sd_h = _box_sd(cand, c_g, r_g, h_g)
                # Keep only candidate human points that are actually closest to uncovered area
                # (i.e. themselves outside collision coverage by > coverage_tol_m).
                if col_parsed:
                    cand_col_sd = np.min(
                        np.stack([_box_sd(cand, c, r, h) for c, r, h in col_parsed], axis=0),
                        axis=0,
                    )
                    keep = cand_col_sd > coverage_tol_m
                    if not np.any(keep):
                        continue
                    sd_h = sd_h[keep]
                min_d = float(sd_h.min())
            else:
                if col_parsed:
                    cand_col_sd = np.min(
                        np.stack([_box_sd(cand, c, r, h) for c, r, h in col_parsed], axis=0),
                        axis=0,
                    )
                    cand = cand[cand_col_sd > coverage_tol_m]
                    if len(cand) == 0:
                        continue
                if gtype in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
                    p0, p1 = u_pts[0], u_pts[-1]
                    ab = p1 - p0
                    ab2 = max(float(ab @ ab), 1e-12)
                    t = np.clip(((cand - p0) @ ab) / ab2, 0.0, 1.0)
                    proj = p0[None, :] + t[:, None] * ab[None, :]
                    min_d = float(np.linalg.norm(cand - proj, axis=1).min()) - float(m_e.geom_size[g, 0])
                else:
                    dists = np.linalg.norm(cand[:, None, :] - u_pts[None, :, :], axis=-1)
                    min_d = float(dists.min())
            if min_d < -max_visual_penetration_m:
                gname = mujoco.mj_id2name(m_e, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
                findings.append(
                    {
                        "entity": str(entry.get("name", "")),
                        "geom": gname,
                        "uncovered_frac": round(uncov_frac, 3),
                        "penetration_mm": round(-min_d * 1000.0, 2),
                    }
                )
    return findings


def _visible_gpu_set() -> set[int]:
    raw = os.environ.get("A3_GPU_IDS", "").strip()
    if raw:
        return {int(i.strip()) for i in raw.split(",") if i.strip()}
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            found = {int(line.strip()) for line in proc.stdout.splitlines() if line.strip().isdigit()}
            if found:
                return found
    except Exception:
        pass
    return {0}


def audit_episode_clearance(
    room_dir: str | Path,
    ep_dir: str | Path,
    *,
    out_dir: str | Path | None = None,
    human_penetration_tol_m: float = 0.048,
    human_core_penetration_tol_m: float = 0.025,
    active_wrist_min_clearance_m: float = 0.022,
    moving_obj_penetration_tol_m: float = 0.004,
    floor_sink_tol_m: float = 0.045,
    human_floor_sink_p05_tol_m: float = 0.065,
    human_floor_sink_abs_tol_m: float = 0.120,
    room_envelope_margin_m: float = 1.50,
    open_side_envelope_margin_m: float = 3.50,
) -> dict[str, Any]:
    """Read-only per-episode clearance audit against an immutable, already-validated RoomPackage.

    Never modifies `room_dir`. Distinguishes `known_wall_penetration`, `wrist_clearance`,
    `moving_object_penetration`, `floor_sink`, and `out_of_modeled_room`.
    """
    rdir = Path(room_dir).resolve()
    edir = Path(ep_dir).resolve()
    val_p = rdir / "room_validation.json"
    val = json.loads(val_p.read_text()) if val_p.is_file() else {}
    if not val.get("all_gates_passed"):
        raise ValueError(f"Frozen RoomPackage is not validated: {rdir}")

    aes = json.loads((rdir / "aesthetics.json").read_text())
    col_boxes = aes["collision_boxes"]
    task = json.loads((edir / "task.json").read_text())
    fps = float(task.get("fps", 30.0))

    obj_mesh = trimesh.load(task["object"]["visual_mesh"], force="mesh", process=False)
    v_obj_all = np.asarray(obj_mesh.vertices, dtype=np.float64)
    v_obj = v_obj_all[:: max(1, len(v_obj_all) // 600)]

    hm = np.asarray(np.load(edir / "input" / "human_mesh.npz")["vertices"], dtype=np.float64)[:, ::4]
    hj_path = edir / "input" / "human.npz"
    core_joints: np.ndarray | None = None
    if hj_path.is_file():
        hj_doc = np.load(hj_path)
        if "human_joints" in hj_doc.files:
            hj_arr = np.asarray(hj_doc["human_joints"], dtype=np.float64)
            if hj_arr.ndim == 3 and hj_arr.shape[1] >= 18:
                core_joints = hj_arr[:, :18, :]
    hh = np.load(edir / "input" / "human_hands.npz")
    ct = np.load(edir / "input" / "contacts.npz")
    oq = np.asarray(np.load(edir / "input" / "object.npz")["qpos"], dtype=np.float64)

    lw_act = ct["left_weights"].sum(axis=1) > 0.05
    rw_act = ct["right_weights"].sum(axis=1) > 0.05
    l_wrist = np.asarray(hh["left_joints_world"][:, 0], dtype=np.float64)
    r_wrist = np.asarray(hh["right_joints_world"][:, 0], dtype=np.float64)
    hands_v = np.concatenate([hh["left_vertices_world"][:, ::2], hh["right_vertices_world"][:, ::2]], axis=1)
    all_h = np.concatenate([hm, hands_v], axis=1)

    rots = Rotation.from_quat(oq[:, 3:7], scalar_first=True).as_matrix()
    pts_o = np.einsum("tij,vj->tvi", rots, v_obj) + oq[:, None, :3]
    # World-space vertex speed captures both translation and pure rotation about COM
    if len(pts_o) > 1:
        vtx_speed = np.linalg.norm(np.diff(pts_o, axis=0), axis=-1).max(axis=1) * fps
        obj_speed = np.r_[0.0, vtx_speed]
    else:
        obj_speed = np.zeros(len(pts_o), dtype=np.float64)
    mid_manip = (lw_act | rw_act) & (obj_speed > 0.12)

    worst_human_pen_m = 0.0
    worst_human_detail: dict[str, Any] | None = None
    worst_core_pen_m = 0.0
    worst_core_detail: dict[str, Any] | None = None
    panel_crossing_detail: dict[str, Any] | None = None
    worst_wrist_clear_m = float("inf")
    worst_wrist_detail: dict[str, Any] | None = None
    worst_moving_obj_pen_m = 0.0
    worst_moving_obj_detail: dict[str, Any] | None = None

    box_xy_lo = np.array([np.inf, np.inf], dtype=np.float64)
    box_xy_hi = np.array([-np.inf, -np.inf], dtype=np.float64)

    for cb in col_boxes:
        c = np.asarray(cb["center"], dtype=np.float64)
        r = np.asarray(cb["rot"], dtype=np.float64)
        h = np.asarray(cb["half_size"], dtype=np.float64)
        gname = f"{cb['entity']}/{cb['geom']}"

        # Track modeled room XY bounds from collision box corners
        signs = np.array([[-1, -1, -1], [1, -1, -1], [-1, 1, -1], [1, 1, -1],
                          [-1, -1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, 1]], dtype=np.float64)
        corners = (signs * h) @ r.T + c
        box_xy_lo = np.minimum(box_xy_lo, corners[:, :2].min(axis=0))
        box_xy_hi = np.maximum(box_xy_hi, corners[:, :2].max(axis=0))

        sd_h = _box_sd(all_h, c, r, h).min(axis=1)
        f_h = int(np.argmin(sd_h))
        pen_h = max(0.0, -float(sd_h[f_h]))
        if pen_h > worst_human_pen_m:
            worst_human_pen_m = pen_h
            worst_human_detail = {"frame": f_h, "geom": gname, "penetration_mm": round(pen_h * 1000.0, 2)}

        if core_joints is not None:
            sd_c = _box_sd(core_joints, c, r, h).min(axis=1)
            f_c = int(np.argmin(sd_c))
            pen_c = max(0.0, -float(sd_c[f_c]))
            if pen_c > worst_core_pen_m:
                worst_core_pen_m = pen_c
                worst_core_detail = {"frame": f_c, "geom": gname, "core_penetration_mm": round(pen_c * 1000.0, 2)}
            # Thin-panel crossing test: only for genuinely thin wall/door panels (thickness <= 0.30m
            # and aspect ratio >= 4.0) so finite furniture boxes do not false-positive when walked around.
            h_min = float(np.min(h))
            h_max = float(np.max(h))
            if panel_crossing_detail is None and h_min <= 0.15 and (h_max / max(h_min, 1e-6)) >= 4.0:
                k_thin = int(np.argmin(h))
                other = [ax for ax in range(3) if ax != k_thin]
                rel_core = (core_joints - c) @ r
                in_fp = (
                    (np.abs(rel_core[..., other[0]]) <= h[other[0]])
                    & (np.abs(rel_core[..., other[1]]) <= h[other[1]])
                )
                # Flag an actual centerline crossing between consecutive frames while inside
                # the panel's in-plane footprint (walking around a finite panel end stays clean).
                if len(rel_core) >= 2:
                    s_prev = rel_core[:-1, :, k_thin]
                    s_next = rel_core[1:, :, k_thin]
                    crossed_mask = in_fp[:-1] & in_fp[1:] & ((s_prev * s_next) < 0.0)
                    if np.any(crossed_mask):
                        f_x = int(np.flatnonzero(crossed_mask.any(axis=1))[0]) + 1
                        panel_crossing_detail = {"frame": f_x, "geom": gname, "reason": "core_crossed_panel_centerline"}

        sd_obj_all = _box_sd(pts_o, c, r, h).min(axis=1)
        stationary_lean_mask = bool(cb.get("load_bearing_or_lean")) & (sd_obj_all < 0.045) & (obj_speed < 0.12)
        for side_name, w_pts, act_mask in (("left", l_wrist, lw_act), ("right", r_wrist, rw_act)):
            chk_idx = np.flatnonzero(act_mask & (~stationary_lean_mask))
            if len(chk_idx) > 0:
                sd_w = _box_sd(w_pts[chk_idx], c, r, h)
                k_w = int(np.argmin(sd_w))
                if float(sd_w[k_w]) < worst_wrist_clear_m:
                    worst_wrist_clear_m = float(sd_w[k_w])
                    worst_wrist_detail = {
                        "frame": int(chk_idx[k_w]),
                        "side": side_name,
                        "geom": gname,
                        "wrist_clearance_mm": round(float(sd_w[k_w]) * 1000.0, 2),
                    }

        # Non-support geometry must never be penetrated at any frame (including pure rotation or rest);
        # load-bearing/lean surfaces allow boundary resting contact outside mid-manipulation.
        if cb.get("load_bearing_or_lean"):
            mov_mask = mid_manip.copy()
            mov_mask[:10] = False
            mov_mask[-10:] = False
        else:
            mov_mask = np.ones(len(pts_o), dtype=bool)
        if np.any(mov_mask):
            sd_om = sd_obj_all[mov_mask]
            k_om = int(np.argmin(sd_om))
            pen_om = max(0.0, -float(sd_om[k_om]))
            if pen_om > worst_moving_obj_pen_m:
                worst_moving_obj_pen_m = pen_om
                worst_moving_obj_detail = {
                    "frame": int(np.flatnonzero(mov_mask)[k_om]),
                    "geom": gname,
                    "penetration_mm": round(pen_om * 1000.0, 2),
                }

    human_min_z_per_frame = all_h[..., 2].min(axis=1)
    human_min_z = float(human_min_z_per_frame.min())
    human_min_z_p05 = float(np.quantile(human_min_z_per_frame, 0.05))
    obj_min_z = float(pts_o[..., 2].min())
    out_of_room = False
    if col_boxes and np.all(np.isfinite(box_xy_lo)):
        h_xy = all_h[..., :2]
        o_xy = pts_o[..., :2]
        # Only widen envelope on an open-floor axis whose collision fixtures span < 0.50 m
        # (e.g. a single flat backdrop wall); enclosed rooms keep strict room_envelope_margin_m.
        box_span = box_xy_hi - box_xy_lo
        margins = np.where(box_span < 0.50, max(room_envelope_margin_m, open_side_envelope_margin_m), room_envelope_margin_m)
        lo = box_xy_lo - margins
        hi = box_xy_hi + margins
        if (
            np.any(h_xy < lo) or np.any(h_xy > hi)
            or np.any(o_xy < lo) or np.any(o_xy > hi)
        ):
            out_of_room = True

    reasons: list[str] = []
    eff_surface_tol = human_penetration_tol_m if core_joints is not None else min(human_penetration_tol_m, human_core_penetration_tol_m)
    if panel_crossing_detail is not None:
        reasons.append(f"known_wall_penetration_human:{panel_crossing_detail}")
    elif worst_core_pen_m > human_core_penetration_tol_m:
        reasons.append(f"known_wall_penetration_human:{worst_core_detail}")
    elif worst_human_pen_m > eff_surface_tol:
        reasons.append(f"known_wall_penetration_human:{worst_human_detail}")
    if worst_wrist_clear_m < active_wrist_min_clearance_m:
        reasons.append(f"active_wrist_clearance:{worst_wrist_detail}")
    if worst_moving_obj_pen_m > moving_obj_penetration_tol_m:
        reasons.append(f"known_wall_penetration_object:{worst_moving_obj_detail}")
    if obj_min_z < -floor_sink_tol_m or human_min_z_p05 < -human_floor_sink_p05_tol_m or human_min_z < -human_floor_sink_abs_tol_m:
        reasons.append(
            f"floor_sink:human_z={human_min_z:.3f}m(p05={human_min_z_p05:.3f}m),obj_z={obj_min_z:.3f}m"
        )
    if out_of_room:
        reasons.append("out_of_modeled_room")

    report = {
        "episode": edir.name,
        "room_dir": str(rdir),
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "worst_human_penetration_mm": round(worst_human_pen_m * 1000.0, 2),
        "worst_human_detail": worst_human_detail,
        "worst_core_penetration_mm": round(worst_core_pen_m * 1000.0, 2),
        "worst_core_detail": worst_core_detail,
        "panel_crossing_detail": panel_crossing_detail,
        "worst_active_wrist_clearance_mm": (
            round(worst_wrist_clear_m * 1000.0, 2) if np.isfinite(worst_wrist_clear_m) else None
        ),
        "worst_wrist_detail": worst_wrist_detail,
        "worst_moving_object_penetration_mm": round(worst_moving_obj_pen_m * 1000.0, 2),
        "worst_moving_obj_detail": worst_moving_obj_detail,
        "human_min_z_m": round(human_min_z, 4),
        "human_min_z_p05_m": round(human_min_z_p05, 4),
        "obj_min_z_m": round(obj_min_z, 4),
        "out_of_modeled_room": out_of_room,
    }
    if out_dir is not None:
        od = Path(out_dir).resolve()
        od.mkdir(parents=True, exist_ok=True)
        (od / f"{edir.name}_clearance.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def audit_room_package(
    room_dir: str | Path,
    context_dir: str | Path,
    *,
    gpu_id: int | None = None,
    human_penetration_tol_m: float = 0.003,
    active_wrist_min_clearance_m: float = 0.022,
    lean_contact_max_gap_m: float = 0.045,
) -> dict[str, Any]:
    """Run all 4 objective physics + visual gates on a compiled `RoomPackage`."""
    allowed_gpus = _visible_gpu_set()
    if gpu_id is None:
        gpu_id = min(allowed_gpus)
    if gpu_id not in allowed_gpus:
        raise ValueError(f"GPU {gpu_id} is outside the assigned physical GPU set {sorted(allowed_gpus)}")

    rdir = Path(room_dir).resolve()
    cdir = Path(context_dir).resolve()
    aes = json.loads((rdir / "aesthetics.json").read_text())
    env_list = []
    for entry in json.loads((rdir / "environment.json").read_text()):
        e_copy = dict(entry)
        if "xml" in e_copy:
            xp = Path(e_copy["xml"])
            if not xp.is_absolute() or not xp.is_file():
                cand = rdir / xp.name
                if cand.is_file():
                    e_copy["xml"] = str(cand.resolve())
        env_list.append(e_copy)
    ctx = json.loads((cdir / "scene_constraints.json").read_text())
    col_boxes = aes["collision_boxes"]

    obj_mesh = trimesh.load(ctx["object_visual_mesh"], force="mesh", process=False)
    v_obj_all = np.asarray(obj_mesh.vertices, dtype=np.float64)
    v_obj = v_obj_all[:: max(1, len(v_obj_all) // 600)]

    # Gate 1 & Gate 2: Per-episode human/hand/active-wrist clearance & object support/motion check
    worst_human_pen_m = 0.0
    worst_human_detail: dict[str, Any] | None = None
    worst_wrist_clear_m = float("inf")
    worst_wrist_detail: dict[str, Any] | None = None
    worst_moving_obj_pen_m = 0.0
    worst_moving_obj_detail: dict[str, Any] | None = None
    lean_min_gap_by_entity: dict[str, float] = {
        b["entity"]: float("inf") for b in col_boxes if b.get("load_bearing_or_lean")
    }
    workspace_human_chunks: list[np.ndarray] = []

    for ep_dir_str in ctx["episode_dirs"]:
        ep_dir = Path(ep_dir_str)
        ep = ep_dir.name
        hm = np.asarray(np.load(ep_dir / "input" / "human_mesh.npz")["vertices"], dtype=np.float64)[:, ::4]
        hh = np.load(ep_dir / "input" / "human_hands.npz")
        ct = np.load(ep_dir / "input" / "contacts.npz")
        oq = np.asarray(np.load(ep_dir / "input" / "object.npz")["qpos"], dtype=np.float64)
        fps = float(ctx["episodes"][ep]["fps"])

        lw_act = ct["left_weights"].sum(axis=1) > 0.05
        rw_act = ct["right_weights"].sum(axis=1) > 0.05
        l_wrist = np.asarray(hh["left_joints_world"][:, 0], dtype=np.float64)
        r_wrist = np.asarray(hh["right_joints_world"][:, 0], dtype=np.float64)
        hands_v = np.concatenate([hh["left_vertices_world"][:, ::2], hh["right_vertices_world"][:, ::2]], axis=1)
        all_h = np.concatenate([hm, hands_v], axis=1)
        workspace_human_chunks.append(hands_v[::2, ::8].reshape(-1, 3))
        workspace_human_chunks.append(hm[::4, ::16].reshape(-1, 3))

        rots = Rotation.from_quat(oq[:, 3:7], scalar_first=True).as_matrix()
        pts_o = np.einsum("tij,vj->tvi", rots, v_obj) + oq[:, None, :3]
        obj_speed = np.r_[0.0, np.linalg.norm(np.diff(oq[:, :3], axis=0), axis=1) * fps]
        mid_manip = (lw_act | rw_act) & (obj_speed > 0.12)

        for cb in col_boxes:
            c = np.asarray(cb["center"], dtype=np.float64)
            r = np.asarray(cb["rot"], dtype=np.float64)
            h = np.asarray(cb["half_size"], dtype=np.float64)
            gname = f"{cb['entity']}/{cb['geom']}"

            sd_h = _box_sd(all_h, c, r, h).min(axis=1)
            f_h = int(np.argmin(sd_h))
            pen_h = max(0.0, -float(sd_h[f_h]))
            if pen_h > worst_human_pen_m:
                worst_human_pen_m = pen_h
                worst_human_detail = {"episode": ep, "frame": f_h, "geom": gname, "penetration_mm": round(pen_h * 1000.0, 2)}

            # Active grasp wrist clearance: enforced on every collision box whenever the object is not
            # stationary-leaning right against a `load_bearing_or_lean` surface (`sd_obj < 0.045` & low speed).
            sd_obj_all = _box_sd(pts_o, c, r, h).min(axis=1)
            stationary_lean_mask = bool(cb.get("load_bearing_or_lean")) & (sd_obj_all < 0.045) & (obj_speed < 0.12)
            for side_name, w_pts, act_mask in (("left", l_wrist, lw_act), ("right", r_wrist, rw_act)):
                chk_idx = np.flatnonzero(act_mask & (~stationary_lean_mask))
                if len(chk_idx) > 0:
                    sd_w = _box_sd(w_pts[chk_idx], c, r, h)
                    k_w = int(np.argmin(sd_w))
                    if float(sd_w[k_w]) < worst_wrist_clear_m:
                        worst_wrist_clear_m = float(sd_w[k_w])
                        worst_wrist_detail = {
                            "episode": ep,
                            "frame": int(chk_idx[k_w]),
                            "side": side_name,
                            "geom": gname,
                            "wrist_clearance_mm": round(float(sd_w[k_w]) * 1000.0, 2),
                        }

            # Moving-object non-penetration: exclude first/last 10 boundary frames on lean-supporting boxes
            mov_mask = mid_manip.copy()
            if cb.get("load_bearing_or_lean"):
                mov_mask[:10] = False
                mov_mask[-10:] = False
            if np.any(mov_mask):
                sd_om = sd_obj_all[mov_mask]
                k_om = int(np.argmin(sd_om))
                pen_om = max(0.0, -float(sd_om[k_om]))
                if pen_om > worst_moving_obj_pen_m:
                    worst_moving_obj_pen_m = pen_om
                    worst_moving_obj_detail = {
                        "episode": ep,
                        "frame": int(np.flatnonzero(mov_mask)[k_om]),
                        "geom": gname,
                        "penetration_mm": round(pen_om * 1000.0, 2),
                    }

            if cb.get("load_bearing_or_lean") and cb["entity"] in lean_min_gap_by_entity:
                for f_rest in (0, len(pts_o) - 1):
                    gap = float(sd_obj_all[f_rest])
                    lean_min_gap_by_entity[cb["entity"]] = min(lean_min_gap_by_entity[cb["entity"]], gap)

    workspace_human_pts = (
        np.concatenate(workspace_human_chunks, axis=0)
        if workspace_human_chunks
        else np.zeros((0, 3), dtype=np.float64)
    )
    uncovered_visual_obstacles = check_uncovered_visual_obstacles(
        env_list, col_boxes, workspace_human_pts
    )
    gate1_passed = (
        (worst_human_pen_m <= human_penetration_tol_m)
        and (worst_wrist_clear_m >= active_wrist_min_clearance_m)
        and (len(uncovered_visual_obstacles) == 0)
    )
    lean_ok = all(-0.010 <= v <= lean_contact_max_gap_m for v in lean_min_gap_by_entity.values())
    gate2_passed = (worst_moving_obj_pen_m <= 0.004) and lean_ok

    # Gate 3: Stage A + Stage B (`supermimic`) + GPU MuJoCo-Warp `smoke_gpu` verification
    obj_free_joint = ctx.get("object_free_joint", f"{ctx['object_name']}_free_joint")
    obj_xml = Path(ctx["object_xml"]) if ctx.get("object_xml") else None
    obj_art_joints = tuple(ctx.get("object_articulated_joint_names") or ())
    obj_cfg = ObjectSpec(
        name=ctx["object_name"],
        body=ctx.get("object_body", ctx["object_name"]),
        free_joint=obj_free_joint,
        visual_mesh=Path(ctx["object_visual_mesh"]),
        collision_meshes=[Path(p) for p in ctx["object_collision_meshes"]],
        xml=obj_xml,
        mass_kg=float(ctx["object_mass_kg"]),
        friction=(0.9, 0.015, 0.001),
        articulated_joint_names=obj_art_joints,
    )
    env_cfgs = [EnvironmentSpec(**e) for e in env_list]

    spec = mujoco.MjSpec()
    spec.option.timestep = 0.005
    spec.option.ccd_iterations = 50
    spec.worldbody.add_geom(
        name="terrain",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[100, 100, 0.1],
        contype=1,
        conaffinity=7,
        friction=[1.0, 0.005, 0.0001],
        rgba=[0.2, 0.3, 0.4, 1.0],
    )
    spec.attach(mujoco.MjSpec.from_file(str(OUTPUT / "robot.xml")), prefix="robot/", frame=spec.worldbody.add_frame())
    spec.attach(h2r_obj_spec(obj_cfg), prefix=f"{obj_cfg.name}/", frame=spec.worldbody.add_frame())
    for ec in env_cfgs:
        spec.attach(h2r_env_spec(ec), prefix=f"{ec.name}/", frame=spec.worldbody.add_frame())
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD
    model_phys = spec.compile()

    # Check Stage B `supermimic` environment_spec compatibility inside the RL interpreter:
    repo_root = Path(__file__).resolve().parents[3]
    rl_py = _resolve_rl_python(repo_root)
    stage_b_ok, stage_b_err = _check_stage_b_environment_specs(env_list, repo_root, rl_py)

    # Run `smoke_gpu.py` on the assigned physical GPU.
    smoke_ok = False
    smoke_report: dict[str, Any] = {}
    h2r_root = repo_root
    with tempfile.TemporaryDirectory() as tmpd:
        tp = Path(tmpd)
        mujoco.mj_saveModel(model_phys, str(tp / "scene.mjb"))
        spec.to_zip(str(tp / "scene.zip"))
        q0 = model_phys.qpos0.copy()
        q0[2] = 0.98
        if obj_cfg.free_joint:
            obj_jadr = model_phys.joint(f"{obj_cfg.name}/{obj_cfg.free_joint}").qposadr[0]
            q0[obj_jadr : obj_jadr + 3] = [0.0, 0.0, 0.65]
        elif obj_cfg.articulated_joint_names:
            for jn in obj_cfg.articulated_joint_names:
                jid = model_phys.joint(f"{obj_cfg.name}/{jn}").id
                jadr = int(model_phys.jnt_qposadr[jid])
                if bool(model_phys.jnt_limited[jid]):
                    q0[jadr] = 0.5 * float(model_phys.jnt_range[jid, 0] + model_phys.jnt_range[jid, 1])
        np.savez_compressed(tp / "motion.npz", qpos=q0[None, :])
        env_sub = {
            **dict(os.environ),
            "CUDA_VISIBLE_DEVICES": str(gpu_id),
            "MUJOCO_EGL_DEVICE_ID": str(gpu_id),
            "PYTHONPATH": f"{h2r_root}:{h2r_root / 'src'}",
        }
        proc = subprocess.run(
            [
                rl_py,
                "-m",
                "tasks.agibot_a3.smoke_gpu",
                str(tp / "scene.mjb"),
                str(tp / "motion.npz"),
                str(tp / "smoke.json"),
            ],
            cwd=str(h2r_root),
            env=env_sub,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and (tp / "smoke.json").is_file():
            smoke_report = json.loads((tp / "smoke.json").read_text())
            smoke_ok = bool(smoke_report.get("finite", False))
        else:
            smoke_report = {"returncode": proc.returncode, "stderr": proc.stderr[-500:]}

    gate3_passed = bool(stage_b_ok and smoke_ok)

    # Gate 4: Render `audit_reprojection_board.jpg` and `audit_textured_renders.jpg`
    reproj_tiles: list[np.ndarray] = []
    for ep, info in ctx["episodes"].items():
        if not info.get("clean_plate") or not Path(info["clean_plate"]).is_file() or info.get("camera") is None:
            continue
        im = cv2.imread(info["clean_plate"])
        h_im, w_im = im.shape[:2]
        # Draw collision boxes in bright cyan, visual-only boxes in warm gold:
        for e in env_list:
            m_e = mujoco.MjModel.from_xml_path(e["xml"])
            d_e = mujoco.MjData(m_e)
            mujoco.mj_forward(m_e, d_e)
            for g in range(m_e.ngeom):
                if m_e.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
                    continue
                is_col = bool(m_e.geom_contype[g] or m_e.geom_conaffinity[g])
                color = (255, 235, 0) if is_col else (60, 195, 255)
                thick = 2 if is_col else 1
                for p1, p2 in _box_wireframe_edges(
                    d_e.geom_xpos[g], d_e.geom_xmat[g].reshape(3, 3), m_e.geom_size[g]
                ):
                    uv, z = project_metric_points_to_image(np.stack([p1, p2]), info["camera"])
                    if np.all(z > 0.12):
                        pt1 = tuple(np.clip(uv[0], -2000, 4000).astype(int))
                        pt2 = tuple(np.clip(uv[1], -2000, 4000).astype(int))
                        cv2.line(im, pt1, pt2, color, thick, cv2.LINE_AA)
        im_small = cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA)
        cv2.rectangle(im_small, (0, 0), (430, 30), (18, 18, 22), -1)
        cv2.putText(
            im_small,
            f"{ep}: Cyan=Collision Boxes, Gold=Visual Trim",
            (8, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        reproj_tiles.append(im_small)

    reproj_path = rdir / "audit_reprojection_board.jpg"
    if reproj_tiles:
        cols = min(3, len(reproj_tiles))
        rows = int(np.ceil(len(reproj_tiles) / cols))
        while len(reproj_tiles) < rows * cols:
            reproj_tiles.append(np.zeros_like(reproj_tiles[0]))
        board = np.vstack([np.hstack(reproj_tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
        cv2.imwrite(str(reproj_path), board, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # Build dressed visual MuJoCo model and render side-by-side comparison vs real video:
    vis_spec = mujoco.MjSpec()
    vis_spec.option.timestep = 0.005
    vis_spec.worldbody.add_geom(
        name="terrain",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[12.0, 12.0, 0.1],
        contype=0,
        conaffinity=0,
        rgba=[1.0, 1.0, 1.0, 1.0],
    )
    vis_spec.attach(mujoco.MjSpec.from_file(str(OUTPUT / "robot.xml")), prefix="robot/", frame=vis_spec.worldbody.add_frame())
    vis_spec.attach(h2r_obj_spec(obj_cfg), prefix=f"{obj_cfg.name}/", frame=vis_spec.worldbody.add_frame())
    for ec in env_cfgs:
        vis_spec.attach(h2r_env_spec(ec), prefix=f"{ec.name}/", frame=vis_spec.worldbody.add_frame())
    dress_scene_spec(vis_spec, rdir, obj_name=obj_cfg.name, shadowsize=4096, offsamples=4)
    shown_eps = list(ctx["episodes"].items())[:2]
    for ep_name, ep_info in shown_eps:
        cm = ep_info.get("camera")
        if cm is not None and "cam_right_metric" in cm:
            c_r = np.asarray(cm["cam_right_metric"], dtype=np.float64)
            c_u = np.asarray(cm["cam_up_metric"], dtype=np.float64)
            c_r /= max(np.linalg.norm(c_r), 1e-8)
            c_u = c_u - float(c_u @ c_r) * c_r
            c_u /= max(np.linalg.norm(c_u), 1e-8)
            vis_spec.worldbody.add_camera(
                name=f"src_cam_{ep_name}",
                pos=cm["cam_pos_metric"],
                xyaxes=[*c_r.tolist(), *c_u.tolist()],
                fovy=float(cm["fovy_deg"]),
            )
    vis_spec.visual.global_.offwidth = 960
    vis_spec.visual.global_.offheight = 540
    m_vis = vis_spec.compile()
    d_vis = mujoco.MjData(m_vis)

    oj_adr = m_vis.joint(f"{obj_cfg.name}/{obj_cfg.free_joint}").qposadr[0] if obj_cfg.free_joint else None
    oj_art_adrs = [
        int(m_vis.joint(f"{obj_cfg.name}/{jn}").qposadr[0]) for jn in obj_cfg.articulated_joint_names
    ]
    s_opt = mujoco.MjvOption()
    s_opt.geomgroup[3] = 0
    ren = mujoco.Renderer(m_vis, height=540, width=960)
    render_rows: list[np.ndarray] = []

    for ep_name, ep_info in shown_eps:
        ep_d = next(Path(p) for p in ctx["episode_dirs"] if Path(p).name == ep_name)
        obj_npz_e = np.load(ep_d / "input" / "object.npz")
        oq_e = obj_npz_e["qpos"]
        hj_e = np.load(ep_d / "input" / "human.npz")["human_joints"]
        mi = len(oq_e) // 2
        d_vis.qpos[:] = m_vis.qpos0
        d_vis.qpos[:3] = [hj_e[mi, 0, 0], hj_e[mi, 0, 1], 0.94]
        if oj_adr is not None:
            d_vis.qpos[oj_adr : oj_adr + 7] = oq_e[mi]
        if oj_art_adrs and "joint_pos" in obj_npz_e.files:
            d_vis.qpos[oj_art_adrs] = obj_npz_e["joint_pos"][mi]
        mujoco.mj_forward(m_vis, d_vis)

        real_bgr = (
            cv2.resize(cv2.imread(ep_info["clean_plate"]), (640, 360), interpolation=cv2.INTER_AREA)
            if ep_info.get("clean_plate") and Path(ep_info["clean_plate"]).is_file()
            else np.zeros((360, 640, 3), dtype=np.uint8)
        )
        cv2.rectangle(real_bgr, (0, 0), (340, 28), (18, 18, 22), -1)
        cv2.putText(real_bgr, f"[1] {ep_name} Real Clean Room Plate", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

        # Render from exact calibrated 6-DoF source camera viewpoint:
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(m_vis, cam)
        cam_name = f"src_cam_{ep_name}"
        has_named_cam = mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_CAMERA, cam_name) >= 0
        if has_named_cam:
            ren.update_scene(d_vis, camera=cam_name, scene_option=s_opt)
            c_fwd = np.asarray(ep_info["camera"]["cam_forward_metric"], dtype=np.float64)
            cam.azimuth = float(np.degrees(np.arctan2(c_fwd[1], c_fwd[0])))
        else:
            ren.update_scene(d_vis, camera=cam, scene_option=s_opt)
        src_rgb = ren.render()
        src_bgr = cv2.resize(cv2.cvtColor(src_rgb, cv2.COLOR_RGB2BGR), (640, 360), interpolation=cv2.INTER_AREA)
        cv2.rectangle(src_bgr, (0, 0), (410, 28), (18, 18, 22), -1)
        cv2.putText(src_bgr, f"[2] {ep_name} Textured MuJoCo Room (Source Cam)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 255, 160), 1, cv2.LINE_AA)

        # Render 3/4 wide indoor studio view:
        m_vis.vis.global_.fovy = 44.0
        cam.lookat[:] = [hj_e[mi, 0, 0], hj_e[mi, 0, 1], 0.85]
        cam.distance = 2.75
        cam.azimuth = cam.azimuth + 32.0
        cam.elevation = -18.0
        ren.update_scene(d_vis, camera=cam, scene_option=s_opt)
        ov_rgb = ren.render()
        ov_bgr = cv2.resize(cv2.cvtColor(ov_rgb, cv2.COLOR_RGB2BGR), (640, 360), interpolation=cv2.INTER_AREA)
        cv2.rectangle(ov_bgr, (0, 0), (410, 28), (18, 18, 22), -1)
        cv2.putText(ov_bgr, f"[3] {ep_name} 3/4 Studio View + Soft Shadows", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 220, 120), 1, cv2.LINE_AA)

        # Render exact Stage-B dynamic-success gameplay orbit (`az=145°, el=-16°, dist=2.85m`):
        cam.lookat[:] = [hj_e[mi, 0, 0], hj_e[mi, 0, 1], 0.72]
        cam.distance = 2.85
        cam.azimuth = 145.0
        cam.elevation = -16.0
        ren.update_scene(d_vis, camera=cam, scene_option=s_opt)
        sb_rgb = ren.render()
        sb_bgr = cv2.resize(cv2.cvtColor(sb_rgb, cv2.COLOR_RGB2BGR), (640, 360), interpolation=cv2.INTER_AREA)
        cv2.rectangle(sb_bgr, (0, 0), (450, 28), (18, 18, 22), -1)
        cv2.putText(sb_bgr, f"[4] {ep_name} Stage-B Gameplay Cam (Props & Floor)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (165, 225, 255), 1, cv2.LINE_AA)

        render_rows.append(np.hstack([real_bgr, src_bgr, ov_bgr, sb_bgr]))
    ren.close()

    tex_render_path = rdir / "audit_textured_renders.jpg"
    if render_rows:
        cv2.imwrite(str(tex_render_path), np.vstack(render_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 93])

    gate4_passed = reproj_path.is_file() and tex_render_path.is_file()
    all_passed = bool(gate1_passed and gate2_passed and gate3_passed and gate4_passed)

    report = {
        "schema": "a3-room-validation/v1",
        "room_id": aes["room_id"],
        "all_gates_passed": all_passed,
        "gates": {
            "gate1_human_and_wrist_clearance": {
                "passed": bool(gate1_passed),
                "max_human_penetration_mm": round(worst_human_pen_m * 1000.0, 2),
                "tolerance_mm": round(human_penetration_tol_m * 1000.0, 2),
                "worst_human": worst_human_detail,
                "min_active_grasp_wrist_clearance_mm": (
                    round(worst_wrist_clear_m * 1000.0, 2) if np.isfinite(worst_wrist_clear_m) else None
                ),
                "required_wrist_clearance_mm": round(active_wrist_min_clearance_m * 1000.0, 2),
                "worst_wrist": worst_wrist_detail,
                "uncovered_visual_obstacles": uncovered_visual_obstacles,
            },
            "gate2_object_support_and_motion": {
                "passed": bool(gate2_passed),
                "max_moving_object_penetration_mm": round(worst_moving_obj_pen_m * 1000.0, 2),
                "worst_moving_object": worst_moving_obj_detail,
                "lean_entity_min_gap_mm": {
                    k: round(v * 1000.0, 2) if np.isfinite(v) else None for k, v in lean_min_gap_by_entity.items()
                },
            },
            "gate3_stage_a_stage_b_and_warp_smoke": {
                "passed": bool(gate3_passed),
                "collision_box_count": len(col_boxes),
                "stage_b_environment_spec_ok": stage_b_ok,
                "stage_b_error": stage_b_err,
                "warp_smoke_gpu_ok": smoke_ok,
                "warp_smoke_report": smoke_report,
            },
            "gate4_visual_boards": {
                "passed": bool(gate4_passed),
                "reprojection_board": str(reproj_path),
                "textured_renders_board": str(tex_render_path),
            },
        },
    }
    (rdir / "room_validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room-dir", type=Path, required=True)
    parser.add_argument("--context-dir", type=Path, required=True)
    parser.add_argument("--gpu-id", type=int, default=None)
    args = parser.parse_args()
    rep = audit_room_package(args.room_dir, args.context_dir, gpu_id=args.gpu_id)
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
    if not rep["all_gates_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
