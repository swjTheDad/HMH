"""Scene Agent post-processing step: automatic UV unwrapping + video-calibrated object texture baking.

Upgrades UV-less `object_visual.obj` meshes (0 `vt` records) with zero geometric or physical
perturbation (`mesh_pos` and `mesh_quat` remain bit-identical) and synthesizes realistic
1024x1024 textures (`object_baked.png`) from calibrated source videos + procedural PBR detail:
  - `box_6face_atlas`: 6-tile (`3x2`) OBB face UV atlas with multi-frame human-occlusion-aware
    video back-projection blended over corrugated kraft cardboard.
  - `elongated_tool_atlas`: 4-band semantic part UV atlas (ergonomic top grip, painted metallic
    shaft, wringer/clamp housing, and grooved cellular sponge/working head).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .textures import generate_procedural_texture, project_metric_points_to_image, save_rgb_png

# 6-tile (3 cols x 2 rows) layout for `box_6face_atlas`:
# Each entry: (face_name, axis_idx, axis_sign, u_axis_idx, u_sign, v_axis_idx, v_sign, tile_col, tile_row)
_BOX_FACE_TILES: tuple[tuple[str, int, float, int, float, int, float, int, int], ...] = (
    ("+X", 0, +1.0, 1, +1.0, 2, +1.0, 0, 0),
    ("-X", 0, -1.0, 1, -1.0, 2, +1.0, 1, 0),
    ("+Y", 1, +1.0, 0, -1.0, 2, +1.0, 2, 0),
    ("-Y", 1, -1.0, 0, +1.0, 2, +1.0, 0, 1),
    ("+Z", 2, +1.0, 0, +1.0, 1, +1.0, 1, 1),
    ("-Z", 2, -1.0, 0, -1.0, 1, +1.0, 2, 1),
)


def has_obj_texcoords(obj_bytes: bytes) -> bool:
    """Return True if Wavefront `.obj` bytes already contain `vt ` texture coordinates."""
    return b"\nvt " in obj_bytes or obj_bytes.startswith(b"vt ")


def parse_obj_vertices_and_faces(obj_bytes: bytes) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Parse raw `v` lines, `(N, 3)` float64 vertices, and `(F, 3)` 0-indexed triangles from `.obj`."""
    v_lines: list[str] = []
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for raw in obj_bytes.decode("utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if s.startswith("v "):
            parts = s.split()
            if len(parts) >= 4:
                v_lines.append(s)
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif s.startswith("f "):
            parts = s.split()[1:]
            idxs = [int(tok.split("/")[0]) - 1 for tok in parts if tok]
            for k in range(1, len(idxs) - 1):
                faces.append([idxs[0], idxs[k], idxs[k + 1]])
    if not verts or not faces:
        raise ValueError("Wavefront OBJ has no vertices or faces")
    return v_lines, np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def detect_object_uv_mode(verts: np.ndarray, faces: np.ndarray | None = None) -> str:
    """Auto-classify mesh geometry into `elongated_tool_atlas` or `box_6face_atlas`."""
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-6)
    order = np.argsort(span)
    ax_mid, ax_long = int(order[1]), int(order[2])
    if span[ax_long] / span[ax_mid] >= 3.0:
        pts = verts
        if faces is not None and len(faces) > 0:
            edge_mids = 0.5 * (verts[faces[:, [0, 1, 2]]] + verts[faces[:, [1, 2, 0]]]).reshape(-1, 3)
            pts = np.vstack([verts, verts[faces].mean(axis=1), edge_mids])
        s_long = (pts[:, ax_long] - vmin[ax_long]) / span[ax_long]
        mid_mask = (s_long >= 0.35) & (s_long <= 0.80)
        if np.count_nonzero(mid_mask) >= 6:
            mid_v = pts[mid_mask]
            mid_span = mid_v.max(axis=0) - mid_v.min(axis=0)
            other_axes = [a for a in range(3) if a != ax_long]
            shaft_diam = max(float(mid_span[other_axes[0]]), float(mid_span[other_axes[1]]))
            if shaft_diam < 0.55 * float(span[ax_mid]):
                return "elongated_tool_atlas"
    return "box_6face_atlas"


def unwrap_uvless_obj_bytes(
    obj_bytes: bytes,
    mode: str = "auto",
) -> tuple[bytes, str, dict[str, Any]]:
    """Inject bleed-free per-face `vt` coordinates into a UV-less `.obj` without altering `v`.

    Preserving the exact `v` vertex table guarantees MuJoCo's compiled `mesh_pos` and `mesh_quat`
    remain bit-for-bit identical (`0.0` translational/rotational shift).
    """
    if has_obj_texcoords(obj_bytes):
        return obj_bytes, "existing", {}

    v_lines, verts, faces = parse_obj_vertices_and_faces(obj_bytes)
    uv_mode = detect_object_uv_mode(verts, faces) if mode == "auto" else mode

    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    center = 0.5 * (vmin + vmax)
    half = np.maximum(0.5 * (vmax - vmin), 1e-6)
    span = 2.0 * half

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fnorm = np.cross(v1 - v0, v2 - v0)
    fnorm_len = np.maximum(np.linalg.norm(fnorm, axis=-1, keepdims=True), 1e-12)
    fnorm = fnorm / fnorm_len
    fcent = (v0 + v1 + v2) / 3.0

    # `face_uv_img` has shape `(F, 3, 2)` in image UV coordinates:
    # `u_img in [0, 1]` (left->right), `v_img in [0, 1]` (top->bottom of PNG!).
    face_uv_img = np.zeros((len(faces), 3, 2), dtype=np.float64)
    meta: dict[str, Any] = {
        "uv_mode": uv_mode,
        "bbox_min": vmin.tolist(),
        "bbox_max": vmax.tolist(),
    }

    if uv_mode == "box_6face_atlas":
        pad_u, pad_v = 0.014, 0.018
        # Match each face normal to its dominant signed coordinate axis:
        dots = np.stack(
            [fnorm[:, ax] * sgn for _, ax, sgn, _, _, _, _, _, _ in _BOX_FACE_TILES],
            axis=-1,
        )
        tile_ids = np.argmax(dots, axis=-1)
        rel = verts - center[None, :]
        for k, (_, _, _, u_ax, u_sgn, v_ax, v_sgn, t_col, t_row) in enumerate(_BOX_FACE_TILES):
            mask = tile_ids == k
            if not np.any(mask):
                continue
            f_idx = faces[mask]  # (M, 3)
            u_loc = np.clip((rel[f_idx, u_ax] * u_sgn) / half[u_ax], -1.0, 1.0)
            v_loc = np.clip((rel[f_idx, v_ax] * v_sgn) / half[v_ax], -1.0, 1.0)
            u0_t = t_col / 3.0 + pad_u
            u1_t = (t_col + 1) / 3.0 - pad_u
            v0_t = t_row / 2.0 + pad_v
            v1_t = (t_row + 1) / 2.0 - pad_v
            face_uv_img[mask, :, 0] = u0_t + 0.5 * (u_loc + 1.0) * (u1_t - u0_t)
            # +v_loc (+Z / top) maps to `v0_t` (top of tile in PNG):
            face_uv_img[mask, :, 1] = v0_t + 0.5 * (1.0 - v_loc) * (v1_t - v0_t)
    elif uv_mode == "elongated_tool_atlas":
        order = np.argsort(span)
        ax_long = int(order[2])
        other = [a for a in range(3) if a != ax_long]
        # Order lateral axes so `ax_wide` is the wider head axis (e.g. X on mop):
        if span[other[0]] >= span[other[1]]:
            ax_wide, ax_depth = other[0], other[1]
        else:
            ax_wide, ax_depth = other[1], other[0]

        s_vert = np.clip((verts[:, ax_long] - vmin[ax_long]) / span[ax_long], 0.0, 1.0)
        s_cent = np.clip((fcent[:, ax_long] - vmin[ax_long]) / span[ax_long], 0.0, 1.0)

        mid_pts = verts[(s_vert >= 0.42) & (s_vert <= 0.78)]
        if len(mid_pts) < 8:
            mid_pts = verts
        shaft_c_w = float(np.median(mid_pts[:, ax_wide]))
        shaft_c_d = float(np.median(mid_pts[:, ax_depth]))
        r_mid = np.hypot(mid_pts[:, ax_wide] - shaft_c_w, mid_pts[:, ax_depth] - shaft_c_d)
        shaft_r = max(float(np.percentile(r_mid, 90)), 0.008)

        r_cent = np.hypot(fcent[:, ax_wide] - shaft_c_w, fcent[:, ax_depth] - shaft_c_d)

        # 4 semantic horizontal UV bands (`v_img` in `[0,1]`):
        #   Band 0 `[0.02, 0.23]`: top grip & hanging cap (`s >= 0.885`)
        #   Band 1 `[0.27, 0.48]`: main painted cylindrical shaft (`0.120 <= s < 0.885` & near shaft axis)
        #   Band 2 `[0.52, 0.73]`: wringer lever / collar / clamp housing (`0.088 <= s < 0.120` or off-axis mechanism)
        #   Band 3 `[0.77, 0.98]`: bottom sponge / brush working head (`s < 0.088`)
        band_grip = s_cent >= 0.885
        band_head = s_cent < 0.088
        band_shaft = (~band_grip) & (~band_head) & (s_cent >= 0.120) & (r_cent <= 2.15 * shaft_r)
        band_mech = (~band_grip) & (~band_head) & (~band_shaft)

        def _cyl_u(f_sub: np.ndarray) -> np.ndarray:
            dw = verts[f_sub, ax_wide] - shaft_c_w
            dd = verts[f_sub, ax_depth] - shaft_c_d
            ang = (np.arctan2(dd, dw) + np.pi) / (2.0 * np.pi)  # [0, 1]
            # Unwrap seam-crossing triangles so cylindrical seam never stretches across [0, 1]:
            lo = ang.min(axis=1, keepdims=True)
            hi = ang.max(axis=1, keepdims=True)
            wrapped = np.where((hi - lo > 0.65) & (ang < 0.35), ang + 1.0, ang)
            return 0.03 + 0.94 * np.clip(wrapped / 1.05, 0.0, 1.0)

        if np.any(band_grip):
            f_sub = faces[band_grip]
            face_uv_img[band_grip, :, 0] = _cyl_u(f_sub)
            s_loc = np.clip((s_vert[f_sub] - 0.885) / 0.115, 0.0, 1.0)
            face_uv_img[band_grip, :, 1] = 0.02 + (1.0 - s_loc) * 0.21

        if np.any(band_shaft):
            f_sub = faces[band_shaft]
            face_uv_img[band_shaft, :, 0] = _cyl_u(f_sub)
            s_loc = np.clip((s_vert[f_sub] - 0.120) / (0.885 - 0.120), 0.0, 1.0)
            face_uv_img[band_shaft, :, 1] = 0.27 + (1.0 - s_loc) * 0.21

        if np.any(band_mech):
            f_sub = faces[band_mech]
            u_loc = np.clip((verts[f_sub, ax_wide] - vmin[ax_wide]) / span[ax_wide], 0.0, 1.0)
            s_loc = np.clip((s_vert[f_sub] - 0.088) / 0.35, 0.0, 1.0)
            face_uv_img[band_mech, :, 0] = 0.03 + 0.94 * u_loc
            face_uv_img[band_mech, :, 1] = 0.52 + (1.0 - s_loc) * 0.21

        if np.any(band_head):
            f_sub = faces[band_head]
            u_loc = np.clip((verts[f_sub, ax_wide] - vmin[ax_wide]) / span[ax_wide], 0.0, 1.0)
            s_loc = np.clip(s_vert[f_sub] / 0.088, 0.0, 1.0)
            face_uv_img[band_head, :, 0] = 0.03 + 0.94 * u_loc
            # s_loc=1.0 (top clamp edge of head) -> v_img=0.77; s_loc=0.0 (bottom wiping face) -> v_img=0.98
            face_uv_img[band_head, :, 1] = 0.77 + (1.0 - s_loc) * 0.21

        meta.update(
            ax_long=ax_long,
            ax_wide=ax_wide,
            ax_depth=ax_depth,
            shaft_center=[shaft_c_w, shaft_c_d],
            shaft_radius=shaft_r,
        )
    else:
        raise ValueError(f"Unsupported object UV mode: {uv_mode!r}")

    # Deduplicate quantized `(u_obj, v_obj)` pairs (`v_obj = 1.0 - v_img` for Wavefront OBJ):
    uv_obj = np.empty_like(face_uv_img)
    uv_obj[..., 0] = np.clip(face_uv_img[..., 0], 0.001, 0.999)
    uv_obj[..., 1] = np.clip(1.0 - face_uv_img[..., 1], 0.001, 0.999)
    uv_quant = np.round(uv_obj.reshape(-1, 2), 5)
    uniq_uv, inv_idx = np.unique(uv_quant, axis=0, return_inverse=True)
    vt_tri = inv_idx.reshape(len(faces), 3) + 1  # 1-based OBJ `vt` indices

    out_lines: list[str] = ["# Auto-UV unwrapped by scene_agent.object_texturing"]
    out_lines.extend(v_lines)
    out_lines.extend(f"vt {u:.5f} {v:.5f}" for u, v in uniq_uv)
    out_lines.extend(
        f"f {v_a + 1}/{t_a} {v_b + 1}/{t_b} {v_c + 1}/{t_c}"
        for (v_a, v_b, v_c), (t_a, t_b, t_c) in zip(faces, vt_tri)
    )
    return ("\n".join(out_lines) + "\n").encode("utf-8"), uv_mode, meta


def _build_corrugated_box_base_atlas(
    base_rgb: tuple[float, float, float] = (0.75, 0.59, 0.41),
    secondary_rgb: tuple[float, float, float] = (0.63, 0.48, 0.31),
    size: int = 1024,
    kraft_detail: bool = True,
) -> np.ndarray:
    """Create a six-tile fallback atlas, adding kraft packing details only if requested."""
    kraft = generate_procedural_texture("procedural_cardboard", base_rgb, secondary_rgb, size=size, seed=303)
    atlas = kraft.astype(np.float32)

    for _, _, _, _, _, _, _, t_col, t_row in _BOX_FACE_TILES:
        x0 = int(round(t_col * size / 3.0))
        x1 = int(round((t_col + 1) * size / 3.0))
        y0 = int(round(t_row * size / 2.0))
        y1 = int(round((t_row + 1) * size / 2.0))
        tw, th = x1 - x0, y1 - y0
        yy, xx = np.mgrid[0:th, 0:tw].astype(np.float32)
        # Subtle folded carton corner bevel darkening near tile borders:
        dx = np.minimum(xx, tw - 1 - xx) / max(tw, 1)
        dy = np.minimum(yy, th - 1 - yy) / max(th, 1)
        edge = np.clip(np.minimum(dx / 0.06, dy / 0.05), 0.86, 1.0)[:, :, None]
        tile = atlas[y0:y1, x0:x1] * edge
        # Center closure seam & tan packing tape on +Z / -Z end flaps (tiles (1,1) and (2,1)):
        if kraft_detail and t_row == 1 and t_col in (1, 2):
            cx = 0.5 * tw
            seam = (np.abs(xx - cx) < 1.8).astype(np.float32)[:, :, None]
            tape = (np.abs(xx - cx) < 0.11 * tw).astype(np.float32)[:, :, None]
            tape_rgb = np.array([186.0, 150.0, 102.0], dtype=np.float32)[None, None, :]
            tile = (1.0 - 0.38 * tape) * tile + 0.38 * tape * tape_rgb
            tile = (1.0 - 0.45 * seam) * tile + 0.45 * seam * (tape_rgb * 0.68)
        atlas[y0:y1, x0:x1] = tile

    return np.clip(atlas, 0.0, 255.0).astype(np.uint8)


def _resolve_episode_dir(
    ep: str,
    ep_info: dict[str, Any],
    sc: dict[str, Any],
    episodes_dir: Path | None,
) -> Path | None:
    if ep_info.get("task_json"):
        return Path(ep_info["task_json"]).parent
    by_name = {Path(p).name: Path(p) for p in sc.get("episode_dirs", ())}
    if ep in by_name:
        return by_name[ep]
    if episodes_dir is not None:
        return episodes_dir / ep
    return None


def bake_box_atlas_from_videos(
    verts: np.ndarray,
    context_dir: Path | None,
    episodes_dir: Path | None = None,
    base_rgb: tuple[float, float, float] | None = None,
    secondary_rgb: tuple[float, float, float] | None = None,
    size: int = 1024,
    *,
    kraft_detail: bool | None = None,
) -> np.ndarray:
    """Sharpest-frame human-occlusion-aware video back-projection onto the 6-tile box UV atlas."""
    import cv2

    use_kraft = bool(kraft_detail) if kraft_detail is not None else False
    init_base = base_rgb if base_rgb is not None else (0.76, 0.75, 0.72)
    init_sec = secondary_rgb if secondary_rgb is not None else tuple(0.88 * v for v in init_base)
    base_atlas = _build_corrugated_box_base_atlas(init_base, init_sec, size=size, kraft_detail=use_kraft)
    if context_dir is None:
        return base_atlas
    sc_path = context_dir / "scene_constraints.json"
    if not sc_path.is_file():
        return base_atlas

    sc = json.loads(sc_path.read_text())
    ep_map: dict[str, Any] = sc.get("episodes", {})
    if not ep_map:
        return base_atlas

    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    center = 0.5 * (vmin + vmax)
    half = np.maximum(0.5 * (vmax - vmin), 1e-6)
    pad_u, pad_v = 0.014, 0.018

    # Select the single sharpest, highest-visibility unoccluded observation per box face
    # (prevents cross-episode 1-2 cm tracker jitter from blurring courier labels & text):
    best_per_tile: dict[int, tuple[float, np.ndarray, np.ndarray]] = {}
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    target_luma = float(np.mean(init_base) * 255.0) if base_rgb is not None else None

    for ep, ep_info in sorted(ep_map.items()):
        ep_dir = _resolve_episode_dir(ep, ep_info, sc, episodes_dir)
        if ep_dir is None:
            continue
        task_p = ep_dir / "task.json"
        obj_p = ep_dir / "input" / "object.npz"
        hm_p = ep_dir / "input" / "human_mesh.npz"
        if not (task_p.is_file() and obj_p.is_file() and hm_p.is_file()):
            continue

        task_doc = json.loads(task_p.read_text())
        src_vid = task_doc.get("inputs", {}).get("source_video")
        if not src_vid or not Path(src_vid).is_file():
            continue
        prov_p = ep_dir / "input_provenance.json"
        prov = json.loads(prov_p.read_text()) if prov_p.is_file() else {}
        trim_start = int(prov.get("trim", {}).get("start_frame", 0))

        cam_meta = ep_info.get("camera")
        if not cam_meta:
            continue
        cam_pos = np.asarray(cam_meta["cam_pos_metric"], dtype=np.float64)

        oq = np.asarray(np.load(obj_p)["qpos"], dtype=np.float64)
        hm_verts = np.asarray(np.load(hm_p)["vertices"], dtype=np.float64)
        hm_faces = np.asarray(np.load(hm_p)["faces"], dtype=np.int32)
        n_frames = min(len(oq), len(hm_verts))
        if n_frames < 3:
            continue

        lin_spd = np.linalg.norm(np.gradient(oq[:n_frames, :3], axis=0), axis=-1) * 30.0
        sample_ts = np.unique(np.linspace(0, n_frames - 1, min(22, n_frames), dtype=int))

        cap = cv2.VideoCapture(str(src_vid))
        if not cap.isOpened():
            continue
        total_vf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        for t in sample_ts:
            if lin_spd[t] > 0.55:
                continue
            r_obj = Rotation.from_quat(oq[t, 3:7], scalar_first=True).as_matrix()
            p_obj = oq[t, :3]
            to_cam = cam_pos - p_obj
            dist_cam = float(np.linalg.norm(to_cam))
            if dist_cam < 0.25:
                continue
            to_cam_local = r_obj.T @ (to_cam / dist_cam)

            vis_tiles = [
                (k, info)
                for k, info in enumerate(_BOX_FACE_TILES)
                if float(to_cam_local[info[1]] * info[2]) > 0.68
            ]
            if not vis_tiles:
                continue

            vid_idx = min(trim_start + int(t), max(total_vf - 1, 0))
            cap.set(cv2.CAP_PROP_POS_FRAMES, vid_idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            h_img, w_img = bgr.shape[:2]
            frame_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

            hv = hm_verts[t]
            uv_h, z_h = project_metric_points_to_image(hv, cam_meta)
            _, z_box_c = project_metric_points_to_image(p_obj[None, :], cam_meta)
            fg_vert = (z_h > 0.08) & (z_h < float(z_box_c[0]) + 0.06)
            occ_mask = np.zeros((h_img, w_img), dtype=np.uint8)
            tri_fg = fg_vert[hm_faces[:, 0]] & fg_vert[hm_faces[:, 1]] & fg_vert[hm_faces[:, 2]]
            if np.any(tri_fg):
                pts_tri = np.clip(uv_h[hm_faces[tri_fg]], -400, max(w_img, h_img) + 400).astype(np.int32)
                for tri_px in pts_tri[::2]:
                    cv2.fillConvexPoly(occ_mask, tri_px, 255)
                occ_mask = cv2.dilate(occ_mask, dilate_kernel, iterations=1)

            spd_w = float(np.clip(1.0 - lin_spd[t] / 0.65, 0.25, 1.0))

            for k_tile, (_, ax, sgn, u_ax, u_sgn, v_ax, v_sgn, t_col, t_row) in vis_tiles:
                cos_th = float(to_cam_local[ax] * sgn)
                x0 = int(round((t_col / 3.0 + pad_u) * size))
                x1 = int(round(((t_col + 1) / 3.0 - pad_u) * size))
                y0 = int(round((t_row / 2.0 + pad_v) * size))
                y1 = int(round(((t_row + 1) / 2.0 - pad_v) * size))
                tw, th = x1 - x0, y1 - y0

                us = np.linspace(-1.0, 1.0, tw, dtype=np.float64)
                vs = np.linspace(1.0, -1.0, th, dtype=np.float64)
                uu, vv = np.meshgrid(us, vs)
                # Inset border margin (`|u| < 0.88, |v| < 0.92`) so background corridor walls never bleed onto box edges:
                in_margin = (np.abs(uu) <= 0.88) & (np.abs(vv) <= 0.92)

                pts_local = np.broadcast_to(center, (th, tw, 3)).copy()
                pts_local[..., ax] = center[ax] + sgn * half[ax]
                pts_local[..., u_ax] = center[u_ax] + uu * u_sgn * half[u_ax]
                pts_local[..., v_ax] = center[v_ax] + vv * v_sgn * half[v_ax]
                pts_world = pts_local.reshape(-1, 3) @ r_obj.T + p_obj

                uv_p, z_p = project_metric_points_to_image(pts_world, cam_meta)
                mx = uv_p[:, 0].reshape(th, tw).astype(np.float32)
                my = uv_p[:, 1].reshape(th, tw).astype(np.float32)
                valid = (
                    in_margin
                    & (z_p.reshape(th, tw) > 0.12)
                    & (mx >= 2.0)
                    & (mx <= w_img - 3.0)
                    & (my >= 2.0)
                    & (my <= h_img - 3.0)
                )
                occ_s = cv2.remap(occ_mask, mx, my, interpolation=cv2.INTER_NEAREST) > 0
                clean_vis = valid & (~occ_s)
                cov = float(np.count_nonzero(clean_vis)) / max(float(np.count_nonzero(in_margin)), 1.0)
                if cov < 0.45:
                    continue

                patch_rgb = cv2.remap(frame_rgb, mx, my, interpolation=cv2.INTER_CUBIC)
                obs_med_luma = float(np.median(patch_rgb[clean_vis].mean(axis=-1)))
                gain = (
                    float(np.clip(target_luma / max(obs_med_luma, 35.0), 0.84, 1.30))
                    if target_luma is not None
                    else 1.0
                )
                patch_norm = np.clip(patch_rgb * gain, 0.0, 255.0)

                gray = patch_norm.mean(axis=-1).astype(np.float32)
                sharp = float(np.std(cv2.Laplacian(gray, cv2.CV_32F)[clean_vis]))
                score = (cos_th ** 3) * cov * spd_w * (1.0 + 0.08 * min(sharp, 25.0))

                if k_tile not in best_per_tile or score > best_per_tile[k_tile][0]:
                    vis_u8 = clean_vis.astype(np.uint8)
                    dist_in = cv2.distanceTransform(vis_u8, cv2.DIST_L2, 5)
                    # Smooth feather inward from box edges and any hand mask boundary:
                    edge_f = (
                        np.clip((0.88 - np.abs(uu)) / 0.12, 0.0, 1.0)
                        * np.clip((0.92 - np.abs(vv)) / 0.10, 0.0, 1.0)
                    )
                    alpha_tile = np.clip(dist_in / 14.0, 0.0, 1.0) * edge_f * 0.90
                    best_per_tile[k_tile] = (score, patch_norm, alpha_tile)

        cap.release()

    if base_rgb is None and best_per_tile:
        obs_pixels = np.concatenate(
            [p[a > 0.35] for _, p, a in best_per_tile.values() if np.any(a > 0.35)],
            axis=0,
        )
        if len(obs_pixels) > 0:
            est = tuple(np.clip(np.median(obs_pixels, axis=0) / 255.0, 0.05, 0.95).tolist())
            base_atlas = _build_corrugated_box_base_atlas(
                est, tuple(0.88 * v for v in est), size=size, kraft_detail=False
            )

    out = base_atlas.astype(np.float64)
    for k_tile, (_, patch_norm, alpha_tile) in best_per_tile.items():
        _, _, _, _, _, _, _, t_col, t_row = _BOX_FACE_TILES[k_tile]
        x0 = int(round((t_col / 3.0 + pad_u) * size))
        x1 = int(round(((t_col + 1) / 3.0 - pad_u) * size))
        y0 = int(round((t_row / 2.0 + pad_v) * size))
        y1 = int(round(((t_row + 1) / 2.0 - pad_v) * size))
        a3 = alpha_tile[:, :, None]
        out[y0:y1, x0:x1] = (1.0 - a3) * out[y0:y1, x0:x1] + a3 * patch_norm
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def parse_obj_mesh_uv(obj_bytes: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Parse `(N, 3)` vertices, `(F, 3)` triangle vertex indices, and optional `(F, 3, 2)` image-space UVs."""
    verts: list[list[float]] = []
    vts: list[list[float]] = []
    faces: list[list[int]] = []
    face_vts: list[list[int]] = []
    has_all_vt = True
    for raw in obj_bytes.decode("utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if s.startswith("v "):
            parts = s.split()
            if len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif s.startswith("vt "):
            parts = s.split()
            if len(parts) >= 3:
                u_val = float(parts[1]) % 1.0
                v_val = float(parts[2]) % 1.0
                vts.append([u_val, 1.0 - v_val])  # OBJ bottom-up v -> PNG top-down v_img
        elif s.startswith("f "):
            toks = [tok for tok in s.split()[1:] if tok]
            v_idx: list[int] = []
            vt_idx: list[int] = []
            for tok in toks:
                chunks = tok.split("/")
                v_idx.append(int(chunks[0]) - 1)
                if len(chunks) >= 2 and chunks[1]:
                    vt_idx.append(int(chunks[1]) - 1)
                else:
                    has_all_vt = False
            for k in range(1, len(v_idx) - 1):
                faces.append([v_idx[0], v_idx[k], v_idx[k + 1]])
                if has_all_vt and len(vt_idx) == len(v_idx):
                    face_vts.append([vt_idx[0], vt_idx[k], vt_idx[k + 1]])
    if not verts or not faces:
        raise ValueError("Wavefront OBJ has no vertices or faces")
    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int32)
    if has_all_vt and vts and len(face_vts) == len(faces):
        vt_arr = np.asarray(vts, dtype=np.float64)
        fuv_img = vt_arr[np.asarray(face_vts, dtype=np.int32)]
        return v_arr, f_arr, np.clip(fuv_img, 0.0, 1.0)
    return v_arr, f_arr, None


def bake_mesh_uv_atlas_from_videos(
    verts: np.ndarray,
    faces: np.ndarray,
    face_uv_img: np.ndarray,
    context_dir: Path | None = None,
    episodes_dir: Path | None = None,
    base_rgb: tuple[float, float, float] | None = None,
    size: int = 1024,
) -> np.ndarray:
    """Universal multi-view human-occlusion-masked video RGB baker onto arbitrary mesh UVs `(F, 3, 2)`.

    Works on any 3D object topology (chairs, buckets, tools, mops, kettles, Hunyuan3D native UV meshes,
    or auto-unwrapped cylindrical/triplanar meshes) with zero hardcoded object-class colors or filenames.
    """
    import cv2

    default_rgb = np.array(base_rgb if base_rgb is not None else (0.76, 0.75, 0.72), dtype=np.float32) * 255.0
    rng = np.random.default_rng(509)
    micro = cv2.GaussianBlur(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), (5, 5), 1.1)

    if context_dir is None or not (context_dir / "scene_constraints.json").is_file():
        solid = np.clip(default_rgb[None, None, :] + 2.5 * micro[:, :, None], 0.0, 255.0)
        return solid.astype(np.uint8)

    sc = json.loads((context_dir / "scene_constraints.json").read_text())
    ep_map: dict[str, Any] = sc.get("episodes", {})
    if not ep_map:
        solid = np.clip(default_rgb[None, None, :] + 2.5 * micro[:, :, None], 0.0, 255.0)
        return solid.astype(np.uint8)

    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fnorm_local = np.cross(v1 - v0, v2 - v0)
    fnorm_local /= np.maximum(np.linalg.norm(fnorm_local, axis=-1, keepdims=True), 1e-12)
    fcent_local = (v0 + v1 + v2) / 3.0

    # Pre-rasterize per-face UV texels `(t_ids, yy_all, xx_all, b_w)` so even meshes with mirrored/shared UVs
    # evaluate every face independently without back-faces overwriting front-faces:
    valid_uv = np.zeros((size, size), dtype=bool)
    f_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    x_chunks: list[np.ndarray] = []
    b_chunks: list[np.ndarray] = []
    uv_px = face_uv_img * float(size - 1)
    for fi in range(len(faces)):
        pts2d = uv_px[fi]  # (3, 2)
        x_lo = max(0, int(np.floor(pts2d[:, 0].min())))
        x_hi = min(size - 1, int(np.ceil(pts2d[:, 0].max())))
        y_lo = max(0, int(np.floor(pts2d[:, 1].min())))
        y_hi = min(size - 1, int(np.ceil(pts2d[:, 1].max())))
        if x_hi < x_lo or y_hi < y_lo:
            continue
        p0, p1, p2 = pts2d[0], pts2d[1], pts2d[2]
        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(float(denom)) < 1e-5:
            continue
        yy, xx = np.mgrid[y_lo : y_hi + 1, x_lo : x_hi + 1].astype(np.float64)
        w0 = ((p1[1] - p2[1]) * (xx - p2[0]) + (p2[0] - p1[0]) * (yy - p2[1])) / denom
        w1 = ((p2[1] - p0[1]) * (xx - p2[0]) + (p0[0] - p2[0]) * (yy - p2[1])) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if np.any(inside):
            valid_uv[y_lo : y_hi + 1, x_lo : x_hi + 1] |= inside
            yi = yy[inside].astype(np.int32)
            xi = xx[inside].astype(np.int32)
            f_chunks.append(np.full(len(yi), fi, dtype=np.int32))
            y_chunks.append(yi)
            x_chunks.append(xi)
            b_chunks.append(np.stack([w0[inside], w1[inside], w2[inside]], axis=-1).astype(np.float32))

    if not f_chunks:
        solid = np.clip(default_rgb[None, None, :] + 2.5 * micro[:, :, None], 0.0, 255.0)
        return solid.astype(np.uint8)

    t_ids = np.concatenate(f_chunks)
    yy_all = np.concatenate(y_chunks)
    xx_all = np.concatenate(x_chunks)
    b_w = np.concatenate(b_chunks).astype(np.float64)
    tex_pts_local = (
        b_w[:, 0:1] * verts[faces[t_ids, 0]]
        + b_w[:, 1:2] * verts[faces[t_ids, 1]]
        + b_w[:, 2:3] * verts[faces[t_ids, 2]]
    )
    tex_nrm_local = fnorm_local[t_ids]

    accum_rgb = np.zeros((len(t_ids), 3), dtype=np.float64)
    accum_w = np.zeros(len(t_ids), dtype=np.float64)
    sampled_colors: list[np.ndarray] = []
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))

    for ep, ep_info in sorted(ep_map.items()):
        ep_dir = _resolve_episode_dir(ep, ep_info, sc, episodes_dir)
        if ep_dir is None:
            continue
        task_p = ep_dir / "task.json"
        obj_p = ep_dir / "input" / "object.npz"
        hm_p = ep_dir / "input" / "human_mesh.npz"
        if not (task_p.is_file() and obj_p.is_file()):
            continue
        task_doc = json.loads(task_p.read_text())
        src_vid = task_doc.get("inputs", {}).get("source_video") or task_doc.get("raw_video")
        if not src_vid or not Path(src_vid).is_file():
            continue
        cam_meta = ep_info.get("camera")
        if not cam_meta:
            continue
        prov_p = ep_dir / "input_provenance.json"
        prov = json.loads(prov_p.read_text()) if prov_p.is_file() else {}
        trim_start = int(prov.get("trim", {}).get("start_frame", 0))
        cam_pos = np.asarray(cam_meta["cam_pos_metric"], dtype=np.float64)

        oq = np.asarray(np.load(obj_p)["qpos"], dtype=np.float64)
        has_hm = hm_p.is_file()
        hm_verts = np.asarray(np.load(hm_p)["vertices"], dtype=np.float64) if has_hm else None
        hm_faces = np.asarray(np.load(hm_p)["faces"], dtype=np.int32) if has_hm else None
        n_frames = min(len(oq), len(hm_verts)) if hm_verts is not None else len(oq)
        if n_frames < 2:
            continue
        fps = float(task_doc.get("fps", 30.0))
        lin_spd = np.linalg.norm(np.gradient(oq[:n_frames, :3], axis=0), axis=-1) * fps if n_frames > 1 else np.zeros(n_frames)
        sample_ts = np.unique(np.linspace(0, n_frames - 1, min(16, n_frames), dtype=int))

        cap = cv2.VideoCapture(str(src_vid))
        if not cap.isOpened():
            continue
        total_vf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        for t in sample_ts:
            if lin_spd[t] > 0.65:
                continue
            r_obj = Rotation.from_quat(oq[t, 3:7], scalar_first=True).as_matrix()
            p_obj = oq[t, :3]
            vid_idx = min(trim_start + int(t), max(total_vf - 1, 0))
            cap.set(cv2.CAP_PROP_POS_FRAMES, vid_idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            h_img, w_img = bgr.shape[:2]
            frame_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

            # Foreground human occlusion mask:
            occ_mask = np.zeros((h_img, w_img), dtype=np.uint8)
            if hm_verts is not None and hm_faces is not None:
                hv = hm_verts[t]
                uv_h, z_h = project_metric_points_to_image(hv, cam_meta)
                _, z_obj_c = project_metric_points_to_image(p_obj[None, :], cam_meta)
                fg_vert = (z_h > 0.08) & (z_h < float(z_obj_c[0]) + 0.08)
                tri_fg = fg_vert[hm_faces[:, 0]] & fg_vert[hm_faces[:, 1]] & fg_vert[hm_faces[:, 2]]
                if np.any(tri_fg):
                    pts_tri = np.clip(uv_h[hm_faces[tri_fg]], -400, max(w_img, h_img) + 400).astype(np.int32)
                    for tri_px in pts_tri[::2]:
                        cv2.fillConvexPoly(occ_mask, tri_px, 255)
                    occ_mask = cv2.dilate(occ_mask, dilate_kernel, iterations=1)

            # Coarse object depth buffer (4px bins) so front faces prevent back-face bleed-through:
            fc_w = fcent_local @ r_obj.T + p_obj
            uv_fc, z_fc = project_metric_points_to_image(fc_w, cam_meta)
            pts_w = tex_pts_local @ r_obj.T + p_obj
            nrm_w = tex_nrm_local @ r_obj.T
            view_dir = cam_pos[None, :] - pts_w
            view_dist = np.maximum(np.linalg.norm(view_dir, axis=-1), 1e-6)
            cos_ang = np.sum(nrm_w * (view_dir / view_dist[:, None]), axis=-1)

            uv_tex, z_tex = project_metric_points_to_image(pts_w, cam_meta)
            px_x = uv_tex[:, 0]
            px_y = uv_tex[:, 1]
            in_view = (
                (cos_ang > 0.28)
                & (z_tex > 0.12)
                & (px_x >= 3.0)
                & (px_x <= w_img - 4.0)
                & (px_y >= 3.0)
                & (px_y <= h_img - 4.0)
            )
            if not np.any(in_view):
                continue

            # Z-buffer self-occlusion check on 8x8 pixel grid:
            gw, gh = (w_img + 7) // 8, (h_img + 7) // 8
            zbuf = np.full((gh, gw), np.inf, dtype=np.float64)
            fc_in = (z_fc > 0.10) & (uv_fc[:, 0] >= 0) & (uv_fc[:, 0] < w_img) & (uv_fc[:, 1] >= 0) & (uv_fc[:, 1] < h_img)
            if np.any(fc_in):
                gx_f = np.clip((uv_fc[fc_in, 0] // 8).astype(int), 0, gw - 1)
                gy_f = np.clip((uv_fc[fc_in, 1] // 8).astype(int), 0, gh - 1)
                np.minimum.at(zbuf, (gy_f, gx_f), z_fc[fc_in])
            gx_t = np.clip((px_x[in_view] // 8).astype(int), 0, gw - 1)
            gy_t = np.clip((px_y[in_view] // 8).astype(int), 0, gh - 1)
            front_ok = z_tex[in_view] <= zbuf[gy_t, gx_t] + 0.035

            ix = np.round(px_x[in_view]).astype(int)
            iy = np.round(px_y[in_view]).astype(int)
            unocc = (occ_mask[iy, ix] == 0) & front_ok
            if np.count_nonzero(unocc) < 16:
                continue

            vis_indices = np.flatnonzero(in_view)[unocc]
            cols = frame_rgb[iy[unocc], ix[unocc]]
            w_obs = (cos_ang[vis_indices] ** 2) * float(np.clip(1.0 - lin_spd[t] / 0.75, 0.25, 1.0))
            accum_rgb[vis_indices] += cols * w_obs[:, None]
            accum_w[vis_indices] += w_obs
            sampled_colors.append(cols[:: max(1, len(cols) // 256)])

        cap.release()

    if base_rgb is None and sampled_colors:
        all_samp = np.concatenate(sampled_colors, axis=0)
        fill_rgb = np.median(all_samp, axis=0).astype(np.float32)
    else:
        fill_rgb = default_rgb

    atlas = np.clip(fill_rgb[None, None, :] + 2.0 * micro[:, :, None], 0.0, 255.0)
    hit = accum_w > 1e-6
    if np.any(hit):
        canvas_rgb = np.zeros((size, size, 3), dtype=np.float64)
        canvas_w = np.zeros((size, size), dtype=np.float64)
        np.add.at(canvas_rgb, (yy_all[hit], xx_all[hit]), accum_rgb[hit])
        np.add.at(canvas_w, (yy_all[hit], xx_all[hit]), accum_w[hit])
        pix_hit = canvas_w > 1e-6
        obs_canvas = atlas.copy()
        obs_canvas[pix_hit] = np.clip(canvas_rgb[pix_hit] / canvas_w[pix_hit, None], 0.0, 255.0).astype(np.float32)
        obs_mask = (pix_hit.astype(np.uint8)) * 255
        # Inpaint unobserved UV islands smoothly from adjacent video-observed texels:
        unobs_uv = valid_uv & (obs_mask == 0)
        if np.any(unobs_uv):
            inpainted = cv2.inpaint(
                obs_canvas.astype(np.uint8),
                unobs_uv.astype(np.uint8) * 255,
                inpaintRadius=9.0,
                flags=cv2.INPAINT_TELEA,
            ).astype(np.float32)
            atlas[valid_uv] = inpainted[valid_uv]
        else:
            atlas[valid_uv] = obs_canvas[valid_uv]
        # Dilate UV island borders by 3 px to prevent mipmap seam bleeding:
        seam_ring = cv2.dilate(valid_uv.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        ring_only = seam_ring & (~valid_uv)
        if np.any(ring_only):
            atlas = cv2.inpaint(
                atlas.astype(np.uint8),
                ring_only.astype(np.uint8) * 255,
                inpaintRadius=5.0,
                flags=cv2.INPAINT_TELEA,
            ).astype(np.float32)

    return np.clip(atlas, 0.0, 255.0).astype(np.uint8)


def compile_room_object_texture(
    room_dir: str | Path,
    obj_visual_mesh: str | Path,
    *,
    context_dir: str | Path | None = None,
    episodes_dir: str | Path | None = None,
    size: int = 1024,
) -> dict[str, Any]:
    """Scene Agent post-processing step: bake `textures/object_baked.png` and register in `aesthetics.json`."""
    rdir = Path(room_dir)
    aes_path = rdir / "aesthetics.json"
    aes = json.loads(aes_path.read_text())
    tex_dir = rdir / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)

    obj_bytes = Path(obj_visual_mesh).read_bytes()
    ctx_p = Path(context_dir) if context_dir is not None else None
    eps_p = Path(episodes_dir) if episodes_dir is not None else None
    obj_mat_key = aes.get("object_material")
    palette = aes.get("materials", {}).get(obj_mat_key, {}) if obj_mat_key != "object_video_baked" else {}
    pal_base = tuple(palette["rgba"][:3]) if palette and "rgba" in palette else None

    if has_obj_texcoords(obj_bytes):
        verts, faces, face_uv = parse_obj_mesh_uv(obj_bytes)
        if face_uv is not None:
            uv_mode = "existing"
            rgb = bake_mesh_uv_atlas_from_videos(
                verts, faces, face_uv, ctx_p, eps_p, base_rgb=pal_base, size=size
            )
            mat_name = "object_video_baked"
            mat_kind = "video_baked_native_uv"
        else:
            unwrapped, uv_mode, _ = unwrap_uvless_obj_bytes(obj_bytes)
            verts, faces, face_uv = parse_obj_mesh_uv(unwrapped)
            assert face_uv is not None
            rgb = bake_mesh_uv_atlas_from_videos(
                verts, faces, face_uv, ctx_p, eps_p, base_rgb=pal_base, size=size
            )
            mat_name = "object_video_baked"
            mat_kind = "video_baked_mesh_uv"
    else:
        _, verts, faces = parse_obj_vertices_and_faces(obj_bytes)
        uv_mode = detect_object_uv_mode(verts, faces)
        if uv_mode == "box_6face_atlas":
            kwargs: dict[str, Any] = {}
            if pal_base is not None:
                kwargs = {
                    "base_rgb": pal_base,
                    "secondary_rgb": tuple(0.88 * v for v in pal_base),
                    "kraft_detail": False,
                }
            rgb = bake_box_atlas_from_videos(verts, ctx_p, eps_p, size=size, **kwargs)
            mat_name = "object_video_baked"
            mat_kind = "video_baked_box_atlas"
        else:
            unwrapped, uv_mode, _ = unwrap_uvless_obj_bytes(obj_bytes, mode=uv_mode)
            verts_u, faces_u, face_uv = parse_obj_mesh_uv(unwrapped)
            assert face_uv is not None
            rgb = bake_mesh_uv_atlas_from_videos(
                verts_u, faces_u, face_uv, ctx_p, eps_p, base_rgb=pal_base, size=size
            )
            mat_name = "object_video_baked"
            mat_kind = "video_baked_mesh_uv"

    mat_cfg = {
        "name": mat_name,
        "kind": mat_kind,
        "texture_png": "textures/object_baked.png",
        "rgba": [1.0, 1.0, 1.0, 1.0],
        "specular": palette.get("specular", 0.08),
        "shininess": palette.get("shininess", 0.22),
        "reflectance": palette.get("reflectance", 0.0),
        "texrepeat": [1.0, 1.0],
        "texuniform": False,
    }

    out_png = tex_dir / "object_baked.png"
    save_rgb_png(rgb, out_png)

    # Also normalize all room material `texture_png` entries to portable relative `textures/<name>.png`:
    for mcfg in aes.get("materials", {}).values():
        t_p = mcfg.get("texture_png")
        if t_p:
            fname = Path(t_p).name
            if (tex_dir / fname).is_file():
                mcfg["texture_png"] = f"textures/{fname}"

    aes["materials"][mat_name] = mat_cfg
    aes["object_material"] = mat_name
    aes["object_uv_mode"] = uv_mode
    aes_path.write_text(json.dumps(aes, indent=2, ensure_ascii=False) + "\n")
    return {
        "room_dir": str(rdir),
        "object_material": mat_name,
        "material_kind": mat_kind,
        "uv_mode": uv_mode,
        "texture_png": str(out_png),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--room-dir", type=Path, required=True)
    p.add_argument("--obj-mesh", type=Path, required=True)
    p.add_argument("--context-dir", type=Path, default=None)
    p.add_argument("--episodes-dir", type=Path, default=None)
    a = p.parse_args()
    info = compile_room_object_texture(
        a.room_dir, a.obj_mesh, context_dir=a.context_dir, episodes_dir=a.episodes_dir
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
