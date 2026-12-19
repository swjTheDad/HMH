"""Realistic texture synthesis: video clean-plate homography unwarping + procedural PBR maps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def project_metric_points_to_image(
    pts_metric: np.ndarray, cam_meta: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D metric room coordinates `(N, 3)` to pixel `(u, v)` and positive depth `z_cam`."""
    scale = float(cam_meta["meters_per_source_unit"])
    rot = np.asarray(cam_meta["rotation_src_to_metric"], dtype=np.float64)
    trans = np.asarray(cam_meta["translation_src_to_metric"], dtype=np.float64)
    c2w = np.asarray(cam_meta["c2w_source"], dtype=np.float64)
    k_px = np.asarray(cam_meta["K_pixel"], dtype=np.float64)

    pts_src = ((np.asarray(pts_metric, dtype=np.float64) - trans) / scale) @ rot
    pts_cam = (pts_src - c2w[:3, 3]) @ c2w[:3, :3]
    z = pts_cam[..., 2]
    z_safe = np.where(np.abs(z) < 1e-6, 1e-6, z)
    u = k_px[0, 0] * (pts_cam[..., 0] / z_safe) + k_px[0, 2]
    v = k_px[1, 1] * (pts_cam[..., 1] / z_safe) + k_px[1, 2]
    return np.stack([u, v], axis=-1), z


def unwarp_planar_quad_texture(
    clean_plate_bgr: np.ndarray,
    cam_meta: dict[str, Any],
    quad_center: np.ndarray,
    quad_u_vec: np.ndarray,
    quad_v_vec: np.ndarray,
    fallback_rgb: tuple[float, float, float] = (0.85, 0.84, 0.82),
    out_size: int = 1024,
) -> np.ndarray:
    """Sample a perspective-rectified `(out_size, out_size, 3)` RGB texture from a clean video plate.

    Convention matches MuJoCo `mjGEOM_BOX` `+Z` face: image top (`row=0`) corresponds to `+v` (`+Y_local`),
    image bottom (`row=H-1`) to `-v` (`-Y_local`), left (`col=0`) to `-u`, right (`col=W-1`) to `+u`.
    """
    import cv2

    h_img, w_img = clean_plate_bgr.shape[:2]
    plate_rgb = cv2.cvtColor(clean_plate_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    us = np.linspace(-1.0, 1.0, out_size, dtype=np.float64)
    vs = np.linspace(1.0, -1.0, out_size, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    pts_3d = (
        np.asarray(quad_center, dtype=np.float64)[None, None, :]
        + uu[:, :, None] * np.asarray(quad_u_vec, dtype=np.float64)[None, None, :]
        + vv[:, :, None] * np.asarray(quad_v_vec, dtype=np.float64)[None, None, :]
    ).reshape(-1, 3)

    uv, z = project_metric_points_to_image(pts_3d, cam_meta)
    map_x = uv[:, 0].reshape(out_size, out_size).astype(np.float32)
    map_y = uv[:, 1].reshape(out_size, out_size).astype(np.float32)
    valid = (
        (z.reshape(out_size, out_size) > 0.08)
        & (map_x >= 4.0)
        & (map_x <= w_img - 5.0)
        & (map_y >= 4.0)
        & (map_y <= h_img - 5.0)
    )

    valid_fraction = float(np.mean(valid))
    if valid_fraction < 0.62:
        # Reject out-of-frustum / edge-clipped panels (e.g. props partially cut off at lens border)
        # rather than smearing border pixels across 3D geometry via `cv2.BORDER_REPLICATE`:
        return generate_procedural_texture(
            "procedural_plaster",
            fallback_rgb,
            tuple(max(0.0, c * 0.92) for c in fallback_rgb),
            size=out_size,
            seed=41,
        )

    px_span_x = float(map_x[valid].max() - map_x[valid].min())
    px_span_y = float(map_y[valid].max() - map_y[valid].min())
    if min(px_span_x, px_span_y) < 18.0:
        return generate_procedural_texture(
            "procedural_plaster",
            fallback_rgb,
            tuple(max(0.0, c * 0.92) for c in fallback_rgb),
            size=out_size,
            seed=43,
        )

    sampled = cv2.remap(
        plate_rgb,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if not np.all(valid):
        # Smoothly feather out-of-frustum regions toward the median valid border tone:
        valid_u8 = valid.astype(np.uint8)
        dist_out = cv2.distanceTransform(1 - valid_u8, cv2.DIST_L2, 5)
        alpha = np.clip(dist_out / (0.12 * out_size), 0.0, 1.0)[:, :, None]
        med_color = np.median(sampled[valid], axis=0).astype(np.float32)[None, None, :]
        sampled = (1.0 - alpha) * sampled + alpha * med_color

    return np.clip(sampled, 0.0, 255.0).astype(np.uint8)


def generate_procedural_texture(
    kind: str,
    primary_rgb: tuple[float, float, float],
    secondary_rgb: tuple[float, float, float],
    size: int = 1024,
    seed: int = 17,
) -> np.ndarray:
    """Synthesize tileable 1024x1024 RGB textures for indoor architectural & object materials."""
    import cv2

    rng = np.random.default_rng(seed)
    c1 = np.asarray(primary_rgb, dtype=np.float32) * 255.0
    c2 = np.asarray(secondary_rgb, dtype=np.float32) * 255.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

    if kind == "procedural_wood_floor":
        n_planks = 8
        plank_w = size / n_planks
        col_idx = np.floor(xx / plank_w).astype(np.int32)
        stagger = ((col_idx * 37) % 100) / 100.0 * size
        row_len = size / 2.0
        row_idx = np.floor((yy + stagger) / row_len).astype(np.int32)
        plank_hash = ((col_idx * 73856093) ^ (row_idx * 19349663)) % 997
        tone = 0.90 + 0.18 * (plank_hash / 997.0)
        wobble = 6.0 * np.sin(2.0 * np.pi * yy / size * 2.0 + plank_hash * 0.1)
        grain = 0.5 + 0.5 * np.sin((xx + wobble) * 0.28 + (plank_hash % 13))
        fine = 0.5 + 0.5 * np.sin((xx * 1.1 + wobble * 0.5) * 0.85)
        mix = 0.65 * grain + 0.35 * fine
        img = (c1[None, None, :] * (1.0 - 0.28 * mix[:, :, None]) + c2[None, None, :] * (0.28 * mix[:, :, None]))
        img *= tone[:, :, None]
        seam_x = np.minimum(xx % plank_w, plank_w - (xx % plank_w))
        seam_y = np.minimum((yy + stagger) % row_len, row_len - ((yy + stagger) % row_len))
        bevel = np.clip(np.minimum(seam_x, seam_y) / 2.4, 0.72, 1.0)
        img *= bevel[:, :, None]
    elif kind == "procedural_tile_floor":
        n_tiles = 4
        tile_s = size / n_tiles
        tx = np.floor(xx / tile_s).astype(np.int32)
        ty = np.floor(yy / tile_s).astype(np.int32)
        th = ((tx * 31 + ty * 97) % 53) / 53.0
        low_noise = cv2.GaussianBlur(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), (0, 0), 22.0)
        low_noise = 0.5 + 0.5 * np.tanh(low_noise * 2.5)
        img = (1.0 - 0.16 * low_noise[:, :, None]) * c1 + (0.16 * low_noise[:, :, None]) * c2
        img *= (0.96 + 0.06 * th)[:, :, None]
        gx = np.minimum(xx % tile_s, tile_s - (xx % tile_s))
        gy = np.minimum(yy % tile_s, tile_s - (yy % tile_s))
        grout = np.where(np.minimum(gx, gy) < 2.2, 0.76, 1.0).astype(np.float32)
        img *= grout[:, :, None]
    elif kind == "procedural_wood_grain":
        wobble = 9.0 * np.sin(2.0 * np.pi * yy / size * 1.5) + 3.5 * np.cos(2.0 * np.pi * xx / size * 2.0)
        ring = 0.5 + 0.5 * np.sin((xx + wobble) * 0.19)
        streak = cv2.GaussianBlur(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), (3, 45), 0)
        streak = np.clip(0.5 + 0.18 * streak, 0.0, 1.0)
        t = np.clip(0.65 * ring + 0.35 * streak, 0.0, 1.0)[:, :, None]
        img = (1.0 - t) * c1 + t * c2
    elif kind == "procedural_cardboard":
        flute = 0.5 + 0.5 * np.sin(2.0 * np.pi * xx / 10.0)
        fiber = cv2.GaussianBlur(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), (5, 5), 1.4)
        img = (1.0 - 0.12 * flute[:, :, None]) * c1 + (0.12 * flute[:, :, None]) * c2 + 5.5 * fiber[:, :, None]
        # Subtle packing tape band along middle:
        tape = (np.abs(xx - 0.5 * size) < 0.045 * size).astype(np.float32)[:, :, None]
        img = (1.0 - 0.25 * tape) * img + 0.25 * tape * (c2[None, None, :] * 0.92)
    elif kind == "procedural_metal":
        brush = cv2.GaussianBlur(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), (1, 35), 0)
        sheen = 0.5 + 0.5 * np.cos(2.0 * np.pi * xx / size)
        img = (0.85 + 0.15 * sheen[:, :, None]) * c1 + 9.0 * brush[:, :, None]
    elif kind == "procedural_sponge":
        pores = cv2.GaussianBlur(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), (7, 7), 1.8)
        p_mask = np.clip(0.5 + 0.4 * pores, 0.0, 1.0)[:, :, None]
        img = (1.0 - 0.30 * p_mask) * c1 + 0.30 * p_mask * c2
    else:
        # "procedural_plaster" and default matte micro-textured surface:
        macro = cv2.GaussianBlur(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), (0, 0), 28.0)
        micro = cv2.GaussianBlur(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), (3, 3), 0.9)
        t = np.clip(0.5 + 0.25 * macro, 0.0, 1.0)[:, :, None]
        img = (1.0 - t) * c1 + t * c2 + 2.2 * micro[:, :, None]

    fine_grain = rng.normal(0.0, 1.5, (size, size, 1)).astype(np.float32)
    return np.clip(img + fine_grain, 0.0, 255.0).astype(np.uint8)


def save_rgb_png(rgb: np.ndarray, path: Path) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
