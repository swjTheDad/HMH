"""Incremental camera registration & scene delivery against a frozen shared_environment/scene.json.

Registers newly added monocular videos against read-only batch-0 anchor videos (with accepted
cameras, depth maps, dynamic masks, and registrations into the frozen shared scene), without ever
re-fitting the room geometry or modifying batch-0 artifacts.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..scene import geometry_boxes, quaternion_matrix, validate_scene
from ..workflow.io import read, write
from ..workflow.shared_environment import similarity
from .data import Clip, image, normalize_manifest, video_info
from .delivery import source_scene
from .geometry import project, unproject
from .preparation import prepare as prepare_batch_env
from .registration import solve_camera
from .session import board, sha


def _draw_scene_wireframe(img: np.ndarray, scene: dict, K: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Project frozen scene boxes as a lightweight wireframe overlay for visual registration audit."""
    out = img.copy()
    palette = [
        (40, 220, 255),
        (80, 255, 120),
        (255, 180, 60),
        (240, 100, 255),
        (100, 200, 255),
    ]
    edges = (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    signs = np.array([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ], dtype=np.float64)
    h, w = out.shape[:2]
    for idx, obj in enumerate(scene.get("objects", [])):
        col = palette[idx % len(palette)]
        R_obj = np.asarray(quaternion_matrix(obj["quaternion_wxyz"]), dtype=np.float64)
        p_obj = np.asarray(obj["position"], dtype=np.float64)
        for box in geometry_boxes(obj):
            half = np.asarray(box["half_size"], dtype=np.float64)
            center = np.asarray(box["position"], dtype=np.float64)
            verts = ((signs * half) + center) @ R_obj.T + p_obj
            pc = (verts - C[:3, 3]) @ C[:3, :3]
            for a, b in edges:
                za, zb = float(pc[a, 2]), float(pc[b, 2])
                if za <= 0.05 and zb <= 0.05:
                    continue
                pa_w, pb_w = verts[a], verts[b]
                if za <= 0.05:
                    t = (0.05 - za) / (zb - za)
                    pa_w = pa_w + t * (pb_w - pa_w)
                elif zb <= 0.05:
                    t = (0.05 - zb) / (za - zb)
                    pb_w = pb_w + t * (pa_w - pb_w)
                uv = project(np.stack([pa_w, pb_w]), K, C)
                pa = tuple(np.rint(uv[0]).astype(int))
                pb = tuple(np.rint(uv[1]).astype(int))
                if (-w <= pa[0] <= 2 * w and -h <= pa[1] <= 2 * h
                        and -w <= pb[0] <= 2 * w and -h <= pb[1] <= 2 * h):
                    cv2.line(out, pa, pb, col, 2, cv2.LINE_AA)
    return out


def register_pair(
    ref_row: dict[str, Any],
    dst_row: dict[str, Any],
    *,
    ref_frame: int = 0,
    dst_frame: int = 0,
    refine_focal: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute a single static-feature PnP + target-depth similarity candidate from `dst_row` into
    the shared coordinate frame of `ref_row` (which may have a non-identity accepted registration)."""
    ref = Clip(ref_row)
    dst = Clip(dst_row)
    try:
        a = image(ref_row, ref_frame)
        b = image(dst_row, dst_frame)
        mask_a = (ref.dynamic(ref_frame, list(a.shape[1::-1])) == 0).astype(np.uint8) * 255
        mask_b = (dst.dynamic(dst_frame, list(b.shape[1::-1])) == 0).astype(np.uint8) * 255
        sift = cv2.SIFT_create(nfeatures=6000)
        ka, da = sift.detectAndCompute(a, mask_a)
        kb, db = sift.detectAndCompute(b, mask_b)
        if da is None or db is None or len(ka) < 20 or len(kb) < 20:
            raise ValueError("Insufficient static SIFT texture")
        matches = [
            v[0] for v in cv2.BFMatcher().knnMatch(da, db, k=2)
            if len(v) == 2 and v[0].distance < 0.72 * v[1].distance
        ]
        if len(matches) < 20:
            raise ValueError(f"Only {len(matches)} static feature matches (< 20)")
        uv = np.asarray([ka[m.queryIdx].pt for m in matches], dtype=np.float64)
        target_uv = np.asarray([kb[m.trainIdx].pt for m in matches], dtype=np.float64)

        dep, conf, _ = ref.depth(ref_frame)
        xy = np.rint(uv * [dep.shape[1] / a.shape[1], dep.shape[0] / a.shape[0]]).astype(int)
        xy = np.clip(xy, [0, 0], [dep.shape[1] - 1, dep.shape[0] - 1])
        depths = dep[xy[:, 1], xy[:, 0]]
        good = np.isfinite(depths) & (depths > 0) & np.isfinite(conf[xy[:, 1], xy[:, 0]])
        if int(good.sum()) < 20:
            raise ValueError(f"Only {int(good.sum())} valid reference depth matches (< 20)")

        K_ref, C_ref = ref.camera(ref_frame)
        points = unproject(uv[good], depths[good], K_ref, C_ref, ref.scale)
        target_uv = target_uv[good]

        K_dst_src, _ = dst.camera(dst_frame)
        solved = solve_camera(points, target_uv, K_dst_src, refine_focal=refine_focal, seed=seed)

        ddep, _, _ = dst.depth(dst_frame)
        sample = np.rint(target_uv * [ddep.shape[1] / b.shape[1], ddep.shape[0] / b.shape[0]]).astype(int)
        sample = np.clip(sample, [0, 0], [ddep.shape[1] - 1, ddep.shape[0] - 1])
        d_vals = ddep[sample[:, 1], sample[:, 0]]
        pc = (points - solved["C"][:3, 3]) @ solved["C"][:3, :3]
        ix = solved["train_ids"]
        valid = np.isfinite(d_vals[ix]) & (d_vals[ix] > 0) & (pc[ix, 2] > 0)
        ratios = pc[ix[valid], 2] / d_vals[ix[valid]]
        if len(ratios) < 10:
            raise ValueError(f"Insufficient matched target depth for scale ({len(ratios)} < 10)")

        s = float(np.median(ratios))
        mad = float(np.median(np.abs(ratios - s)))
        if not (np.isfinite(s) and s > 0):
            raise ValueError(f"Non-positive or non-finite recovered scale: {s}")
        scale_mad_rel = mad / max(s, 1e-8)

        src_idx = int(np.flatnonzero(dst.ids == dst_frame)[0])
        source_C = dst.C[src_idx]
        R = solved["C"][:3, :3] @ source_C[:3, :3].T
        # Orthogonalize tiny numerical drift & verify proper rotation
        u, _, vt = np.linalg.svd(R)
        R = u @ vt
        if np.linalg.det(R) < 0.999:
            raise ValueError(f"Improper rotation determinant: {np.linalg.det(R):.6f}")
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = solved["C"][:3, 3] - s * (R @ source_C[:3, 3])

        focal_ratio = float(solved["K"][0, 0] / K_dst_src[0, 0])
        reg = {
            "source_to_task_scale": s,
            "source_to_task_rigid": T.tolist(),
            "status": "needs_visual_review",
            "episode_id": dst_row["id"],
            "anchor_episode": ref_row["id"],
            "anchor_frame": int(ref_frame),
            "target_frame": int(dst_frame),
            "refine_focal": bool(refine_focal),
            "focal_ratio": focal_ratio,
        }
        similarity(reg)  # raises if non-rigid/non-finite

        return {
            "registration": reg,
            "solved_K": solved["K"],
            "solved_C": solved["C"],
            "focal_ratio": focal_ratio,
            "inliers": int(len(solved["train_ids"])),
            "heldout_median_px": float(solved["heldout_median_px"]),
            "heldout_p95_px": float(solved["heldout_p95_px"]),
            "matched_scale_mad": mad,
            "scale_mad_rel": float(scale_mad_rel),
            "test_points": points[solved["test_ids"]],
            "test_uv": target_uv[solved["test_ids"]],
            "target_image": b,
        }
    finally:
        ref.close()
        dst.close()


def register_video_against_anchors(
    anchor_rows: list[dict[str, Any]],
    dst_row: dict[str, Any],
    scene: dict[str, Any],
    out_dir: Path,
    *,
    preferred_anchor_id: str | None = None,
    max_heldout_median_px: float = 12.0,
    max_heldout_p95_px: float = 35.0,
    max_scale_mad_rel: float = 0.15,
    min_inliers: int = 20,
) -> dict[str, Any]:
    """Search frozen anchor views & frames for the tightest static camera registration."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered_anchors = sorted(
        anchor_rows,
        key=lambda r: (0 if r["id"] == preferred_anchor_id else 1, r["id"]),
    )
    dst_n = int(dst_row["frames"])
    dst_frames = sorted({0, max(0, dst_n // 3), max(0, (2 * dst_n) // 3)})

    best: dict[str, Any] | None = None
    attempts_log: list[dict[str, Any]] = []

    for anchor in ordered_anchors:
        ref_n = int(anchor["frames"])
        ref_frames = sorted({0, max(0, ref_n // 2)})
        for rf in ref_frames:
            for df in dst_frames:
                for refine_focal in (False, True):
                    try:
                        cand = register_pair(
                            anchor, dst_row, ref_frame=rf, dst_frame=df, refine_focal=refine_focal, seed=0
                        )
                    except Exception as exc:
                        attempts_log.append({
                            "anchor": anchor["id"], "rf": rf, "df": df,
                            "refine_focal": refine_focal, "error": str(exc),
                        })
                        continue
                    cand_passed = (
                        cand["heldout_median_px"] <= max_heldout_median_px
                        and cand["heldout_p95_px"] <= max_heldout_p95_px
                        and cand["scale_mad_rel"] <= max_scale_mad_rel
                        and cand["inliers"] >= min_inliers
                    )
                    score = (
                        cand["heldout_median_px"] + 25.0 * cand["scale_mad_rel"]
                        + (0.5 if refine_focal else 0.0)
                    )
                    cand["passed"] = bool(cand_passed)
                    cand["score"] = float(score)
                    cand["rank_key"] = (0 if cand_passed else 1, float(score))
                    attempts_log.append({
                        "anchor": anchor["id"], "rf": rf, "df": df, "refine_focal": refine_focal,
                        "inliers": cand["inliers"],
                        "heldout_median_px": round(cand["heldout_median_px"], 3),
                        "heldout_p95_px": round(cand["heldout_p95_px"], 3),
                        "scale_mad_rel": round(cand["scale_mad_rel"], 4),
                        "focal_ratio": round(cand["focal_ratio"], 4),
                        "passed": bool(cand_passed),
                        "score": round(score, 3),
                    })
                    if best is None or cand["rank_key"] < best["rank_key"]:
                        best = cand
        # Fast exit once an anchor achieves tight sub-3px reprojection & <4% scale MAD
        if (
            best is not None
            and best["passed"]
            and best["heldout_median_px"] <= 3.0
            and best["heldout_p95_px"] <= 10.0
            and best["scale_mad_rel"] <= 0.04
            and best["inliers"] >= 40
        ):
            break

    if best is None:
        write(out_dir / "attempts.json", attempts_log)
        raise ValueError(f"{dst_row['id']}: all anchor registration attempts failed ({len(attempts_log)} tried)")

    passed = (
        best["heldout_median_px"] <= max_heldout_median_px
        and best["heldout_p95_px"] <= max_heldout_p95_px
        and best["scale_mad_rel"] <= max_scale_mad_rel
        and best["inliers"] >= min_inliers
    )

    # Save refined cameras.npz if refine_focal won, else reuse prepared cameras.npz
    cameras_path = Path(dst_row["cameras"]).resolve()
    if best["registration"]["refine_focal"] and abs(best["focal_ratio"] - 1.0) > 1e-6:
        with np.load(cameras_path) as z:
            nk = z["K"].copy()
            c2w = z["c2w"].copy()
            fids = z["frame_ids"].copy()
        nk[:, 0, 0] *= best["focal_ratio"]
        nk[:, 1, 1] *= best["focal_ratio"]
        cameras_path = out_dir / "cameras.npz"
        np.savez_compressed(cameras_path, K=nk, c2w=c2w, frame_ids=fids)

    reg = copy.deepcopy(best["registration"])
    reg["cameras"] = str(cameras_path)
    reg["status"] = "accepted" if passed else "rejected_quantitative"
    reg["metrics"] = {
        "inliers": best["inliers"],
        "heldout_median_px": best["heldout_median_px"],
        "heldout_p95_px": best["heldout_p95_px"],
        "matched_scale_mad": best["matched_scale_mad"],
        "scale_mad_rel": best["scale_mad_rel"],
    }

    # Visual audit board: held-out match reprojection + 3-frame frozen scene wireframe overlay
    marked = best["target_image"].copy()
    projected = project(best["test_points"], best["solved_K"], best["solved_C"])
    for pred, obs in zip(projected, best["test_uv"]):
        cv2.circle(marked, tuple(np.rint(obs).astype(int)), 4, (0, 255, 0), 1)
        cv2.line(marked, tuple(np.rint(obs).astype(int)), tuple(np.rint(pred).astype(int)), (255, 0, 255), 2)
    cv2.imwrite(str(out_dir / "heldout_matches.jpg"), marked)

    check_row = copy.deepcopy(dst_row)
    check_row["cameras"] = str(cameras_path)
    check_row["registration"] = reg
    check_clip = Clip(check_row)
    tiles = [{"path": str(out_dir / "heldout_matches.jpg"), "video": dst_row["id"],
              "frame": reg["target_frame"], "view": "heldout_matches"}]
    try:
        for f in sorted({0, dst_n // 2, max(0, dst_n - 1)}):
            img_f = image(check_row, f)
            Kf, Cf = check_clip.camera(f)
            ov = _draw_scene_wireframe(img_f, scene, Kf, Cf)
            ov_p = out_dir / f"scene_overlay_f{f:06d}.jpg"
            cv2.imwrite(str(ov_p), ov)
            tiles.append({"path": str(ov_p), "video": dst_row["id"], "frame": int(f), "view": "scene_overlay"})
    finally:
        check_clip.close()

    board_path = board(
        out_dir / "board",
        tiles,
        kind="registration",
        context={"video": dst_row["id"], "anchor": reg["anchor_episode"], "passed": passed},
    )
    write(out_dir / "attempts.json", attempts_log)
    write(out_dir / "registration.json", reg)
    write(out_dir / "report.json", {
        "episode_id": dst_row["id"],
        "passed": passed,
        "board": board_path,
        "registration": reg,
        "attempts_tried": len(attempts_log),
    })
    return {
        "passed": passed,
        "registration": reg,
        "cameras": str(cameras_path),
        "board": board_path,
        "report": str(out_dir / "report.json"),
    }


def attach_videos_to_frozen_scene(
    *,
    frozen_scene_path: str | Path,
    anchor_manifest_path: str | Path,
    precompute_paths: str | Path,
    new_videos: list[dict[str, str]],
    out_dir: str | Path,
    expected_scene_sha256: str | None = None,
    max_heldout_median_px: float = 12.0,
    max_heldout_p95_px: float = 35.0,
    max_scale_mad_rel: float = 0.15,
) -> dict[str, Any]:
    """Prepare new videos' cameras/masks and register them onto a frozen shared scene using batch-0 anchors."""
    scene_p = Path(frozen_scene_path).resolve()
    if expected_scene_sha256 and sha(scene_p) != expected_scene_sha256:
        raise ValueError(f"Frozen scene.json digest mismatch: {sha(scene_p)[:12]} != {expected_scene_sha256[:12]}")
    scene = read(scene_p)
    validate_scene(scene)

    anchor_p = Path(anchor_manifest_path).resolve()
    anchor_manifest = normalize_manifest(read(anchor_p), anchor_p.parent)
    anchor_rows = list(anchor_manifest["videos"])
    preferred_anchor = anchor_manifest.get("reference") or (anchor_rows[0]["id"] if anchor_rows else None)
    if not anchor_rows:
        raise ValueError(f"Anchor manifest {anchor_p} has no reference videos")

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    prep_dir = out / "prepared_new"

    # Build cameras.npz + observations.npz for ONLY the new videos via native preparation.prepare()
    new_ids = [v["id"] for v in new_videos]
    prep_req = {
        "scene_group": anchor_manifest.get("scene_group", "frozen_scene"),
        "reference": new_ids[0],
        "fit_videos": [new_ids[0]],
        "models": ["human3r", "sam3", "da3", "moge3"],
        "precompute_paths": str(Path(precompute_paths).resolve()),
        "videos": [{"id": v["id"], "video": str(Path(v["video"]).resolve())} for v in new_videos],
    }
    prep_res = prepare_batch_env(prep_req, prep_dir)
    if not prep_res.get("manifest"):
        raise RuntimeError(f"Preparation incomplete for new videos: {prep_res}")
    new_manifest = normalize_manifest(read(prep_res["manifest"]), prep_dir)

    registrations: dict[str, str] = {}
    episodes_out: list[dict[str, Any]] = []
    manifest_videos = copy.deepcopy(anchor_rows)
    accepted_ids: list[str] = []
    failed: dict[str, str] = {}
    boards: dict[str, str] = {}

    for row in new_manifest["videos"]:
        vid = row["id"]
        ep_reg_dir = out / "registrations" / vid
        try:
            res = register_video_against_anchors(
                anchor_rows,
                row,
                scene,
                ep_reg_dir,
                preferred_anchor_id=preferred_anchor,
                max_heldout_median_px=max_heldout_median_px,
                max_heldout_p95_px=max_heldout_p95_px,
                max_scale_mad_rel=max_scale_mad_rel,
            )
            boards[vid] = res["board"]
            if not res["passed"]:
                m = res["registration"]["metrics"]
                failed[vid] = (
                    f"registration gate failed: med={m['heldout_median_px']:.2f}px "
                    f"p95={m['heldout_p95_px']:.2f}px scale_mad_rel={m['scale_mad_rel']:.3f} inliers={m['inliers']}"
                )
                continue
        except Exception as exc:
            failed[vid] = str(exc)
            continue

        ep_dir = out / "episodes" / vid
        ep_dir.mkdir(parents=True, exist_ok=True)
        reg = res["registration"]
        local_scene = source_scene(scene, reg)
        write(ep_dir / "scene.json", local_scene)
        write(ep_dir / "registration.json", reg)
        registrations[vid] = str((ep_dir / "registration.json").resolve())

        updated_row = copy.deepcopy(row)
        updated_row["cameras"] = res["cameras"]
        updated_row["registration"] = reg
        manifest_videos.append(updated_row)
        episodes_out.append({
            "id": vid,
            "video": row["video"],
            "cameras": res["cameras"],
            "camera_size": row["camera_size"],
            "scene": str((ep_dir / "scene.json").resolve()),
            "registration": registrations[vid],
        })
        accepted_ids.append(vid)

    merged_manifest = {
        "schema": "batch-environment/v1",
        "scene_group": anchor_manifest.get("scene_group", "frozen_scene"),
        "reference": preferred_anchor,
        "fit_videos": list(anchor_manifest.get("fit_videos") or [preferred_anchor]),
        "videos": manifest_videos,
    }
    manifest_path = out / "manifest.json"
    write(manifest_path, merged_manifest)
    definition = {
        "schema": "batch-environment-delivery/v1",
        "scene": str(scene_p),
        "reference_episode": preferred_anchor,
        "registrations": registrations,
        "episodes": episodes_out,
        "status": "accepted_frozen_attach" if not failed else "partial_frozen_attach",
        "failed_registrations": failed,
        "boards": boards,
        "coordinates": "Frozen parent shared reconstruction units; new episode scenes transformed to source gauge",
    }
    def_path = out / "definition.json"
    write(def_path, definition)
    if failed:
        write(out / "failed_registrations.json", failed)

    return {
        "definition": str(def_path.resolve()),
        "manifest": str(manifest_path.resolve()),
        "scene": str(scene_p),
        "accepted_videos": accepted_ids,
        "failed_videos": failed,
        "boards": boards,
    }
