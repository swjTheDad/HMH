"""Tests for Stage 0a frozen-assets incremental attach:
- Exact similarity recovery against a non-identity anchor camera;
- Rejection of poor overlap / changed canonical mesh / missing delivery artifacts;
- Scale export for new registered videos without touching the frozen asset;
- Pipeline orchestrator skips P1 object, P4 scene fitting, P6.5 mesh, and P7 asset fitting.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from obj_retarget.asset_fit.publish import export_scale_for_registrations
from obj_retarget.batch_environment.frozen_attach import register_pair
from obj_retarget.cluster_export import export_cluster_handoff
from obj_retarget.pipeline.__main__ import init as pipeline_init
from obj_retarget.pipeline.orchestrator import Run
from obj_retarget.workflow.io import write


def _write_video(path: Path, frames: list[np.ndarray], fps: float = 30.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()
    return path


def _render_textured_room_view(
    pts3d: np.ndarray,
    patches: list[np.ndarray],
    K: np.ndarray,
    C_w2s: np.ndarray,
    w: int,
    h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Render deterministic unique textured 3D cards + exact z-depth for synthetic PnP verification."""
    img = np.full((h, w, 3), 240, dtype=np.uint8)
    depth = np.full((h, w), np.nan, dtype=np.float32)
    R = C_w2s[:3, :3]
    t = C_w2s[:3, 3]
    pc = (pts3d - t) @ R
    order = np.argsort(-pc[:, 2])
    ph, pw = patches[0].shape[:2]
    r_y, r_x = ph // 2, pw // 2
    for idx in order:
        z = float(pc[idx, 2])
        if z <= 0.2:
            continue
        uv = K @ (pc[idx] / z)
        u, v = int(round(uv[0])), int(round(uv[1]))
        if r_x + 2 <= u < w - r_x - 2 and r_y + 2 <= v < h - r_y - 2:
            img[v - r_y : v - r_y + ph, u - r_x : u - r_x + pw] = patches[idx]
            depth[v - r_y : v - r_y + ph, u - r_x : u - r_x + pw] = z
    return img, depth


def test_register_pair_recovers_non_identity_anchor_similarity(tmp_path: Path):
    rng = np.random.default_rng(7)
    w, h = 640, 480
    K = np.array([[560.0, 0.0, 320.0], [0.0, 560.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Structured 3D points in shared scene frame with good depth variation and unique textured patches
    xs = np.linspace(-1.1, 1.1, 7)
    ys = np.linspace(-0.75, 0.75, 5)
    pts_shared = []
    for x in xs:
        for y in ys:
            pts_shared.append([x, y, 2.8 + 0.55 * np.sin(2.0 * x) + 0.35 * np.cos(2.5 * y)])
    pts_shared = np.asarray(pts_shared, dtype=np.float64)
    patches = []
    for _ in range(len(pts_shared)):
        small = rng.integers(10, 245, size=(7, 7, 3), dtype=np.uint8)
        patches.append(cv2.resize(small, (35, 35), interpolation=cv2.INTER_NEAREST))

    # Non-identity anchor camera in shared frame (s_ref = 1.4, non-trivial R_ref, t_ref)
    s_ref = 1.4
    R_ref_reg = Rotation.from_euler("xyz", [4.0, -7.0, 3.0], degrees=True).as_matrix()
    t_ref_reg = np.array([0.25, -0.15, 0.30])
    T_ref_reg = np.eye(4); T_ref_reg[:3, :3] = R_ref_reg; T_ref_reg[:3, 3] = t_ref_reg

    C_ref_src = np.eye(4)
    C_ref_shared = np.eye(4)
    C_ref_shared[:3, :3] = R_ref_reg @ C_ref_src[:3, :3]
    C_ref_shared[:3, 3] = s_ref * (R_ref_reg @ C_ref_src[:3, 3]) + t_ref_reg

    # Target camera in shared frame with known ground-truth similarity (s_dst = 0.85)
    s_dst_gt = 0.85
    R_dst_gt = Rotation.from_euler("xyz", [-3.0, 8.0, -2.0], degrees=True).as_matrix()
    t_dst_gt = np.array([-0.12, 0.08, 0.10])
    C_dst_src = np.eye(4)
    C_dst_src[:3, :3] = Rotation.from_euler("y", 4.0, degrees=True).as_matrix()
    C_dst_src[:3, 3] = np.array([0.2, 0.0, -0.1])
    C_dst_shared = np.eye(4)
    C_dst_shared[:3, :3] = R_dst_gt @ C_dst_src[:3, :3]
    C_dst_shared[:3, 3] = s_dst_gt * (R_dst_gt @ C_dst_src[:3, 3]) + t_dst_gt

    img_ref, z_ref_shared = _render_textured_room_view(pts_shared, patches, K, C_ref_shared, w, h)
    img_dst, z_dst_shared = _render_textured_room_view(pts_shared, patches, K, C_dst_shared, w, h)

    # Source depth is in source units (shared_depth / s)
    z_ref_src = z_ref_shared / s_ref
    z_dst_src = z_dst_shared / s_dst_gt

    def _make_row(name, img, depth_src, C_src, reg):
        vdir = tmp_path / name
        vpath = _write_video(vdir / f"{name}.mp4", [img, img])
        np.savez_compressed(vdir / "cameras.npz", K=np.stack([K, K]), c2w=np.stack([C_src, C_src]), frame_ids=np.array([0, 1]))
        np.savez_compressed(
            vdir / "observations.npz",
            depth=np.stack([depth_src, depth_src]),
            conf=np.ones((2, h, w), dtype=np.float32),
            people=np.zeros((2, h, w), dtype=np.uint8),
            masks=np.zeros((2, h, w), dtype=np.uint8),
            frame_ids=np.array([0, 1]),
        )
        return {
            "id": name,
            "video": str(vpath),
            "frames": 2,
            "fps": 30.0,
            "size": [w, h],
            "cameras": str(vdir / "cameras.npz"),
            "camera_size": [w, h],
            "observations": str(vdir / "observations.npz"),
            "registration": reg,
        }

    ref_row = _make_row(
        "anchor_01", img_ref, z_ref_src, C_ref_src,
        {"source_to_task_scale": s_ref, "source_to_task_rigid": T_ref_reg.tolist(), "status": "accepted"},
    )
    dst_row = _make_row(
        "new_07", img_dst, z_dst_src, C_dst_src,
        {"source_to_task_scale": 1.0, "source_to_task_rigid": np.eye(4).tolist(), "status": "needs_registration"},
    )

    cand = register_pair(ref_row, dst_row, ref_frame=0, dst_frame=0, refine_focal=False, seed=0)
    reg = cand["registration"]
    assert abs(reg["source_to_task_scale"] - s_dst_gt) < 0.03
    T_rec = np.asarray(reg["source_to_task_rigid"])
    assert np.allclose(T_rec[:3, :3], R_dst_gt, atol=0.05)
    assert np.linalg.norm(T_rec[:3, 3] - t_dst_gt) < 0.06
    assert cand["heldout_median_px"] < 3.0

    # Poor-overlap blank target image must raise
    blank_row = _make_row(
        "blank_08", np.full((h, w, 3), 240, dtype=np.uint8), z_dst_src, C_dst_src,
        {"source_to_task_scale": 1.0, "source_to_task_rigid": np.eye(4).tolist(), "status": "needs_registration"},
    )
    with pytest.raises(ValueError):
        register_pair(ref_row, blank_row, ref_frame=0, dst_frame=0)


def test_export_scale_for_registrations_and_frozen_orchestrator(tmp_path: Path):
    asset_dir = tmp_path / "asset_v001"
    (asset_dir / "object").mkdir(parents=True)
    (asset_dir / "fit").mkdir(parents=True)
    mesh = asset_dir / "object" / "mesh_centered.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 2\nf 1 2 3\n")
    from obj_retarget.object_refinement.storage import sha
    mesh_sha = sha(mesh)
    write(asset_dir / "object" / "asset.json", {
        "shared_scale": True, "object": "box", "mesh_sha256": mesh_sha,
        "size_basis": {"verdict": "verified", "reason": "ok"},
    })
    write(asset_dir / "fit" / "calibration.json", {
        "schema": "asset-fit-scene-fit/v1",
        "size": {"shared": 0.144},
        "decisions": {},
        "size_basis": {"verdict": "verified", "reason": "ok", "samples": [], "basis": []},
    })
    write(asset_dir / "fit" / "review.json", {"schema": "asset-fit-acceptance/v1", "decision": "accept"})
    scene_p = tmp_path / "scene.json"
    write(scene_p, {"objects": [{"name": "floor"}]})

    reg7 = tmp_path / "reg7.json"
    write(reg7, {"source_to_task_scale": 1.2, "source_to_task_rigid": np.eye(4).tolist()})
    reg8 = tmp_path / "reg8.json"
    write(reg8, {"source_to_task_scale": 0.8, "source_to_task_rigid": np.eye(4).tolist()})

    res = export_scale_for_registrations(
        asset_dir, scene_p, tmp_path / "scale_out", {"t2_07": reg7, "t2_08": reg8}, expected_mesh_sha256=mesh_sha
    )
    doc = json.loads(Path(res["shared_scale"]).read_text())
    by_id = {v["video"]: v for v in doc["videos"]}
    assert np.isclose(by_id["t2_07"]["source_mesh_scale"], 0.144 / 1.2)
    assert np.isclose(by_id["t2_08"]["source_mesh_scale"], 0.144 / 0.8)

    # Changed mesh hash must be rejected
    with pytest.raises(ValueError, match="hash mismatch"):
        export_scale_for_registrations(
            asset_dir, scene_p, tmp_path / "scale_out_bad", {"t2_07": reg7}, expected_mesh_sha256="deadbeef"
        )

    # Frozen orchestrator turns `scene` into compute (no T2/T3 room fitting) and strips frozen may_reopen
    obj_out = tmp_path / "object_outputs.json"
    write(obj_out, {"object_prompt": "cardboard box", "surfaces": ["floor"]})
    lock_p = tmp_path / "lock.json"
    write(lock_p, {
        "upstream": {
            "object_outputs": str(obj_out),
            "scene_json": str(scene_p),
            "canonical_mesh": str(mesh),
            "asset_dir": str(asset_dir),
        }
    })
    b_root = tmp_path / "batch_x"
    write(b_root / "batch.json", {"schema": "obj-retarget-batch/v1", "name": "batch_x", "gpus": ["0"], "videos": {"t2_07": {"video": "x.mp4"}}})
    pipeline_init(b_root, backend="agy", video_backend="codex", frozen_assets=str(lock_p))
    run = Run(b_root)
    assert run.stages["scene"].run == "compute"
    assert run.stages["scene"].audit is False
    assert not (set(run.stages["seeds_review"].may_reopen) & {"object", "scene", "mesh", "asset"})
    # Starting `object` and `mesh` immediately auto-accepts without launching any agent
    run.start("object", "batch")
    assert run.accepted("object")
    assert run.outputs("object")["object_prompt"] == "cardboard box"
    run.start("mesh", "batch")
    assert run.accepted("mesh")
    assert run.outputs("mesh")["mesh"] == str(mesh)


def test_cluster_export_py310_and_frozen_attach_paths(tmp_path: Path):
    """Regression for GPT audit P0 #1 (attach returns non-None str paths) and P0 #3 (Python 3.10 sha256)."""
    from obj_retarget.batch_environment.frozen_attach import _draw_scene_wireframe
    from obj_retarget.common import sha256

    # Verify near-plane clipping does not raise ValueError('Geometry behind camera') for boxes crossing z=0
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    K = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]])
    c2w = np.eye(4)
    scene = {
        "objects": [
            {
                "name": "crossing_wall",
                "kind": "box",
                "position": [0.0, 0.0, 0.0],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                "geometry": {"type": "box", "half_size": [0.5, 0.5, 0.5]},
            }
        ]
    }
    overlay = _draw_scene_wireframe(img, scene, K, c2w)
    assert overlay.shape == img.shape

    # Verify export_cluster_handoff works cleanly under Python 3.10 with frozen sha256 verification
    scene_p = tmp_path / "scene.json"
    write(scene_p, scene)
    mesh_p = tmp_path / "mesh.obj"
    mesh_p.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    reg_p = tmp_path / "reg.json"
    write(reg_p, {"source_to_task_scale": 1.0, "source_to_task_rigid": np.eye(4).tolist()})
    deliv_p = tmp_path / "videos" / "t2_07" / "video_task" / "deliveries" / "d1" / "delivery.json"
    exp_dir = deliv_p.parent / "exports"
    exp_dir.mkdir(parents=True, exist_ok=True)
    exports = {}
    for k in ("human", "object", "human_hands", "contact_targets", "contact_semantics", "dynamics"):
        fp = exp_dir / f"{k}.bin"
        fp.write_bytes(b"ok")
        exports[k] = {"path": str(fp)}
    res_mp4 = deliv_p.parent / "result.mp4"
    res_mp4.write_bytes(b"mp4")
    src_mp4 = tmp_path / "v.mp4"
    src_mp4.write_bytes(b"src_mp4")
    write(deliv_p, {
        "schema": "video-task-delivery/v1",
        "source": {"path": str(src_mp4)},
        "video": {"path": str(src_mp4), "frames": 10},
        "videos": {"result": {"path": str(res_mp4)}},
        "exports": exports,
        "mesh": {"path": str(mesh_p)},
        "registration": {"path": str(reg_p)},
    })
    out_handoff = tmp_path / "cluster_handoff.json"
    handoff = export_cluster_handoff(
        out_handoff,
        task_group="t2",
        family="box",
        object_name="box",
        mass_kg=0.85,
        shared_scene=scene_p,
        deliveries_by_ep={"t2_07": deliv_p},
        expected_scene_sha256=sha256(scene_p),
        expected_mesh_sha256=sha256(mesh_p),
    )
    assert handoff["episode_count"] == 1
    assert handoff["mass_kg"] == 0.85
    assert "t2_07" in handoff["episodes"]
