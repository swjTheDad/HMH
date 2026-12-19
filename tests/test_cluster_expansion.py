"""Unit tests for immutable-baseline adoption, idempotent batch planning, receipts, quarantine, and release transactions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline.cluster_workspace import (
    BASELINE_SCHEMA,
    BatchRequest,
    ClusterWorkspace,
    TrainingSpec,
)
from pipeline.e2e_paths import sha256_file


def _touch(path: Path, content: str | bytes = "{}") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content)
    return path


def _make_baseline_fixture(tmp_path: Path) -> tuple[Path, list[Path], list[Path]]:
    src = tmp_path / "legacy_ro"
    vids_old = [_touch(src / "videos" / f"old_{i:02d}.mp4", f"OLD-VIDEO-BYTES-{i:02d}".encode()) for i in range(1, 7)]
    vids_new = [_touch(src / "videos" / f"new_{i:02d}.mp4", f"NEW-VIDEO-BYTES-{i:02d}".encode()) for i in range(7, 21)]

    up = src / "upstream"
    scene_json = _touch(up / "scene.json", json.dumps({"objects": [{"name": "floor"}]}))
    scene_def = _touch(up / "definition.json", json.dumps({"scene": str(scene_json), "registrations": {}}))
    anchor_manifest = _touch(up / "manifest.json", json.dumps({"schema": "batch-environment/v1", "videos": []}))
    obj_outputs = _touch(up / "object_outputs.json", json.dumps({"object_prompt": "cardboard box"}))
    asset_dir = up / "asset_v001"
    _touch(asset_dir / "object" / "mesh_centered.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    _touch(asset_dir / "object" / "asset.json", json.dumps({"shared_scale": True}))
    _touch(asset_dir / "fit" / "calibration.json", json.dumps({"size": {"shared": 0.144}}))
    _touch(asset_dir / "fit" / "review.json", json.dumps({"schema": "asset-fit-acceptance/v1"}))
    shared_scale = _touch(up / "shared_scale.json", json.dumps({"schema": "shared-object-scale/v1", "videos": []}))

    met = src / "metric_shared"
    vis_obj = _touch(met / "object_visual.obj", "v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nf 1 2 3\n")
    _touch(met / "collision" / "part_000.obj", "v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nf 1 2 3\n")
    env_xml = _touch(met / "wall.xml", "<mujoco/>")
    _touch(met / "environment.json", json.dumps([{"name": "wall", "kind": "xml", "xml": str(env_xml)}]))
    rf_path = _touch(
        met / "room_frame.json",
        json.dumps({
            "task_group": "t2",
            "shared_scene_path": str(scene_json),
            "s_room": 2.0,
            "R_room": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "t_room": [0.0, 0.0, 0.0],
            "mesh_metric_scale": 0.3,
            "collision_part_names": ["part_000.obj"],
            "visual_sha256": sha256_file(vis_obj),
        }),
    )

    room = src / "room_pkg"
    room_xml = _touch(room / "wall.xml", "<mujoco/>")
    _touch(room / "environment.json", json.dumps([{"name": "wall", "kind": "xml", "xml": str(room_xml)}]))
    _touch(room / "aesthetics.json", json.dumps({"collision_boxes": []}))
    _touch(room / "room_validation.json", json.dumps({"all_gates_passed": True}))

    priors = _touch(src / "visual_physics_priors.json", json.dumps({"families": {"box": {"object_mass_kg": 0.85}}}))

    run_dir = src / "stage_b_run"
    _touch(run_dir / "train_config.json", json.dumps({"recipe": {"name": "universal_v3"}}))
    ckpt = run_dir / "checkpoints" / "step_0050000"
    for fn in ("world_model.pt", "actor.pt", "actor_ema.pt", "critic.pt"):
        _touch(ckpt / fn, f"CKPT-{fn}".encode())

    episodes = {}
    for i, vp in enumerate(vids_old, 1):
        ep = f"t2_{i:02d}"
        ep_root = src / "eps" / ep
        episodes[ep] = {
            "source_video": str(vp),
            "delivery_json": str(_touch(ep_root / "delivery.json", json.dumps({"ep": ep}))),
            "task_json": str(_touch(ep_root / "task.json", json.dumps({"ep": ep}))),
            "stage_a_report": str(_touch(ep_root / "report.json", json.dumps({"passed": True}))),
            "clip_json": str(_touch(ep_root / "clip.json", json.dumps({"episode": ep}))),
            "eval_s2_metrics": str(_touch(ep_root / "s2" / "metrics.json", json.dumps({"sr": 0.8}))),
            "eval_s3_metrics": str(_touch(ep_root / "s3" / "metrics.json", json.dumps({"sr": 0.8}))),
        }

    baseline_path = _touch(
        src / "t2_batch0.json",
        json.dumps({
            "schema": BASELINE_SCHEMA,
            "cluster_id": "t2_box",
            "task_group": "t2",
            "family": "box",
            "object_name": "box",
            "id_prefix": "t2_",
            "id_width": 2,
            "upstream": {
                "scene_json": str(scene_json),
                "scene_definition": str(scene_def),
                "anchor_manifest": str(anchor_manifest),
                "object_outputs": str(obj_outputs),
                "asset_dir": str(asset_dir),
                "shared_scale_json": str(shared_scale),
            },
            "metric": {"room_frame_json": str(rf_path)},
            "room_pkg_dir": str(room),
            "physics_priors": str(priors),
            "base_stage_b": {
                "run_dir": str(run_dir),
                "checkpoint": "step_0050000",
                "policy": "learned_ema",
                "recipe": "universal_v3",
            },
            "episodes": episodes,
        }),
    )
    return baseline_path, vids_old, vids_new


def test_adopt_plan_idempotency_receipts_and_release(tmp_path: Path):
    baseline_path, vids_old, vids_new = _make_baseline_fixture(tmp_path)
    old_hashes_before = {p.name: sha256_file(p) for p in vids_old}

    cluster_dir = tmp_path / "clusters" / "t2_box"
    ws = ClusterWorkspace.adopt(cluster_dir, baseline_path)
    assert ws.current_release_id() == "r0000"
    assert ws.current_dataset()["episode_count"] == 6

    # Re-adopting identical baseline is idempotent
    ws2 = ClusterWorkspace.adopt(cluster_dir, baseline_path)
    assert ws2.asset_lock()["lock_sha256"] == ws.asset_lock()["lock_sha256"]

    # Planning with all 20 videos schedules exactly the 14 new ones
    plan1 = ws.plan_batch(BatchRequest(batch_id="b0001", videos=tuple(vids_old + vids_new)))
    assert plan1["already_published_count"] == 6
    assert plan1["new_episode_count"] == 14
    assert plan1["new_episodes"] == [f"t2_{i:02d}" for i in range(7, 21)]

    # Reordered globs and renamed copy of an existing video resolve identically
    renamed_copy = _touch(tmp_path / "copy_of_new_07.mp4", vids_new[0].read_bytes())
    plan2 = ws.plan_batch(
        BatchRequest(batch_id="b0001", videos=tuple(reversed(vids_new)) + (renamed_copy,) + tuple(vids_old))
    )
    assert plan2["new_episodes"] == plan1["new_episodes"]

    # Conflicting explicit ID fails loudly
    fake_other = _touch(tmp_path / "different.mp4", b"DIFFERENT-BYTES")
    with pytest.raises(ValueError, match="Episode ID conflict"):
        ws.plan_batch(BatchRequest(batch_id="b0002", explicit_inputs={"t2_01": fake_other}))

    # Receipts require matching output hash; corruption invalidates receipt
    lock_sha = ws.asset_lock()["lock_sha256"]
    v07_sha = sha256_file(vids_new[0])
    out_deliv = _touch(cluster_dir / "batches" / "b0001" / "t2_07_delivery.json", json.dumps({"ok": True}))
    ws.record_receipt("b0001", "t2_07", "reconstruct_0a", video_sha256=v07_sha, lock_sha256=lock_sha, outputs={"delivery": str(out_deliv)})
    assert ws.has_valid_receipt("b0001", "t2_07", "reconstruct_0a", v07_sha, lock_sha)
    out_deliv.write_text('{"ok": false}')
    assert not ws.has_valid_receipt("b0001", "t2_07", "reconstruct_0a", v07_sha, lock_sha)

    # Quarantine isolates a bad clip cleanly
    ws.quarantine_episode("b0001", "t2_08", "room_0c", "wall_penetration_12mm")
    assert "t2_08" in ws.list_quarantined("b0001")

    # Release promotion is atomic & rejects stale parent (simulated concurrent publisher)
    ep7_dir = cluster_dir / "ep7_art"
    new_row = {
        "episode_id": "t2_07",
        "batch_id": "b0001",
        "source_video": str(vids_new[0]),
        "delivery_json": str(_touch(ep7_dir / "delivery.json", "{}")),
        "task_json": str(_touch(ep7_dir / "task.json", "{}")),
        "stage_a_report": str(_touch(ep7_dir / "report.json", "{}")),
        "clip_json": str(_touch(ep7_dir / "clip.json", "{}")),
    }
    rel1 = ws.publish_release("r0001", expected_parent="r0000", batch_id="b0001", new_episodes={"t2_07": new_row})
    assert rel1["episode_count"] == 7
    assert ws.current_release_id() == "r0001"

    with pytest.raises(RuntimeError, match="Stale release parent"):
        ws.publish_release("r0002", expected_parent="r0000", batch_id="b0001", new_episodes={"t2_09": new_row})

    # Verify old source files were never mutated
    assert {p.name: sha256_file(p) for p in vids_old} == old_hashes_before


def test_auditor_catches_rotating_box_wall_penetration(tmp_path: Path):
    """Regression for GPT audit P1 #11: pure rotation about fixed center penetrating a non-support wall."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from tasks.agibot_a3.scene_agent.auditor import audit_episode_clearance

    room_dir = tmp_path / "room_pkg"
    room_dir.mkdir(parents=True)
    _touch(room_dir / "room_validation.json", json.dumps({"all_gates_passed": True}))
    # Non-support wall with face at x = 0.50 m
    _touch(
        room_dir / "aesthetics.json",
        json.dumps({
            "collision_boxes": [
                {
                    "entity": "wall_right",
                    "geom": "panel",
                    "center": [0.60, 0.0, 0.5],
                    "rot": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    "half_size": [0.10, 1.5, 1.0],
                    "load_bearing_or_lean": False,
                }
            ]
        }),
    )

    ep_dir = tmp_path / "t2_rot"
    (ep_dir / "input").mkdir(parents=True)
    (ep_dir / "assets").mkdir(parents=True)
    # Long bar/box along Y (half-length 0.30 m in Y, 0.10 m in X) centered at x = 0.28 m -> at yaw=0 clears wall (x<=0.38);
    # rotating to yaw=90 deg puts tip at x = 0.28 + 0.30 = 0.58 m -> 80 mm penetration into x >= 0.50 wall!
    box_obj = ep_dir / "assets" / "object_visual.obj"
    box_obj.write_text(
        "\n".join([
            "v -0.10 -0.30 -0.10", "v 0.10 -0.30 -0.10", "v 0.10 0.30 -0.10", "v -0.10 0.30 -0.10",
            "v -0.10 -0.30 0.10", "v 0.10 -0.30 0.10", "v 0.10 0.30 0.10", "v -0.10 0.30 0.10",
            "f 1 2 3", "f 1 3 4", "f 5 6 7", "f 5 7 8",
        ]) + "\n"
    )
    _touch(ep_dir / "task.json", json.dumps({"fps": 30.0, "object": {"visual_mesh": str(box_obj)}}))

    T = 40
    yaws = np.linspace(0.0, np.pi / 2.0, T)
    quats = Rotation.from_euler("z", yaws[:, None]).as_quat(scalar_first=True)
    qpos = np.zeros((T, 7), dtype=np.float64)
    qpos[:, 0] = 0.28
    qpos[:, 2] = 0.40
    qpos[:, 3:7] = quats
    np.savez(ep_dir / "input" / "object.npz", qpos=qpos)
    np.savez(ep_dir / "input" / "human_mesh.npz", vertices=np.tile(np.array([-0.5, 0.0, 0.5]), (T, 8, 1)))
    np.savez(
        ep_dir / "input" / "human_hands.npz",
        left_joints_world=np.tile(np.array([-0.4, 0.1, 0.5]), (T, 4, 1)),
        right_joints_world=np.tile(np.array([-0.4, -0.1, 0.5]), (T, 4, 1)),
        left_vertices_world=np.tile(np.array([-0.4, 0.1, 0.5]), (T, 4, 1)),
        right_vertices_world=np.tile(np.array([-0.4, -0.1, 0.5]), (T, 4, 1)),
    )
    np.savez(
        ep_dir / "input" / "contacts.npz",
        left_weights=np.zeros((T, 4), dtype=np.float64),
        right_weights=np.zeros((T, 4), dtype=np.float64),
    )

    rep = audit_episode_clearance(room_dir, ep_dir)
    assert rep["passed"] is False
    assert rep["worst_moving_object_penetration_mm"] >= 75.0
