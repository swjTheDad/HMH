"""Unit tests for video-cluster handoff discovery, bundle validation, and export."""

from __future__ import annotations

import json
from pathlib import Path

from obj_retarget.cluster_export import (
    discover_latest_deliveries,
    discover_shared_scene,
    export_cluster_handoff,
)


def test_discover_and_export_cluster_handoff(tmp_path: Path) -> None:
    batch = tmp_path / "sample_batch"
    scene_dir = batch / "pipeline" / "stages" / "scene" / "shared_environment"
    scene_dir.mkdir(parents=True)
    scene_file = scene_dir / "scene.json"
    scene_file.write_text(json.dumps({"coordinates": {"up_axis": [0, 0, 1]}, "objects": []}))

    for ep in ("take_alpha", "take_beta"):
        ep_deliv = batch / "videos" / ep / "video_task" / "deliveries" / "v_final"
        ep_deliv.mkdir(parents=True)
        files = {}
        for key in ("human", "object", "human_hands", "contact_targets", "contact_semantics", "dynamics"):
            f = ep_deliv / (f"{key}.json" if key == "dynamics" else f"{key}.npz")
            f.write_bytes(b"{}" if key == "dynamics" else b"npz")
            files[key] = {"path": str(f)}
        reg = ep_deliv / "registration.json"
        reg.write_text(json.dumps({"source_to_task_scale": 1.0}))
        mesh = ep_deliv / "object.obj"
        mesh.write_text("v 0 0 0\nf 1 1 1\n")
        vid = ep_deliv / "raw_take.mp4"
        vid.write_bytes(b"mp4")
        res_vid = ep_deliv / "result.mp4"
        res_vid.write_bytes(b"mp4")

        (ep_deliv / "delivery.json").write_text(
            json.dumps(
                {
                    "exports": files,
                    "registration": {"path": str(reg)},
                    "mesh": {"path": str(mesh)},
                    "source": {"path": str(vid)},
                    "videos": {"result": {"path": str(res_vid)}},
                    "visual_acceptance": True,
                }
            )
        )

    found = discover_latest_deliveries([batch])
    assert list(found.keys()) == ["take_alpha", "take_beta"]
    found_scene = discover_shared_scene([batch])
    assert found_scene == scene_file.resolve()

    out_handoff = tmp_path / "cluster_handoff.json"
    doc = export_cluster_handoff(
        out_handoff,
        task_group="demo_group",
        family="parcel_box",
        shared_scene=found_scene,
        deliveries_by_ep=found,
    )
    assert doc["schema"] == "obj-human-to-robot-cluster/v1"
    assert doc["episode_count"] == 2
    assert set(doc["episodes"]) == {"take_alpha", "take_beta"}
    assert out_handoff.is_file()
