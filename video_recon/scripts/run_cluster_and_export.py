#!/usr/bin/env python3
"""Run monocular video-cluster 3D human/object/room reconstruction and export `cluster_handoff.json`.

Modes:
  1. Raw video cluster reconstruction + handoff export:
       python scripts/run_cluster_and_export.py \
         --videos /path/to/videos/*.mp4 \
         --task-group my_task --family box --gpu 0,1,2,3 \
         --out-handoff /path/to/cluster_handoff.json

  2. Export an already-reconstructed batch / delivery tree into `cluster_handoff.json`:
       python scripts/run_cluster_and_export.py \
         --scan-roots /path/to/runs/my_batch \
         --shared-scene /path/to/shared_environment/scene.json \
         --task-group my_task --family box \
         --out-handoff /path/to/cluster_handoff.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from obj_retarget.cluster_export import (  # noqa: E402
    discover_batch_kinematics,
    discover_latest_deliveries,
    discover_shared_scene,
    export_cluster_handoff,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task-group", required=True, help="Logical room/task cluster identifier")
    p.add_argument("--family", required=True, help="Object family name (e.g. box, mop, tray, chair)")
    p.add_argument("--object-name", default=None, help="Optional explicit MuJoCo object entity name")
    p.add_argument("--mass-kg", type=float, default=0.80, help="Initial object mass prior in kg")
    p.add_argument("--coacd-threshold", type=float, default=0.025, help="CoACD concavity threshold for rigid collision decomposition")
    p.add_argument("--videos", nargs="*", default=None, help="Raw monocular .mp4 files to reconstruct")
    p.add_argument("--ids", default=None, help="Optional comma-separated episode IDs for --videos")
    p.add_argument("--case-id", default=None, help="Unique execution/run batch ID (defaults to --task-group)")
    p.add_argument("--mesh", type=Path, default=None, help="Optional pre-built object visual mesh")
    p.add_argument("--frozen-assets", type=Path, default=None, help="Path to frozen_assets/lock.json for incremental expansion")
    p.add_argument("--video-backend", default="codex", choices=("codex", "agy", "claude"))
    p.add_argument("--video-model", default=os.environ.get("HMH_SOL_MODEL") or os.environ.get("OBJ_RETARGET_CODEX_MODEL", "gpt-6.2-sol"))
    p.add_argument("--video-effort", default=os.environ.get("HMH_SOL_EFFORT") or os.environ.get("OBJ_RETARGET_CODEX_EFFORT", "max"))
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--gpu", default="0", help="GPU ID(s) for reconstruction")
    p.add_argument("--harness-root", type=Path, default=CODE_ROOT.parent, help="Harness runtime workspace")
    p.add_argument("--scan-roots", type=Path, nargs="*", default=None, help="Existing batch/run directories to scan")
    p.add_argument("--shared-scene", type=Path, default=None, help="Explicit shared_environment/scene.json path")
    p.add_argument("--episodes", nargs="*", default=None, help="Optional subset of episode IDs to export")
    p.add_argument("--out-handoff", type=Path, required=True, help="Output path for cluster_handoff.json")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    search_roots = [Path(r).resolve() for r in (a.scan_roots or [])]

    frozen_lock = json.loads(a.frozen_assets.read_text()) if a.frozen_assets else None
    case_id = a.case_id or a.task_group

    if a.videos:
        launcher = CODE_ROOT / "scripts" / "ordinary_launcher.py"
        if not launcher.is_file():
            launcher = a.harness_root / "supervision" / "ordinary.py"
        cmd = [
            sys.executable,
            str(launcher),
            case_id,
            "--videos",
            *[str(Path(v).resolve()) for v in a.videos],
            "--gpu",
            str(a.gpu),
            "--code",
            str(CODE_ROOT),
            "--harness-root",
            str(a.harness_root.resolve()),
            "--video-backend",
            str(a.video_backend),
            "--video-model",
            str(a.video_model),
            "--video-effort",
            str(a.video_effort),
        ]
        if a.ids:
            cmd += ["--ids", a.ids]
        if a.mesh:
            cmd += ["--mesh", str(a.mesh.resolve())]
        if a.frozen_assets:
            cmd += ["--frozen-assets", str(a.frozen_assets.resolve())]
        if a.allow_dirty:
            cmd.append("--allow-dirty")
        if a.resume:
            cmd.append("--resume")
        subprocess.run(cmd, check=True)
        batch_dir = a.harness_root.resolve() / "runs" / f"{case_id}-raw"
        search_roots.append(batch_dir)

    if not search_roots:
        raise ValueError("Provide --videos to reconstruct raw videos or --scan-roots to package existing deliveries")

    deliveries = discover_latest_deliveries(search_roots)
    if a.episodes:
        wanted = set(a.episodes)
        deliveries = {ep: p_del for ep, p_del in deliveries.items() if ep in wanted}
    if not deliveries:
        raise FileNotFoundError(f"No delivery.json bundles found in {search_roots}")

    if frozen_lock:
        scene_path = Path(frozen_lock["upstream"]["scene_json"]).resolve()
    else:
        scene_path = a.shared_scene.resolve() if a.shared_scene else discover_shared_scene(search_roots)
    if scene_path is None or not scene_path.is_file():
        raise FileNotFoundError(f"Could not find shared_environment/scene.json in {search_roots}; pass --shared-scene")

    kin_doc = discover_batch_kinematics(search_roots, deliveries)
    handoff = export_cluster_handoff(
        a.out_handoff,
        task_group=a.task_group,
        family=a.family,
        object_name=a.object_name or a.family,
        mass_kg=a.mass_kg,
        coacd_threshold=a.coacd_threshold,
        shared_scene=scene_path,
        deliveries_by_ep=deliveries,
        expected_scene_sha256=(frozen_lock["upstream"]["scene_sha256"] if frozen_lock else None),
        expected_mesh_sha256=(frozen_lock["upstream"]["canonical_mesh_sha256"] if frozen_lock else None),
        kinematics=kin_doc,
    )
    print(
        f"[CLUSTER-HANDOFF OK] {handoff['task_group']} ({handoff['family']}): "
        f"{handoff['episode_count']} episodes -> {a.out_handoff}",
        flush=True,
    )


if __name__ == "__main__":
    main()
