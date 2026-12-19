#!/usr/bin/env python3
"""Master End-to-End Orchestrator: Raw Monocular Video Cluster -> Dynamically Successful PBR-Rendered A3 MP4.

Connected 7-Stage Pipeline:
  0a (`reconstruct_video`): Raw monocular `.mp4` cluster (or existing batch) -> `cluster_handoff.json`
                            via upstream `obj-retarget-neon-harness` (`full_obj_human-retaget`).
  0b (`package_human`)    : `cluster_handoff.json` (SMPL-X/MANO + 6D object + shared room)
                            -> unified metric `tasks_shared/<ep>/task.json` + CoACD hulls.
  0c (`build_room`)       : Automated Scene Agent (`extract_scene_context` + dual-layer `RoomSpec` +
                            optional `codex` 3D prop refinement + auto-UV video/PBR object baking +
                            4-gate MuJoCo-Warp & clearance audit) -> `rooms/<tg>_room_pkg`.
  1  (`retarget_a`)       : Source hand fitting, contact-constrained whole-body retargeting and independent gates.
  2  (`prepare_b`)        : FP32 mimic packaging + static-support `start_frame` audit + native CPU and 64-world CUDA zero-residual stability gate.
  3  (`train_b`)          : 8-GPU `SuperMimic-ObjWM-A3 v5.1` (`SE(2)` GenCoord + Actor EMA + stratified RSI + Polish).
  4  (`render_mp4`)       : 64-world zero-teleport closed-loop physics selection + PBR-dressed 50 Hz `.mp4` & `.npz` export.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from e2e_paths import (
    ALL_EPISODES,
    CARI4D_PYTHON,
    H2R_PYTHON,
    HARNESS_ROOT,
    PIPELINE_DIR,
    REPO_ROOT,
    SM_PYTHON,
    UPSTREAM_RETARGET_CODE,
    allowed_gpu_ids,
    discover_suites,
    human2robot_env,
    supermimic_env,
)

STAGES = (
    "reconstruct_video",
    "package_human",
    "build_room",
    "retarget_a",
    "prepare_b",
    "train_b",
    "render_mp4",
)


def _resolve_episodes(explicit_eps: list[str] | None, work: Path, tasks_dir: Path, handoff: Path | None) -> list[str]:
    if explicit_eps:
        return list(explicit_eps)
    import os

    old_tasks = os.environ.get("A3_TASKS_DIR")
    old_handoff = os.environ.get("A3_CLUSTER_HANDOFF")
    try:
        os.environ["A3_TASKS_DIR"] = str(tasks_dir)
        if handoff and handoff.is_file():
            os.environ["A3_CLUSTER_HANDOFF"] = str(handoff)
        suites = discover_suites(work)
        return [ep for eps in suites.values() for ep in eps]
    finally:
        if old_tasks is None:
            os.environ.pop("A3_TASKS_DIR", None)
        else:
            os.environ["A3_TASKS_DIR"] = old_tasks
        if old_handoff is None:
            os.environ.pop("A3_CLUSTER_HANDOFF", None)
        else:
            os.environ["A3_CLUSTER_HANDOFF"] = old_handoff


def main() -> None:
    import sys

    if len(sys.argv) >= 2 and sys.argv[1] in ("adopt", "expand"):
        from expand_cluster import main as expand_main

        expand_main()
        return

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work-root", type=Path, default=Path(os.environ.get("A3_E2E_WORK_ROOT", REPO_ROOT / "work")))
    p.add_argument("--from-stage", choices=STAGES, default="package_human")
    p.add_argument("--to-stage", choices=STAGES, default="render_mp4")
    p.add_argument("--videos", nargs="*", default=None, help="Raw monocular .mp4 files for `reconstruct_video`")
    p.add_argument("--scan-roots", type=Path, nargs="*", default=None, help="Existing upstream batch dirs to export in `reconstruct_video`")
    p.add_argument("--shared-scene", type=Path, default=None, help="Optional explicit shared_environment/scene.json for `reconstruct_video`")
    p.add_argument("--cluster-handoff", type=Path, default=None, help="Path to `cluster_handoff.json` (`obj-human-to-robot-cluster/v1`)")
    p.add_argument("--task-group", default="custom_task", help="Task group ID when running `reconstruct_video`")
    p.add_argument("--family", default="box", help="Object family name when running `reconstruct_video`")
    p.add_argument("--object-name", default=None, help="Optional MuJoCo object name override")
    p.add_argument("--mass-kg", type=float, default=0.80, help="Object mass prior (kg) when running `reconstruct_video`")
    p.add_argument("--reconstruct-gpu", default="0", help="GPU ID(s) for upstream monocular video reconstruction")
    p.add_argument("--upstream-code", type=Path, default=UPSTREAM_RETARGET_CODE, help="Path to `full_obj_human-retaget` repo")
    p.add_argument("--harness-root", type=Path, default=HARNESS_ROOT)
    p.add_argument("--tasks-dir", type=Path, default=None)
    p.add_argument("--rooms-dir", type=Path, default=None)
    p.add_argument("--rebuild-rooms", action="store_true", help="Force Scene Agent room rebuild instead of reusing prebuilt `configs/rooms`")
    p.add_argument("--no-codex", action="store_true", help="Run deterministic Scene Agent room compiler without `codex` CLI")
    p.add_argument("--scene-gpu", type=int, default=None, help="Physical GPU ID for Scene Agent MuJoCo-Warp room audit")
    p.add_argument("--stage-a-refs", type=Path, default=None)
    p.add_argument("--rollout-root", type=Path, default=None, help="Optional pre-evaluated rollout dir for stage `render_mp4`")
    p.add_argument("--phase1-minutes", type=float, default=80.0)
    p.add_argument("--polish-minutes", type=float, default=30.0)
    p.add_argument("--episodes", nargs="*", default=None)
    a = p.parse_args()

    work = a.work_root.resolve()
    allowed = Path(os.environ["A3_E2E_WORK_ROOT"]).resolve()
    lo, hi = STAGES.index(a.from_stage), STAGES.index(a.to_stage)
    if lo > hi:
        p.error("The final stage precedes the first stage")
    active = STAGES[lo : hi + 1]
    building = "package_human" in active or "build_room" in active
    source = Path(os.environ.get("A3_TASKS_DIR", work / "tasks_shared"))
    tasks_dir = (a.tasks_dir or (work / "tasks_shared" if building else source)).resolve()
    rooms_dir = (a.rooms_dir or (work / "rooms")).resolve()
    refs_dir = (a.stage_a_refs or (work / "stage_a_refs")).resolve()
    clips_dir = work / "clips"
    mp4_dir = work / "dynamic_success_mp4"
    handoff_path = a.cluster_handoff.resolve() if a.cluster_handoff else (work / "cluster_handoff.json")

    writes = [work]
    if building:
        writes.append(tasks_dir)
    if "build_room" in active:
        writes.append(rooms_dir)
    if "retarget_a" in active:
        writes.append(refs_dir)
    if "reconstruct_video" in active:
        writes.append(handoff_path)
    for path in writes:
        if not path.is_relative_to(allowed):
            p.error(f"Output {path} is outside {allowed}")
    work.mkdir(parents=True, exist_ok=True)

    if "reconstruct_video" in active:
        export_script = a.upstream_code.resolve() / "scripts" / "run_cluster_and_export.py"
        cmd = [
            CARI4D_PYTHON,
            str(export_script),
            "--task-group",
            a.task_group,
            "--family",
            a.family,
            "--mass-kg",
            str(a.mass_kg),
            "--gpu",
            str(a.reconstruct_gpu),
            "--harness-root",
            str(a.harness_root.resolve()),
            "--out-handoff",
            str(handoff_path),
        ]
        if a.object_name:
            cmd += ["--object-name", a.object_name]
        if a.videos:
            cmd += ["--videos", *[str(Path(v).resolve()) for v in a.videos]]
        if a.scan_roots:
            cmd += ["--scan-roots", *[str(Path(r).resolve()) for r in a.scan_roots]]
        if a.shared_scene:
            cmd += ["--shared-scene", str(a.shared_scene.resolve())]
        if a.episodes:
            cmd += ["--episodes", *a.episodes]
        subprocess.run(cmd, cwd=str(a.upstream_code.resolve()), check=True)

    use_handoff = handoff_path if handoff_path.is_file() else None
    episodes = _resolve_episodes(a.episodes, work, tasks_dir, use_handoff) or list(ALL_EPISODES)

    def _with_cluster_env(base_env: dict[str, str]) -> dict[str, str]:
        env = dict(base_env)
        env["A3_E2E_WORK_ROOT"] = str(work)
        env["A3_TASKS_DIR"] = str(tasks_dir)
        if use_handoff:
            env["A3_CLUSTER_HANDOFF"] = str(use_handoff)
        return env

    if "package_human" in active:
        env = _with_cluster_env(human2robot_env())
        env["A3_HARNESS_ROOT"] = str(a.harness_root.resolve())
        cmd = [
            H2R_PYTHON,
            str(PIPELINE_DIR / "step0_package_human_task.py"),
            "--no-evidence",
            "--source-tasks",
            str(source),
            "--tasks-dir",
            str(tasks_dir),
        ]
        if use_handoff:
            cmd += ["--cluster-handoff", str(use_handoff)]
        if a.episodes:
            cmd += ["--episodes", *episodes]
        subprocess.run(cmd, env=env, cwd=str(REPO_ROOT), check=True)
        episodes = _resolve_episodes(a.episodes, work, tasks_dir, use_handoff)

    if "build_room" in active:
        env = _with_cluster_env(human2robot_env())
        scene_gpu = a.scene_gpu if a.scene_gpu is not None else allowed_gpu_ids()[0]
        cmd = [
            H2R_PYTHON,
            str(PIPELINE_DIR / "step0b_build_room_scene_agent.py"),
            "--tasks-dir",
            str(tasks_dir),
            "--rooms-out",
            str(rooms_dir),
            "--gpu-id",
            str(scene_gpu),
            "--episodes",
            *episodes,
        ]
        if a.rebuild_rooms:
            cmd.append("--rebuild")
        if a.no_codex:
            cmd.append("--no-codex")
        subprocess.run(cmd, env=env, cwd=str(REPO_ROOT), check=True)

    if "retarget_a" in active:
        env = _with_cluster_env(human2robot_env())
        subprocess.run(
            [
                H2R_PYTHON,
                str(PIPELINE_DIR / "step1_retarget_stage_a.py"),
                "--out-root",
                str(refs_dir),
                "--objwm-out",
                str(work / "objwm_raw"),
                "--episodes",
                *episodes,
            ],
            env=env,
            cwd=str(REPO_ROOT),
            check=True,
        )

    if "prepare_b" in active:
        env = _with_cluster_env(supermimic_env(work / "runs"))
        subprocess.run(
            [
                SM_PYTHON,
                str(PIPELINE_DIR / "step2_prepare_and_gate_stage_b.py"),
                "--work-root",
                str(work),
                "--stage-a-refs",
                str(refs_dir),
                "--tasks-dir",
                str(tasks_dir),
                "--episodes",
                *episodes,
            ],
            env=env,
            cwd=str(REPO_ROOT),
            check=True,
        )

    if "train_b" in active:
        env = _with_cluster_env(supermimic_env(work / "runs"))
        subprocess.run(
            [
                SM_PYTHON,
                str(PIPELINE_DIR / "step3_train_and_select_v51.py"),
                "--work-root",
                str(work),
                "--phase1-minutes",
                str(a.phase1_minutes),
                "--polish-minutes",
                str(a.polish_minutes),
            ],
            env=env,
            cwd=str(REPO_ROOT),
            check=True,
        )

    if "render_mp4" in active:
        env = _with_cluster_env(supermimic_env(work / "runs"))
        cmd = [
            SM_PYTHON,
            str(PIPELINE_DIR / "step4_export_dynamic_success_mp4.py"),
            "--clips-dir",
            str(clips_dir),
            "--runs-dir",
            str(work / "runs"),
            "--out-dir",
            str(mp4_dir),
            "--episodes",
            *episodes,
        ]
        if a.rollout_root is not None:
            cmd.extend(["--rollout-root", str(a.rollout_root)])
        subprocess.run(cmd, env=env, cwd=str(REPO_ROOT), check=True)


if __name__ == "__main__":
    main()
