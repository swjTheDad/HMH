#!/usr/bin/env python3
"""Stage B.1: Package 50 Hz Stage A references, audit static-support start_frames,
and measure the common zero-residual controller in native CPU and 64 Warp worlds.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from e2e_paths import ALL_EPISODES, PIPELINE_DIR, REPO_ROOT, SM_PYTHON, read_json, supermimic_env


def run_step(script: Path, env: dict[str, str], extra_args: list[str] | None = None) -> None:
    cmd = [SM_PYTHON, str(script), *(extra_args or [])]
    subprocess.run(cmd, env=env, cwd=str(REPO_ROOT), check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-root", type=Path, default=Path(os.environ["A3_E2E_WORK_ROOT"]))
    p.add_argument("--stage-a-refs", type=Path, required=True, help="Directory containing <ep>/reference_50hz/motion_50hz.npz")
    p.add_argument("--tasks-dir", type=Path, required=True, help="Directory containing <ep>/task.json")
    p.add_argument("--episodes", nargs="*", default=ALL_EPISODES)
    p.add_argument(
        "--allow-subset",
        action="store_true",
        help="Allow running Stage B prep/gate on a passing subset of episodes before full 20-clip convergence",
    )
    a = p.parse_args()
    if not a.work_root.resolve().is_relative_to(Path(os.environ["A3_E2E_WORK_ROOT"]).resolve()):
        p.error("Work root must stay under A3_E2E_WORK_ROOT")

    gate = read_json(a.stage_a_refs / "stage_a_gate.json")
    eps_map = gate.get("episodes") or {}
    if not set(a.episodes) <= set(eps_map):
        p.error("Requested episodes are missing from stage_a_gate.json")
    if a.allow_subset:
        failed = [ep for ep in a.episodes if not eps_map[ep].get("passed")]
        if failed:
            p.error(f"Requested subset episodes failed Stage A gate: {failed}")
    elif gate.get("passed") is not True:
        p.error("Stage A suite has not passed for the requested episodes")
    a.work_root.mkdir(parents=True, exist_ok=True)
    env = supermimic_env(a.work_root / "runs")
    env["A3_E2E_WORK_ROOT"] = str(a.work_root.resolve())
    env["A3_STAGE_A_REFS"] = str(a.stage_a_refs.resolve())
    env["A3_TASKS_DIR"] = str(a.tasks_dir.resolve())
    env["A3_EPISODES_FILTER"] = ",".join(a.episodes)

    utils = PIPELINE_DIR / "stage_b_utils"
    print("[Stage B.1a] Packaging 50 Hz references with exact FP32 mimic linkage...", flush=True)
    run_step(utils / "prepare_clips.py", env)
    print("[Stage B.1b] Exporting native CPU scenes and auditing chronological static-support start_frames...", flush=True)
    run_step(utils / "export_cpu_scene.py", env)
    run_step(utils / "audit_preload.py", env, list(a.episodes))
    run_step(utils / "finalize_clips.py", env)
    print("[Stage B.1c] Running native CPU and 64-world Warp zero-residual pilot-cohort gate (seed=1)...", flush=True)
    run_step(utils / "gate_v51_preloads_cuda.py", env)


if __name__ == "__main__":
    main()
