"""Run Stage A V3 whole-body retargeting across all 20 clips in parallel and emit suite gate report."""

from __future__ import annotations

import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from human2robot.metrics.gates import check_suite, failures
from tasks.agibot_a3.trajopt_adapter import retarget_episode

ALL_20 = [
    "c1_01", "c1_02", "c1_03", "c1_04", "c1_05", "c1_06", "c1_07", "c1_08",
    "t2_01", "t2_02", "t2_03", "t2_04", "t2_05", "t2_06",
    "t3_01", "t3_02", "t3_03", "t3_04", "t3_05", "t3_06",
]
REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = Path(os.environ.get("HMH_WORK_ROOT", os.environ.get("A3_E2E_WORK_ROOT", str(REPO_ROOT / "work"))))
SRC_BASE = Path(os.environ.get("HMH_STAGE_A_SRC", str(WORK_ROOT / "stage_a_inputs")))
OUT_BASE = Path(os.environ.get("HMH_STAGE_A_OUT", str(WORK_ROOT / "stage_a_v3_all20")))


def run_one(ep: str):
    t0 = time.perf_counter()
    out = OUT_BASE / ep
    if out.exists():
        shutil.rmtree(out)
    src_task = SRC_BASE / ep / "input_50hz" / "task.json"
    hands = SRC_BASE / ep / "hands_50hz" / "hand_trajectory.npz"
    rep = retarget_episode(src_task, hands, out, log=lambda _: None)
    return ep, rep, time.perf_counter() - t0


def main():
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    workers = int(os.environ.get("STAGE_A_WORKERS", "20"))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(run_one, ALL_20))

    per_clip_metrics = {}
    per_clip_src = {}
    summary = {"episodes": {}, "wall_seconds": round(time.perf_counter() - t_all, 1)}

    print(f"\n================ STAGE A V3 ALL-20 SUITE ({summary['wall_seconds']:.1f}s wall) ================")
    print(f"{'clip':6s} {'conv':4s} {'scn':3s} {'it':2s} {'zmpM':6s} {'zMin':6s} {'comV':4s} {'slip':4s} {'roll':4s} {'tor':4s} {'legJ':4s} {'env':3s} {'slf':3s} {'hEx':4s} {'hipY':4s} {'endV':4s} {'sec':4s} {'exact_ok'}")
    exact_pass_cnt = 0
    for ep, rep, dt in results:
        m = rep["metrics"]
        v3 = rep.get("v3_diagnostics", {})
        per_clip_metrics[ep] = m
        per_clip_src[ep] = rep["source_metrics"]
        nit = len(rep["solver"]["projection"]) - 1
        scn = bool(rep["validation"]["kinematic_scene_passed"])
        conv = bool(rep["solver"]["converged"])
        # Check all exact physics + tracking + scene gates (excluding libccd EPA artifact & pre-preload start_available)
        exact_fails = [
            f for f in rep["failed_checks"]
            if f not in ("hand_pen_max_mm", "source_hand_pen_max_mm", "start_available")
        ]
        if not exact_fails:
            exact_pass_cnt += 1
        summary["episodes"][ep] = {
            "passed_strict": rep["passed"],
            "exact_fails": exact_fails,
            "failed_checks": rep["failed_checks"],
            "converged": conv,
            "kinematic_scene_passed": scn,
            "proj_iters": nit,
            "frames": rep["frames"],
            "prefix": rep["synthetic_lead_in_frames"],
            "suffix": rep["synthetic_settle_frames"],
            "v3_diagnostics": v3,
            "metrics": m,
            "seconds": rep["seconds"],
        }
        print(
            f"{ep:6s} {'Y' if conv else 'N':4s} {'Y' if scn else 'N':3s} {nit:2d} "
            f"{m['zmp_med_mm']:+6.1f} {m['zmp_min_mm']:+6.1f} {m['com_viol_pct']:4.1f} "
            f"{m['slip_grounded_cm_s']:4.2f} {m['pel_roll_max_deg']:4.1f} {m['tor_max_deg']:4.1f} {m['leg_jerk_rms']:4.0f} "
            f"{m['env_pen_exact_max_mm']:3.1f} {m['self_pen_exact_max_mm']:3.1f} {m['hand_pen_exact_max_mm']:4.1f} "
            f"{v3.get('hip_yaw_max_deg', 0):4.1f} {v3.get('end_vel_body_max_rad_s', 0):4.2f} {dt:4.0f} "
            f"{'PASS' if not exact_fails else exact_fails}"
        )

    suite_checks = [c for c in check_suite(per_clip_metrics) if c.scope == "suite"]
    print("\nSuite Means:")
    for c in suite_checks:
        print(f"  [{'PASS' if c.passed else 'FAIL'}] {c.name}: {c.value:.2f} (limit {c.limit})")
    print(f"Exact-physics + scene + tracking passes: {exact_pass_cnt}/20")
    summary["suite_checks"] = [c.__dict__ for c in suite_checks]
    summary["exact_pass_count"] = exact_pass_cnt
    (OUT_BASE / "stage_a_v3_all20_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
