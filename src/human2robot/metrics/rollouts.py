"""Verify measured, full-length physics cohorts from the individual world records."""

from __future__ import annotations

from math import isclose, isfinite

STABILITY_THRESHOLDS = {
    "pelvis_tilt_err_p95_deg": 10.0,
    "pelvis_roll_max_deg": 18.0,
    "stance_foot_tilt_p95_deg": 8.0,
    "pelvis_pos_err_p95_m": 0.15,
    "stance_foot_slip_mean_cm_s": 12.0,
}


def verify_cohort(report: dict, *, seed: int, worlds: int = 64) -> None:
    """Check numerical integrity while retaining every posture failure as an outcome."""
    if (report.get("finite") is not True or report.get("clock_continuous") is not True
            or report.get("no_object_teleport") is not True or report.get("env_seed") != seed
            or report.get("num_envs") != worlds or report.get("protocol") != "full-clip-all-worlds-v1"):
        raise ValueError("Incomplete or incompatible physics cohort")
    writes = report["object_writes_during_episode"]
    if len(writes) != worlds or any(type(x) is not int or x != 0 for x in writes):
        raise ValueError("In-episode object writes or missing world ledger")
    steps = report["evaluated_steps"]
    rows = report["worlds"]
    if (report["start_frame"] < 0 or steps <= 0 or steps != report["clip_frames"] - report["start_frame"] - 1
            or [r["world"] for r in rows] != list(range(worlds))):
        raise ValueError("Missing world or reference transition")
    if report["stability_thresholds"] != STABILITY_THRESHOLDS:
        raise ValueError("Physics acceptance thresholds differ from the evaluation protocol")
    for row in rows:
        first = row["first_failure_step"]
        if type(first) is not int or not 0 <= first <= steps or row["success"] is not (first == steps):
            raise ValueError("World success disagrees with its first recorded failure")
        if not all(isfinite(row[key]) and row[key] >= 0 for key in STABILITY_THRESHOLDS):
            raise ValueError("Invalid physical measurement")
        stable = row["success"] and all(row[k] < limit for k, limit in STABILITY_THRESHOLDS.items())
        if row["stable_success"] is not stable:
            raise ValueError("World stability label disagrees with its measurements")
    if [row["first_failure_step"] for row in rows] != report["first_failure_step_per_env"]:
        raise ValueError("World records disagree with the failure timeline")
    for key in ("success", "stable_success"):
        if not isclose(report[key + "_rate"], sum(row[key] for row in rows) / worlds, abs_tol=1e-8):
            raise ValueError("Cohort success rate disagrees with the world records")
    for key in STABILITY_THRESHOLDS:
        mean = sum(row[key] for row in rows) / worlds
        if not isclose(mean, report["stability_metrics_all_worlds"][key], rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError("Cohort stability mean disagrees with the world records")
