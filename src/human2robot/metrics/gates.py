"""Stage A acceptance gate (HANDOFF_A3_UPGRADE.md section 5, with the readings agreed on 2026-12-03).

Per-clip limits must hold on every clip. Suite limits are means over all clips, except where a
maximum is named. The hand-object penetration limit depends on whether the clip is bimanual, which
is read from the hand-contact labels, never from a clip or family name.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StageAGates:
    # Per clip, upper limits.
    env_pen_max_mm: float = 2.0  # contact tolerance; the target is 0
    lb_obj_pen_mm: float = 0.0
    self_pen_max_mm: float = 3.0
    floor_pen_max_mm: float = 2.0
    hand_gap_med_mm: float = 1.0
    hand_pen_single_hand_mm: float = 6.0
    hand_pen_bimanual_mm: float = 12.0
    slip_cm_s: float = 1.0
    slip_grounded_cm_s: float = 1.0
    foot_tilt_p95_deg: float = 1.0
    pel_roll_max_deg: float = 18.0
    leg_jerk_rms_spike: float = 1000.0
    # Per clip, strict lower limit.
    zmp_med_mm_above: float = 0.0
    holding_position_mm: float = 10.0
    holding_orientation_deg: float = 5.0
    # Suite means.
    mean_zmp_med_mm_min: float = 30.0
    mean_leg_jerk_rms_max: float = 180.0
    mean_pel_roll_max_deg: float = 12.0
    mean_tor_max_deg: float = 48.0
    # Penetrations are reported to 0.01 mm; anything that rounds to zero passes a zero limit.
    resolution_mm: float = 0.005


@dataclass(frozen=True)
class Check:
    name: str
    value: float
    limit: float
    passed: bool
    scope: str  # episode name or "suite"


def check_clip(episode: str, metrics: Mapping[str, float], gates: StageAGates = StageAGates()) -> list[Check]:
    """Evaluate the per-clip limits for one metrics dictionary from ``stage_a.evaluate``."""
    eps = gates.resolution_mm
    hand_limit = gates.hand_pen_bimanual_mm if metrics["bimanual"] else gates.hand_pen_single_hand_mm
    upper = [
        ("env_pen_max_mm", gates.env_pen_max_mm, eps),
        ("lb_obj_pen_mm", gates.lb_obj_pen_mm, eps),
        ("self_pen_max_mm", gates.self_pen_max_mm, eps),
        ("floor_pen_max_mm", gates.floor_pen_max_mm, eps),
        ("hand_gap_med_mm", gates.hand_gap_med_mm, eps),
        ("hand_pen_max_mm", hand_limit, eps),
        ("slip_cm_s", gates.slip_cm_s, 0.0),
        ("slip_grounded_cm_s", gates.slip_grounded_cm_s, 0.0),
        ("foot_tilt_p95_deg", gates.foot_tilt_p95_deg, 0.0),
        ("pel_roll_max_deg", gates.pel_roll_max_deg, 0.0),
        ("leg_jerk_rms", gates.leg_jerk_rms_spike, 0.0),
    ]
    upper.extend((k, limit, eps) for k, limit in (
        ("env_pen_exact_max_mm", gates.env_pen_max_mm), ("lb_obj_pen_exact_mm", gates.lb_obj_pen_mm),
        ("self_pen_exact_max_mm", gates.self_pen_max_mm), ("hand_pen_exact_max_mm", hand_limit),
    ) if k in metrics)
    if "foot_tilt_grounded_p95_deg" in metrics:
        upper.append(("foot_tilt_grounded_p95_deg", gates.foot_tilt_p95_deg, 0.0))
    checks = [
        Check(name, float(metrics[name]), limit, bool(metrics[name] <= limit + slack), episode)
        for name, limit, slack in upper
    ]
    checks.append(
        Check(
            "zmp_med_mm",
            float(metrics["zmp_med_mm"]),
            gates.zmp_med_mm_above,
            bool(metrics["zmp_med_mm"] > gates.zmp_med_mm_above),
            episode,
        )
    )
    return checks


def check_report(episode: str, report: Mapping, gates: StageAGates = StageAGates()) -> list[Check]:
    """Full promotion criteria for a freshly generated reference."""
    metrics = report["metrics"]
    required = ("env_pen_exact_max_mm", "lb_obj_pen_exact_mm", "self_pen_exact_max_mm",
                "hand_pen_exact_max_mm", "foot_tilt_grounded_p95_deg")
    checks = check_clip(episode, metrics, gates)
    if report.get("synthetic_lead_in_frames", 0):
        checks.extend(Check("source_" + c.name, c.value, c.limit, c.passed, c.scope)
                      for c in check_clip(episode, report["source_metrics"], gates))
    measurement_sets = [metrics]
    if report.get("synthetic_lead_in_frames", 0):
        measurement_sets.append(report["source_metrics"])
    flags = {"complete_geometry": all(k in values for values in measurement_sets for k in required),
             "solver_converged": report["solver"]["converged"] is True,
             "kinematic_scene_passed": report["validation"]["kinematic_scene_passed"] is True,
             "object_preserved": report.get("object_preserved") is True,
             "start_available": report.get("lead_in", {}).get("start_frame") is not None}
    checks.extend(Check(k, float(v), 1., v, episode) for k, v in flags.items())
    for side in ("left", "right"):
        tr = report["tracking"][side]
        for name, value, limit in (("position_mm", tr["position_error_mm"]["max"], gates.holding_position_mm),
                                   ("angle_deg", tr["rotation_error_deg_max"], gates.holding_orientation_deg)):
            checks.append(Check(f"{side}_holding_{name}", value, limit, value <= limit, episode))
    return checks


def check_suite(
    per_clip: Mapping[str, Mapping[str, float]], gates: StageAGates = StageAGates()
) -> list[Check]:
    """Evaluate every per-clip limit and the suite means. An empty suite fails."""
    checks: list[Check] = []
    for episode, metrics in per_clip.items():
        checks += check_clip(episode, metrics, gates)

    def mean(key: str) -> float:
        return float(np.mean([m[key] for m in per_clip.values()])) if per_clip else float("nan")

    for key, limit, lower in (
        ("zmp_med_mm", gates.mean_zmp_med_mm_min, True),
        ("leg_jerk_rms", gates.mean_leg_jerk_rms_max, False),
        ("pel_roll_max_deg", gates.mean_pel_roll_max_deg, False),
        ("tor_max_deg", gates.mean_tor_max_deg, False),
    ):
        value = mean(key)
        passed = bool(value >= limit) if lower else bool(value <= limit)
        checks.append(Check("mean_" + key, value, limit, passed, "suite"))
    return checks


def failures(checks: Sequence[Check]) -> list[Check]:
    return [c for c in checks if not c.passed]
