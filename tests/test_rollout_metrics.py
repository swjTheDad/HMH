import pytest

from human2robot.metrics.rollouts import STABILITY_THRESHOLDS, verify_cohort


def measured_pair():
    rows = [
        {"world": i, "first_failure_step": fail, "success": success, "stable_success": success,
         **{k: limit * scale for k, limit in STABILITY_THRESHOLDS.items()}}
        for i, (fail, success, scale) in enumerate(((1, False, 3.), (3, True, .5)))
    ]
    return {
        "protocol": "full-clip-all-worlds-v1", "finite": True, "clock_continuous": True, "no_object_teleport": True,
        "env_seed": 2, "num_envs": 2, "object_writes_during_episode": [0, 0],
        "start_frame": 2, "clip_frames": 6, "evaluated_steps": 3, "worlds": rows,
        "stability_thresholds": STABILITY_THRESHOLDS.copy(), "first_failure_step_per_env": [1, 3],
        "success_rate": .5, "stable_success_rate": .5,
        "stability_metrics_all_worlds": {k: sum(row[k] for row in rows) / 2 for k in STABILITY_THRESHOLDS},
    }


def test_completed_rollout_records_physical_failure_in_rate():
    verify_cohort(measured_pair(), seed=2, worlds=2)


@pytest.mark.parametrize(("key", "value"), (
    ("clock_continuous", False), ("object_writes_during_episode", [0, 1]), ("evaluated_steps", 2),
    ("stable_success_rate", 1.), ("first_failure_step_per_env", [3, 3]),
))
def test_rejects_incomplete_or_inflated_cohort(key, value):
    report = measured_pair()
    report[key] = value
    with pytest.raises(ValueError):
        verify_cohort(report, seed=2, worlds=2)


def test_rejects_nonfinite_or_unstable_success_in_individual_world():
    report = measured_pair()
    for value in (float("nan"), 20.):
        report["worlds"][1]["pelvis_tilt_err_p95_deg"] = value
        with pytest.raises(ValueError):
            verify_cohort(report, seed=2, worlds=2)
