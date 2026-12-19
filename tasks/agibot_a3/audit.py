"""Independently remeasure a completed native A3 body candidate."""

import argparse
import json
from pathlib import Path

import numpy as np

from human2robot.data.contracts import load_task
from tasks.shared_trajectory.audit import measure
from tasks.shared_trajectory.optimizer import ConstrainedTrajectory, Settings

from .assets import save
from .scene import prepare_backend


def audit(output, motion=None, report_path=None):
    if motion is not None and report_path is None:
        raise ValueError("A checkpoint audit needs a separate report path")
    task = load_task(output / "task.json")
    backend, provider, targets, raw = prepare_backend(task, output / "backend")
    opt = ConstrainedTrajectory(
        backend, provider, raw, targets, Settings(**json.loads((output / "settings.json").read_text()))
    )
    q = np.load(motion or output / "gait/candidate.npz")["body_qpos"]
    report = measure(opt, q)
    save(report_path or output / "numerical_audit.json", report)
    if report_path is not None:
        return report
    save(
        output / "status.json",
        {
            "status": "numerical_passed_pending_visual_review"
            if report["body_numerical_passed"]
            else "numerical_constraints_not_met",
            "body_numerical_passed": report["body_numerical_passed"],
            "fixed_targets_passed": report["fixed_targets_passed"],
            "rl_training_started": False,
        },
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--motion", type=Path)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    audit(a.output, a.motion, a.report)
