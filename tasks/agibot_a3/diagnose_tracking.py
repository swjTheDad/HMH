"""Measure source/body disagreement without moving or rescaling the displayed human."""

import argparse
from pathlib import Path

import numpy as np

from human2robot.data.contracts import load_task
from human2robot.retarget.omni.interaction import KEYPOINT_NAMES, HumanKeypointMap

from .assets import save
from .scene import prepare_backend


def diagnose(body, motion, output):
    task = load_task(body / "task.json")
    backend, _, targets, raw = prepare_backend(task, output / "backend")
    human = HumanKeypointMap().extract(raw)
    records, series = {}, {}
    for label, path in (
        ("source_initial", body / "source_initial/candidate.npz"),
        ("body_initial", body / "initial/candidate.npz"),
        ("final", motion),
    ):
        q = np.load(path)["body_qpos"]
        points = np.stack([backend._robot_keypoints(pose) for pose in q])
        delta = points - human
        metrics = {}
        for k, name in enumerate(KEYPOINT_NAMES):
            for axes, suffix in (([0, 1], "xy"), ([2], "z"), ([0, 1, 2], "xyz")):
                error = np.linalg.norm(delta[:, k, axes], axis=1)
                metrics[name + "_" + suffix] = {
                    "mean_m": float(error.mean()),
                    "max_m": float(error.max()),
                    "worst_frame": int(error.argmax()),
                }
        for side in ("left", "right"):
            for segment, a, b in (
                ("thigh", "hip", "knee"),
                ("shin", "knee", "ankle"),
                ("upper_arm", "shoulder", "elbow"),
                ("forearm", "elbow", "wrist"),
            ):
                i, j = [KEYPOINT_NAMES.index(side + "_" + n) for n in (a, b)]
                x, y = points[:, j] - points[:, i], human[:, j] - human[:, i]
                angle = np.rad2deg(
                    np.arccos(
                        np.clip(
                            np.sum(x * y, axis=1) / np.linalg.norm(x, axis=1) / np.linalg.norm(y, axis=1),
                            -1,
                            1,
                        )
                    )
                )
                metrics[side + "_" + segment + "_angle"] = {
                    "mean_deg": float(angle.mean()),
                    "max_deg": float(angle.max()),
                }
        records[label] = metrics
        series[label + "_points"] = points
    wrist_offsets = {}
    for side in ("left", "right"):
        distance = np.linalg.norm(
            getattr(targets, side)[:, :3, 3] - human[:, KEYPOINT_NAMES.index(side + "_wrist")], axis=1
        )
        wrist_offsets[side] = {"mean_m": float(distance.mean()), "max_m": float(distance.max())}
    save(output / "tracking.json", {"stages": records, "native_wrist_to_human_wrist": wrist_offsets})
    np.savez_compressed(
        output / "tracking.npz", human=human, frames=targets.frames, fps=targets.fps, **series
    )
    print(records["final"]["pelvis_xy"], wrist_offsets, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("body", type=Path)
    p.add_argument("motion", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    diagnose(a.body, a.motion, a.output)
