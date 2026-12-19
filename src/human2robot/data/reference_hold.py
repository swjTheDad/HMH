"""Append static reference targets without changing the source motion samples."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from human2robot.data.transforms import save_json, sha256

VELOCITY_FIELDS = {
    "joint_vel",
    "body_lin_vel_w",
    "body_ang_vel_w",
    "object_lin_vel_w",
    "object_ang_vel_w",
    "object_joint_vel",
}
POSE_FIELDS = {
    "joint_pos",
    "body_pos_w",
    "body_quat_w",
    "object_pos_w",
    "object_quat_w",
    "xhand_left_qpos",
    "xhand_right_qpos",
    "left_active",
    "right_active",
    "source_frame",
    "object_joint_pos",
    "left_contact_topology",
    "right_contact_topology",
}
METADATA_FIELDS = {"fps", "joint_names", "body_names", "object_joint_names", "phase_end_frame"}


def phase_end_frame(motion, frame_count):
    """Old references retain their phase convention; padded ones saturate earlier."""
    value = np.asarray(motion.get("phase_end_frame", frame_count - 1))
    if value.size != 1 or value.dtype.kind not in "iu":
        raise ValueError("phase_end_frame must be one integer")
    frame = int(value.reshape(-1)[0])
    if not 0 <= frame < frame_count:
        raise ValueError("phase_end_frame is outside the reference")
    return frame


def append_terminal_hold(motion, seconds=1.0):
    """Repeat the final poses/contact targets and zero only the appended velocities.

    This changes reference targets, never simulated state. The original last
    sample (including its velocity) is preserved; no braking ramp is invented.
    """
    fps_array = np.asarray(motion["fps"])
    if fps_array.size != 1:
        raise ValueError("fps must be one positive number")
    fps = float(fps_array.reshape(-1)[0])
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("fps and hold seconds must be finite and positive")
    frames = seconds * fps
    count = int(round(frames))
    if count < 1 or not np.isclose(frames, count, rtol=0, atol=1e-8):
        raise ValueError("Hold duration must be an integer number of control frames")
    original_count = len(motion["joint_pos"])
    if original_count < 2:
        raise ValueError("Reference requires at least two samples")
    end = phase_end_frame(motion, original_count)
    result = {}
    for key, value in motion.items():
        value = np.asarray(value)
        if value.dtype.kind in "fiu" and not np.isfinite(value).all():
            raise ValueError("Nonfinite reference array " + key)
        if key in METADATA_FIELDS:
            result[key] = value.copy()
        elif key in POSE_FIELDS | VELOCITY_FIELDS:
            if value.ndim == 0 or len(value) != original_count:
                raise ValueError("Reference frame count mismatch: " + key)
            tail = np.repeat(value[-1:], count, axis=0)
            if key in VELOCITY_FIELDS:
                tail.fill(0)
            result[key] = np.concatenate((value, tail), axis=0)
        else:
            raise ValueError("Unknown reference field; define its hold behavior: " + key)
    result["phase_end_frame"] = np.asarray(end, dtype=np.int64)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=1.0)
    args = parser.parse_args()
    report_path = args.output.with_suffix(".hold.json")
    if args.output.exists() or report_path.exists():
        raise FileExistsError("Choose a new reference output")
    with np.load(args.source, allow_pickle=False) as archive:
        original = dict(archive)
    result = append_terminal_hold(original, args.seconds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **result)
    n, total = len(original["joint_pos"]), len(result["joint_pos"])
    fps = float(np.asarray(result["fps"]).reshape(-1)[0])
    report = {
        "source": str(args.source.resolve()),
        "source_sha256": sha256(args.source),
        "output": str(args.output.resolve()),
        "output_sha256": sha256(args.output),
        "original_frames": n,
        "appended_frames": total - n,
        "total_frames": total,
        "fps": fps,
        "hold_seconds": (total - n) / fps,
        "duration_s": (total - 1) / fps,
        "phase_end_frame": int(result["phase_end_frame"]),
        "original_samples_unchanged": True,
        "appended_velocities_zero": True,
        "dynamics_validated": False,
        "note": "Static targets only; endpoint poses and release flags are inherited, not optimized.",
    }
    save_json(report_path, report)
    print(report)


if __name__ == "__main__":
    main()
