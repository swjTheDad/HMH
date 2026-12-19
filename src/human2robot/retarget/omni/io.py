"""Portable input/output helpers for the independent retargeter."""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from .mount import (
    compose_robot_wrist_to_xhand,
)
from .types import WristTargetTrajectory


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def _record_transforms(record: dict[str, Any], side: str) -> np.ndarray:
    if side not in record or "transform" not in record[side]:
        raise ValueError(f"Wrist target record does not contain {side}.transform")
    transforms = np.asarray(record[side]["transform"], dtype=np.float64)
    if transforms.ndim != 3 or transforms.shape[1:] != (4, 4):
        raise ValueError(f"Expected {side}.transform with shape (T, 4, 4), got {transforms.shape}")
    return transforms


def load_wrist_targets(
    path: str | Path,
    *,
    target_frame: str = "auto",
    fps: float | None = None,
) -> WristTargetTrajectory:
    """Load pickle/NPZ targets and resolve the target-frame convention once."""

    path = Path(path).expanduser().resolve()
    if target_frame not in {"auto", "robot-wrist", "xhand-base"}:
        raise ValueError("target_frame must be auto, robot-wrist, or xhand-base")
    if path.suffix.lower() == ".pkl":
        record = _load_pickle(path)
        if not isinstance(record, dict):
            raise TypeError(f"Expected a dictionary in {path}, got {type(record).__name__}")
        frames = np.asarray(record.get("frames"), dtype=np.int64).reshape(-1)
        left = _record_transforms(record, "left").copy()
        right = _record_transforms(record, "right").copy()
        object_transforms = (
            None
            if record.get("object_transform") is None
            else np.asarray(record["object_transform"], dtype=np.float64).copy()
        )
        record_fps = float(record.get("fps", fps or 30.0))
        pose_format = str(record.get("pose_format", "unknown"))
        convention = str(record.get("frame_convention", "unknown"))
        metadata = {
            "format": str(record.get("format", "unknown")),
            "pose_format": pose_format,
            "frame_convention": convention,
            "sequence": str(record.get("sequence", path.stem)),
            "object_key": str(record.get("object_key", "")),
        }
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            frames = np.asarray(archive["frames"], dtype=np.int64).reshape(-1)
            left_key = "left_transform" if "left_transform" in archive else "left"
            right_key = "right_transform" if "right_transform" in archive else "right"
            left = np.asarray(archive[left_key], dtype=np.float64).copy()
            right = np.asarray(archive[right_key], dtype=np.float64).copy()
            object_transforms = (
                np.asarray(archive["object_transform"], dtype=np.float64).copy()
                if "object_transform" in archive
                else None
            )
            record_fps = (
                float(np.asarray(archive["fps"]).reshape(-1)[0]) if "fps" in archive else float(fps or 30.0)
            )
            if fps is not None and not np.isclose(record_fps, fps):
                raise ValueError("Wrist target and task sample rates differ")
            npz_xhand_marker = any(
                key in archive
                for key in (
                    "left_object_relative_transform",
                    "right_object_relative_transform",
                    "object_transform",
                )
            )
        pose_format = "npz_unspecified"
        convention = "optimized_xhand_base_npz" if npz_xhand_marker else "npz_unspecified"
        metadata = {"format": "npz", "pose_format": pose_format, "frame_convention": convention}
    else:
        raise ValueError(f"Unsupported wrist target format: {path}")

    if left.shape[0] != frames.size or right.shape[0] != frames.size:
        raise ValueError("Wrist target transform count does not match frames")
    detected_xhand = (
        "xhand" in pose_format.lower()
        or "x-hand" in pose_format.lower()
        or "xhand" in convention.lower()
        or "x-hand" in convention.lower()
    )
    source_is_xhand = target_frame == "xhand-base" or (target_frame == "auto" and detected_xhand)
    if source_is_xhand:
        # Preserve the optimized X-Hand base transform verbatim.  The solver's
        # virtual end-effector frame includes the official mount translation
        # and rotation, so there is no hybrid-frame conversion here.
        semantics = "absolute_optimized_xhand_base_se3_hard_constraint"
    else:
        left = compose_robot_wrist_to_xhand(left, "left")
        right = compose_robot_wrist_to_xhand(right, "right")
        semantics = "robot_wrist_input_composed_to_xhand_base_se3_hard_constraint"
    metadata.update(
        {
            "source_path": str(path),
            "source_sha256": sha256(path),
            "requested_target_frame": target_frame,
            "source_target_frame": "xhand-base" if source_is_xhand else "robot-wrist",
            "solver_target_frame": "xhand-base",
            "xhand_mount_adapter_applied": not bool(source_is_xhand),
            "xhand_transform_preserved_verbatim": bool(source_is_xhand),
        }
    )
    return WristTargetTrajectory(
        frames=frames,
        left=left,
        right=right,
        fps=float(fps or record_fps),
        source_semantics=semantics,
        metadata=metadata,
        object_transforms=object_transforms,
    )


def load_human_joints(path: str | Path, frames: np.ndarray) -> np.ndarray:
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() == ".pkl":
        values = _load_pickle(path)
    elif path.suffix.lower() == ".npy":
        values = np.load(path)
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            for key in (
                "global_joint_positions",
                "joint_positions",
                "human_joints",
                "joints",
            ):
                if key in archive:
                    values = np.asarray(archive[key])
                    break
            else:
                raise ValueError(
                    f"{path} has no global_joint_positions/joint_positions/human_joints/joints array"
                )
    else:
        raise ValueError(f"Unsupported human trajectory format: {path}")
    joints = np.asarray(values, dtype=np.float64)
    if joints.ndim != 3 or joints.shape[-1] != 3:
        raise ValueError(f"Expected human joints with shape (T, J, 3), got {joints.shape}")
    frames = np.asarray(frames, dtype=np.int64)
    if np.min(frames) >= 0 and np.max(frames) < joints.shape[0]:
        return joints[frames].copy()
    if joints.shape[0] == frames.size:
        return joints.copy()
    raise ValueError(
        f"Cannot align {joints.shape[0]} human frames to source frame IDs "
        f"{int(np.min(frames))}..{int(np.max(frames))}"
    )
