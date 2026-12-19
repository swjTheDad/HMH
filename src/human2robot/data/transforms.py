"""Explicit metric SE(3) and time operations shared by all stages."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def save_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def diagnostic_json(value):
    if isinstance(value, dict):
        return {str(k): diagnostic_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [diagnostic_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    return value


def pose7(transforms: np.ndarray) -> np.ndarray:
    """[T,4,4] object-to-world matrices -> [T, xyz + quaternion wxyz]."""
    t = np.asarray(transforms, dtype=float)
    if t.ndim != 3 or t.shape[1:] != (4, 4):
        raise ValueError("SE(3) input must have shape [T,4,4]")
    q = Rotation.from_matrix(t[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]
    return np.c_[t[:, :3, 3], q]


def matrices(poses: np.ndarray) -> np.ndarray:
    poses = np.asarray(poses, dtype=float)
    result = np.tile(np.eye(4), (len(poses), 1, 1))
    result[:, :3, :3] = Rotation.from_quat(poses[:, [4, 5, 6, 3]]).as_matrix()
    result[:, :3, 3] = poses[:, :3]
    return result


def sample_times(count: int, fps: float) -> np.ndarray:
    if count < 2 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("A motion requires at least two samples and positive fps")
    return np.arange(count, dtype=float) / fps


def resample_qpos(model, values, source_times, target_times):
    """Interpolate scalar joints linearly and every free/ball rotation with SLERP."""
    import mujoco

    q = np.asarray(values)
    source_times, target_times = np.asarray(source_times), np.asarray(target_times)
    if (
        np.any(np.diff(source_times) <= 0)
        or target_times[0] < source_times[0]
        or target_times[-1] > source_times[-1] + 1e-10
    ):
        raise ValueError("Resampling requires increasing source times and no extrapolation")
    out = np.stack([np.interp(target_times, source_times, q[:, j]) for j in range(model.nq)], axis=1)
    for j in range(model.njnt):
        kind, address = model.jnt_type[j], int(model.jnt_qposadr[j])
        if kind not in (mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_BALL):
            continue
        address += 3 if kind == mujoco.mjtJoint.mjJNT_FREE else 0
        rot = Rotation.from_quat(q[:, address : address + 4][:, [1, 2, 3, 0]])
        out[:, address : address + 4] = Slerp(source_times, rot)(target_times).as_quat()[:, [3, 0, 1, 2]]
    return out
