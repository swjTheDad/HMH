"""Configuration, immutable pose revisions, and explicit coordinate metadata."""
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from . import __version__

CONVENTION = "object_to_camera; OpenCV camera +X right, +Y down, +Z forward"
UNITS = "DA3-LARGE-1.1 reconstruction units (not calibrated meters)"


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding='utf-8')
    temp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def config(path):
    c = yaml.safe_load(Path(path).read_text())
    if not Path(c["run_dir"]).is_relative_to("/data"):
        raise ValueError("Run artifacts must live under /data")
    if c["sources"]["da3_model"] != "DA3-LARGE-1.1":
        raise ValueError("V1 is configured for DA3-LARGE-1.1; explicitly adapt other camera gauges")
    if c["sources"]["da3_preprocess"] != "upper_bound_resize":
        raise ValueError("V1 requires full-frame resize; crop transforms need an explicit adapter")
    c["code_version"] = __version__
    return c


def observations(c):
    with np.load(Path(c["run_dir"]) / "observations.npz", allow_pickle=False) as z:
        result = dict(z)
    asset = Path(c["run_dir"]) / "asset.npz"
    if asset.exists():
        with np.load(asset, allow_pickle=False) as z:
            result.update(dict(z))
    return result


def head(c):
    return read_json(Path(c["run_dir"]) / "state.json")["head"]


def load_pose(c, revision=None):
    path = Path(c["run_dir"]) / "poses" / f"{revision or head(c)}.npz"
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def validate_pose(pose):
    p = pose["poses_camera"]
    if p.ndim != 3 or p.shape[1:] != (4, 4) or not np.isfinite(p).all():
        raise ValueError("Expected finite N x 4 x 4 object-to-camera transforms")
    r = p[:, :3, :3]
    if not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-5):
        raise ValueError("Rotations must be orthonormal; mesh scale stays outside the 4x4")
    if not np.allclose(np.linalg.det(r), 1, atol=1e-5):
        raise ValueError("Rotations must have determinant +1")
    if not np.allclose(p[:, 3], [0, 0, 0, 1], atol=1e-7):
        raise ValueError("Invalid homogeneous bottom row")
    if (p[:, 2, 3] <= 0).any() or not np.isfinite(float(pose["scale"])) or float(pose["scale"]) <= 0:
        raise ValueError("Positive depth and one positive global mesh scale are required")


def save_revision(c, poses, scale, kind, details, expected_head=None, fixed_outside=None):
    """Single-writer command API; never overwrite an existing pose revision."""
    root = Path(c["run_dir"])
    state_path = root / "state.json"
    state = read_json(state_path) if state_path.exists() else {"head": None, "revisions": []}
    if state["head"] != expected_head:
        raise ValueError("Head changed; regenerate candidates against the current pose")
    obs = observations(c)
    if np.asarray(poses).shape != (len(obs["frame_ids"]), 4, 4):
        raise ValueError("Pose count must exactly match the prepared frame IDs")
    bundle = dict(poses_camera=np.asarray(poses, dtype=np.float64), scale=np.array(float(scale)),
                  frame_ids=obs["frame_ids"], intrinsics=obs["K"], camera_to_world=obs["c2w"],
                  fps=obs["fps"], mesh_center=obs["mesh_center"], convention=np.array(CONVENTION),
                  units=np.array(UNITS), version=np.array(c["version"]))
    bundle["poses_world"] = obs["c2w"] @ bundle["poses_camera"]
    if fixed_outside is not None:
        if expected_head is None:raise ValueError('Exact local preservation requires a parent revision')
        parent=load_pose(c,expected_head);rows=np.asarray(fixed_outside,dtype=int)
        for key in ('scale','frame_ids','intrinsics','camera_to_world','fps','mesh_center'):
            if not np.array_equal(bundle[key],parent[key]):raise ValueError(f'Local correction changed fixed {key}')
            bundle[key]=parent[key].copy()
        if not np.array_equal(bundle['poses_camera'][rows],parent['poses_camera'][rows]):
            raise ValueError('Local correction changed camera poses outside the declared range')
        bundle['poses_world'][rows]=parent['poses_world'][rows]
    validate_pose(bundle)
    revision = f"r{len(state['revisions']):04d}"
    path = root / "poses" / f"{revision}.npz"
    path.parent.mkdir(exist_ok=True)
    with path.open("xb") as f:
        np.savez_compressed(f, **bundle)
    meta = dict(revision=revision, parent=state["head"], kind=kind, details=details,
                sha256=sha256(path))
    from .input_checks import register_written
    register_written(path, meta["sha256"])
    write_json(path.with_suffix(".json"), meta)
    state["head"] = revision
    state["revisions"].append(meta)
    write_json(state_path, state)
    return revision
