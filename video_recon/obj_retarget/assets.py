"""Geometry normalization and declarative object priors; no video fitting."""
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from .common import sha256, write_json
from .geometry import tray_rotation


def prepare(source, dest, profile=None):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "asset.json").exists():
        raise FileExistsError("Asset is already prepared")
    profile = profile or {}
    if profile.get("rigid", True) is not True:
        raise ValueError("This pipeline supports one rigid object")
    mesh = trimesh.load(source, force="mesh", process=False)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError("Expected a finite triangle mesh")
    rotation = np.asarray(profile.get("source_to_canonical_rotation", np.eye(3)), dtype=float)
    if rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3)) or not np.isclose(np.linalg.det(rotation), 1):
        raise ValueError("Asset axis transform must be a proper rotation")
    mesh.vertices = np.asarray(mesh.vertices) @ rotation.T
    center = mesh.bounds.mean(axis=0).copy()
    mesh.vertices -= center
    if (mesh.extents <= 0).any():
        raise ValueError("Asset must have nonzero extent in all three dimensions")
    mesh.export(dest / "mesh_centered.obj")
    arrays = dict(vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces), mesh_center=center)
    np.savez_compressed(dest / "asset.npz", **arrays)
    write_json(dest / "asset.json", dict(source=str(Path(source).resolve()), source_sha256=sha256(source),
        profile=profile, source_to_canonical_rotation=rotation.tolist(), mesh_center=center.tolist(),
        mesh_extent=mesh.extents.tolist(), mesh_faces=len(mesh.faces),
        mesh_sha256=sha256(dest / "mesh_centered.obj"),
        convention="canonical_vertex = source_to_canonical_rotation @ source_vertex - mesh_center"))
    return arrays


def orientation_candidates(settings):
    """Legacy upright prior or explicit/general SO(3) seeds, independent of names."""
    mode = settings.get("orientation_mode", "upright")
    if mode == "upright":
        for tilt in settings["top_tilts_deg"]:
            for yaw in settings["long_axis_yaws_deg"]:
                yield tray_rotation(yaw, tilt), dict(tilt_deg=tilt, yaw_deg=yaw)
    elif mode == "explicit":
        for angles in settings["seed_euler_xyz_deg"]:
            yield Rotation.from_euler("xyz", angles, degrees=True).as_matrix(), dict(euler_xyz_deg=angles)
    elif mode == "so3":
        count = int(settings.get("orientation_samples", 64))
        if count < 1:
            raise ValueError("orientation_samples must be positive")
        yield np.eye(3), dict(sample=0)
        if count > 1:
            for i, r in enumerate(Rotation.random(count-1, random_state=0).as_matrix(), 1):
                yield r, dict(sample=i)
    else:
        raise ValueError(f"Unknown orientation mode: {mode}")


def select_scale_frame(obs, setting):
    if setting != "auto":
        i = int(setting)
        if not 0 <= i < len(obs["frame_ids"]):
            raise ValueError("Scale frame outside video")
        return i
    return int(np.argmax(obs["reliable"].sum(axis=(1, 2))))


def facing_frames(poses, profile):
    axis = profile.get("visible_front_axis")
    if axis is None:
        return None
    axis = np.asarray(axis, dtype=float)
    if axis.shape != (3,) or not np.isclose(np.linalg.norm(axis), 1):
        raise ValueError("visible_front_axis must be a unit vector")
    normals = poses[:, :3, :3] @ axis
    return np.where(np.einsum("ni,ni->n", normals, poses[:, :3, 3]) >= 0)[0].tolist()
