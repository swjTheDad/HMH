"""Explicit visual review: generate candidates, record choices, preserve history.

This module does not call an LLM and does not claim to inspect images itself.
The assistant/user opens the rendered grids and submits a choice and a reason.
"""
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from .common import head, load_pose, observations, read_json, save_revision, sha256, write_json
from .geometry import crop_box, delta_pose
from .render import Renderer, overlay, save_image, tile
from .review_paths import review_root


def candidate_deltas(degrees, pixels, depth_fraction=None, *, rotation_frame="camera"):
    if rotation_frame not in ("camera", "object"):
        raise ValueError("rotation_frame must be camera or object")
    if not 0 < degrees <= 45 or not 0 < pixels <= 64:
        raise ValueError("Use rotation steps in (0,45] degrees and translation steps in (0,64] pixels")
    options = {"current": {}}
    if depth_fraction is not None:
        if not 0 < depth_fraction <= 0.25:
            raise ValueError("Depth fraction must be in (0,0.25]")
        options.update(nearer={"depth_fraction": -depth_fraction}, farther={"depth_fraction": depth_fraction})
        return options
    options.update(left={"dx": -pixels}, right={"dx": pixels}, up={"dy": -pixels}, down={"dy": pixels})
    for name, axis in [("roll", 0), ("pitch", 1), ("yaw", 2)]:
        for label, sign in [("plus", 1), ("minus", -1)]:
            options[f"{name}_{label}"] = dict(axis=axis, degrees=sign * degrees)
            if rotation_frame != "camera":
                options[f"{name}_{label}"]["rotation_frame"] = rotation_frame
    return options


def candidate_label(name, delta):
    """Name actual increments without ambiguous Euler names or percent rounding."""
    if "degrees" in delta:
        return f"{delta.get('rotation_frame', 'camera')} {'XYZ'[delta['axis']]} {delta['degrees']:+g} deg"
    if "depth_fraction" in delta:
        return f"{name}: camera ray {100*delta['depth_fraction']:+g}%"
    if "dx" in delta or "dy" in delta:
        return f"image dx {delta.get('dx', 0):+g} dy {delta.get('dy', 0):+g} px"
    return name


def coordinate_convention(rotation_frame):
    return dict(camera_axes="OpenCV +X image-right, +Y image-down, +Z forward away from camera",
                object_axes="Existing centered canonical mesh XYZ; see the asset axes, not anatomical left/right",
                rotation_frame=rotation_frame, rotation_pivot="Existing canonical object origin; camera translation unchanged",
                rotation_update="R_new = dR_camera @ R" if rotation_frame == "camera" else "R_new = R @ dR_object",
                translation="dx/dy move projected origin in image pixels; positive dy down",
                depth_update="t_camera_new = (1 + depth_fraction) * t_camera; positive farther, negative nearer; projected origin unchanged",
                units="Depth fraction is dimensionless; translations use the existing source gauge, not calibrated meters")


def make_bundle(c, frame, degrees=None, pixels=None, depth=False, *, rotation_frame="camera"):
    revision = head(c)
    pose = load_pose(c, revision)
    obs = observations(c)
    if not 0 <= frame < len(pose["poses_camera"]):
        raise ValueError("Frame index is outside this sequence")
    degrees = c["review"]["rotation_step_deg"] if degrees is None else degrees
    pixels = c["review"]["translation_step_px"] if pixels is None else pixels
    deltas = candidate_deltas(degrees, pixels, c["review"]["depth_step_fraction"] if depth else None,
                              rotation_frame=rotation_frame)
    root = Path(c["run_dir"])
    bundle_id = f"f{frame:06d}_{revision}_{uuid4().hex[:8]}"
    dest = review_root(c) / bundle_id
    dest.mkdir(parents=True)
    current, scale, k = pose["poses_camera"][frame], float(pose["scale"]), obs["K"][frame]
    crop = crop_box(obs["masks"][frame], current, obs["vertices"], scale, k,
                    c["image_size"], c["review"]["crop_size"])
    panels = [tile(obs["rgb"][frame], f"Original MP4 | frame {frame}", crop)]
    geometry_panels = [panels[0]]
    candidates = {}
    with Renderer(root / "mesh_centered.obj", scale, c["image_size"]) as renderer:
        (dest / "scene.xml").write_text(renderer.xml)
        for name, delta in deltas.items():
            p = delta_pose(current, k, **delta)
            alpha, _, rgb = renderer.render(p, k, color=True)
            result = overlay(obs["rgb"][frame], rgb, alpha, obs["masks"][frame], obs["people"][frame])
            label = candidate_label(name, delta)
            panels.append(tile(result, label, crop))
            geometry_panels.append(tile(rgb, label, crop))
            save_image(dest / f"{name}.png", result)
            if name == "current":
                save_image(dest / "current_mujoco.png", rgb)
            candidates[name] = dict(delta=delta, pose_camera=p.tolist())
        # Neighbors are supplied separately so the main board remains exactly 12 panels.
        offset = c["review"]["neighbor_offset"]
        ids = [max(0, frame-offset), frame, min(len(obs["rgb"])-1, frame+offset)]
        originals, overlays = [], []
        for i in ids:
            alpha, _, rgb = renderer.render(pose["poses_camera"][i], obs["K"][i], color=True)
            result = overlay(obs["rgb"][i], rgb, alpha, obs["masks"][i], obs["people"][i])
            originals.append(tile(obs["rgb"][i], f"Original frame {i}", crop))
            overlays.append(tile(result, f"Current frame {i}", crop))
        save_image(dest / "context.png", np.vstack([np.hstack(originals), np.hstack(overlays)]))
    columns = 4
    grid = np.vstack([np.hstack(panels[i:i+columns]) for i in range(0, len(panels), columns)])
    save_image(dest / "grid.png", grid)
    save_image(dest / "geometry_grid.png", np.vstack(
        [np.hstack(geometry_panels[i:i+columns]) for i in range(0, len(geometry_panels), columns)]))
    save_image(dest / "original.png", obs["rgb"][frame])
    write_json(dest / "candidates.json", dict(
        id=bundle_id, frame=frame, parent_revision=revision,
        parent_sha256=sha256(root / "poses" / f"{revision}.npz"), scale=scale,
        camera_intrinsics=k.tolist(), crop_xywh=crop, candidates=candidates,
        original_frame_sha256=read_json(root / "inputs.json")["frame_sha256"][frame],
        delta_convention=coordinate_convention(rotation_frame),
        legend="green=SAM3; orange=full object outline; object fill uses approximate SAM3 person occlusion",
        renderer="MuJoCo; original mesh; fixed per-frame intrinsic calibration",
        status="pending_visual_review"))
    print(str(dest / "grid.png"), flush=True)
    return bundle_id


def apply_choice(c, bundle, choice, reason, radius=0, reviewer="assistant_visual"):
    if not reason.strip():
        raise ValueError("A visual reason is required")
    if not 0 <= radius <= 30:
        raise ValueError("Neighborhood radius must be between 0 and 30 frames")
    root = Path(c["run_dir"])
    dest = review_root(c) / bundle
    manifest = read_json(dest / "candidates.json")
    if (dest / "decision.json").exists():
        raise ValueError("This candidate bundle already has a recorded decision")
    parent = head(c)
    if parent != manifest["parent_revision"] or sha256(root / "poses" / f"{parent}.npz") != manifest["parent_sha256"]:
        raise ValueError("Stale candidate bundle: regenerate against the current pose")
    if choice not in manifest["candidates"]:
        raise ValueError(f"Unknown choice {choice}")
    before = load_pose(c, parent)
    poses = before["poses_camera"].copy()
    frame = manifest["frame"]
    selected = np.array(manifest["candidates"][choice]["pose_camera"])
    delta_r = Rotation.from_matrix(selected[:3, :3] @ poses[frame, :3, :3].T).as_rotvec()
    delta_t = selected[:3, 3] - poses[frame, :3, 3]
    affected = []
    for i in range(max(0, frame-radius), min(len(poses), frame+radius+1)):
        weight = 1 - abs(i-frame) / (radius+1)
        poses[i, :3, :3] = Rotation.from_rotvec(delta_r * weight).as_matrix() @ poses[i, :3, :3]
        poses[i, :3, 3] += delta_t * weight
        affected.append(dict(frame=i, weight=weight))
    decision = dict(bundle=bundle, frame=frame, choice=choice, reason=reason, reviewer=reviewer,
                    radius=radius, affected_frames=affected, parent_revision=parent,
                    neighborhood_policy="triangular weights in each camera frame; inspect neighboring results")
    if choice == "current":
        revision = parent
    else:
        revision = save_revision(c, poses, before["scale"], "visual_choice", decision, expected_head=parent)
    decision["result_revision"] = revision
    write_json(dest / "decision.json", decision)
    # Immediate before/after of the center and neighborhood, using a common crop.
    obs = observations(c)
    half = max(1, (radius+1)//2)
    ids = sorted(set(int(np.clip(frame+offset, 0, len(poses)-1))
                     for offset in [-radius-1, -half, 0, half, radius+1]))
    pairs = []
    with Renderer(root / "mesh_centered.obj", float(before["scale"]), c["image_size"]) as renderer:
        for i in ids:
            row = [tile(obs["rgb"][i], f"Original f{i}", manifest["crop_xywh"])]
            for label, sequence in [("Before", before["poses_camera"]), ("After", poses)]:
                alpha, _, rgb = renderer.render(sequence[i], obs["K"][i], color=True)
                result = overlay(obs["rgb"][i], rgb, alpha, obs["masks"][i], obs["people"][i])
                row.append(tile(result, f"{label} f{i}", manifest["crop_xywh"]))
            pairs.append(np.hstack(row))
    save_image(dest / "decision_comparison.png", np.vstack(pairs))
    print(f"Recorded {choice} at frame {frame}: {parent} -> {revision}", flush=True)
    return revision


def rollback(c, target, reason):
    if not reason.strip():
        raise ValueError("A rollback reason is required")
    previous = head(c)
    pose = load_pose(c, target)
    return save_revision(c, pose["poses_camera"], pose["scale"], "rollback",
                         dict(target=target, reason=reason), expected_head=previous)
