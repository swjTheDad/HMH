"""Continuous object-local X-Hand solve and world-space trajectory export."""

import json
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from human2robot.data.transforms import pose7, save_json, sha256

from .optimize import run_optimize


def solve(output: Path, start=0, end=None, label="optimized", **overrides):
    manifest = json.loads((output / "inputs.json").read_text())
    entries = manifest["entries"][start:end]
    destination = output / label
    destination.mkdir(parents=True, exist_ok=True)
    options = {
        "task_profile": "source_contact",
        "joint_bimanual": False,
        "dense_contact_weight": 1.0,
        "dense_contact_sample_points": 128,
        "penetration_weight": 60.0,
        "penetration_margin_m": 0.0005,
        "penetration_sample_points": 384,
        "temporal_weight": 0.35,
        "inactive_retarget_alpha": 1.0,
        "wrist_rot_prior_weight": 1.0,
        "wrist_rot_temporal_weight": 10.0,
        "joint_pose_prior_weight": 0.10,
        "joint_pose_temporal_weight": 3.0,
        "palm_orient_prior_weight": 0.75,
    }
    options.update(overrides)
    previous = {"left": None, "right": None}
    records = []
    save_json(destination / "settings.json", options)
    for entry in entries:
        frame = entry["frame"]
        directory = destination / f"{frame:06d}"
        directory.mkdir(exist_ok=True)
        for name in ("object.npz", "mano_pregrasp.npz"):
            link = directory / name
            if not link.exists():
                link.symlink_to(Path(entry["work_dir"]) / name)
        before = time.monotonic()
        # Keep optimizing free/released hands too. Source per-finger weights
        # gate contact attraction; solver activation does not imply contact.
        activation = {s: 1.0 for s in previous}
        results = run_optimize(
            directory,
            left_qpos_prior=previous["left"],
            right_qpos_prior=previous["right"],
            left_activation_weight=activation["left"],
            right_activation_weight=activation["right"],
            **options,
        )
        previous = {s: results[s].qpos.astype(float) for s in previous}
        row = {
            "frame": frame,
            "seconds": time.monotonic() - before,
            "contacts": {s: results[s].contact_distance.tolist() for s in previous},
        }
        records.append(row)
        save_json(
            destination / "progress.json", {"solved": len(records), "total": len(entries), "latest": row}
        )
        print(json.dumps(row), flush=True)
    save_json(destination / "solve_report.json", records)


def solve_sequence(output: Path, **options):
    """Carry the previous solution through every frame, including release.

    Independent chunks with a short warm-up can settle into different finger
    branches. Their boundaries must not be stitched into a continuous result.
    """
    manifest = json.loads((output / "inputs.json").read_text())
    solve(output, **options)
    directories = {f: output / "optimized" / f"{f:06d}" for f in range(manifest["frames"])}
    save_json(
        output / "optimized/sequence.json",
        {"solver_order": "continuous chronological", "frames": {f: str(d) for f, d in directories.items()}},
    )
    export_sequence(output, directories)


def export_sequence(output: Path, directories: dict[int, Path]):
    """Compose the optimized local wrists into world SE(3), retaining fingers."""
    from .collision_proxy import collision_meshes_from_object
    from .geom import deepest_convex_union_penetration
    from .grasp_quality import evaluate
    from .retarget_and_optimize import LEFT_ACTIVE, RIGHT_ACTIVE

    manifest = json.loads((output / "inputs.json").read_text())
    mesh = trimesh.load(output / "object_visual.obj", force="mesh", process=False)
    collision_meshes, _ = collision_meshes_from_object(dict(np.load(output / "object.npz")))
    oq = np.asarray(manifest["object_qpos"])
    rotations = Rotation.from_quat(oq[:, [4, 5, 6, 3]]).as_matrix()
    payload = {
        "frames": np.asarray(manifest.get("frame_ids", list(range(len(oq))))),
        "fps": np.array(manifest["fps"]),
        "object_name": np.array(manifest["object_name"]),
        "object_part_name": np.array("base"),
        "sim_object_qpos": oq,
        "target_object_qpos": oq,
        "sim_chair_qpos": oq,
        "target_chair_qpos": oq,
    }
    statistics = {}
    entries = []
    for f in range(len(oq)):
        d = directories[f]
        quality = evaluate(d)
        save_json(d / "grasp_quality.json", quality)
        entries.append(
            (
                dict(np.load(d / "xhand_grasp.npz")),
                dict(np.load(d / "mano_pregrasp.npz")),
                json.loads((d / "xhand_grasp_summary.json").read_text()),
                quality,
            )
        )
    for side, order in [("left", LEFT_ACTIVE), ("right", RIGHT_ACTIVE)]:
        raw = np.stack([e[0][side + "_qpos"] for e in entries]).astype(float)
        local = np.tile(np.eye(4), (len(raw), 1, 1))
        local[:, :3, :3] = Rotation.from_rotvec(raw[:, 3:6]).as_matrix()
        local[:, :3, 3] = raw[:, :3]
        world = local.copy()
        world[:, :3, :3] = rotations @ local[:, :3, :3]
        world[:, :3, 3] = np.einsum("tij,tj->ti", rotations, local[:, :3, 3]) + oq[:, :3]
        world7 = pose7(world)
        sim = np.c_[world7, raw[:, 6:]]
        payload["sim_" + side + "_qpos"] = sim
        payload["raw_" + side + "_qpos"] = np.c_[
            world7[:, :3], Rotation.from_matrix(world[:, :3, :3]).as_rotvec(), raw[:, 6:]
        ]
        payload[side + "_object_local_raw_qpos"] = raw
        payload[side + "_hand_relative_object_pose"] = pose7(local)
        payload[side + "_active"] = np.array([int(e[0][side + "_active"]) for e in entries])
        payload[side + "_finger_joint_names"] = np.array(order)
        contacts = []
        region_error = []
        penetration = []
        palm = []
        for grasp, mano, summary, quality in entries:
            tips = grasp[side + "_tip_world"]
            contacts.append(trimesh.proximity.closest_point(mesh, tips)[1])
            region_error.append(np.linalg.norm(tips - mano[side + "_finger_contact_targets_world"], axis=1))
            penetration.append(
                deepest_convex_union_penetration(grasp[side + "_mesh_verts"], collision_meshes)[0] * 1000
            )
            palm.append(summary[side + "_palm_orient_err_deg"])
        contact = np.asarray(contacts)
        active = payload[side + "_active"].astype(bool)
        payload[side + "_contact_distance"] = contact
        payload[side + "_finger_contact_weights"] = np.stack(
            [e[1][side + "_finger_contact_weights"] for e in entries]
        )
        payload[side + "_finger_contact_targets_obj"] = np.stack(
            [e[1][side + "_finger_contact_targets_obj"] for e in entries]
        )
        payload[side + "_finger_contact_targets_world"] = (
            np.einsum("tij,tkj->tki", rotations, payload[side + "_finger_contact_targets_obj"])
            + oq[:, None, :3]
        )
        payload[side + "_contact_topology"] = (contact < 0.015) & (
            payload[side + "_finger_contact_weights"] > 0
        )
        statistics[side] = {
            "active_frames": int(active.sum()),
            "active_min_surface_distance_p95_mm": float(np.percentile(contact[active].min(1) * 1000, 95))
            if active.any()
            else None,
            "active_at_least_two_tips_within_15mm_fraction": float(
                np.mean((contact[active] < 0.015).sum(1) >= 2)
            ),
            "active_region_error_mean_mm": float(np.asarray(region_error)[active].mean() * 1000)
            if active.any()
            else None,
            "active_palm_orientation_error_p95_deg": float(np.percentile(np.asarray(palm)[active], 95))
            if active.any()
            else None,
            "full_mesh_penetration_max_mm": float(max(penetration)),
            "active_finger_range_max_rad": float(np.ptp(raw[active, 6:], axis=0).max())
            if active.any()
            else None,
            "finger_step_max_rad": float(np.max(np.abs(np.diff(raw[:, 6:], axis=0)))),
        }
    np.savez_compressed(output / "xhand_trajectory.npz", **payload)
    save_json(
        output / "validation.json",
        {
            "schema": "xhand-source-contact-review/v1",
            "frames": len(oq),
            "fps": manifest["fps"],
            "finite": all(np.isfinite(payload["sim_" + s + "_qpos"]).all().item() for s in ("left", "right")),
            "source_object_unchanged": True,
            "sides": statistics,
            "approved_for_robot_retarget": False,
            "review_status": "awaiting_visual_review",
            "input_manifest_sha256": sha256(output / "inputs.json"),
        },
    )
    print(json.dumps(statistics, indent=2), flush=True)


def optimize_task_hands(task, output):
    """Solve a prepared metric hand problem; never modify the input directory."""
    import shutil

    from human2robot.data.contracts import write_task
    from human2robot.data.transforms import matrices

    if task.inputs.hand_problem is None:
        if task.inputs.human_hands is None or task.inputs.contact_targets is None:
            raise ValueError("Provide hand_problem or human_hands plus contact_targets; see docs/INPUTS.md")
        from .prepare import prepare_problem

        prepared = Path(output).with_name(Path(output).name + "_problem")
        prepare_problem(task, task.inputs.human_hands, task.inputs.contact_targets, prepared)
        task = task.model_copy(deep=True)
        task.inputs.hand_problem = prepared
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    shutil.copytree(task.inputs.hand_problem, output, symlinks=False)
    manifest = json.loads((output / "inputs.json").read_text())
    manifest["object_name"] = task.object.name
    for e in manifest["entries"]:
        e["work_dir"] = str(output / "frames" / f"{e['frame']:06d}")
    save_json(output / "inputs.json", manifest)
    solve_sequence(output, hand_package=str(task.robot.hand_package))
    trajectory = np.load(output / "xhand_trajectory.npz")
    np.savez_compressed(
        output / "wrist_targets.npz",
        frames=trajectory["frames"],
        fps=task.fps,
        left_transform=matrices(trajectory["sim_left_qpos"][:, :7]),
        right_transform=matrices(trajectory["sim_right_qpos"][:, :7]),
        object_transform=matrices(trajectory["sim_object_qpos"]),
    )
    updated = task.model_copy(deep=True)
    updated.inputs.hand_trajectory = output / "xhand_trajectory.npz"
    updated.inputs.wrist_targets = output / "wrist_targets.npz"
    write_task(output / "task.with_hands.json", updated)
    from human2robot.visualization.hands import render_hands

    render_hands(updated, updated.inputs.hand_trajectory, output / "visualization")
    return {
        "hands": str(updated.inputs.hand_trajectory),
        "task": str(output / "task.with_hands.json"),
        "next": "Prepare evidence and review for the updated task, then run Omni.",
    }
