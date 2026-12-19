"""Explicit Omni and gait stages. Omni never accepts a prior robot-body seed."""

from __future__ import annotations

import json
import time
from pathlib import Path

import mujoco
import numpy as np

from human2robot.data.transforms import diagnostic_json, save_json
from human2robot.scene.constraints import OmniSceneConstraints, load_model
from human2robot.scene.extensions import ExtendedConstraints
from human2robot.understanding.review import validate_review

from .omni import HardRetargetConfig, OmniStyleHardEndEffectorRetargeter
from .omni.io import load_human_joints, load_wrist_targets


def prepare_backend(task, scene, motion, output):
    from human2robot.extensions import load_plugins

    load_plugins(task)
    review = validate_review(task)
    model = load_model(scene)
    from human2robot.scene.builder import validate_environment_layout

    validate_environment_layout(task, model)
    regions = [
        {"id": "ground", "geoms": ["terrain"]},
        {"id": "object", "bodies": [task.object.name + "/" + task.object.body]},
    ]
    for side in ("left", "right"):
        regions.extend(
            [
                {"id": side + "_hand", "subtrees": ["robot/" + side + "_xhand_base"]},
                {"id": side + "_foot", "subtrees": ["robot/" + side + "_ankle_roll_link"]},
            ]
        )
    for env in task.environment:
        # Legacy scene imports are optional; current scenes always use entity prefixes.
        candidate = f"{env.name}/{env.name}_top" if env.kind == "table" else None
        legacy = f"table_{env.name.removeprefix('table_')}_top"
        if candidate and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, candidate) >= 0:
            regions.append({"id": env.name, "geoms": [candidate]})
        elif candidate and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, legacy) >= 0:
            regions.append({"id": env.name, "geoms": [legacy]})
        else:
            regions.append({"id": env.name, "subtrees": [env.name + "/" + env.name]})
    existing = {r["id"] for r in regions}
    for region in review.regions:
        if region["id"] in existing:
            raise ValueError("Duplicate reviewed region " + region["id"])
        regions.append(region)
        existing.add(region["id"])
    source = np.load(motion)
    config = {
        "scene": str(scene),
        "trajectory": str(motion),
        "timeline": {"frames": len(source["qpos"]), "fps": task.fps},
        "robot_root": "robot/" + task.robot.root_body,
        "robot_joint_prefix": "robot/",
        "regions": regions,
    }
    program = {
        "phases": review.phases,
        "contacts": review.contacts,
        "default_clearance_m": review.default_clearance_m,
    }
    names = {r["id"] for r in regions}
    for rule in program["contacts"]:
        if rule["a"] not in names or rule["b"] not in names:
            raise ValueError("Unknown reviewed contact region")
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "scene_policy.json", {"task": config, "program": program})
    robot = load_model(task.robot.omni_xml)
    provider = OmniSceneConstraints(config, program, robot)
    extras = task.optimization.additional_constraints + (
        review.optional_constraints if task.optimization.use_model_constraints else []
    )
    if extras:
        provider = ExtendedConstraints(provider, extras)
    from importlib.resources import files

    baseline = json.loads(files("human2robot").joinpath("configs/g1_omni_baseline.json").read_text())
    settings = {**baseline, **task.optimization.omni, "fail_on_infeasible": False}
    solver = OmniStyleHardEndEffectorRetargeter(
        robot, config=HardRetargetConfig(**settings), scene_constraints=provider
    )
    targets = load_wrist_targets(task.inputs.wrist_targets, target_frame="xhand-base", fps=task.fps)
    if not np.array_equal(targets.frames, provider.arrays["frames"]):
        raise ValueError("Wrist and scene frame IDs differ")
    human = load_human_joints(task.inputs.human_motion, targets.frames)
    return solver, provider, targets, human


def solve_omni(task, scene, motion, output):
    output = Path(output)
    if (output / "candidate.npz").exists():
        raise FileExistsError("Omni output exists; select a new run")
    solver, provider, targets, human = prepare_backend(task, scene, motion, output)
    start = time.monotonic()
    partial = []

    def completed(index, pose, diagnostics):
        partial.append(pose)
        with (output / "diagnostics.jsonl").open("a") as f:
            f.write(json.dumps(diagnostic_json(diagnostics)) + "\n")
        np.save(output / "partial_g1_qpos.npy", partial)
        save_json(
            output / "progress.json",
            {"completed": index + 1, "total": len(human), "elapsed_s": time.monotonic() - start},
        )
        if index % 10 == 0:
            print(f"Omni {index + 1}/{len(human)} elapsed={time.monotonic() - start:.1f}s", flush=True)

    result = solver.retarget(human, targets, frame_callback=completed)
    scene_q = np.stack([provider.compose(q, i) for i, q in enumerate(result.qpos)])
    np.savez_compressed(
        output / "candidate.npz",
        qpos=scene_q,
        g1_qpos=result.qpos,
        frames=result.frames,
        fps=targets.fps,
        **{k: v for k, v in provider.arrays.items() if k.startswith("mocap_")},
    )
    save_json(output / "summary.json", diagnostic_json(result.summary))
    save_json(
        output / "lineage.json",
        {
            "body_initialization": "neutral model + original Omni initialization; no previous robot seed",
            "object_and_fingers_source": str(motion),
            "kimodo": False,
            "elapsed_s": time.monotonic() - start,
        },
    )
    return output / "candidate.npz"


def refine_gait(task, scene, motion, output):
    from .gait.audit import audit_gait
    from .gait.optimizer import TemporalGaitOptimizer
    from .gait.reference import build_reference
    from .omni.interaction import HumanKeypointMap, estimate_morphology_scales, normalize_human_morphology

    output = Path(output)
    if (output / "candidate.npz").exists():
        raise FileExistsError("Gait output exists; select a new run directory")
    solver, provider, targets, raw = prepare_backend(task, scene, motion, output)
    seed = np.load(motion)["g1_qpos"]
    human = HumanKeypointMap().extract(raw)
    scales = estimate_morphology_scales(human, solver._robot_keypoints(solver.model.qpos0))
    normalized = normalize_human_morphology(
        human, scales, targets.left[:, :3, 3], targets.right[:, :3, 3], align_to_wrist_midpoint=False
    )
    aligned = normalize_human_morphology(
        human, scales, targets.left[:, :3, 3], targets.right[:, :3, 3], align_to_wrist_midpoint=True
    )
    ankles = []
    for q in seed:
        solver._forward(q)
        ankles.append(solver.data.xpos[[solver.foot_body_ids[s] for s in ("left", "right")]].copy())
    gait = build_reference(human, normalized, targets.fps, np.asarray(ankles))
    save_json(output / "gait_reference.json", gait.report)
    np.savez_compressed(
        output / "gait_reference.npz",
        human=human,
        smoothed_human=gait.human,
        contacts=gait.contacts,
        confidence=gait.confidence,
        segment_ids=gait.segment_ids,
        positions=gait.positions,
        yaw=gait.yaw,
        frames=targets.frames,
        fps=targets.fps,
    )
    opt = TemporalGaitOptimizer(solver, provider, gait.human, aligned, targets, seed, gait, targets.fps)
    if task.optimization.gait_initial:
        initial = np.load(task.optimization.gait_initial)
        opt.initial = initial["g1_qpos"]
        opt.anchors = initial["anchors"]
        if opt.initial.shape != seed.shape or opt.anchors.shape != opt.anchors_prior.shape:
            raise ValueError("Invalid gait warm start")

    def checkpoint(q, anchors, history):
        np.savez_compressed(output / "partial.npz", g1_qpos=q, anchors=anchors)
        save_json(output / "history.json", diagnostic_json(history))
        print("Gait", history[-1], flush=True)

    q, anchors, history = opt.solve(task.optimization.gait_iterations, callback=checkpoint)
    combined = np.stack([provider.compose(qi, i) for i, qi in enumerate(q)])
    fixed = sorted(
        set(range(provider.policy.model.nq)) - {b + k for _, b, n, _, _, _ in provider.maps for k in range(n)}
    )
    np.testing.assert_array_equal(combined[:, fixed], provider.arrays["qpos"][:, fixed])
    np.savez_compressed(
        output / "candidate.npz",
        qpos=combined,
        g1_qpos=q,
        frames=targets.frames,
        fps=targets.fps,
        **{k: v for k, v in provider.arrays.items() if k.startswith("mocap_")},
    )
    np.save(output / "stance_anchors.npy", anchors)
    save_json(
        output / "lineage.json",
        {
            "source_omni": str(motion),
            "numeric_initial": str(task.optimization.gait_initial)
            if task.optimization.gait_initial
            else "source Omni",
            "kimodo": False,
            "iterations": task.optimization.gait_iterations,
        },
    )
    audit_gait(opt, seed, q, anchors, output)
    return output / "candidate.npz"
