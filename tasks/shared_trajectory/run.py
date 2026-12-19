"""Explicit entry point: canonical task inputs -> source initialization -> SQP."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from human2robot.data.contracts import load_task, write_task
from human2robot.data.transforms import diagnostic_json
from human2robot.pipeline import source_scene
from human2robot.retarget.gait.audit import audit_gait
from human2robot.retarget.pipeline import prepare_backend
from human2robot.understanding.review import signature, validate_review

from .audit import measure
from .footsteps import anchors_from_motion
from .geometry import project_initial_joint_velocity
from .initial_pose import initialize_poses
from .optimizer import ConstrainedTrajectory, Settings


def save(path, value):
    path.write_text(json.dumps(diagnostic_json(value), ensure_ascii=False, indent=2) + "\n")


def run(source, output, iterations=None, checkpoint=None):
    original = load_task(source)
    if checkpoint is not None:
        if source.resolve() != (checkpoint / "task.json").resolve():
            raise ValueError("Continuation must use that checkpoint's task.json")
        previous_status = json.loads((checkpoint / "status.json").read_text())
        if previous_status["status"] not in (
            "numerical_constraints_not_met",
            "numerical_passed_pending_visual_review",
        ):
            raise ValueError("Continuation requires a completed shared-trajectory solve")
        if not (checkpoint / "source_initial/candidate.npz").exists():
            raise ValueError("Results predating coupled full-body initialization require a cold run")
    iterations = iterations or (30 if checkpoint is not None else 65)
    scene, scene_motion = source_scene(original)
    task = original.model_copy(deep=True)
    task.inputs.source_scene = scene
    task.inputs.source_scene_motion = scene_motion
    output.mkdir(parents=True, exist_ok=False)
    task.output_dir = output
    task.model_review = output / "model_review.json"
    task.optimization.gait_initial = None
    task.optimization.gait_iterations = iterations
    review = json.loads(original.model_review.read_text())
    review["task_signature"] = signature(task)
    review["observations"].append(
        "Unified source-driven trajectory optimization. Unchanged reviewed inputs, "
        "geometry and contact rules; body initialization comes from this human, "
        "no historical body seed. Shared independent reach95 and velocity constraints."
    )
    save(task.model_review, review)
    write_task(output / "task.json", task)
    (output / "evidence").mkdir()
    shutil.copyfile(original.output_dir / "evidence/evidence.json", output / "evidence/evidence.json")
    validate_review(task)
    settings = (
        Settings(iterations=iterations)
        if checkpoint is None
        else Settings(
            iterations=iterations,
            exact_restoration_start=0,
            restoration_penalty=10000.0,
        )
    )
    save(output / "settings.json", settings.__dict__)
    save(
        output / "lineage.json",
        {
            "source_task": str(source),
            "method": "shared_trajectory",
            "body_initialization": "model + this clip's smoothed human skeleton; no historical robot trajectory",
            "visual_feedback_in_solver": False,
            "task_specific_numeric_overrides": False,
            "settings_sha256": hashlib.sha256((output / "settings.json").read_bytes()).hexdigest(),
            "geometry_human_object_hand_inputs_unchanged": True,
            "legacy_omni_mode_not_used": True,
            "continuation": None
            if checkpoint is None
            else {
                "directory": str(checkpoint),
                "purpose": "Uniform exact-penalty feasibility refinement of this source-driven solve",
                "motion_sha256": hashlib.sha256((checkpoint / "gait/candidate.npz").read_bytes()).hexdigest(),
                "lineage_sha256": hashlib.sha256((checkpoint / "lineage.json").read_bytes()).hexdigest(),
            },
            "method_source_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")
            },
        },
    )
    backend, provider, targets, raw = prepare_backend(
        task, task.inputs.source_scene, task.inputs.source_scene_motion, output / "backend"
    )
    opt = ConstrainedTrajectory(backend, provider, raw, targets, settings)
    gait_dir = output / "gait"
    gait_dir.mkdir()
    (output / "initial").mkdir()
    (output / "source_initial").mkdir()
    fixed = sorted(
        set(range(provider.policy.model.nq)) - {b + k for _, b, n, _, _, _ in provider.maps for k in range(n)}
    )

    def motion(path, q):
        combined = np.stack([provider.compose(qi, i) for i, qi in enumerate(q)])
        np.testing.assert_array_equal(combined[:, fixed], provider.arrays["qpos"][:, fixed])
        np.savez_compressed(
            path,
            qpos=combined,
            g1_qpos=q,
            frames=targets.frames,
            fps=targets.fps,
            **{k: v for k, v in provider.arrays.items() if k.startswith("mocap_")},
        )

    motion(output / "source_initial/candidate.npz", opt.initial)
    state = None
    if checkpoint is not None:
        seed = np.load(checkpoint / "source_initial/candidate.npz")
        # Bounded IK / interior-point solves can differ at sub-microradian
        # precision between processes; compare at their numerical accuracy.
        np.testing.assert_allclose(seed["g1_qpos"], opt.initial, rtol=0, atol=1e-5)
        previous = np.load(checkpoint / "gait/candidate.npz")
        np.testing.assert_array_equal(previous["frames"], targets.frames)
        np.testing.assert_allclose(previous["fps"], targets.fps, rtol=0, atol=1e-9)
        state = previous["g1_qpos"], np.load(checkpoint / "gait/stance_anchors.npy"), []
        opt.initial = np.load(checkpoint / "initial/candidate.npz")["g1_qpos"]
    else:
        save(output / "status.json", {"status": "initializing_full_body"})
        try:
            initialized, anchors, initialization_report = initialize_poses(opt)
            motion(output / "initial/before_velocity_projection.npz", initialized)
            opt.initial = project_initial_joint_velocity(
                backend,
                initialized,
                targets.fps,
                settings.joint_velocity_limit,
                root_linear_limit=settings.root_velocity_limit,
                root_angular_limit=settings.root_angular_velocity_limit,
            )
            anchors = anchors_from_motion(opt, opt.initial)
            opt.anchors = anchors
            save(output / "initial/report.json", initialization_report)
            np.save(output / "initial/anchors.npy", anchors)
        except Exception as exc:
            save(output / "status.json", {"status": "initialization_failed", "error": str(exc)})
            raise
    motion(output / "initial/candidate.npz", opt.initial)
    save(gait_dir / "gait_reference.json", opt.gait.report)
    np.savez_compressed(
        gait_dir / "gait_reference.npz",
        human=opt.human,
        smoothed_human=opt.human,
        contacts=opt.gait.contacts,
        confidence=opt.gait.confidence,
        segment_ids=opt.gait.segment_ids,
        positions=opt.gait.positions,
        yaw=opt.gait.yaw,
        frames=targets.frames,
        fps=targets.fps,
    )

    def save_checkpoint(q, anchors, history):
        np.savez_compressed(gait_dir / "partial.npz", g1_qpos=q, anchors=anchors)
        save(gait_dir / "history.json", history)
        save(output / "status.json", {"status": "running", "iteration": len(history), "last": history[-1]})

    try:
        q, anchors, history = opt.solve(callback=save_checkpoint, state=state)
    except Exception as exc:
        save(output / "status.json", {"status": "solver_failed", "error": str(exc)})
        raise
    motion(gait_dir / "candidate.npz", q)
    np.save(gait_dir / "stance_anchors.npy", anchors)
    audit = audit_gait(opt, opt.initial, q, anchors, gait_dir)
    numerical = measure(opt, q)
    save(output / "numerical_audit.json", numerical)
    save(
        output / "status.json",
        {
            "status": "numerical_passed_pending_visual_review"
            if numerical["body_numerical_passed"]
            else "numerical_constraints_not_met",
            "iterations": len(history),
            "legacy_static_com_gate_passed": audit["kinematic_gate_passed"],
            "body_numerical_passed": numerical["body_numerical_passed"],
            "fixed_targets_passed": numerical["fixed_targets_passed"],
            "requires_hand_or_input_repair": not numerical["fixed_targets_passed"],
            "balance_model": settings.balance_model,
            "fixed_columns_unchanged": True,
        },
    )
    print(output, flush=True)
    return numerical["body_numerical_passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--continue-from", type=Path, dest="continuation")
    args = parser.parse_args()
    raise SystemExit(0 if run(args.task, args.output, args.iterations, args.continuation) else 2)
