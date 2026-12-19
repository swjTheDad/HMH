"""Native A3 hands -> source-initialized shared body/gait trajectory."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

from human2robot.data.transforms import resample_qpos
from tasks.shared_trajectory.audit import measure
from tasks.shared_trajectory.footsteps import anchors_from_motion
from tasks.shared_trajectory.geometry import project_initial_joint_velocity
from tasks.shared_trajectory.initial_pose import initialize_poses
from tasks.shared_trajectory.optimizer import ConstrainedTrajectory, Settings

from .assets import save
from .scene import assemble, prepare_backend


def run(
    source,
    hands,
    output,
    iterations=65,
    workers=4,
    continuation=None,
    resample_from=None,
    updated_hands=False,
    initial_from=None,
    *,
    wrist_position_tolerance=0.0005,
    wrist_axis_tolerance=0.001,
    exact_restoration_start=None,
    second_order_corrections=2,
    init_iterations=12,
):
    if sum(x is not None for x in (continuation, resample_from, initial_from)) > 1:
        raise ValueError("Select one continuation mode")
    if updated_hands and not continuation:
        raise ValueError("Updated-hand restoration must continue the same body module")
    task = assemble(source, hands, output)
    default_exact_start = 0 if continuation or resample_from else 35
    settings = Settings(
        iterations=iterations,
        evaluation_workers=workers,
        exact_restoration_start=default_exact_start if exact_restoration_start is None else exact_restoration_start,
        second_order_corrections=second_order_corrections,
        init_iterations=init_iterations,
        wrist_position_tolerance=wrist_position_tolerance,
        wrist_axis_tolerance=wrist_axis_tolerance,
        restoration_penalty=10000.0 if continuation or resample_from else 100.0,
    )
    save(output / "settings.json", settings.__dict__)
    save(
        output / "lineage.json",
        {
            "source_task": str(source),
            "hands": str(hands),
            "hands_sha256": hashlib.sha256(hands.read_bytes()).hexdigest(),
            "body_initialization": "native model + source human; no previous robot body",
            "task_specific_numeric_overrides": False,
            "method": "shared constrained whole-clip body and gait optimization",
            "visual_feedback_in_solver": False,
            "continuation": str(continuation) if continuation else None,
            "resample_from": str(resample_from) if resample_from else None,
            "updated_hands": updated_hands,
            "initial_from": str(initial_from) if initial_from else None,
            "method_source_sha256": {
                str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                for directory in (Path(__file__).parent, Path(__file__).parent.parent / "shared_trajectory")
                for p in directory.glob("*.py")
            },
        },
    )
    backend, provider, targets, raw = prepare_backend(task, output / "backend")
    opt = ConstrainedTrajectory(backend, provider, raw, targets, settings)
    fixed = sorted(
        set(range(provider.policy.model.nq)) - {b + k for _, b, n, _, _, _ in provider.maps for k in range(n)}
    )
    for stage in ("source_initial", "initial", "gait"):
        (output / stage).mkdir()

    def motion(path, poses):
        combined = np.stack([provider.compose(q, i) for i, q in enumerate(poses)])
        np.testing.assert_array_equal(combined[:, fixed], provider.arrays["qpos"][:, fixed])
        np.savez_compressed(
            path,
            qpos=combined,
            body_qpos=poses,
            frames=targets.frames,
            fps=targets.fps,
            **{k: v for k, v in provider.arrays.items() if k.startswith("mocap_")},
        )

    motion(output / "source_initial/candidate.npz", opt.initial)
    save(output / "status.json", {"status": "initializing_full_body"})
    state = None
    if continuation or initial_from:
        import json

        parent = continuation or initial_from
        old = json.loads((parent / "lineage.json").read_text())
        if (
            old["hands_sha256"] != hashlib.sha256(hands.read_bytes()).hexdigest() and not updated_hands
        ) or Path(old["source_task"]).resolve() != source.resolve():
            raise ValueError("Continuation must use the same human/object/native hand input")
        if updated_hands:
            hand_lineage = json.loads((hands.parent / "lineage.json").read_text())
            if Path(hand_lineage["task"]).resolve() != source.resolve():
                raise ValueError("Updated hands must originate from the same canonical task")
        poses = np.load(parent / "initial/candidate.npz")["body_qpos"]
        anchors = np.load(parent / "initial/anchors.npy")
        if continuation:
            partial = dict(np.load(continuation / "gait/partial.npz"))
            anchors = anchors_from_motion(opt, partial["body_qpos"])
            state = partial["body_qpos"], anchors.copy(), []
        reports = [
            {
                "parent": str(parent),
                "purpose": "Resume the same completed source initialization"
                if initial_from
                else "Restore native physical constraints in the same source-driven module",
            }
        ]
    elif resample_from:
        import json

        evidence = json.loads((source.parent / "lineage.json").read_text())
        old = json.loads((resample_from / "lineage.json").read_text())
        if Path(evidence["source_task"]).resolve() != Path(old["source_task"]).resolve():
            raise ValueError("Dense polish must continue the same canonical human task")
        old_input = np.load(resample_from / "initial/candidate.npz")
        partial = np.load(resample_from / "gait/partial.npz")
        old_times = np.arange(len(partial["body_qpos"])) / float(old_input["fps"])
        times = np.arange(len(targets.frames)) / targets.fps
        poses = resample_qpos(backend.model, partial["body_qpos"], old_times, times)
        anchors = anchors_from_motion(opt, poses)
        state = poses.copy(), anchors.copy(), []
        reports = [
            {
                "resample_from": str(resample_from),
                "purpose": "Joint native body/contact/temporal polish at final reference sample times",
            }
        ]
    else:
        poses, anchors, reports = initialize_poses(opt, iterations=settings.init_iterations)
    motion(output / "initial/before_velocity_projection.npz", poses)
    opt.initial = project_initial_joint_velocity(
        backend,
        poses,
        targets.fps,
        settings.joint_velocity_limit,
        root_linear_limit=settings.root_velocity_limit,
        root_angular_limit=settings.root_angular_velocity_limit,
    )
    if state is None:
        anchors = anchors_from_motion(opt, opt.initial)
    opt.anchors = anchors
    save(output / "initial/report.json", reports)
    np.save(output / "initial/anchors.npy", anchors)
    motion(output / "initial/candidate.npz", opt.initial)
    np.savez_compressed(
        output / "gait/gait_reference.npz",
        human=opt.human,
        contacts=opt.gait.contacts,
        positions=opt.gait.positions,
        segment_ids=opt.gait.segment_ids,
        confidence=opt.gait.confidence,
        yaw=opt.gait.yaw,
        frames=targets.frames,
        fps=targets.fps,
    )
    save(output / "gait/gait_reference.json", opt.gait.report)

    def checkpoint(q, anchors, history):
        pending = output / "gait/partial_next.npz"
        np.savez_compressed(pending, body_qpos=q, anchors=anchors)
        os.replace(pending, output / "gait/partial.npz")
        save(output / "gait/history.json", history)
        save(output / "status.json", {"status": "running", "iteration": len(history), "last": history[-1]})

    q, anchors, history = opt.solve(callback=checkpoint, state=state)
    motion(output / "gait/candidate.npz", q)
    np.save(output / "gait/stance_anchors.npy", anchors)
    report = measure(opt, q)
    save(output / "numerical_audit.json", report)
    save(
        output / "status.json",
        {
            "status": "numerical_passed_pending_visual_review"
            if report["body_numerical_passed"]
            else "numerical_constraints_not_met",
            "iterations": len(history),
            "body_numerical_passed": report["body_numerical_passed"],
            "fixed_targets_passed": report["fixed_targets_passed"],
            "fixed_columns_unchanged": True,
            "rl_training_started": False,
        },
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("hands", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--iterations", type=int, default=65)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--continue-from", type=Path)
    p.add_argument("--resample-from", type=Path)
    p.add_argument("--updated-hands", action="store_true")
    p.add_argument("--from-initial", type=Path)
    p.add_argument("--wrist-pos-tol", type=float, default=0.0005)
    p.add_argument("--wrist-rot-tol", type=float, default=0.001)
    p.add_argument("--exact-start", type=int, default=None)
    p.add_argument("--soc", type=int, default=2)
    p.add_argument("--init-iterations", type=int, default=12)
    a = p.parse_args()
    try:
        run(
            a.source,
            a.hands,
            a.output,
            a.iterations,
            a.workers,
            a.continue_from,
            a.resample_from,
            a.updated_hands,
            a.from_initial,
            wrist_position_tolerance=a.wrist_pos_tol,
            wrist_axis_tolerance=a.wrist_rot_tol,
            exact_restoration_start=a.exact_start,
            second_order_corrections=a.soc,
            init_iterations=a.init_iterations,
        )
    except Exception as exc:
        if a.output.exists():
            save(a.output / "status.json", {"status": "failed", "error": str(exc)})
        raise
