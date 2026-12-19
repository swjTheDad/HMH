"""Stage orchestration: no hidden model calls, prior trajectories, or training."""

from pathlib import Path

from human2robot.data.contracts import write_task


def source_scene(task):
    if bool(task.inputs.source_scene) != bool(task.inputs.source_scene_motion):
        raise ValueError("source_scene and source_scene_motion must be supplied together")
    if task.inputs.source_scene:
        return task.inputs.source_scene, task.inputs.source_scene_motion
    from .scene.builder import initialize_motion

    folder = task.output_dir / "scene"
    if not (folder / "scene.mjb").is_file():
        initialize_motion(task, folder)
    else:
        import json

        from human2robot.understanding.review import signature

        saved = folder / "stage.json"
        if not saved.is_file() or json.loads(saved.read_text()).get("task_signature") != signature(task):
            raise ValueError("Prepared scene belongs to another task revision; use a new output directory")
    return folder / "scene.mjb", folder / "scene_motion.npz"


def run_stage(task, stage, *, output=None, motion=None, scene=None, repair=True):
    from .physics.reference import export_reference
    from .retarget.pipeline import refine_gait, solve_omni
    from .understanding.review import validate_review
    from .visualization.render import render_motion

    if stage == "run" and output is not None:
        raise ValueError("Full runs use task.output_dir; --output selects one stage output only")
    validate_review(task)
    if task.inputs.hand_trajectory is None or task.inputs.wrist_targets is None:
        raise ValueError("Run hands first and use its task.with_hands.json artifact")
    base_scene, base_motion = source_scene(task)
    scene = scene or base_scene
    task.output_dir.mkdir(parents=True, exist_ok=True)
    write_task(task.output_dir / "task.resolved.json", task)
    if stage in ("omni", "run"):
        folder = Path(output) if output and stage == "omni" else task.output_dir / "omni"
        candidate = solve_omni(task, scene, motion or base_motion, folder)
        render_motion(scene, candidate, folder / "robot.mp4", title=task.name + " Omni")
        if stage == "omni":
            return str(candidate)
    if stage in ("gait", "run"):
        folder = Path(output) if output and stage == "gait" else task.output_dir / "gait"
        candidate = refine_gait(task, scene, motion or task.output_dir / "omni/candidate.npz", folder)
        render_motion(scene, candidate, folder / "robot.mp4", title=task.name + " gait")
        if stage == "gait":
            return str(candidate)
    if stage in ("reference", "run"):
        folder = Path(output) if output else task.output_dir / "reference"
        reference = export_reference(
            task,
            scene,
            motion or task.output_dir / "gait/candidate.npz",
            folder,
            repair=repair and task.optimization.hand_repair,
            **task.optimization.hand_repair_settings,
        )
        render_motion(
            folder / "scene.mjb",
            folder / "robot_reference.npz",
            folder / "robot.mp4",
            title=task.name + " physical reference",
        )
        from .visualization.details import render_details

        render_details(task, folder / "scene.mjb", folder / "robot_reference.npz", folder / "details")
        from .visualization.report import build_report

        build_report(task, task.output_dir)
        return str(reference)
