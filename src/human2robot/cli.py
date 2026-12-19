"""Stable command-line entry points; optimization and RL run in separate envs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

from human2robot.data.contracts import load_task
from human2robot.data.transforms import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "doctor",
            "prepare",
            "review-check",
            "hands",
            "scene",
            "omni",
            "gait",
            "reference",
            "run",
            "render",
            "rewards",
            "validate",
            "train",
            "evaluate",
            "report",
            "curves",
        ],
    )
    parser.add_argument("task", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--motion", type=Path)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--gpu-ids", type=int, nargs="+")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--no-repair", action="store_true")
    parser.add_argument("--randomized", action="store_true")
    args = parser.parse_args()
    task = load_task(args.task)
    if args.command == "doctor":
        from .doctor import doctor

        result = doctor(task)
    elif args.command == "prepare":
        from .understanding.review import prepare_prompt
        from .visualization.render import render_human

        evidence = render_human(task, task.output_dir / "evidence")
        prepare_prompt(task, evidence)
        result = {
            "next": "View digital-human evidence and write the one-time model review",
            "prompt": str(task.output_dir / "understanding_prompt.md"),
        }
    elif args.command == "review-check":
        from .understanding.review import validate_review

        result = validate_review(task).model_dump()
    elif args.command == "hands":
        from .hands.sequence import optimize_task_hands

        result = optimize_task_hands(task, args.output or task.output_dir / "hands")
    elif args.command == "scene":
        from .scene.builder import initialize_motion

        result = initialize_motion(task, args.output or task.output_dir / "scene")
    elif args.command in ("omni", "gait", "reference", "run"):
        from .pipeline import run_stage

        result = run_stage(
            task,
            args.command,
            output=args.output,
            motion=args.motion,
            scene=args.scene,
            repair=not args.no_repair,
        )
    elif args.command == "render":
        from .visualization.render import render_motion

        result = render_motion(
            args.scene or task.output_dir / "reference/scene.mjb",
            args.motion or task.output_dir / "reference/robot_reference.npz",
            args.output or task.output_dir / "reference/robot.mp4",
            title=task.name,
        )
    elif args.command == "rewards":
        from .rl.rewards import resolve_rewards

        terms, changes = resolve_rewards(task)
        result = {"terms": terms, "changes": changes}
        save_json(args.output or task.output_dir / "rewards.resolved.json", result)
    elif args.command == "validate":
        from .rl.validate import validate_reference

        result = validate_reference(
            task,
            args.motion or task.output_dir / "reference/motion_50hz.npz",
            args.output or task.output_dir / "validation",
            num_envs=args.num_envs or 8,
        )
    elif args.command == "train":
        if args.worker:
            from .rl.train import train

            result = train(
                args.task,
                args.motion or task.output_dir / "reference/motion_50hz.npz",
                args.output or task.output_dir / "train",
                iterations=args.iterations,
                num_envs=args.num_envs,
                checkpoint=args.checkpoint,
                resume=args.resume,
            )
        else:
            gpu_ids = args.gpu_ids or task.training.gpu_ids
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=",".join(map(str, gpu_ids)),
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MUJOCO_GL="egl",
            )
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={len(gpu_ids)}",
                "-m",
                "human2robot.cli",
                *sys.argv[1:],
                "--worker",
            ]
            completed = subprocess.run(command, env=env, check=False)
            raise SystemExit(completed.returncode)
    elif args.command == "curves":
        from .visualization.metrics import plot_training

        result = plot_training(
            args.log_dir or task.output_dir / "train", args.output or task.output_dir / "train/curves"
        )
    elif args.command == "evaluate":
        if args.checkpoint is None:
            parser.error("evaluate requires --checkpoint")
        from .rl.evaluate import evaluate

        output = args.output or task.output_dir / "evaluation"
        result = evaluate(
            task,
            args.motion or task.output_dir / "reference/motion_50hz.npz",
            args.checkpoint,
            output,
            num_envs=args.num_envs or 1,
            nominal=not args.randomized,
        )
        from .visualization.render import render_motion

        render_motion(
            output / "scene.mjb",
            output / "policy_motion.npz",
            output / "policy.mp4",
            title=task.name + " policy",
        )
    else:
        from .visualization.report import build_report

        result = build_report(task, args.output or task.output_dir)
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
