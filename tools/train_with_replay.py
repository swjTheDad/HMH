"""Run a fresh training, then evaluate and render its final checkpoint."""

import argparse
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from human2robot.data.contracts import load_task
from human2robot.data.transforms import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--gpu-ids", type=int, nargs="+")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--iterations", type=int)
    args = parser.parse_args()
    task = load_task(args.task)
    run = args.run_dir or task.output_dir
    status_file = run / "lifecycle.json"
    if status_file.exists() or (run / "train/launch.json").exists():
        raise FileExistsError("Fresh training requires a new run directory")
    run.mkdir(parents=True, exist_ok=True)
    gpu_ids = args.gpu_ids or task.training.gpu_ids
    motion = task.output_dir / "reference/motion_50hz.npz"
    base = [sys.executable, "-m", "human2robot.cli"]
    train = [
        *base,
        "train",
        str(args.task),
        "--motion",
        str(motion),
        "--output",
        str(run / "train"),
        "--gpu-ids",
        *map(str, gpu_ids),
        "--num-envs",
        str(args.num_envs or task.training.num_envs_per_gpu),
        "--iterations",
        str(args.iterations or task.training.iterations),
    ]
    state = {"supervisor_pid": os.getpid(), "initialization": "random; no checkpoint or resume"}

    def update(stage, **extra):
        state.update(stage=stage, updated_at_utc=datetime.now(timezone.utc).isoformat(), **extra)
        save_json(status_file, state)

    try:
        update("training", train_command=train)
        subprocess.run(train, check=True)
        if not (run / "train/completion.json").is_file():
            raise RuntimeError("Trainer exited without a completion record")
        checkpoints = list((run / "train").glob("model_*.pt"))
        checkpoint = max(checkpoints, key=lambda p: int(p.stem.split("_")[-1]))
        evaluate = [
            *base,
            "evaluate",
            str(args.task),
            "--motion",
            str(motion),
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(run / "evaluation_final"),
            "--num-envs",
            "1",
        ]
        update("evaluating", checkpoint=str(checkpoint), evaluation_command=evaluate)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_ids[0]))
        with (run / "evaluation_final.log").open("w") as log:
            subprocess.run(evaluate, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        update("completed", video=str(run / "evaluation_final/policy.mp4"))
    except Exception as exc:
        update("failed", error=str(exc))
        raise


if __name__ == "__main__":
    main()
