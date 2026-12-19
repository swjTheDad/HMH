"""Train from scratch or an explicitly chosen checkpoint; torchrun handles DDP."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

from human2robot.data.contracts import load_task, write_task
from human2robot.data.transforms import save_json
from human2robot.understanding.review import validate_review


def train(task_file, motion_file, output, *, iterations=None, num_envs=None, checkpoint=None, resume=False):
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.utils.os import dump_yaml
    from mjlab.utils.torch import configure_torch_backends

    from .config import env_cfg, rl_cfg
    from .rewards import resolve_rewards
    from .runner import InteractionOnPolicyRunner

    task = load_task(Path(task_file))
    validate_review(task)
    output = Path(output)
    if not resume and (output / "launch.json").exists():
        raise FileExistsError("Training output exists; choose a new directory or explicitly resume")
    output.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = f"cuda:{local}"
    if not torch.cuda.is_available():
        raise RuntimeError("MJLab training requires the RL environment and CUDA")
    configure_torch_backends()
    torch.cuda.set_device(local)
    cfg = env_cfg(task, motion_file, num_envs=num_envs)
    cfg.seed = task.training.seed + local
    agent = rl_cfg(task)
    agent.seed = cfg.seed
    if iterations is not None:
        agent.max_iterations = iterations
    environment = ManagerBasedRlEnv(cfg, device)
    wrapper = RslRlVecEnvWrapper(environment, clip_actions=agent.clip_actions)
    runner = InteractionOnPolicyRunner(wrapper, asdict(agent), str(output), device)
    if checkpoint:
        runner.load(str(checkpoint), load_optimizer=resume, map_location=device)
        if not resume:
            runner.current_learning_iteration = 0
    elif resume:
        raise ValueError("Resume requires an explicit checkpoint")
    if rank == 0:
        write_task(output / "task.resolved.json", task)
        terms, changes = resolve_rewards(task)
        save_json(output / "rewards.json", terms)
        save_json(output / "reward_changes.json", changes)
        dump_yaml(output / "params/env.yaml", asdict(cfg))
        dump_yaml(output / "params/agent.yaml", asdict(agent))
        save_json(
            output / "launch.json",
            {
                "pid": os.getpid(),
                "world_size": int(os.environ.get("WORLD_SIZE", 1)),
                "num_envs_per_gpu": cfg.scene.num_envs,
                "iterations": agent.max_iterations,
                "motion": str(Path(motion_file).resolve()),
                "initialization": "resume"
                if resume
                else "explicit pretrained policy"
                if checkpoint
                else "random initialization",
                "checkpoint": str(checkpoint) if checkpoint else None,
            },
        )
    try:
        runner.learn(agent.max_iterations, init_at_random_ep_len=False)
    finally:
        environment.close()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    if rank == 0:
        save_json(output / "completion.json", {"completed": True, "iterations": agent.max_iterations})
