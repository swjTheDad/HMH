# HMH Quick Start

1. Read [`README.md`](README.md) for the three-stage **Human -> Meta-Human -> Humanoid** architecture and environment variables.
2. Source [`env.sh`](env.sh) (after setting `HMH_DATA_ROOT`, `HMH_WORK_ROOT`, and optional `HMH_SOL_MODEL` / `HMH_NEON_MODEL`) and verify imports with `./bin/check-env`.
3. Choose the stage guide that matches your task:
   - **Stage 0 (Video -> Meta-Human, Sol & Neon)**: [`video_recon/README.md`](video_recon/README.md), [`video_recon/docs/BATCH.md`](video_recon/docs/BATCH.md), [`video_recon/docs/VIDEO_TASK.md`](video_recon/docs/VIDEO_TASK.md).
   - **Stage A (Meta-Human -> Humanoid Reference)**: [`docs/INPUTS.md`](docs/INPUTS.md), [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md), [`tasks/agibot_a3/README.md`](tasks/agibot_a3/README.md).
   - **Stage B (Closed-Loop Physics / RL)**: [`supermimic/README.md`](supermimic/README.md), [`docs/REWARDS.md`](docs/REWARDS.md), [`docs/VALIDATION.md`](docs/VALIDATION.md), [`README_JOINT_V3.md`](README_JOINT_V3.md).
   - **Full End-to-End Run**: [`E2E_HUMAN2PHYSICS_README.md`](E2E_HUMAN2PHYSICS_README.md) and [`REPRODUCE_ON_NEW_SERVER.md`](REPRODUCE_ON_NEW_SERVER.md).

## Core Operating Discipline

- Never mutate original input videos, upstream datasets, or pinned robot vendor files. Write all new run artifacts under `${HMH_WORK_ROOT}`.
- Keep each stage modular and auditable through explicit on-disk contracts (`delivery.json`, `cluster_handoff.json`, `task.json`, `motion_50hz.npz`, `motion_objwm.npz`).
- Run `pytest` and `./bin/ruff-check check .` after code edits; visually inspect rendered contact sheets (`./bin/video-sheets`) and held-out rollout metrics before declaring any stage complete.
