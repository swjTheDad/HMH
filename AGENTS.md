# Repository Conventions (HMH)

Scope:
- Stage 0 (Human -> Meta-Human reconstruction with Sol & Neon backends) lives in `video_recon/`.
- Stage A (Meta-Human -> Humanoid kinematic & contact retargeting) lives in `src/human2robot/` and `tasks/`.
- Stage B (`SuperMimic-ObjWM` closed-loop humanoid physics & RL) lives in `supermimic/`.
- End-to-end orchestration scripts live in `pipeline/`.

## Engineering Rules

- **Import & path hygiene**: Run commands through `./bin/{py-recon,py-retarget,py-rl,py-supermimic,torchrun-supermimic}` (or `source env.sh`). Never hardcode host-specific absolute paths or commit symlinks; resolve all data, weights, and outputs from `HMH_ROOT`, `HMH_DATA_ROOT`, `HMH_WORK_ROOT`, and `HMH_EXTERNAL_ROOT`.
- **Read-only inputs**: Never modify source video datasets, downloaded checkpoints, or pinned robot vendor assets. Write all run outputs and caches under `${HMH_WORK_ROOT}`.
- **Zero per-clip / per-family hacks**: Do not add `if/else` branches, trim tables, or whitelists keyed on clip IDs, episode names, or specific object names. Derive behavior from general physical and geometric quantities; keep object mass priors centralized in `configs/visual_physics_priors.json`.
- **Single source of truth**: Maintain one typed config per solver/controller/reward, one model loader (`human2robot.scene.model_io.load_model`), and one independent gate-metric module (`human2robot.metrics`).
- **Honest evaluation & visual verification**: Never loosen acceptance gates, silently accept unconverged solves, or claim success without inspecting complete JSON metrics and rendered visual sheets (`./bin/video-sheets`).
- **Verification discipline**: Keep `pytest` passing and `./bin/ruff-check check .` clean across changes.
