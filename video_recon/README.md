# HMH Stage 0: Monocular Video to Meta-Human (`video_recon` / `obj_retarget`)

Monocular videos -> shared 3D indoor environment + metric 6-DoF object trajectories + full-body SMPL-X (body, hands, and fingers). Agent sessions (**Sol** via `codex` CLI or **Neon** via `agy` CLI) drive visual inspection, decisions, and records while Python tools perform numerical fitting, rendering, and auditing. Agent operating rules live in [`AGENTS.md`](AGENTS.md).

## Pipeline Flow

```text
Batch workspace (under ${HMH_WORK_ROOT}/batches/<name>/)
 ├─ Main preparation (once per cluster)           docs/MAIN_PREP.md
 │    Perception workers: Human3R / SAM3 / DA3 / MoGe + mask review
 │    Shared environment reconstruction + per-video camera registration
 │    Object mesh asset (Hunyuan3D-2mv -> asset_fit: scale, colors, audit) + shared metric scale
 │    Workflow: observations, human registration, FP+SAM3 seeds -> per-video handoff
 │    batch collect / prompts -> per-video prompt + LAUNCH.md
 └─ Per-video reconstruction (one per clip)       docs/VIDEO_TASK.md
      semantics -> object (solve, audit loop, review) -> active -> references -> anyhand
      -> baseline -> humanfit (handseq + full-body fit, audit, boards) -> render -> delivery
```

Per-video deliverables: `result.mp4` (source overlay, side views, hand close-ups with source timestamps), `human_smplx.npz`, 6-DoF object motion NPZ (video frame & shared scene frame), `human_hands.npz`, `contact_targets.npz`, and `delivery.json` (with self-audit and explicit limitations).

## Quick Start

```bash
source ../env.sh

# Option A: Create a batch and launch Sol (codex) / Neon (agy) staged pipeline
../bin/py-recon -B -m obj_retarget.batch new my_batch \
  --videos /path/to/videos/*.mp4 --gpus 0,1,2,3
../bin/py-recon -B -m obj_retarget.batch status my_batch

# Option B: Unified Neon / Sol ordinary launcher on raw videos or handoffs
../bin/py-recon scripts/ordinary_launcher.py \
  my_case --videos /path/to/videos/*.mp4 --gpu 0
```

When main preparation is already completed, start directly from handoffs:
`batch new NAME --handoffs handoffs.json --gpus 0,1 --asset /path/to/asset_dir`.

## Package Layout

| Package | Role |
|---|---|
| `obj_retarget/batch` | Batch directory layout, prompts, `run.sh`/`job.sh` (GPU & Blender binding, background jobs), status, and issue tracking |
| `obj_retarget/batch_environment` | Batched perception inference & caching, mask review, shared scene fitting, and camera registration |
| `obj_retarget/asset_fit`, `shape_patch` | Fitting generated object meshes to video (proportions, scale, colors), publishing, auditing, and scale requests |
| `obj_retarget/shared_object_scale` | Shared metric scale fitting, auditing, review, and export |
| `obj_retarget/workflow` | Main-prep workflow (frames, observations, environment, human registration, FP+SAM3 seeds, handoffs) |
| `obj_retarget/video_task` | Per-video session stages, operations, validation, rendering, and delivery |
| `obj_retarget/object_refinement` | 6-DoF object trajectory optimization, candidate selection, auditing, previews, and export |
| `obj_retarget/active_vision` | Active bimanual visual inspection, event bisection, and high-res hand references |
| `obj_retarget/humanfit` | Full-body SMPL-X & dexterous hand sequence (`handseq`) fitting, auditing, and boards |

Runtime worker paths are parameterized in [`configs/runtime.yaml`](configs/runtime.yaml) and [`configs/workflow_runtime.json`](configs/workflow_runtime.json) using `${project_root}`, `${data_root}`, and `${external_root}`. See [`docs/INSTALL.md`](docs/INSTALL.md) for installation.

Tests: `../bin/py-recon -m pytest -q tests` (CPU unit tests; GPU-specific tests skip automatically when `nvidia-smi` is absent).

## Downstream Handoff to Humanoid Retargeting & Closed-Loop Physics

Export reconstructed clusters as a portable `cluster_handoff.json` and run downstream Stage A/B directly inside HMH:

```bash
# 1. Export portable cluster_handoff.json
../bin/py-recon scripts/run_cluster_and_export.py \
  --videos /path/to/videos/my_task/*.mp4 \
  --task-group my_task --family box --gpu 0,1,2,3 \
  --out-handoff "${HMH_WORK_ROOT}/my_task_cluster_handoff.json"

# 2. Run Stage A retargeting + Scene Agent PBR + Stage B SuperMimic-ObjWM -> MP4
../bin/py-retarget ../pipeline/run_e2e_human_to_mp4.py \
  --cluster-handoff "${HMH_WORK_ROOT}/my_task_cluster_handoff.json" \
  --work-root "${HMH_WORK_ROOT}/work_my_task" \
  --from-stage package_human --to-stage render_mp4
```
