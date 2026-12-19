# Main Preparation (Once per Video Cluster)

The main-preparation session builds shared batch prerequisites and per-video `handoff` packages, then generates per-video prompts (`docs/VIDEO_TASK.md`). It covers: perception workers (Human3R, SAM3, DA3, MoGe) and mask review, shared indoor environment + per-video camera registration, object mesh asset + shared metric scale, and scene-scaled MoGe depth + FoundationPose seeds. Reuse completed stages whenever available.

## Command Conventions

Let `M` denote the batch's `main/` directory. Run short commands via `M/run.sh` and long/background jobs via `M/job.sh` (`docs/BATCH.md`). Main-prep GPU workers self-schedule across batch GPUs; do not set `CUDA_VISIBLE_DEVICES` manually. Store workflow state in `M/workflow` and requests/answers/logs under `M`.

```bash
M/run.sh python -B -m obj_retarget.batch doctor BATCH
M/run.sh python -B -m obj_retarget.workflow --root M/workflow status
```

## Steps

### 1. Perception Workers & SAM3 Mask Review (`docs/BATCH_ENVIRONMENT_COLDSTART.txt` §1)

```bash
M/run.sh python -B -m obj_retarget.batch_environment scan VIDEO_DIR M/scan_v001
M/job.sh start precompute_v001 -- python -B -m obj_retarget.batch_environment precompute M/prepare_v001.json M/precomputed_v001
M/run.sh python -B -m obj_retarget.batch_environment mask-review M/precomputed_v001/paths.json M/mask_answers_v001.json M/masks_v001
```

Pass `reuse_paths` to reuse existing precomputed outputs (and `fixed` when re-running a batch with frozen model outputs). Inspect each video's SAM3 board and full-clip `object.timeline` (orange: tracked object, white outline: text detection, blue: human). If tracking drifts or drops, provide `sam3_anchors` boxes on clear frames and re-run SAM3 only before marking `keep`.

### 2. Shared Environment & Per-Video Camera Registration (`docs/BATCH_ENVIRONMENT_COLDSTART.txt` §2+)

Videos filmed in the same room share one physical environment (floor, walls, cabinets, tables) while each clip gets its own camera-to-scene scale and rigid transform (and refined focal length). Default focal length uses the geometric mean of DA3 and MoGe estimates (`focal` in `prepare`) to prevent DA3 focal bias from distorting person/object/floor sizes.

### 3. Main Workflow: Observations, Human Registration & FP Seeds

```bash
M/run.sh python -B -m obj_retarget.video_task prepare-config M/config_request.json M/config_v001.json
M/run.sh python -B -m obj_retarget.workflow --root M/workflow create --config M/config_v001.json
M/job.sh start prepare_v001 --cpu -- python -B -m obj_retarget.workflow --root M/workflow prepare
```

`config_request.json` contains `{"precompute_paths": "<reviewed paths.json>", "config": {...}}` (see `configs/independent_video.example.json`). `prepare` pauses at interactive checkpoints (`status` -> `waiting`):
- `source_overview`: Inspect representative frames, identify the manipulated object, and record via `provide`.
- `mask_review`: Auto-completed from reviewed `paths.json`.
- `asset`: Auto-completed when `shared_object_scale` is supplied; otherwise proceed to Steps 4–5.

### 4. Object Asset Fitting (Skip if Asset Already Exists)

**Default (same-scene multi-video cluster)**: Use automated proportion/scale correction (`docs/ASSET_FIT.md` -> `correct`), which simultaneously produces shared metric scale:

```bash
M/run.sh python -B -m obj_retarget.asset_fit init TASK.json M/asset/fit
M/job.sh start asset_correct -- python -B -m obj_retarget.asset_fit correct M/asset/fit SCENE.json [--plan PLAN]
M/run.sh python -B -m obj_retarget.asset_fit colors <calibration.json> M/asset/fit/colors_v001 --accept
M/run.sh python -B -m obj_retarget.asset_fit publish M/asset/fit <acceptance.json> M/asset/asset_v001 --shared-scale --colors <colors_acceptance.json>
M/run.sh python -B -m obj_retarget.asset_fit export-scale M/asset/asset_v001 SCENE.json M/asset/shared_scale
M/run.sh python -B -m obj_retarget.asset_fit audit M/asset/asset_v001 M/asset/audit --no-stability
```

Visually verify `decisions.jpg`, `shape.jpg`, and `poses_*.jpg`, then wire `shared_scale.json` via `workflow set-scale` (Step 5). When multi-part calibration or non-shared scenes are needed, follow the staged `init -> survey -> poses -> plan -> scene-fit/calibrate -> colors -> publish -> audit` flow in `docs/ASSET_FIT.md` (with multi-view generation in `docs/ASSET_RECONSTRUCTION.md`), always reserving 2–3 holdout clips.

**Non-rigid strap handles**: If the object has a flexible strap/loop handle that bends when lifted, register it by material label after publishing:

```bash
M/run.sh python -B -m obj_retarget.asset_parts define ASSET_DIR M/parts_spec.json ASSET_DIR/parts
```

Verify the strap centerline (red) and attachment endpoints (green) in `ASSET_DIR/parts/board.jpg`. `humanfit` automatically reads `ASSET_DIR/parts/parts.json`.

### 5. Shared Metric Scale (`docs/SHARED_OBJECT_SCALE_COLDSTART.txt`)

Run `asset_fit scale-request` -> `shared_object_scale fit` -> `audit` -> visual review -> `export` -> `asset_fit share` -> `asset_fit audit`. Use grounded resting frames (or held frames pressing against a known floor/wall/cabinet with human mask as occluder). Clips with zero grounded frames can be marked `registered_only` (inheriting the cluster's metric scale via camera registration with an explicit limitation note).

Attach the exported scale and resume preparation:

```bash
M/run.sh python -B -m obj_retarget.workflow --root M/workflow set-scale --scale <shared_scale.json>
M/job.sh start prepare_v002 --cpu -- python -B -m obj_retarget.workflow --root M/workflow prepare
```

### 6. Scene-Scaled MoGe Depth & Seed Boards

Observations default to scene-scaled MoGe depth (aligned per frame to floor/walls; DA3 is retained in `observations_da3.npz` for reference). Collect handoffs and run depth/seed verification:

```bash
M/run.sh python -B -m obj_retarget.batch collect BATCH --workflow M/workflow --asset <scaled_asset_dir>
M/job.sh start depth_v001 --cpu -- python -B -m obj_retarget.batch depth BATCH
```

Inspect two boards per video:
1. `depth_scales.jpg`: Confirm object, human, and floor align cleanly in the MoGe column with minimal interpolated outliers (`foreground_dropped` removes isolated single-frame depth spikes).
2. `M/depth/<id>/seed_board/board.jpg`: Check start/mid/end/init frames for tracking loss, wrong target, gross scale errors, or flipped object orientation. Fix systemic asset/seed issues during main prep; leave isolated frame errors to per-video sessions.

Record all judgments in `M/report.md` (never inject main-prep visual conclusions into per-video handoffs or prompts).

### 7. Per-Video Prompts

Step 6 automatically writes `BATCH/prompts/<id>.md` and `BATCH/prompts/LAUNCH.md`. Re-run `batch prompts BATCH` after editing `batch.json`.

## Operating Principles

- Ground every conclusion in actually viewed images with SHA-256 bindings.
- Keep custom local plugins (`VisualCorrection` subclasses) under `M/extensions/`.
- Never edit repository code during execution; log gaps with `batch issue`.
- Never loosen tolerances or hide fixable issues as limitations; preserve failed attempts as evidence.
