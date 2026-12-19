# Stage 0 Agent Operating Guide (`video_recon`)

This package reconstructs monocular video clusters into a shared 3D indoor environment, per-video 6-DoF object trajectories, and full-body SMPL-X motion (body, hands, and fingers) using **Sol** (`codex` CLI) and **Neon** (`agy` CLI) agent sessions. Python tools handle numerical computation, rendering, and audits; agents perform visual inspection, decisions, and logging.

## Goal

Build a **universal** reconstruction pipeline: any in-scope monocular video enters and produces an audited scene, 6-DoF object trajectory, and digital-human track.

- **Acceptance criterion**: Contacts are physically and visually right (which part, when, push vs. grasp) and overall body + object motion is coherent. Digital human and object matter equally.
- **Explicit limitations over endless blocking**: Minor deviations that do not affect contact, support, occlusion, or approach paths are documented with concrete bounds (part, frames, evidence, failure conditions) and delivered rather than blocking indefinitely.
- **General issues only**: Missing capabilities are logged via `batch issue` describing the *general* gap—never hack per-video special cases.
- **Honest accounting**: Track quality, wall time, and token/model usage; never save time by skipping visual checks or loosening gates. Generalization is proven on unseen videos in fresh sessions.

## Object Scope

- Each video reconstructs a **single loosely rigid object** using one rigid mesh model (minor deformation noted as a limitation; non-rigid strap handles registered explicitly via `asset_parts`).
- Does not extend to multi-part articulated assemblies (hinges, lids, drawers) within this single-rigid asset pipeline.
- Supported interactions span grasping, pushing, pressing, sliding, supporting, handing over, and tool use as observed in source frames.

## Core Principles

1. **Universality first**:
   - No per-video, per-object, or per-task branches or magic thresholds in repository code.
   - Keep the repository blind: do not embed specific video filenames, frame indices, or clip answers in docs, comments, or tests (`tests/workflow/test_blind_repo.py` enforces this). All per-video judgments stay in that video's run directory under `${HMH_WORK_ROOT}`.
2. **Code provides tools for the agent**: Computations, renders, audits, and editing operations are packaged as CLI commands to save tokens and preserve reproducibility.
3. **The agent resolves corner cases visually**:
   - Inspect 3D side views, not just camera overlays (2D image overlap does not guarantee 3D contact).
   - Inspect the full clip before deciding: clear frames constrain occluded frames (sustained holds persist until release).
   - Distinguish occlusion by the object vs. body, and propagate across blur/occlusion from both temporal directions.
   - Fix errors with tool options (`handseq` lanes, intervals, regions, splits, facing; workbench ops) rather than waiting for new code.
4. **Metrics guide inspection, not replace it**:
   - Fix visually wrong results even if metrics look good.
   - Retain visually confirmed good results with documented justification when a metric alert is a measurement artifact.

## Two Session Types

- **Main preparation (once per batch)**: Runs perception, shared environment, object asset + shared scale, and per-video handoffs (`docs/MAIN_PREP.md`).
- **Per-video session (one per clip)**: Runs `semantics -> object -> active -> references -> anyhand -> baseline -> humanfit (handseq + body) -> render -> delivery` (`docs/VIDEO_TASK.md`). Progress is persisted in stage records, `V/report.md`, and `V/notes.md`. Large contact-sheet batches may be delegated to a fresh visual reviewer (`docs/LOOK.md`).

All task data lives under `${HMH_WORK_ROOT}` (never inside the repository).

## Isolation & Reproducibility Rules

- Execute all commands via `run.sh` (short) and `job.sh` (long/background), which bind the assigned GPU UUID, Blender MCP instance, `PYTHONPATH`, and single-threaded BLAS. Never manually override `CUDA_VISIBLE_DEVICES` or `BLENDER_PORT`.
- Execution agents never edit repository code or docs; log bugs via `python -B -m obj_retarget.batch issue ...`.
- Visual conclusions must cite actually viewed images/videos (path + SHA-256). Independent blind contact annotation (`docs/CONTACT_AUDIT.md`) runs in a history-free fresh instance receiving only the sanitized source packet.
- Read source video frames exclusively via `obj_retarget.video_frames` (never raw OpenCV random seek).
- Disable personal memory recall/storage/import on every worker launch (see `docs/BATCH.md`).

## Context Compaction Checklist

When compacting long sessions, always preserve:
- Batch root, task directory (`V`, session `S`), repo path, and `notes.md` path;
- Current stage, active step, next action, and running background job names;
- Confirmed facts/choices (frames, hands, faces, chosen runs, documented limitations, issue IDs) and failed attempts;
- One working example each of key command/request formats.

After compaction, resume from `notes.md` and `video_task next` rather than re-reading all docs from scratch.

## Module Documentation Index

| Module | Document |
|---|---|
| Batch tools (`run.sh`, `job.sh`, `status`, `issue`) | `docs/BATCH.md` |
| Visual reviewer subagent (`look`) | `docs/LOOK.md` |
| Perception workers, mask review, shared room & registration | `docs/BATCH_ENVIRONMENT_COLDSTART.txt` |
| Object mesh generation | `docs/ASSET_RECONSTRUCTION.md` |
| Asset fitting, colors, publish, audit, shape patch | `docs/ASSET_FIT.md`, `docs/SHAPE_PATCH.md` |
| Shared metric object scale | `docs/SHARED_OBJECT_SCALE_COLDSTART.txt` |
| Main preparation, human registration, FP+SAM3 | `docs/MAIN_PREP.md`, `docs/HUMAN_REGISTRATION.md`, `docs/FP_SAM_AUTOMATIC.md` |
| 6-DoF object trajectory refinement | `docs/OBJECT_REFINEMENT_COLDSTART.txt`, `docs/OBJECT_ENVIRONMENT_PRIORS.txt` |
| Active hand vision & clear references | `docs/ACTIVE_HAND_VISION.txt` |
| Dexterous hand sequences & full-body SMPL-X fitting | `docs/HANDSEQ.md`, `docs/HUMANFIT.md`, `docs/HUMANFIT_AUDIT.md` |
| Scene format & installation | `docs/SCENE.md`, `docs/INSTALL.md` |

Tests: `../bin/py-recon -m pytest -q tests`.
