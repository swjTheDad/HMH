# Staged Reconstruction Pipeline: Architecture & Specification

Applies to any "single person, single rigid object, shared scene" monocular video cluster or standalone clip. The orchestration framework (`obj_retarget/pipeline/`) is task-agnostic: both main preparation (`P0–P10`) and per-video reconstruction (`P11`) are instances of the same staged state machine powered by **Sol** (`codex`) and **Neon** (`agy`) agent backends.

## 1. Framework Primitives

- **Stage**: A discrete unit of work combining deterministic compute, typed decision points, acceptance checks, and diagnostic flags.
- **Scope**: `batch` (cluster-wide) or `item` (per-video parallel).
- **Artifact**: Immutable, content-addressed output under `BATCH/pipeline/artifacts/<stage>/<scope>/<key>/` (`manifest.json` + one-page `summary.json`), keyed by SHA-256 of stage version, input keys, decision hashes, parameters, and stage-local code hashes.
- **Decision (`decision/v1`)**: Auditable, replayable record under `BATCH/pipeline/decisions/<stage>/<scope>/<id>.json` capturing `question`, `kind` (`choose | approve | annotate | describe | exception | reopen`), `policy` (`rule | agent | agent+audit`), `candidates`, `choice`, `reason`, `viewed` (paths + SHA-256), `inputs_key`, and `decided_by`.
- **Visual Review Tasks**: Small focused `task.json` packets exposing only the question, candidates, boards, rules, and decision template. Reviews inspect **all flagged items plus >= 3 unflagged random controls per scope**, always presenting candidates before asking for choices and binding every viewed image by SHA-256.
- **Five Acceptance Mechanisms**: (1) versioned numeric `gate`, (2) `holdout` validation, (3) independent `cross_check`, (4) `visual` inspection, and (5) explicit `exception` (for irreducible limitations).

### Deterministic Orchestrator (`orchestrator.py`, `progress.py`, `repair.py`)

- **Scheduling & Caching**: Dispatches ready compute stages into GPU queues and agent stages at configured tier concurrency, reusing validated content-addressed artifacts automatically.
- **Dependency Invalidation & Reopen**: A valid `reopen` decision invalidates the target upstream stage and its downstream dependents (scoping to a single video when `target.scope` names one video on an item-scoped stage).
- **Progress-Based Caps**: Limits track lack of progress (identical repeated requests on the same input version, two consecutive unchanged outputs, or 3 consecutive identical missing-check rounds) rather than penalizing legitimate iterative repairs. Running background jobs (`OBJ_RETARGET_ATTEMPT`) do not consume acceptance rounds; the orchestrator wakes the same session once owned jobs finish.
- **Retries & Clean Shutdown**: Transient CLI/API errors retry with backoff (`5 / 15 / 30 min`) resuming the same session (logging an issue after 3 consecutive failures). Stopping sends `SIGINT` to the process group first (preserving session state), then `SIGTERM` after 60 s, then `SIGKILL` after 120 s.
- **Run Modes**: `fresh`, `replay RUN` (reuses decisions with matching `inputs_key`), `re-decide RUN` (blind re-decision for stability auditing), and `compare RUN_A RUN_B`.

### Role Tiers (Sol & Neon)

| Tier | Role | Default Strategy |
|---|---|---|
| `T1` | Per-item reviewer (masks, registration candidates, pose options) | Parallel Sol (`codex`) or Neon (`agy`) sessions |
| `T2` | Batch integrator (scene planes, evidence selection, asset/scale review, reopen) | Serial high-effort Sol or Neon session |
| `T3` | Independent auditor (`agent+audit` second opinion on scene, asset, scale) | Independent session (ideally distinct model/backend from `T2`) |
| `TV` | Per-video owner (`P11` video reconstruction from handoff to delivery) | Parallel Sol (`codex`) and/or Neon (`agy`) sessions |

Configure backends per tier or stage in `pipeline/pipeline.json` (priority: `stage > tier > default`; see [`../BATCH.md`](../BATCH.md)).

## 2. Main Preparation Stages (`P0–P10`)

```text
P0 intake -> P0.5 models (Human3R/DA3/MoGe, parallel with P1)
          -> P1 timeline & object (T1 + T2) -> P2 perception (SAM3 + cache)
          -> P3 mask review (T1) -> P4 scene (T2 + T3) -> P5 camera registration
          -> P6 observations -> P6.5 object mesh (T2, skipped if --mesh given)
          -> P7 object asset & shared scale (automated asset_fit correct)
          -> P9 FP seeds & handoffs (compute + T2 cluster board) -> P10 delivery (LAUNCH.md)
```

- **P0 (`intake`)**: Decode verification (container vs. decoded frame count), black/corrupt frame scan, thumbnail strips, background optical flow, and `batch doctor --start-blender`.
- **P0.5 (`models`)**: Prompt-free GPU perception (`Human3R`, `DA3`, `MoGe3`) started immediately after P0 in parallel with P1 into content-addressed cache.
- **P1 (`timeline` & `object`)**: T1 writes per-video frame-complete timelines (`rest | held | contact | in_air | occluded | out_of_frame`), visible faces, and candidate SAM3 prompts; T2 unifies cluster object phrases and surface vocabularies.
- **P2 (`perception`)**: Runs SAM3 with P1 phrases/P3 anchors (reusing P0.5 caches) and flags `mask_missing`, `mask_area_jump` (`> 30%`), `mask_iou_drop` (`< 0.8` during rest), and `mask_touches_person`.
- **P3 (`masks`)**: T1 reviews all flagged spans plus >= 3 random controls, issuing `keep`, re-tracking `sam3_anchors`, or `exclude` polygons (may reopen `P1`).
- **P4 (`scene`) & P5 (`registration`)**: Selects reference/training views, fits candidate scene planes, aligns per-video cameras (`{original_focal, refined_focal} × reference_frames` scored by held-out reprojection), audited by T3.
- **P6 (`observations`)**: Builds scene-scaled MoGe observations (dropping single-frame foreground spikes) and human preparation.
- **P6.5 (`mesh`)**: Generates multi-view mesh via Hunyuan3D-2mv when no `--mesh` is supplied.
- **P7 (`asset`)**: Runs automated `asset_fit correct` (jointly fitting cross-section proportions, shared scale, and sample poses across ~16 frames with 3 holdout clips, leave-1/3-out bootstrap, color assignment, publish, `export-scale`, and audit).
- **P9 (`seeds` & `seeds_review`)**: Runs FoundationPose tracking anchored on resting segments, emits per-video handoffs with tracking diagnostics (`tracked | poor_fit | weak_observation | unobserved`), and gives T2 one side-by-side cluster seed board to catch systemic asset errors (supporting explicit `opening` or `plan` reopen edits).
- **P10 (`delivery`)**: Compiles batch summary, decisions, exceptions, and `LAUNCH.md`.

## 3. Per-Video Reconstruction (`P11`) & Upstream Repair Loop

Per-video sessions follow `V1 handoff -> V2 object trajectory -> V3 object review -> V4 humanfit (handseq + body) -> V5 interaction review -> V6 delivery`.

When a video session hits an irreducible upstream defect, it delivers a validated `blocked` handoff packet instead of silently degrading quality. `pipeline/repair.py` opens or updates a tracked `upstream_review/<case>/` task for T2, which diagnoses with fresh evidence and chooses exactly one of four exits:
1. `edit` + `reopen`: cleanly stops dependent jobs, re-runs the upstream stage (or asset `opening`/`plan`/`calibration`/`shape` edit) and downstream stages, and spawns a clean revision directory `videos/<v>/r<k>/` if the handoff changed; automatically rolls back to the pre-edit state if the edit fails acceptance.
2. `accept_limitation` + `exception`: documents unaffected criteria and resumes the video session.
3. `resume_video` + `describe`: provides concrete recovery instructions using existing video-stage tools.
4. `waiting` + `describe`: parks the case transparently when a missing capability or external evidence blocks progress.

## 4. Implementation Modules (`obj_retarget/pipeline/`)

| File | Responsibility |
|---|---|
| `spec.py` | Stage/leg/point data structures and `P0–P11` stage table |
| `decisions.py` | Decision schema validation, SHA-256 verification, and replay lookup |
| `artifacts.py` | Content-addressed artifact storage, manifests, and invalidation |
| `agents.py` | Sol (`codex`) and Neon (`agy`) process launch, polling, telemetry, retries, and graceful group stop |
| `reviews.py` | Focused review packet generation and response verification |
| `orchestrator.py` | Main scheduling loop, GPU queueing, concurrency, reopening, and status |
| `progress.py` | Progress-based retry/send-back caps |
| `repair.py` | Blocked-handoff validation, upstream repair case management, and rollback |
| `compare.py` | Stage-by-stage comparison across pipeline runs |
| `__main__.py` | CLI entry (`init`, `run`, `status`, `decide`, `retry`, `watch`, `usage`, `compare`) |
