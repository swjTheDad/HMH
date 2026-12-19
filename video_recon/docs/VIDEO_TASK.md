# Per-Video Reconstruction Workflow (`video_task`)

Each video starts from main-preparation's `handoff` (with scene-scaled MoGe depth and FoundationPose seeds) and produces a refined 6-DoF object trajectory, full-body SMPL-X (body, hands, and fingers), `result.mp4`, and verified handoff exports.

Progress is tracked by `video_task` sessions: stage records are immutable, upstream edits invalidate only dependent downstream stages, and `video_task next` always reports exact state and next steps after compaction or interruption. Review [`../AGENTS.md`](../AGENTS.md) for universality and visual-inspection rules first.

## Context Economy

Long per-video sessions re-read full history on every turn. Keep context lean:
- Persist confirmed decisions (frames, hands, faces, selected runs, failed attempts, next actions) in `V/notes.md`; after compaction, resume from `V/notes.md` and `video_task next` instead of re-reading full manuals.
- Use `step` receipts (`$S`, `$V` shorthand paths accepted in requests) and query specific fields from `packet.json` rather than dumping giant JSON files.
- Batch independent commands and image opens in parallel; list viewed image paths directly in `images` (the tool computes SHA-256 hashes automatically).
- Delegate large board packs (10+ boards) to a visual reviewer subagent (`docs/LOOK.md`, recording `"look": "<dir>"`); inspect source videos and decisive keyframes yourself.
- Wait on slow jobs with `job.sh wait` or end the turn for orchestrator wakeup rather than polling status/logs repeatedly.

## Commands & Background Jobs

Let `V` = video directory (`<batch>/videos/<id>`), `S` = `V/video_task`, `VIDEO` = source `.mp4`. Execute all commands via `V/run.sh` (short) or `V/job.sh` (long/background; see [`BATCH.md`](BATCH.md)). Place requests/answers in `V/work/`.

```bash
V/job.sh start <name> [--cpu] -- <cmd ...>
V/job.sh wait <name>
```

Typical wall times per 100 frames (for scheduling): object solve ~0.5 min (CPU), body-only ~1.2 min, `handseq` ~1–2 min/hand (parallelizes on spare batch GPUs), full-body `humanfit` ~3 min, `humanfit_repair` ~4 min, `humanfit_local` ~1.7 min, object export ~1.5 min, final render ~1 min.

### Unified `step` Interface (Preferred)

```bash
# Initialize session
V/job.sh start start -- python -B -m obj_retarget.video_task step S --json '{"handoff":"HANDOFF","asset":"ASSET"}'
# Run an operation or record a reviewed stage
V/job.sh start change -- python -B -m obj_retarget.video_task step S --json '{"op":"OP","options":{}}'
V/job.sh start accept -- python -B -m obj_retarget.video_task step S --json '{"record":{"stage":"STAGE","result":{...}}}'
```

`step` writes immutable requests, binds hashes, auto-prepares eligible fast/background candidates (baseline, active overview, HaMeR body-only, object normal/held candidates, `handseq` bench), and prints a compact receipt (`S`, `V`, `packet`, `progress`, `completed`, `boards`, `actions`, `humanfit` grouped findings). Use `advance: "quick"` during `semantics` to get fast prep immediately while running heavy solves in a separate background `step '{}'`. Requests also support sequential `actions: [...]`, inline `artifacts: {NAME: {...}}` (`{"$file":"NAME"}` / `{"$bound":"NAME"}`), `native: {module, args}`, and grouped finding decisions (`{"decide": {"packet": ..., "review": ..., "groups": [...], "findings": [...]}}` — bone penetration, deep penetration, and wrong support stay in `individual` and require per-finding decisions).

Low-level commands remain available: `init`, `next`, `run`, `record`, `hands`, `finalize`, `carry`. Always read source video frames via `obj_retarget.video_frames` (`sheets` / `export`), never raw OpenCV seek.

## Stages Overview

| Stage | Depends On | Purpose | Recorded Via |
|---|---|---|---|
| `semantics` | — | Full-clip review: hands, feet, body support, object states & environment priors | `record` |
| `object` | `semantics` | 6-DoF object trajectory: init -> solve -> select -> audit loop -> fine refinement -> preview/review -> export -> timeline review | `timeline-review` `record_request` |
| `active` | `semantics` | Active bimanual overview, transition boundaries, and clear anchors (`contact`/`free` fingers) | `record` |
| `references` | `active` | Enlarged source crop (`reference-upscale`, default) or audited shape-hint reference per anchor | `references_export` (auto) |
| `anyhand` | `references` | AnyHand batch inference on clear references + per-keyframe `pass`/`reject` review | `record` |
| `baseline` | `semantics` | Human3R baseline check (height/shape refined automatically in `humanfit_body`) | `record` |
| `humanfit` | `object`, `anyhand`, `baseline` | Dual-hand sequence (`handseq` -> `docs/HANDSEQ.md`) + full-body SMPL-X fitting, audit, local/hand repairs | `record` |
| `render` | `humanfit` | Renders `result.mp4`, `human_smplx.npz`, `human_hands.npz`, `contact_targets.npz`, `dynamics.json` | `render` (auto) |
| `delivery` | `render` | Full result video inspection + independent source contact audit (`docs/CONTACT_AUDIT.md`) | `finalize` |

`active`, `references`, `anyhand`, and `baseline` can run in parallel with `object`. Run `baseline` and `humanfit_body` early so palm-in holds can compare object solves with and without `held_points`.

## semantics

Inspect contact sheets (and zoomed source exports where unclear), then record `hands`, `feet`, `body_support`, `object_states`, and `environment_priors`:
- `hands` / `feet`: gapless, non-overlapping intervals `{"start", "end", "state", "basis", "confidence"}` (feet add `part`: `sole|heel|forefoot|none|unknown`). Hand states: `hold|touch|slide|approach|release|free|unknown`; foot states: `fixed|pivot|slide|airborne|unknown`. Use `touch` for initial contact / finger closing / opening transitions before full `hold`; never mark 2D overlap as `hold` without depth confirmation.
- `body_support`: non-foot body support intervals (seated pelvis, back, knees, elbows) so balance checks include them.
- `object_states` & `environment_priors`: generate template via `object_refinement priors-template S/input.json V/work/priors_template.json` (uses `"lengths": "object_length"` and pre-populated floor/wall barriers), add observed `gap` contacts and contact `"motion"` (`pinned | rolling | sliding`). Record `supported_holds` vs. `unsupported_holds` explicitly where load-bearing is clear.
- If hand/foot labels are revised later without changing object priors, reuse unaffected stages via `video_task carry S object active references anyhand baseline`.

## object

1. Run `static_poses` (extracts verified shared-scale static poses; notes any `skipped` ambiguous groups).
2. Run `object_init` (binds `mesh_colors` from handoff).
3. Run `humanfit_body` (`{"dense": {"model": "hamer"}}`) whenever the person touches/holds the object. For palm-in holds, solve twice (default vs. `held_points` from `humanfit_body`), inspect side-by-side via `object_compare`, and `object_select` (`adopt`/`reject`). Adopted full-clip `held_points` persist across follow-up solves unless overridden with `"held_points": null`.
4. Run `object_refinement audit` (with `--held` when held) and iterate on findings using `object_compare`, `object_adjust`, `object_candidates`, and `object_compose` (merging disjoint window candidates cleanly) until `clean` or `clean_with_limitations`.
5. Run **Fine refinement** (`docs/OBJECT_REFINEMENT_COLDSTART.txt`): register surface prints (`identity propose/register/observe`), optical flow (`identity flow`), check `alike_turns.jpg` on symmetric shapes, verify resting stability (`support`/`slide`), and pin keyframes (`repair view` + `repair keys`) wherever alignment drifts.
6. Run `object_preview` -> `object_refinement review` -> `object_export` -> view full comparison video (split via `video_frames sheets`) -> `object_refinement timeline-review` -> `video_task record`.

## active, references, anyhand

- Drive active hand inspection via `video_task hands` (`active_init`, `reference-read`, `next`, `reference-board`, `reference-enhance`, `reference-upscale` [default] or `reference-compare`, `reference-review`, `record`, `references_export`, `anyhand`). See [`ACTIVE_HAND_VISION.txt`](ACTIVE_HAND_VISION.txt).
- Inspect every `readings/<side>_<frame>.jpg` board from AnyHand and mark misread frames `reject` before recording `anyhand`.
- Unsupported holds with unresolved body-object depth conflict may test `options.fit.joint_object=true` (emitting an `object_proposal` vetted through normal object review) or `asset_fit.held_scale` when an entire clip is airborne without grounded scale samples.

## baseline

- Check `baseline` (`scale_multiplier=1`; `humanfit_body` searches optimal body scale `[0.7, 1.2]` and shared 10-D shape).

## working-preview

- Save an early full-clip draft via `{"op": "joint_preview", "advance": false, "options": {"draft": true, "object_motion": "MOTION.npz"}}` (`first_result.mp4` + `media/manifest.json`), and compare candidates under the same camera with `joint_compare`.

## humanfit
- **Step 1 — Dual-hand sequences (`handseq`)**: Run `op: handseq` to build `BENCH` (`regions.jpg` / `regions.json`), run independent blind source-contact annotation (`docs/CONTACT_AUDIT.md`), write `lines_v001.json`, and iterate `handseq solve -> check -> review` (using `handseq turn` or `import-key` if needed) until no open agent flags remain.
- **Step 2 — Full-body SMPL-X fit (`humanfit`)**: Run `{"op": "humanfit", "options": {"hand_tracks": "V/work/hands_v00N"}}`, then inspect `overview.jpg`, `hands.jpg`, `timeline.jpg`, and every `finding_NN.jpg`.
- **Step 3 — Root-cause fixes**:
  - Hand errors inside tracked spans -> edit `handseq` lines and re-solve.
  - Bad keyframe readings -> reject in `anyhand` or inspect `boards/set_aside.jpg` (`key_set_aside`).
  - Bone/skin penetration or wrist-limit issues with valid timing/grip -> `humanfit_repair` (keeps timing/contacts fixed, optimizes local bone separation and forearm compensation).
  - Free arms/legs/torso/head pulled off image -> `humanfit_local` (`move`, `free_hand`, `follow: "alone"`, or `ignore` + `bridge: true` for bad/occluded detections and `unobserved_limb_drift`).
  - At most one **endpoint re-selection** back to the alternate object candidate if the chosen object severely distorts the full body (`pulled_joint` / unreachable grasp).
  - Non-rigid straps (`parts/parts.json`): override rigid grasps via `{"straps": {"rigid": ["left:24-89"]}}`.
- **Step 4 — Adjudicate & record `humanfit`**: Fix real `contact`/`hand` errors (or mark irreducible cases `escalated` -> `needs_review`); mark confirmed minor/measurement residuals `accepted_limitation` with cited images.

## render and delivery

1. Run `{"op": "render"}` (produces `result.mp4`, `human_smplx.npz`, `human_hands.npz`, `contact_targets.npz`, `dynamics.json`; `fast_dynamics_mode: true` skips showcase video for high-throughput dynamics export with `visual_acceptance: false`).
2. Inspect `dynamics.json` findings (`unsupported_wrench`, `slip`, `environment_support`, `body_support`, `torque`) and record any remaining items in `review.dynamics_findings`.
3. Run independent source-contact audit (`docs/CONTACT_AUDIT.md`) comparing the fresh blind source annotations against semantics, `handseq`, and final SMPL-X (`review.contact_source_audit` or `contact_source_unassessed` -> `needs_review`).
4. Inspect `result.mp4` end-to-end and run `finalize` (`completed_self_reviewed` or `needs_review`), emitting `S/deliveries/<id>/delivery.json`.

## 6. Blocked Upstream Handoff (Pipeline `P11`)

When a frozen shared input (`asset`, `scene`, `camera`, `masks`, `object_seed`, `observations`, etc.) prevents valid delivery and cannot be fixed by documented video-stage operations:
1. Log the issue via `batch issue`.
2. Write `V/work/blocker.json` (`schema: "pipeline-blocker/v1"`) binding `handoff`, `stopped_before`, `problems`, `evidence`, `attempted` (or `why_not_attempted`), and `requested_action` (`diagnose` or `edit`).
3. Summarize the stop in `V/report.md` and write `A/outputs.json` with `{"status": "blocked", "blocker": ..., "report": ...}` (no `delivery`).

The orchestrator validates the blocker packet and routes it to T2 `upstream_review` (`docs/design/STAGED_PIPELINE.md` §3).
