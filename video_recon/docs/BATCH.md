# Batch Tools & Agent Orchestration (`Sol` & `Neon`)

A batch is a self-contained directory under `${HMH_WORK_ROOT}/batches/` (overridable via `OBJ_RETARGET_BATCHES`):

```text
<batch>/
  batch.json        Videos (id, source video, episode id, GPU, handoff), available GPUs, code version, Python executable
  main/             Main-preparation session: run.sh, job.sh, workflow, assets, scale, report.md
  videos/<id>/      Per-video session: run.sh, job.sh, video_task/, work/, jobs/, report.md
  prompts/          main.md, <id>.md, LAUNCH.md (one-line launch prompts)
  issues/           Code gaps logged by sessions
```

CLI entry: `python -B -m obj_retarget.batch ...` (from `video_recon/` or via any `run.sh`).

## Creating Batches & Prompts

```bash
batch new NAME --videos A.mp4 B.mp4 ... --gpus 0,1,2,3 [--precompute paths.json] [--environment ENV] \
    [--mesh MESH] [--asset ASSET] [--scale SCALE] [--notes NOTES.md]
batch new NAME --handoffs handoffs.json --gpus 0,1 [--asset ASSET_DIR]
batch collect BATCH --workflow WORKFLOW_ROOT [--asset ASSET_DIR]
batch depth BATCH [--videos a,b]
batch prompts BATCH [--videos a,b]
```

Videos are assigned round-robin across batch GPUs (`batch assign BATCH VIDEO --gpu N` reassigns). Videos still using raw DA3 depth must run `batch depth` first (`docs/MAIN_PREP.md` §6). Launch sessions cleanly with the single line in `LAUNCH.md` rather than pasting long text; interrupted or compacted sessions resume from `video_task next` using the same prompt.

## Short Commands (`run.sh`) & Background Jobs (`job.sh`)

```bash
V/run.sh python -B -m obj_retarget.video_task next V/video_task
```

`run.sh` automatically binds the video's GPU UUID (`CUDA_VISIBLE_DEVICES`), its per-card Blender MCP instance (`${HMH_BLENDER_STATE}/instances/<GPU_UUID>`, port `11000 + card_idx`), `PYTHONPATH`, and single-threaded BLAS.

```bash
V/job.sh start NAME [--cpu] -- <cmd ...>       # Detached process group; survives shell exit
V/job.sh wait NAME [--timeout 540 | --until-done]
V/job.sh status [NAME]
V/job.sh log NAME [--lines 80] [--chars 6000]
V/job.sh stop NAME                             # SIGTERM, then SIGKILL after 60s
```

Use `start` followed by `wait` for all long-running steps. `wait` outputs compact bounded summaries (`~2000` chars on completion, `result_in` pointing to the full JSON line; `~3000` chars on failure) to keep agent context clean. Under pipeline orchestration, agents may also finish their turn while background jobs (`OBJ_RETARGET_ATTEMPT`) remain running; the orchestrator automatically wakes the same session once all owned jobs finish.

- **GPU & CPU locking**: GPU jobs acquire per-card locks (`waiting_for_gpu`); `--cpu` jobs skip GPU locks. `video_task` acquires card locks only around GPU sub-operations, separates `.object.lock` from `.compute.lock` (allowing parallel object + body-only solves), borrows spare idle batch GPUs for independent dual-hand solves (`batch.gpus.spare`), and parallelizes independent CPU frames via `OBJ_RETARGET_CPU_WORKERS` (default `8`).
- **Watcher**: `B/main/job.sh start supervise --cpu -- python -B -m obj_retarget.pipeline watch B --notify <argv>` monitors process/stage status every 10 seconds without invoking models and emits one-shot notifications on failure, unresolved blockers, or completion.

## Cost & Telemetry Analysis (Read-Only)

```bash
python -B -m obj_retarget.batch cost --events /path/to/events*.jsonl --session /path/to/videos/ID --output /path/to/cost.json
```

Summarizes command counts by stage/op, input/cached/output token usage (`usage_by_backend`), background compute union wall times, queue delays, and `wait_poll` output volume.

## Agent Backends: Sol (`codex`) and Neon (`agy`)

Every model stage in `python -B -m obj_retarget.pipeline` runs as an isolated session supporting **Sol (`codex exec`)** and **Neon (`agy -p`)** with uniform orchestration semantics (PID tracking, completion/failure detection, same-session retry on transient interface errors, job-completion wakeup, graceful group shutdown, `last_message.md`, and audit loops).

Configure tiers and per-stage overrides in `pipeline/pipeline.json` (priority: `stage > tier > default`):

```json
{
  "tiers": {
    "T1": {"backend": "agy",   "model": "gemini-3.1-pro-high", "effort": "medium"},
    "T2": {"backend": "agy",   "model": "gemini-3.1-pro-high", "effort": "high"},
    "T3": {"backend": "agy",   "model": "gemini-3.1-pro-high", "effort": "high"},
    "TV": {"backend": "codex", "model": "gpt-5.4",             "effort": "high"}
  },
  "stage_agents": {
    "mesh":          {"backend": "codex", "model": "gpt-5.4",             "effort": "high"},
    "video.hands":   {"backend": "agy",   "model": "gemini-3.1-pro-high", "effort": "high"},
    "video.deliver": {"backend": "agy",   "model": "gemini-3.1-pro-high", "effort": "high"}
  }
}
```

Or set defaults globally via `HMH_SOL_MODEL` (`OBJ_RETARGET_CODEX_MODEL`) and `HMH_NEON_MODEL` (`OBJ_RETARGET_AGY_MODEL`) in `env.sh`.

| Aspect | Sol (`codex`) | Neon (`agy`) |
|---|---|---|
| CLI invocation | `codex exec -m <model> -c model_reasoning_effort=<effort> -C <repo> --json -o last_message.md [resume <thread>] <msg>` | `agy -p <msg> --model <model> --effort <effort> --output-format stream-json --dangerously-skip-permissions --disable-slash-commands [--resume <conv_id> \| --new-project]` |
| Session ID | `thread.started -> thread_id` | `conversation_id` from stream events |
| Completion / failure | `turn.completed` / `turn.failed` | Final `result` event (handles historical `status: "ERROR"` safely when final turn completed cleanly) |
| Memory isolation | Explicitly passes `-c features.memories=false -c memories.use_memories=false -c memories.generate_memories=false -c features.external_agent_memory_import=false -c 'web_search="disabled"'` on every launch/resume | Strips `ANTIGRAVITY_CONVERSATION_ID` / `ANTIGRAVITY_TRAJECTORY_ID` and uses `--new-project` for fresh tasks |
| Native capabilities | Built-in `image_gen`, Blender MCP stdio launcher | Native `.mp4` + image reading, built-in `invoke_subagent` / `image-generator` |

*Note: `agents.py` also retains optional `claude` backend compatibility for legacy tests, while HMH production workflows standardize on Sol (`codex`) and Neon (`agy`).*

Inspect aggregate usage and compute breakdown: `python -B -m obj_retarget.pipeline usage BATCH [--sessions]`.

## Long-Task Context Management

By default, each video runs in a single session with context compaction enabled (`"context": {"compact_at": 400000}`), persisting confirmed state to `V/notes.md` and stage records on disk. Optional multi-leg session splitting (`"context": {"legs": true, "budget": 200000, "stop": 400000}`) splits P11 into 5 sequential legs (`understand -> object -> hands -> body -> deliver`) when desired.

## Status, Issues, and Doctor

```bash
batch status BATCH [--json]
batch issue BATCH [--video ID] --title "..." --details "..." [--file EVIDENCE ...] [--severity blocker|wrong_result|friction]
batch issues BATCH [--all]
batch resolve BATCH N --note "..."
batch doctor BATCH [--start-blender]
```

Workers never edit repository code; report bugs via `batch issue`, fix on a development branch, resolve via `batch resolve`, and query `video_task next` to see which stages require re-running.
