# Visual Reviewer Subagent (`look`)

Every turn in a long agent conversation re-reads its full context history, including previously opened images. `look` delegates large batches of contact sheets or diagnostic boards to a fresh, short-lived visual reviewer subagent that opens the images in its own context, writes concise structured verdicts to disk, and terminates—providing an independent pair of eyes while keeping main-session context lean.

- Under **Sol (`codex`)**: launch a fresh `codex exec` (no `resume`, no `fork`) with full memory-isolation flags (`docs/BATCH.md`).
- Under **Neon (`agy`)**: launch a fresh history-free subagent (`invoke_subagent` / `agy -p --new-project`).
Neither may read supervisor handoffs, personal memory, or unrelated task directories.

## When to Use `look`

| Material | Who Views |
|---|---|
| Original video overview (`semantics` sheets & zooms) | Main session directly |
| Small targeted checks (a few frames, decisive candidate keyframes) | Main session directly |
| Large board packs (10+ boards: object previews, video comparisons, full `humanfit` finding boards, result video sheets) | Delegate to `look` |
| Independent second-pass check on something already reviewed | Delegate to `look` |

Focus on major geometric/contact errors: minor 10-pixel deviations that do not affect contact, support, occlusion, or approach paths should be recorded as limitations rather than triggering endless re-solves.

## Three-Step Usage

```bash
V/run.sh python -B -m obj_retarget.look new V/work/looks/<name> \
  --ask "<specific question>" --session "$S" --kind <kind> --packet PACKET.json
# Launches one-line prompt(s) for fresh subagent reviewer(s)
V/run.sh python -B -m obj_retarget.look check V/work/looks/<name>
# Verifies completeness and unmodified image hashes, writes review.json, prints summary
```

Key flags for `look new`:
- Image inputs: `--packet` (all boards in a step receipt; filter with `--match`), `--glob`, `--images` (split videos into sheets first via `video_frames sheets`). Capped at 20 images / ~60k image tokens per reviewer (`--per`), splitting automatically if larger.
- `--extra N`: Max original-frame fetches allowed per reviewer (default `3`; `0` disables).
- `--ask` / `--each`: Clear, concrete instructions specifying what to check, what counts as an error, and known normal conditions (e.g., expected body occlusion).
- `--session S`: Injects recorded clip semantics and source-frame extraction instructions.
- `--kind`: Board type (`look kinds`: `source`, `object`, `object_video`, `baseline`, `active`, `anyhand`, `handseq`, `humanfit`, `result`, `contact`), or custom `--legend`.
- `--findings AUDIT.json`: Automatically attaches finding frames and numeric diagnostics.
- `--context`: Extra context text or `@file`.

Each image verdict is `ok`, `problem` (frames, body/object part, concrete deviation), or `unclear` (reason). `look check --all` prints all entries (default shows only non-`ok`).

## Recording Reviews

Reference the completed `look` directory directly in `video_task` (`step`/`record`), object answers (`object_select`, `object_observe`, `object_refinement review`, `object_apply`), or `timeline-review`:

```json
{"stage":"humanfit","result":{"run":"...","motion":"...",
  "review":{"look":"V/work/looks/fit_v003","notes":"Summary decision"},
  "findings":[]}}
```

The tools automatically merge the reviewer's verified image paths, SHA-256 hashes, and identity with any additional images viewed directly by the main session. Never edit a finished `look` directory; create a new directory if images or questions change.

Note: Independent blind source-contact annotation (`docs/CONTACT_AUDIT.md`) is strictly separate—never pass fitted results or semantic answers to a blind contact annotator.
