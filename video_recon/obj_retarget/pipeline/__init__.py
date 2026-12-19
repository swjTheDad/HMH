"""A task as stages run by a deterministic orchestrator; judgments are decision records (docs/design/STAGED_PIPELINE.md).

    python -B -m obj_retarget.pipeline init    BATCH [--fixed human3r,da3,moge3] [--mesh MESH] [--measured LENGTHS.json]
    python -B -m obj_retarget.pipeline run     BATCH                 the loop; start it with the batch's job.sh (it goes on
                                                  in the checkout batch.json's code names when that changes)
    python -B -m obj_retarget.pipeline status  BATCH
    python -B -m obj_retarget.pipeline usage   BATCH [--sessions]    what its model tasks spent, per stage and backend
                                                  (--sessions: each session's requests, context size and cache rewrites)
    python -B -m obj_retarget.pipeline retry   BATCH [--recheck STAGE ...]   after a fix: failed work starts again; a
                                                  stage whose checks changed is checked again; then run the loop again
    python -B -m obj_retarget.pipeline check   BATCH STAGE [--item ID]   what the stage still lacks (models run it before finishing)
    python -B -m obj_retarget.pipeline compare BATCH_A BATCH_B OUT

BATCH/pipeline/
  pipeline.json                     settings: tiers and stage_agents (backend, model, effort), concurrency, budgets,
                                    fixed inputs, context (a session's token budget and stop, legs on or off: legs.py);
                                    read when the loop starts
  state.json                        every stage (and item) and its attempts
  stages/<stage>/<item>/<n>/        one attempt: prompt.md (a task made of legs: prompt.<leg>.md, legs/<leg>.json),
                                    agent/ (logs, one events file per process), decisions/, outputs.json, summary.json,
                                    acceptance.json
  report.md                         assembled at delivery from the stages' summaries and decisions
"""
