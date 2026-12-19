---
name: human2robot-pipeline
description: Convert reconstructed digital humans and objects into humanoid reference trajectories and physics/RL tasks (G1 + X-Hand and AgiBot A3). Use for onboarding new tasks, digital-human visual scene understanding, model-assisted reward review, optional Omni scene constraints, trajectory optimization, and physical RL verification.
---

# Human2Robot Task Workflow

Consult `START.md`, `docs/INPUTS.md`, `docs/ALGORITHMS.md`, and `docs/REWARDS.md`. Resolve all paths relative to `${HMH_ROOT}`, `${HMH_DATA_ROOT}`, and `${HMH_WORK_ROOT}`.

1. Identify an explicit task JSON. Validate metric Z-up world coordinates, `wxyz` quaternions, source frame IDs, sample rate, robot assets, object mass/inertia/collision meshes, and environment dimensions. Never fabricate physical quantities as measurements.
2. Reuse supplied hand trajectories or run the source-contact hand optimizer. Never substitute human wrists for mounted robot hand-base transforms.
3. Run `prepare`. Inspect the digital-human contact sheet and key individual frames as primary evidence (supplemented by original video as needed).
4. Complete `human2robot-review/v1` bound to the actual task signature, citing viewed evidence IDs, task phases, required/allowed/avoided contacts, and load-bearing support vs. geometric contact. Keep unknowns explicit; CoACD parts are geometry, not semantic labels.
5. Review all inherited reward values. Keep the baseline intact; express any additions/replacements/removals via explicit `training.reward_changes` with reasons. Use trusted Python registry plugins for custom rewards (never executable Python in JSON).
6. Run `review-check`. For G1 flat-ground tasks, use [`tasks/shared_trajectory/README.md`](../../tasks/shared_trajectory/README.md); for AgiBot A3 tasks, use [`tasks/agibot_a3/README.md`](../../tasks/agibot_a3/README.md) or Stage A V3 in `pipeline/`. Keep finger/object columns fixed during body/gait optimization.
7. Render human, free-hand, robot stages, and hand/feet/contact close-ups. Report invariant collisions and elastic-QP residuals transparently. Run physical hand repair and 50 Hz export separately, then revalidate.
8. Validate RL reset and reward signals in the RL runtime, verifying per-world isolation, mechanical joint limits on random starts, and observation-layout parity with any checkpoint.
9. When training, use explicit output, reference, GPUs, and initialization. Run a short smoke test before launching long runs; never interrupt unrelated runs.
10. Replay the first physical episodes before reset; report actual object error, contacts, body/environment collisions, terminations, and sustained placement separately. Generate an HTML summary and concise delivery report.
