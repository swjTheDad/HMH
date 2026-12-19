# ObjWM training and evaluation

Run commands from the checkout root in the SuperMimic environment. The A3 adapter reads its native MJCF and manifest from `A3_DERIVED_DIR`. A clip bundle contains `clip.json` and its sibling motion NPZ. Suite entries resolve relative to the suite JSON, so a copied bundle can be used without rewriting its motion data.

## Recipes

| Training invocation | Plant and action filter | Object rewards | Update budget |
| --- | --- | --- | --- |
| No recipe | Original CLI defaults, including scalar LPF flags | Dense tracking | Replay 16, 1,000,000 iteration cap |
| `--recipe v1_legacy` | Native PD, unfiltered actions | Dense tracking | Replay 16, 50,001 iterations |
| `--recipe universal_v1` | Body damping floor 40 ms, body LPF 0.60 | Dense tracking and leg stability | Replay 16, 50,001 iterations |
| `--recipe universal_v2` | Body 40 ms / 0.60 (incl. arms/wrists) + fingers 25 ms / 0.80 (`body_finger_v2`) | Leg stability, contact consistency 1.0, active-hand grasp 1.5 | Replay 16, 35,001 iterations, constant WM LR + policy hold-cosine (70% hold -> 40% floor) |

`src/supermimic/recipes.py` defines the frozen reward, schedule and training dataclasses. Add a `TrainingRecipe` to `RECIPES` to expose it to both CLIs. An explicit option overrides its preset, including `--no-mask-clip-end` and values equal to a historical default. A standalone `--action-lpf-alpha` selects the scalar body filter. An explicit `--action-lpf-profile` selects the profile that interprets that scalar. The `group_v2` profile supplies its own per-group coefficients.

Training saves the resolved nested recipe and the flat arguments. Evaluation reconstructs the saved recipe before applying explicit overrides. Unversioned configs use the saved flags over V1 defaults. Filtered checkpoints include the previous applied residual in the actor and critic dimensions. Evaluation and warm starts use strict model loading. The older 24-contact room-pose bundles also need their original 18 absolute pose features and full anchor-position goal. Their saved contact count selects this layout. The 24-channel sensor order was reconstructed from the collision-bearing hand bodies in native order. The bundled checkpoints verify dimensions and keys. The original sensor declaration would independently confirm the ordering.

## Where to change behavior

| Module under `src/supermimic/` | Responsibility |
| --- | --- |
| `control_profile.py` | Pure damping-floor and residual-filter operations, with joint order supplied by the caller |
| `tasks/a3/joint_groups.py`, `tasks/a3/assets.py` | A3 group membership, tracked wrists and ankles, native gains and named control profiles |
| `tasks/a3/env_cfg.py`, `motion.py`, `mdp.py` | Scene and reference binding, ordered FK indices and simulator reward inputs |
| `utils/object_helpers.py`, `representations.py` | Shared object-frame kernels and differentiable reward assembly. The representation binds the simulator's configured weights and grasp width |
| `envs/world_model_env.py` | Applied-action history, pre-step reference, post-integration scoring and per-world clip validity |
| `learners/policy_learner.py` | Actor survival discount, one time-limit bootstrap, GAE and valid-step critic loss |
| `learners/optim.py`, `learner_utils.py` | Adam/Muon construction, LR schedule and CUDA graph capture. The scheduled Muon reuses the installed PyTorch Newton–Schulz implementation |
| `runners/reset_sampling.py`, `supermimic_runner.py`, `objwm_runner.py` | Reset distribution, model sizing and collection, budgeted learner updates, rank synchronization and checkpoints |

The simulator scores integrated wrist FK and object free-joint coordinates against the pre-step target. Imagination scores the same object-frame offsets using the FK already computed for tracking. Each active hand receives equal weight. With clip masking, a final valid transition earns its reward and bootstraps the surviving successor once. Clamped steps after that transition have zero actor-reward and critic-loss weight. V2 divides reset probability equally across clips. Within each clip it allocates 6% to the start, 38% uniformly, 50% to low-return focus and 6% to the final fifth of eligible bins.

To port the control scheme, implement the new robot's group classifier and profile vector in its task adapter. Bind its action-manager joint order, tracked wrist and ankle indices, native gains, and object free-joint addresses. Use the shared control and object helpers in collection and imagination. A two-hand reference supplies left/right contact phase, wrist poses and object poses in the same coordinate convention. Test reordered action and body lists along with translated and rotated object frames.

## Run and verify

```bash
export PYTHONPATH="$PWD/supermimic/src"
export WANDB_MODE=disabled
python -m pytest

torchrun --standalone --nproc_per_node=4 -m supermimic.scripts.train_objwm_a3 \
  --clip clips/box_6clip_v5.json --recipe universal_v2 --out runs/box_v2 \
  --num-envs 1024 --minutes 90 --snapshot-every 2000

python -m supermimic.scripts.eval_objwm_a3 \
  --run runs/box_v2 --clip clips/t2_06/clip.json --checkpoint latest \
  --out runs/eval_box_v2/t2_06 --num-envs 64 --seed 1 --no-video
```

Repeat with `clips/mop_6clip_v5.json` and the six mop clips. Use the same hardware, seeds, environment count and evaluated frames for V1 and V2. The 90-minute ceiling leaves room to measure time to the iteration cap. Under `policy_hold_cosine`, the world-model LR stays constant at 2e-4 while policy actor/critic LRs hold until step 24,500 (70%) and cosine-decay to 40% (8e-5) at step 35,000. The logged LRs are the rates used by the most recent learner round. The logger's `it` counts log intervals.

Compare late snapshots using fixed-seed success, first-failure frame, left-hand recall on active frames, and contact recall in the last fifth of each clip. Per-world `contact_left/right`, `phase_left/right` and `frame` are in `rollout.npz`. The historical evaluation window stops before the simulator's motion-end reset. Unit tests separately exercise the exclusive final-frame transition. On CUDA the optimizer regression captures and replays updates across LR changes.
