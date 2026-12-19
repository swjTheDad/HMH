# v0.1 Engineering Validation Record

Validation date: `2026-09-16`. Scope: standalone engineering and pipeline parity verification (without launching a new 8-GPU 10,000-update full training run).

## Environments and Code Hygiene

Optimization and RL use two isolated Python 3.11 environments (Trimesh `5.1` for optimization, Trimesh `4.11.5` for RL/Viser compatibility; MuJoCo `3.4.0`, PyTorch `2.7.1+cu126`).

Code passes Ruff. Unit tests cover ±π quaternion SLERP, FK velocities, optional constraint signs, scene construction without legacy robot bodies, entity renaming / multi-support XML transforms, imported scene consistency, hand-repair invariants, reward inheritance and explicit overrides, contact-point foot slip, phase gating, and model-review binding. GPU tests are opt-in (`-m gpu`).

Validation summary: optimization env `10 passed, 2 skipped`; RL env `15 passed, 1 skipped`; explicit GPU adapter test `1 passed`.

## Numerical Parity Comparison

| Check | Result |
|---|---|
| 169-frame Omni vs. archived reference | Max body `qpos` diff `0`; full scene `qpos` identical |
| Modular gait solver vs. original script in same env | Max body `qpos` diff `0` across all 169 frames |
| Fresh gait re-solve vs. older cached solve | Max joint diff `0.305229 rad` (frame 102 right shoulder yaw); numerical sensitivity documented transparently |
| X-Hand continuous 3-frame L/R solve | Max diff `0` vs. original solve |
| Object-local -> world wrist/finger export | Max diff `0` vs. reference trajectory |
| Canonical human hands -> prepare adapter | All 169 frames prepared; frame-0 geometry diff `< 6e-8 m`, identical contact targets/weights |

## Exported 50 Hz Reference Trajectory

- Resampled from `169` frames (`24 Hz`) to `351` frames (`50 Hz`), `7.0 s` duration.
- Root, waist, legs, and object remain bitwise identical before and after local hand repair.
- Left-hand max penetration: `10.42 mm -> 0.345 mm`; right-hand max penetration: `10.68 mm -> 0.320 mm`.
- Every active frame achieves at least 3 fingertips within `1 mm` contact distance per side.
- Hand-repair max wrist shift: left `10.35 mm` (`5.06°`), right `6.28 mm` (`2.12°`).
- Max gait stance drift: `~0.453 mm`; frames with both feet `> 1 cm` above floor: `0`.

Retained diagnostic caveat: max gait-stage wrist residual is `~1.36 mm / 0.00325 rad` (exceeding strict `1 mm / 0.001 rad` gates), and fixed-hand/object penetrations are reported separately prior to local hand repair.

## GPU Integration Smoke Checks

1. Imported baseline reference: `8` parallel MJLab envs with random start frames and non-zero spacing — body/finger reset error `0`, per-world table pose error `0`, cross-world isolation verified.
2. Newly exported reference: `16` envs — passed reset, table isolation, and finite-reward checks.
3. Multi-GPU PPO smoke (`2 GPUs × 8 envs/GPU`): baseline `2` updates and fresh reference `1` update completed cleanly with checkpoints and TensorBoard logs.
4. Passive-wheel XML / non-tray entity names / no-table scene: `2` GPU envs passed wheel-velocity reset and finite-step checks.

## Legacy Policy Replay Check

Replaying a copied `policy_2000.pt` against its matched baseline reference from frame 0 (no start randomization, single full physical episode):

| Metric | Value |
|---|---:|
| Episode duration | `7.02 s` |
| Mean object position error | `8.54 cm` |
| Terminal object position error | `2.64 cm` |
| Bimanual physical contact ratio | `100%` |
| Protected body-environment contact ratio | `6.84%` |
| Early fall/drop termination | `0` |
| Reached final reference frame | Yes |
| Sustained release & stable placement (`0.5 s`) | **No** |

This verifies standalone execution parity without claiming placement/release convergence on a fresh 10,000-update run.

## Deliverable Artifacts Layout

Under `${HMH_WORK_ROOT}/runs/<run_name>/`:
- `index.html` — overview report
- `evidence/human.mp4`, `hands/xhand.mp4`, `omni/robot.mp4`, `gait/robot.mp4`, `reference/robot.mp4`, `reference/details/{hands,feet,collision}.mp4`, `evaluation/policy.mp4`
- `baseline_parity.json`, `physical_validation.json`, `acceptance.json`, `artifact_inventory.json`
