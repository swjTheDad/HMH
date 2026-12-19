# Lower-Body Joint Position Tracking Experiment (v1)

This experiment adds explicit lower-body joint angle tracking (`lower_body_joint_position`) on top of the 27-term tray baseline and trains from scratch using the standalone RL entry point on an identical copy of the baseline `motion_50hz.npz` reference.

## Added Reward Term

- Name: `lower_body_joint_position`
- Implementation: `human2robot.rl.mdp.joint_rewards.joint_position_tracking` (registered as `reference.joint_position`)
- Scope: 12 leg joints selected explicitly by name — left and right `hip_pitch`, `hip_roll`, `hip_yaw`, `knee`, `ankle_pitch`, `ankle_roll` (waist, arms, and fingers excluded).

```text
e^2 = mean_j((q_actual[j] - q_reference[current_frame, j])^2)
raw_reward = exp(-e^2 / 0.35^2)
weighted_reward_rate = 4.0 * raw_reward
reward_per_control_step = weighted_reward_rate * 0.02
```

Angles are in radians without 2π wrapping (G1 leg joints have finite mechanical limits). The function does not multiply by weight or `dt`; MJLab's reward manager applies each once (`0.08` per step at exact match; `~0.02943` when all 12 joints deviate by `0.35 rad`).

All 27 baseline reward terms remain unchanged (28 total). No joint-velocity tracking or place-and-release reward is added.

## Verification and Training Setup

- Unit tests verify name-based selection (independent of column indices), invariance to unselected joints, per-environment current targets, invalid-parameter rejection, and non-wrapping.
- GPU tests verify `raw_reward = 1` at reset, `exp(-1)` under a uniform `0.35 rad` leg offset in one world, invariance to arm-only changes, single application of weight/`dt`, isolated partial resets, and finite physics-step outputs.
- Logging reports mean per-env RMS error, mean absolute error, mean per-env max absolute error, and per-joint mean absolute error (in radians).
- Training profile: `8` GPUs × `4096` envs/GPU (`32,768` envs), `10,000` PPO updates (`32` steps/update), checkpoints every `100` updates, random initialization.
