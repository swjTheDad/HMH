# Waist Tracking and Trailing 1-Second Static Hold

This experiment adds moderate waist joint tracking and appends a 1-second stationary terminal reference hold, trained from scratch.

## Reference Hold Generation

Using `python -m human2robot.data.reference_hold SOURCE OUTPUT --seconds 1` (refuses to overwrite existing targets):

- The original `351` frames at `50 Hz` (`7.0 s`) are preserved verbatim, including original terminal velocities.
- `50` additional frames are appended (`401` frames total, `8.0 s`), repeating the final pose, finger joints, hand contact targets, and source frame ID while zeroing joint velocities and body/object linear and angular velocities.
- Optional `phase_end_frame=350` keeps action-segment phase at `frame / 350` and saturates at `1.0` during the hold, automatically delaying `motion_complete` by `50` control steps (episode cap remains `16 s`).
- The appended hold freezes reference targets only; robot and object evolve freely under physics simulation.

## Reward and Training

All 27 tray baseline terms and the 12-joint lower-body tracking term are preserved. One term is added:

- `waist_joint_position` (reusing `reference.joint_position`) over `waist_yaw_joint`, `waist_roll_joint`, `waist_pitch_joint` with weight `2.0` and `std = 0.25 rad`: `2 * exp(-mean((q_waist - q_ref_waist)^2) / 0.25^2)`.
- Random initialization (no `--checkpoint` or `--resume`), `8` GPUs × `4096` envs/GPU, `10,000` PPO updates, seed `42`, saving every `100` updates. `tools/train_with_replay.py` automatically runs single-env physical evaluation and video rendering upon completion and records status in `lifecycle.json`.

## Checks and Limitations

- Unit and GPU tests verified array invariance, trailing zero velocities, phase saturation, waist name selection, isolated partial resets, and FK error (`~1.74e-7 m`).
- Because the original final frame still had residual motion, appending a static target does not guarantee static feasibility; terminal stability must be verified from actual physical policy rollouts alongside object error, foot slip, table contact, and waist error.
