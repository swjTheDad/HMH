# Tray Baseline: Complete RL Rewards and Extension Rules

The accepted baseline is the hand-physics V1 profile containing 27 reward entries (26 non-zero), constructed directly by the task factory. Legacy metric names containing `wheelbarrow` are preserved for metric compatibility and do not invoke a separate wheelbarrow task factory.

Each reward function returns an unweighted `[num_envs]` tensor. MJLab's reward manager multiplies every term by `weight * control_dt` (`control_dt = 0.02 s`); plugin functions must **not** multiply by `dt` again. Raw monitoring errors, episode-normalized terms, and total reward carry different units.

## Full Baseline Table

| Term | Weight | Parameters |
|---|---:|---|
| `motion_global_root_pos` | 0.5 | `{"command_name":"motion","std":0.3}` |
| `motion_global_root_ori` | 0.5 | `{"command_name":"motion","std":0.4}` |
| `motion_body_pos` | 1 | `{"command_name":"motion","std":0.3}` |
| `motion_body_ori` | 1 | `{"command_name":"motion","std":0.4}` |
| `motion_body_lin_vel` | 1 | `{"command_name":"motion","std":1.0}` |
| `motion_body_ang_vel` | 1 | `{"command_name":"motion","std":3.14}` |
| `action_rate_l2` | -0.15 | `{}` |
| `joint_limit` | -10 | `{"asset_cfg":{"name":"robot","joint_names":[".*_hip_pitch_joint",".*_hip_roll_joint",".*_hip_yaw_joint",".*_knee_joint",".*_ankle_pitch_joint",".*_ankle_roll_joint","waist_yaw_joint","waist_roll_joint","waist_pitch_joint",".*_shoulder_pitch_joint",".*_shoulder_roll_joint",".*_shoulder_yaw_joint",".*_elbow_joint",".*_wrist_roll_joint",".*_wrist_pitch_joint",".*_wrist_yaw_joint"],"preserve_order":false}}` |
| `self_collisions` | -10 | `{"sensor_name":"self_collision"}` |
| `object_position` | 14 | `{"command_name":"motion","std":0.18}` |
| `object_position_coarse` | 6 | `{"command_name":"motion","std":0.8}` |
| `object_orientation` | 8 | `{"command_name":"motion","std":0.24}` |
| `object_linear_velocity` | 4 | `{"command_name":"motion","std":0.5}` |
| `object_angular_velocity` | 3 | `{"command_name":"motion","std":0.9}` |
| `arm_body_position` | 5 | `{"command_name":"motion","std":0.16,"body_names":["left_shoulder_roll_link","left_elbow_link","left_wrist_yaw_link","right_shoulder_roll_link","right_elbow_link","right_wrist_yaw_link"]}` |
| `arm_body_orientation` | 3 | `{"command_name":"motion","std":0.3,"body_names":["left_shoulder_roll_link","left_elbow_link","left_wrist_yaw_link","right_shoulder_roll_link","right_elbow_link","right_wrist_yaw_link"]}` |
| `wrist_object_relative_position` | 22 | `{"command_name":"motion","std":0.12,"body_names":["left_wrist_yaw_link","right_wrist_yaw_link"],"active_only":true}` |
| `wrist_object_relative_orientation` | 10 | `{"command_name":"motion","std":0.3,"body_names":["left_wrist_yaw_link","right_wrist_yaw_link"],"active_only":true}` |
| `active_hand_object_relative_position` | 8 | `{"command_name":"motion","std":0.12}` |
| `active_hand_object_contact` | 10 | `{"command_name":"motion","sensor_name":"hand_tray_contact"}` |
| `bimanual_wheelbarrow_contact` | 12 | `{"command_name":"motion","sensor_name":"hand_tray_contact"}` |
| `wheelbarrow_handle_contact_topology` | 20 | `{"command_name":"motion","sensor_name":"hand_tray_contact","left_handle_center_obj":[0.215,0,0.02],"right_handle_center_obj":[-0.215,0,0.02],"handle_radius_m":0.12}` |
| `wheel_angular_velocity` | 0 | `{"command_name":"motion","std":2.5}` |
| `foot_slip` | -1 | `{"sensor_name":"feet_ground_contact","asset_cfg":{"name":"robot","body_names":["left_ankle_roll_link","right_ankle_roll_link"],"preserve_order":true}}` |
| `reference_feet_position` | 8 | `{"command_name":"motion","horizontal_std":0.12,"vertical_std":0.04,"body_names":["left_ankle_roll_link","right_ankle_roll_link"]}` |
| `reference_feet_contact_state` | -8 | `{"command_name":"motion","sensor_name":"feet_ground_contact","body_names":["left_ankle_roll_link","right_ankle_roll_link"],"floor_quantile":0.05,"enter_swing_clearance_m":0.022,"exit_swing_clearance_m":0.018,"debounce_frames":2,"minimum_air_time_s":0.015,"minimum_contact_time_s":0.01,"missed_swing_contact_cost":4.0,"false_stance_air_cost":2.0,"double_air_cost":6.0}` |
| `body_table_contact` | -10 | `{"sensor_names":["body_start_table_contact","body_end_table_contact"]}` |

## Pose, Orientation, and Velocity Terms

Position and linear-velocity errors use squared Euclidean distance; angular errors use squared shortest SO(3) rotation angle, typically shaped as `exp(-error_squared / std^2)`. Multi-body terms average squared errors across selected bodies before exponentiating; foot positions exponentiate per foot and then average.

`motion_global_root_*` tracks the command's configured anchor body (`torso` in G1 tracking), not necessarily the floating pelvis. Relative body terms follow the simulated anchor in horizontal XY/yaw while preserving reference world height; object world tracking always uses true world-frame targets.

Wrist-object relative terms compare left/right wrist states in the reference vs. simulated object frames (`active_only=true` returns `1` when no hand is active). Note that `active_hand_object_relative_position` measures palm sites whereas `wrist_object_relative_*` measures configured wrist bodies.

## Three Physical Contact Rewards

- `active_hand_object_contact`: A hand is in contact if any of its 6 slots (palm + 5 distal phalanges) physically touches the object; returns the fraction of active hands in contact (`1` when none are active).
- `bimanual_wheelbarrow_contact`: Returns `1` iff all active hands physically contact the object.
- `wheelbarrow_handle_contact_topology`: `0.65 * slot_match_rate + 0.35 * local_region_ratio`. `slot_match_rate` is bitwise agreement on the 12-slot boolean contact mask vs. reference; `local_region_ratio` checks that every reference-required contact slot touches within its object-local region sphere (`1` when no contact is required). Reference topology is derived from compiled collision geometry + reference FK (or explicit `[T, 6]` masks).

The tray local centers (`±0.215, 0, 0.02`, radius `0.12 m`) are task-specific inputs and must be re-bound for new objects.

## Foot Slip Penalty

For each foot in ground contact, contact-point velocity is computed at the highest-force ground contact slot:

`v_contact = v_body + omega_body × (p_contact - p_body)`

Only horizontal slip `vx^2 + vy^2` on grounded feet is summed and multiplied by `-1`; swing feet incur zero slip penalty.

## Foot Position and Contact State

- `reference_feet_position`: `exp(-horiz_err^2 / 0.12^2 - vert_err^2 / 0.04^2)` averaged over both feet (`weight = +8`).
- `reference_feet_contact_state`: Reference swing/stance labels are decoded from ankle heights using floor quantile estimation, hysteresis thresholds, and debounce frames (flat-ground walking assumption: at least one stance foot). Missed swings, false stance air time, and double-air time accumulate costs multiplied by `-8`.

## Protected Body-Table Contact, Action Rate, and Limits

`body_table_contact` checks only `pelvis`, `waist_yaw_link`, `waist_roll_link`, and `torso_link` against declared protected environment entities (binary cost `1` × `-10`; arms/hands are excluded from this RL penalty).

`action_rate_l2` penalizes squared action differences (`-0.15`). `joint_limit` penalizes excursions beyond `0.9` of mechanical limits (`-10`), while resets enforce hard mechanical limits. `wheel_angular_velocity` defaults to `0` and can be activated via reviewed `reward_changes` for passively wheeled objects.

**There is no place-and-release reward, no automatic arm-table penalty, and no hidden success bonus.** Physical placement and release are reported strictly in evaluation.

## Adding or Modifying Terms

Keep the baseline JSON immutable. Declare additions/replacements/removals in `training.reward_changes` with explicit reasons and verify the expanded diff with `h2r rewards`. Register custom functions with `register_reward` returning finite `[N]` tensors; never disguise reaching the final reference timestamp as physical placement success.
