# Input, Output, and Coordinate Contracts

Stage A (`human2robot`) consumes processed metric digital-human tracks produced by Stage 0 (`video_recon`) or compatible upstream pipelines. All upstream tracks must share a single metric world coordinate frame.

## Global Conventions

- Units: meters, seconds, radians, world `+Z` up.
- `qpos[..., :7] = [x, y, z, qw, qx, qy, qz]`. Transform matrices map local -> world using column-vector conventions.
- All stages preserve sample order and explicit `fps`. `frames` stores source sample IDs; never relabel mismatched frame rates.
- Object meshes must already match the object's local pose frame, scale, and axes. Mass, friction, and support heights must come from real measurements or explicit priors.
- Current robot adapters target **AgiBot A3** (51 actuated DoFs + 12 passive mimic finger joints) and **Unitree G1 (29-DoF) + RobotEra X-Hand v1.3 (12 DoFs per hand)**.

## Task JSON Schema

Defined with strict Pydantic validation in `src/human2robot/data/contracts.py` (unknown fields are rejected). See [`examples/`](../examples/) for templates. Relative paths resolve against the task JSON's directory.

| Field | Meaning |
|---|---|
| `name`, `intent` | Explicit task name and behavioral intent |
| `output_dir` | Fresh output directory under `${HMH_WORK_ROOT}` |
| `inputs.human_motion` | World-frame human joints NPZ |
| `inputs.human_mesh` | Full human mesh sequence for primary visual evidence rendering |
| `inputs.object_motion` | Refined 6-DoF object pose trajectory |
| `inputs.hand_trajectory`, `wrist_targets` | Reusable X-Hand and corresponding wrist SE(3) targets |
| `inputs.hand_problem` | Optional prepared object-local hand optimization directory |
| `inputs.human_hands`, `contact_targets` | Optional canonical human hand + surface contact inputs |
| `inputs.source_scene`, `source_scene_motion` | Optional paired scene import (Omni freezes only object/fingers, never old robot bodies) |
| `robot` | Full robot+hand XML, bare Omni XML, official hand package, collision repair manifest |
| `object` | Entity name, root body, free joint, metric visual/CoACD collision meshes or XML, mass/friction |
| `environment` | Arbitrary list of table / box / rigid XML entities |
| `contact_regions` | Object-local left/right contact region centers and radii (never hardcoded in solvers) |
| `model_review` | Path to one-time semantic & reward model review JSON |
| `optimization` | Omni overrides, optional constraints, gait iterations & optional initial guess, hand repair settings |
| `training` | Baseline reward profile, explicit `reward_changes`, env count, GPUs, updates |
| `evaluation` | Independent physical success thresholds |
| `plugin_modules` | Explicitly trusted Python extension module names |

### Digital Human and Object Formats

- `human_motion.npz`: `human_joints[T, >=55, 3]` (SMPL-X joint indexing), `frames[T]`, `fps`.
- `human_mesh.npz`: `vertices[T, V, 3]`, `faces[F, 3]`, `frames[T]`, `fps`.
- `object_motion.npz`: `qpos[T, 7]`, `frames[T]`, `fps`; for passively articulated objects also `joint_names[K]`, `joint_pos[T, K]` (`wheel_joint_names` is a subset of `articulated_joint_names`).

### Reusable X-Hand Outputs

- `xhand_trajectory.npz`: `sim_left_qpos[T, 19]`, `sim_right_qpos[T, 19]` (world hand base `xyz + wxyz` followed by 12 finger joints in official package order), `sim_object_qpos[T, 7]`, `left_active[T]`, `right_active[T]`, `frames[T]`, `fps`.
- `wrist_targets.npz`: `left_transform[T, 4, 4]`, `right_transform[T, 4, 4]`, `object_transform[T, 4, 4]`, `frames[T]`, `fps`. **Target frames correspond to the mounted X-Hand base, not the bare G1 wrist link or human wrist.**

### Re-Optimizing Hands From Human Hand Meshes

Provide either `hand_problem/inputs.json + object.npz + frames/*/mano_pregrasp.npz`, or the canonical `human_hands.npz + contact_targets.npz`:

- Per side: `*_joints_world[T, 16, 3]` (MANO-ordered SMPL-X hand joints), `*_tips_world[T, 5, 3]` (thumb, index, middle, ring, little), `*_vertices_world[T, Vh, 3]`, `*_faces[Fh, 3]`.
- Per side: `*_targets_obj[T, 5, 3]` and `*_weights[T, 5]` (object-local surface contact anchors and `[0, 1]` weights).

`hands/prepare.py` builds the canonical problem and `hands/sequence.py` optimizes and exports frame-by-frame without silently overwriting user-supplied contact phases via proximity heuristics.

## Stage Outputs

| Stage | Primary Outputs | Invariant vs. Optimized |
|---|---|---|
| `prepare` | `evidence/*.png`, `human.mp4`, review prompt & schema | Read-only inputs |
| `hands` | `xhand_trajectory.npz`, `wrist_targets.npz`, `task.with_hands.json` | Object fixed; wrists & fingers optimized |
| `scene` | `scene.mjb`, `scene.zip`, `scene_motion.npz` | No legacy robot body required |
| `omni` | `candidate.npz`, `diagnostics.jsonl`, `summary.json` | Body solved; object & fingers frozen |
| `gait` | `candidate.npz`, `gait_reference.npz`, `gait_comparison.json`, plots | Full-horizon body refined; object & fingers frozen |
| `reference` | `motion_50hz.npz`, `robot_reference.npz`, `scene.mjb/zip` | Resampled; local arm/finger repair only |
| `validate` | `physical_validation.json` | Verifies simulation resets and rewards |
| `train` | Checkpoints, TensorBoard logs, `launch.json`, full env/agent/reward config | Policy controls 29 body joints; fingers track reference PD |
| `evaluate` | First physical episode metrics, `policy.mp4` | Pure simulated states, not kinematic replay |

Data loaders align strictly by joint/body names rather than assuming identical `qpos` column layouts. Use `scene.zip` as the portable exchange format; `scene.mjb` is a fast MuJoCo-version-specific binary cache.
