# From Digital Human to Reference Trajectory and RL: Algorithms

This document explains the standalone code logic. The task JSON defines the scene and parameters, the model review handles task semantics, and the numerical solvers handle continuous state optimization. There is no Kimodo stage.

For G1 flat-ground tasks, the newer whole-body/gait entry point lives in [`tasks/shared_trajectory`](../tasks/shared_trajectory/README.md) (source-motion initialization, whole-body joint initialization, full-horizon constrained SQP, and independent auditing; vision is used only for result verification). Sections 3–4 and the Omni -> gait branch in the diagram below describe the original core implementation kept for comparison; do not assume all its switches carry over automatically to the newer entry point. Hand repair, export, and RL remain separate stages.

```mermaid
flowchart TD
 H[Metric Digital-Human Joints & Mesh] --> V[Digital Human + Object + Scene Render]
 O[Object Pose / Assets / CoACD / Scene] --> V
 V --> L[One-Time Scene & Reward Model Review]
 H --> X[X-Hand Object-Local Optimization]
 O --> X
 X --> W[Mounted X-Hand Base World SE3]
 H --> M[Omni Body Retargeting]
 W --> M
 O --> M
 L -. Optional Extra Constraints .-> M
 M --> G[Full-Horizon Gait Optimization]
 G --> R[50 Hz Resampling + Physical Hand Repair]
 R --> C[FK Export & Reset Verification]
 L --> P[Explicit Reward Config & Extensions]
 C --> T[MJLab PPO]
 P --> T
 T --> E[Physics Rollout / Real Metrics]
```

## 1. Keep Upstream Estimation Errors Out of Robot Optimization

Input human and object tracks already share a metric world coordinate frame. If human joint heights, object grounding, or table heights disagree, fix the inputs or scene definition rather than adding hardcoded translations keyed on object names. Object geometry, scale, mass, and collision proxies are explicit inputs.

The official G1 + X-Hand asset package defines mounting transforms and joint order. Omni uses the bare G1 model with properly mounted virtual X-Hand base end-effectors, while the full scene retains real fingers, objects, and environment geometry for external collision distances. They map strictly by **joint names**, never by raw column slicing.

## 2. X-Hand Optimization: Graspable Wrist and Fingers First

Per-frame, per-hand variables are 18-dimensional: wrist translation (3), wrist rotation vector (3), and finger joints (12). Human hand geometry is transformed into the object-local frame first to remove transport-induced temporal drift. URDF forward kinematics gives fingertips and real hand meshes.

The `source_contact` objective combines:

1. Human-to-robot fingertip retargeting error.
2. Source contact anchors and per-finger region error; contact weights determine which fingers are attracted to the surface.
3. Fingertip and dense surface sample contact distances.
4. Penetration residuals against the union of CoACD convex parts (not just a single outer convex hull).
5. Wrist position, rotation, and palm-normal priors.
6. Finger pose priors and frame-to-frame temporal smoothness on wrist and fingers.
7. Joint limits and bounded nonlinear least squares, followed by local penetration recovery.

Tray baseline settings: dense contact weight `1` (`128` samples); penetration weight `60`, tolerance `0.5 mm` (`384` samples); temporal weight `0.35`; wrist rotation prior `1`, temporal `10`; finger pose prior `0.1`, temporal `3`; palm-normal prior `0.75`; region contact weight `12`, wrist position weight `2`. Config is saved alongside stage outputs.

Left and right hands are solved continuously with previous-frame warm starts (never stitched from independent chunks). Inactive hands are still retargeted with contact attraction governed by source weights. X-Hand outputs world wrist SE(3) and finger joints, enforced as hard wrist constraints in the Omni baseline.

Contact geometry statistics characterize distance, penetration, and contact count, but alone do not prove force closure. Grasp semantics not visible in a single frame come from the one-time scene review and source contact priors rather than per-step LLM queries during training.

## 3. Omni: Self-Initialized Whole-Body Retargeting

`retarget/pipeline.py:solve_omni` takes no `qpos_seed`. Initialization follows the grounded Omni procedure: default model `qpos`, first-frame wrist midpoint, partial horizontal alignment toward human pelvis, grounding, and wrist constraint projection (`initial_root_backward_offset_m = 0` in the baseline).

Even when `source_scene_motion` comes from an older robot trajectory, `OmniSceneConstraints.compose()` overwrites all body DoFs with the new solve; only object, finger, and environment states are frozen. Old robot bodies never leak in as soft priors or Kimodo seeds.

### Human-Relationship Objective

Sixteen SMPL-X keypoints (pelvis, torso, shoulders, elbows, wrists, hips, knees, ankles) estimate morphological scaling from segment lengths, preserving relative motion, gait, and upper-limb direction while accounting for robot proportions.

Human keypoints plus floor anchors form an interaction mesh (tetrahedral adjacency when non-degenerate, explicit semantic edges otherwise). Local Laplacian shape deformation preserves spatial relationships alongside pelvis/torso tracking, temporal continuity, joint-limit avoidance, and gravity-aligned torso tilt regularization (baseline weight `80`).

### Support and Hard Constraints

Support phases are inferred from human foot height, horizontal/vertical velocity, and temporal smoothing (grounded support-gap fill enabled, tiptoe fallback disabled). Stance feet receive position/orientation anchors while swing feet maintain ground non-penetration.

Constraints cover dual-wrist position and SO(3) orientation, mechanical joint and velocity limits, stance feet, swing-foot clearance, selected self-collisions, full-scene distances, CoM support region, and baseline torso orientation / arm reachability bounds.

At each frame, constraints are linearized via Jacobians; wrist equalities are preserved in the particular/null-space decomposition, solved via a trust-region constrained quadratic approximation with projection and bounded nonlinear recovery as needed. Per-frame residuals, feasibility, and candidate diagnostics are logged (`fail_on_infeasible=False` saves diagnostic candidates without claiming infeasible frames passed).

### Scene Collision Semantics

External physical collisions are checked by default. Allowed contacts (e.g., hands on object, feet on floor) are defined by reviewed phases, regions, and contact modes with bounded penetration tolerances. Pairs whose distance Jacobian with respect to controllable body DoFs is zero under fixed wrist/fingers/object are excluded from the controllable subproblem as invariants, yet **still audited and reported**—which motivates downstream local physical hand repair.

Additional constraints register via `scene/extensions.py` without changing baseline math when inactive.

## 4. Full-Horizon Gait Optimization

Per-frame wrist constraints can push human foot noise into the root and legs, causing stance slip. `retarget/gait` solves a sparse full-horizon SQP with elastic slack variables:

- Inputs: the current Omni body solve, original human motion, and the same wrist targets.
- Support probabilities from human foot height/velocity are decoded with minimum-duration hysteresis; each stance interval shares one optimizable ground anchor.
- Objectives include human leg-segment directions, swing-foot height/trajectory, stance stability around shared anchors, smooth transitions, temporal continuity, and a weak posture prior toward Omni (`0.35` on general DoFs, `[0.2, 0.2, 2]` on root `xyz`).
- Wrist and scene constraints remain enforced; object and finger trajectories stay untouched.

An explicit `gait_initial` file may be passed to warm-start continuation; otherwise optimization starts from the current Omni trajectory. Because elastic slacks are allowed, convergence alone does not guarantee strict feasibility—the audit explicitly reports stance drift, foot height, double-flight frames, wrist residuals, CoM, velocities, and controllable vs. fixed collisions.

## 5. Physical Reference: 50 Hz Resampling + Local Hand Repair

Free/ball-joint rotations use SLERP and scalar joints/translations use linear interpolation without altering wall-clock duration (e.g., `169` frames at `24 Hz` -> `351` frames at `50 Hz`, `7.0 s`).

Local hand repair uses the exact same object collision geometry, palm geometry, and ten distal-phalanx convex hulls as RL. Per side, it optimizes `7` arm joints + `12` finger joints while freezing root, waist, legs, and object (bounded shifts: `0.16 rad` arm, `0.45 rad` fingers, within mechanical limits). Objectives balance hand-object penetration, active finger contact, hand/forearm environment clearance, wrist pose deviation, and temporal smoothness. Missing contacts generate local nearest-point anchors while preserving active phases rather than marking failed grasps inactive.

Baseline scales: penetration `0.1 mm` (allowing `~0.3 mm` micro-penetration), target contact `~-0.2 mm`, hand/arm-to-environment clearance `3 mm`, wrist position prior `4 mm`, rotation `0.04 rad`. Export maps joints by name, recomputes full-body and object FK/velocities/hand bases, asserts invariance of root/waist/legs/object, and saves both reference and compiled scene together.

## 6. MJLab RL

A single `env_cfg(task, motion)` directly builds all entities, sensors, commands, observations, rewards, and terminations without brittle task-config inheritance chains.

Every parallel world owns its own robot, object, and environment entities (tables use per-world mocap states offset by `env_origin`, isolating worlds even at `env_spacing=0`). The policy controls `29` body joints while fingers track the reference via PD; object motion is purely physical and never written per step (only reset writes reference robot/hand/object poses and velocities). Resets respect hard mechanical limits; soft-limit penalties use `0.9` of range.

Reference start frames follow a front-biased distribution keeping at least `100` frames remaining, weighted by `0.15 + (1 - normalized_time)^2`.

PPO baseline: `32`-step rollout, LR `3e-4`, entropy `0.002`, target KL `0.008`, initial action noise `0.35`, default `4096` envs/GPU × `8` GPUs × `10,000` updates (`32 × envs_per_gpu × num_gpus` samples/update, synchronized via RSL-RL/NCCL). Pretrained `--checkpoint` and continuation `--checkpoint --resume` are explicitly specified and recorded in `launch.json`.

## 7. Success Criteria and Visualization

Rewards and evaluation success criteria are kept strictly separate. The baseline has no place-and-release reward, yet evaluation independently measures sustained support on the target table, release, position error, linear speed, and angular speed.

Policy rollout evaluation captures after physics steps and before auto-reset, retaining only the first episode. Reaching the final reference frame, target-table contact, bimanual contact, and sustained stable placement are reported separately; frozen trailing display frames never count as physical hold duration.
