# Shared Whole-Body Trajectory Optimization

Consumes co-registered metric human skeletons, world hand-base SE(3) targets, frozen object/finger trajectories, robot and scene collision geometry, and reviewed contact rules. Produces a full-horizon whole-body trajectory, shared stance-foot anchors, per-iteration residuals, and an independent numerical audit. Hand physical repair, 50 Hz export, and RL remain separate downstream stages.

```bash
source env.sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ./bin/py-retarget -m tasks.shared_trajectory.run \
  /path/to/task.json /path/to/new_run
```

The output directory must not exist yet. If `source_scene` / `source_scene_motion` are omitted on first onboarding, the entry point builds the scene automatically from the robot, object, environment, and hand inputs; in both cases, body initialization starts strictly from the human skeleton (never from a legacy robot body).

## Method Overview

1. **Initialization (`geometry.py`, `initial_pose.py`)**: Extracts limb directions, body heading, and step timing from the source human clip. Solves per-frame whole-body poses (pelvis, waist, legs, arms, temporary stance anchors) in parallel using the exact same wrist, foot, collision, and human-tracking equations as the global solver, preventing per-frame IK error propagation. Combines neutral-arm and neighbor seeds via full-horizon dynamic programming (plus forward/backward sweeps if velocity violations remain) before applying SO(3)+joint velocity projection.
2. **Full-Horizon Constrained Optimization (`optimizer.py`)**: Jointly optimizes all frame poses and per-stance shared foot anchors. Objectives track human leg-segment directions, swing trajectories, torso orientation, velocities, and accelerations; constraints enforce dual wrists, 95% reachability, stance feet, ground clearance, dynamic support, scene clearance, and self-collisions. Mechanical limits, elbow hyperextension bounds, and velocity caps have zero slack; quadratic elastic phases move toward feasibility followed by L1 exact-penalty refinement. Always inspect final true nonlinear residuals.
3. **Collision & QP Backend (`collision.py`, `qp.py`)**: Preserves native MJCF convex collision geometry and contact rules using FCL signed distances and Clarabel. Uses continuous axis-angle residuals with exact rotational derivatives and backtracking acceptance on true nonlinear residuals (finite differences for degenerate contacts).
4. **Independent Audit (`audit.py`)**: Re-runs FK to audit wrist errors, foot slip, joint/root velocities, leg accelerations, reachability, CoM, self-collisions, controllable collisions, and fixed input collisions. Passing numerical checks still requires visual review before downstream physics training.

### Key Physical Regularizers

- **Body path tracking**: Pelvis XY, normalized height, and foot-anchor priors scale with robot leg length (`6%`, `15%`, `8%`) and weight each foot-anchor prior by its stance sample count (invariant to sampling rate).
- **Grounded contact evidence (`contact_evidence.py`)**: Prevents noisy horizontal foot velocity from fabricating flight frames; double flight requires both feet `> 2%` leg length above source ground, and genuine flight clips are explicitly rejected by the flat-ground support model.
- **Step-width & non-crossing (`footsteps.py`)**: Compares inter-ankle spacing along both robot-pelvis and source-human lateral axes to prevent artificial foot crossing while preserving genuine human cross-steps.
- **Full-horizon acceleration limits**: Caps 6-DoF pelvis (`8 m/s^2`, `20 rad/s^2`) and leg/waist joint (`60 rad/s^2`) accelerations globally.
- **Variable-height point-mass balance (`balance.py`)**: Enforces division-free ZMP/moment inequalities with positive normal force and friction cones (following MIT Underactuated Robotics ZMP formulation) using sparse linear CoM coupling. Still omits angular momentum rate and actuator torque limits, which are verified in Stage B physics simulation.

## Outputs and Downstream Handoff

- `source_initial/candidate.npz`: Human-derived initial guess.
- `initial/before_velocity_projection.npz`, `initial/candidate.npz`, `initial/report.json`: Whole-body initialization and per-frame residuals.
- `gait/candidate.npz` & `gait/history.json`: Full-horizon solve (`qpos` full scene, `g1_qpos` body; object & fingers unchanged) and per-iteration nonlinear residuals.
- `numerical_audit.json` & `status.json`: Exit code `2` (`numerical_constraints_not_met`) if body checks fail; otherwise marked ready for visual review.

Re-audit or compare trajectories in the same scene:

```bash
./bin/py-retarget -m tasks.shared_trajectory.audit /path/to/new_run/task.json \
  /path/to/comparison.json /path/to/old/candidate.npz /path/to/new_run/gait/candidate.npz
```

Continue an existing solve with 30 additional L1 refinement iterations in a fresh directory:

```bash
./bin/py-retarget -m tasks.shared_trajectory.run /path/to/previous/task.json \
  /path/to/refined --continue-from /path/to/previous
```

Hand off visually approved body candidates to 50 Hz reference export and local hand repair:

```bash
./bin/py-retarget -m human2robot.cli reference /path/to/new_run/task.json \
  --motion /path/to/new_run/gait/candidate.npz --output /path/to/new_reference
```
