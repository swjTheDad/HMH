# AgiBot A3 Ultra Native Hand and Reference Adaptation

Official robot model: <https://github.com/AgibotTech/A3-A3U-robot-model> (pinned commit `589f508ff357447c610a3f3004419035ddc8f153`, **A3 Ultra T3.0** with dexterous hands). Place vendor and derived robot files under `${HMH_DATA_ROOT}/assets/agibot_a3/{vendor,derived_v1}` (overridable via `A3_VENDOR_DIR` / `A3_DERIVED_DIR`). Original vendor URDF/MJCF files are never modified and retain their upstream license.

## Module Boundaries

- `assets.py`: Derives loadable A3 models without mutating pinned vendor files.
- `hand_model.py`: Defines native wrist frames, 10 active / 16 physical finger joints per hand, and passive mimic equalities.
- `hands.py`: Optimizes native dexterous hands against per-clip human hand geometry and contact regions.
- `scene.py`: Feeds native A3 foot soles, joint velocity limits, vendor self-collision exclusions, and wrist targets into whole-body trajectory optimization.
- `reference.py`: Exports 50 Hz named joints and FK velocities with independent verification.
- `trajopt_adapter.py`, `contact_projection.py`, `grasp_geometry.py`, `start_pose.py`: Stage A V3 whole-body retargeting adapter.

Native hand trajectories are recorded explicitly under `robot_adapter.json.native_hand_trajectory` (distinct from X-Hand's `inputs.hand_trajectory`). Exported `joint_names` lists the 51 native actuated joints; `physical_joint_names` lists all 63 physical joints including 12 passive finger mimic joints (2 neck joints stay at native zero in kinematic reference export).

## Running Native Hand & Whole-Body Retargeting

```bash
source env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl

./bin/py-retarget -m tasks.agibot_a3.hands SOURCE_TASK HAND_OUTPUT
./bin/py-retarget -m tasks.agibot_a3.run SOURCE_TASK HAND_OUTPUT/hand_trajectory.npz BODY_OUTPUT
```

Output directories must be fresh. Whole-body optimization enforces human gait tracking, dual-wrist poses, 95% reachability, native foot soles, dynamic support, mechanical position/velocity limits, and scene + native self-collisions using uniform settings across tasks.

Because linear joint interpolation does not preserve contact or clearance, use `resample_inputs` to resample source human/object/contact evidence to 50 Hz, re-solve hands, continue whole-body optimization with `--resample-from`, and export + audit:

```bash
./bin/py-retarget -m tasks.agibot_a3.resample_inputs SOURCE_TASK INPUT_50HZ
./bin/py-retarget -m tasks.agibot_a3.hands INPUT_50HZ/task.json HAND_50HZ
./bin/py-retarget -m tasks.agibot_a3.run INPUT_50HZ/task.json HAND_50HZ/hand_trajectory.npz BODY_50HZ --resample-from BODY_OUTPUT
./bin/py-retarget -m tasks.agibot_a3.reference BODY_50HZ/task.json BODY_50HZ/gait/candidate.npz REFERENCE
```

Foot-support phases are inferred at the original human sample rate and mapped onto exported timestamps rather than re-classified on interpolated frames. After hand fixes, continue in-task whole-body feasibility via `run --continue-from BODY_50HZ --updated-hands` (preserving input hashes).

Always verify `numerical_audit.json`, `reference/validation.json`, hand close-ups, and full videos before accepting a reference. Notice that `minimum_com_support_margin_m=-0.06` relaxes point-mass support by 6 cm and does not prove strict ZMP or torque feasibility—closed-loop physical dynamics belong to Stage B (`supermimic/`).

Unit tests: `./bin/py-retarget -m pytest -q tasks/agibot_a3 tasks/shared_trajectory`. Use `smoke_gpu.py` in the RL environment to verify MuJoCo-Warp loading (which strips the CPU-only libccd bit at runtime without mutating saved scenes).

## Diagnostics & Continuation Utilities

- `diagnose_tracking BODY MOTION OUTPUT`: Compares human init, whole-body init, and final pelvis/limb deviations.
- `snapshot BODY OUTPUT --preview`: Captures live intermediate solver overlays without stopping optimization.
- `run ... --from-initial BODY`: Reuses verified per-frame initialization in a fresh output directory after a failed full-horizon solve.
- `audit BODY_OUTPUT --motion CHECKPOINT --report SEPARATE_REPORT`: Independently audits any saved full checkpoint.

## Closed-Loop Dynamics & RL

For Stage B closed-loop dynamics (`SuperMimic-ObjWM-A3`), see [`../../README_JOINT_V3.md`](../../README_JOINT_V3.md), [`../../E2E_HUMAN2PHYSICS_README.md`](../../E2E_HUMAN2PHYSICS_README.md), and [`../../supermimic/README.md`](../../supermimic/README.md).

For historical native-friction 4 kg A3 RL experiment notes, see [`../../docs/experiments/a3_nativefriction_4kg_20260927.md`](../../docs/experiments/a3_nativefriction_4kg_20260927.md).
