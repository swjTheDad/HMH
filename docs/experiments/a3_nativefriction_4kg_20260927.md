# AgiBot A3 Box & Chair Carrying: Native Friction and 4 kg Objects

This experiment configuration updates only physical contact friction and object mass/inertia parameters while keeping references, 27 reward terms, the 49-DoF body+hand residual policy, and shared training algorithms unchanged.

| Parameter | Setting |
|---|---|
| Robot foot, hand, shell sliding friction | `1.5` (native A3 Ultra T3.0 MJCF) |
| Robot torsional / rolling friction | `0.005 / 0.0001` (native) |
| Object, scene, ground sliding friction | `0.4` (task setting) |
| Random foot-friction override | Disabled (identical config in training & eval) |
| Box / Chair mass | `4.0 kg` each |
| Box principal inertia (`kg·m^2`) | `[0.10946466610667309, 0.10622457183546088, 0.03247039276788739]` |
| Chair principal inertia (`kg·m^2`) | `[0.23995775288329946, 0.1913678178423944, 0.15655846823466343]` |
| Compute | `4` GPUs per task (`832` envs/GPU) |
| Training | `20,000` PPO updates per task, seed `42`, random init |

Native friction values come from the pinned vendor MJCF and object masses are experimental assumptions rather than hardware measurements. Pass explicit material profiles (`configs/materials.indoor_v1.json` or custom native profile) and `object.mass_kg` in the task JSON; re-bind and validate `model_review.json` whenever task inputs or masses change.

## Launch Example

```bash
source env.sh
EXPERIMENT="${HMH_WORK_ROOT}/a3_nativefriction_4kg"
REFERENCE="${HMH_WORK_ROOT}/a3_references"

./bin/py-rl -m tasks.agibot_a3.rl.run \
  "$EXPERIMENT/case/task/task.json" "$REFERENCE/case/motion_50hz.npz" \
  "${HMH_WORK_ROOT}/new_experiment/case/run_v1" \
  --gpus 0 1 2 3 --num-envs 832 --iterations 20000 --hand-delta \
  --materials configs/materials.indoor_v1.json
```

Each workflow validates the GPU environment, runs an 8-update 4-GPU smoke test plus physical replay, discards the smoke checkpoint, and then launches full training from fresh random weights. Evaluation exports both simulated trajectories and translucent reference-overlay videos.
