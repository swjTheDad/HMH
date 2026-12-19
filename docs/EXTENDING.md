# Modules, Interfaces, and Extensions

## Module Responsibilities

| Directory | Inputs | Outputs / Responsibilities |
|---|---|---|
| `data` | JSON / NPZ | Schema validation, time/SE(3) utilities, atomic JSON I/O |
| `assets` | Official robot packages, collision manifests | Native MuJoCo robot specs |
| `scene` | Task entities & semantics | Full compiled scene, contact rules, distance constraints |
| `understanding` | Digital-human visual evidence, task, reward baseline | One-time model review, binding and coverage verification |
| `hands` | Object-local human hand geometry, CoACD, contact priors | Free-wrist X-Hand solve and world wrist targets |
| `retarget/omni` | Human motion, wrist targets, scene constraints | Per-frame G1 body solve and diagnostics |
| `retarget/gait` | Omni body solve, human gait | Full-horizon contact/gait refinement and plots |
| `physics` | Candidate trajectory, physical collision geometry | 50 Hz local hand repair and FK reference |
| `rl` | Task, reference, reward extensions | Standalone MJLab task, training, physical evaluation |
| `visualization` | Stage scenes, trajectories, metrics | MP4 renders, evidence sheets, HTML reports |
| `pipeline.py` | Explicit stage inputs | Orchestration only; no hidden optimization objectives or model calls |

Omni is decomposed into initialization, wrists, support, posture, arms, objectives, constraints, numerical solver, and diagnostics sharing one solver state.

## Adding Custom Rewards

Define and register rewards in your own Python module:

```python
from human2robot.rl.rewards import register_reward

@register_reward("my_task.object_height", description="Track actual object height", unit="dimensionless")
def object_height(env, command_name, height_m, sigma_m):
    command = env.command_manager.get_term(command_name)
    error = command.simulated_object_pos_w[:, 2] - height_m
    return (-(error / sigma_m).square()).exp()
```

Reference it in the task JSON via `plugin_modules: ["my_package.rewards"]` and `training.reward_changes`:

```json
{
  "name": "object_height",
  "operation": "add",
  "function": "my_task.object_height",
  "weight": 1.0,
  "params": {"command_name": "motion", "height_m": 0.8, "sigma_m": 0.1},
  "reason": "Example only: the reviewed task requires a measured transport height"
}
```

JSON never executes raw Python strings; custom reward modules are reviewed, tested Python code. Modifications to existing reward weights must also be declared as explicit `reward_changes` rather than editing the shared baseline.

Optional `phases: [[1.0, 2.0]]` gates a reward change by reference seconds. Always test custom reward functions on known multi-environment states for values, shapes, and finiteness before running simulation smoke tests.

A built-in general extension `human2robot.rl.mdp.joint_rewards` registers `reference.joint_position` to track explicit named reference joints independent of column indices; see [`LEG_JOINT_TRACKING.md`](LEG_JOINT_TRACKING.md).

## Adding Omni Constraints

Register a factory with `register_constraint(name)`. Each instance exposes `linearize(model, data, columns) -> (A, lower)` representing `A @ delta >= lower` over the active controllable DoF columns (express upper bounds as negated lower bounds).

Built-in `body_height` example:

```json
{
  "kind": "body_height",
  "params": {"body": "robot/torso_link", "minimum": 0.65},
  "reason": "Example of an explicit task-derived height bound"
}
```

Manual constraints go in `optimization.additional_constraints`; model-proposed constraints go in review `optional_constraints` and activate only when `use_model_constraints=true`.

Current generic extension audits report violations in meters; non-distance constraints should define an explicit length scale or extend the reporting interface rather than mixing radians with meters. Always test Jacobian signs, bounds, and infeasible cases. Never hide task-name branches, hardcoded root offsets, or per-frame hand tweaks inside plugins.

## Adding Scenes or Objects

Tables, boxes, and rigid XML entities share the same `EntityCfg` builder with arbitrary counts. Entity transforms define world pose; `top_z` for tables is relative to the entity origin, and parallel worlds add their own `env_origin`.

Free rigid bodies accept visual meshes plus CoACD convex parts; passively articulated objects accept explicit XML plus joint names/positions/velocities. Scene review `regions` bind semantic contact rules to named geometry/body regions rather than arbitrary CoACD part indices.

The current hand preparation adapter assumes a rigid grasped part; for articulated objects where the grasped sub-part moves independently, transform contact priors into that part's local frame in the data/kinematics adapter without duplicating PPO or Omni.

## Artifact Lifecycle

Inputs and historical baselines remain strictly read-only; each new experiment writes to a fresh run directory. Omni refuses to overwrite an existing candidate, and RL training requires an explicit `--resume` flag or a new directory. Modifying reviewed inputs, assets, rewards, or constraints invalidates previous model reviews.

Every stage can be re-run independently via CLI using NPZ/JSON/scene contracts. Interrupted `partial` checkpoints from Omni or gait are diagnostic/resume files and never impersonate completed candidates. Hand repair saves progress every 25 frames.
