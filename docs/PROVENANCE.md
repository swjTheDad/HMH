# Code Provenance and Scope

`HMH` unifies the iterated **Human -> Meta-Human -> Humanoid** modules into a clean, self-contained repository without runtime dependencies on external host checkouts:

- `video_recon/` (`obj_retarget`): Staged monocular video-to-Meta-Human reconstruction (`P0–P11`) with **Sol** (Codex) and **Neon** (AGY) agent backends, shared indoor room registration, 6-DoF object refinement, SMPL-X body/hand fitting, contact audit, and `cluster_handoff.json` export.
- `src/human2robot/retarget/omni`: Grounded whole-body + torso-tilt retargeting core, split by responsibility with zero legacy robot `qpos` warm-start leaks.
- `src/human2robot/retarget/gait`: Full-horizon human gait and contact SQP solver and auditor.
- `src/human2robot/hands`: Object-local source-contact dexterous hand optimizer with standalone URDF/FK and task-generic contact/penetration objectives.
- `src/human2robot/physics/hand_repair.py`: Local wrist/finger physical contact repair parameterized by task object and environment entities.
- `src/human2robot/rl/mdp`: Expanded object, hand, contact, and foot tracking rewards and commands with clean mechanical-limit reset handling.
- `supermimic/`: `SuperMimic-ObjWM` SE(2) object- and contact-aware world model and closed-loop humanoid policy training/evaluation.
- Robot packages (AgiBot A3 Ultra, Unitree G1 + RobotEra X-Hand v1.3), SMPL-X models, and third-party perception weights live externally under `${HMH_DATA_ROOT}` with upstream licenses preserved.

`tools/import_tray_baseline.py` is an optional historical migration adapter and is not executed during normal pipeline runs.
