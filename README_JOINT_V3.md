# A3 Joint V3: Whole-Body Retargeting (Stage A V3) + Closed-Loop Dynamics (Stage B Universal V2)

This standalone workspace implements the **Joint V3** whole-body retargeting + closed-loop MuJoCo/Warp dynamics pipeline for the AgiBot A3 humanoid across all 20 real-world manipulation clips (`t2_01..06`, `t3_01..06`, `c1_01/03/05/07`, `c1_02/04/06/08`).

## Architecture Overview

1. **Stage A V3 — Robust Whole-Body Kinematic Retargeting**
   - `src/human2robot/trajopt/terms.py`, `config.py`, `initialization.py`
     - True signed `SO(2)` heading residual (`atan2(det, dot)`) with exact analytical Jacobian (eliminates 180° flip singularities and `77°–153°` hip-yaw twists).
     - Bilateral `hip_yaw` comfort hinge (`35°` onset) + relaxed A3 free-arm neutral & posterior shoulder guard.
     - Target-speed-weighted `static_com` inward margin (`12 mm`) for balanced standing/squatting under noisy monocular Meta-Human inputs.
     - Moving-object-aware `terminal_vel` damping (`6` frames) so stationary endings decelerate smoothly while moving-carry endings avoid brick-wall object shocks.
     - Whole-body `pelvis retreat` + `knee_z >= 0.14 m` initialization guard (never splits/merges arm seeds).
   - `tasks/agibot_a3/grasp_geometry.py`, `start_pose.py`, `contact_projection.py`, `trajopt_adapter.py`, `exporter.py`
     - Bounded holding-only `project_grasp_surface` (`max_wrist_shift_m = 0.025 m`).
     - Yaw-aligned `prepend_stand()` + stationary-ending `append_settle()` (`0.30 s` balanced foot-landing & pelvis-centering tail activated strictly when `end_obj_spd <= 0.10 m/s`).
     - Native CCD margin-aware `ContactProjection` (`ProjectionTolerances`) with fast finger pre-relaxation, OSQP non-grasp `near_ineq` barriers, and LM trust-region fallback.

2. **Unified Bridge — Stage A V3 → Stage B Universal V2 Packing**
   - `pipeline/pack_joint_v3_clips.py`
     - Single universal C² wrench-derived `preload_offset` (`take_up=0.12`, `squeeze_force_n=14.0`, `support_share=0.60`, `arm_cap_rad=0.045`, release taper).
     - Explicit Stage A `stance_phase` and `frame_kind` (`prefix | source | settle`) exported into every `clips/<ep>/motion_objwm.npz`.
     - V2-plant (`body_finger_v2`) coverage-aware start certifier (`96.6%–100.0%` grasp-frame coverage across all 20 clips).
     - Portable 4-suite manifests in `configs/suites/{t2,t3,c1_sol,c1_neon}.json`.

3. **Stage B — Closed-Loop Dynamics (`universal_v3`)**
   - `supermimic/src/supermimic/scripts/train_objwm_a3.py`, `eval_objwm_a3.py`
   - `supermimic/src/supermimic/tasks/a3/{assets.py,env_cfg.py,motion.py,mdp.py}`, `utils/tracking_reward.py`, `recipes.py`
     - Decoupled `body_finger_v2` PD plant (`40 ms / 0.60` body, `25 ms / 0.80` fingers, `40 ms / 1.0` neck).
     - Unified `hand_object_grasp` (`1.5 / 0.06 m`) + `contact_consistency` (`1.0`) + `smooth_mode=leg_rate_stab_flat` (exact sim–WM parity: pelvis roll rate + planted sole XY slip + $C^\infty$ Charbonnier stance-foot flatness) + clip-end critic/WM masking (`mask_clip_end=True`) + `tail_sample_share=0.06`.
     - `ReturnSampler` (`--sampling-mode return`: equal per-clip allocation, 50% low-return hard-phase focus, 6% start + 6% tail) + `policy_hold_cosine` (`2e-4` hold through 70% / 35k, smooth cooldown to `8e-5` through 50k), `replay_ratio=16`, `policy_horizon=32`, `wm_horizon=8`.

## Reproducible End-to-End Commands

```bash
# 0. Activate isolated environment (sets OMP/OPENBLAS/MKL threads=2 & local PYTHONPATH)
source env.sh

# 1. Run CPU unit tests (Stage A + Stage B)
./bin/py-retarget -m pytest tests/ -q
CUDA_VISIBLE_DEVICES="" ./bin/py-supermimic -m pytest supermimic/tests/test_objwm.py supermimic/tests/test_recipes_and_v2.py supermimic/tests/test_a3_control.py -q

# 2. Re-retarget all 20 clips (Stage A V3) & render visual audit sheets
./bin/py-retarget pipeline/run_stage_a_v3_all20.py --workers 10
./bin/py-retarget pipeline/render_stage_a_v3_sheets.py

# 3. Pack all 20 Stage A V3 references into Stage B Universal V2 clip bundles
./bin/py-supermimic pipeline/pack_joint_v3_clips.py --stage-a-dir runs/stage_a_v3_all20

# 4. Train Stage B Universal V3 on any portable suite manifest (example: t2 on 4 GPUs)
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=0,1,2,3 ./bin/torchrun-supermimic \
  --standalone --nproc_per_node=4 --master_port=29620 \
  -m supermimic.scripts.train_objwm_a3 \
  --clip configs/suites/t2.json \
  --out runs/stage_b_v31/t2_v31_s0 \
  --recipe universal_v3 --sampling-mode return \
  --policy-lr 2e-4 --wm-lr 2e-4 --policy-horizon 32 --wm-horizon 8 \
  --save-interval 2500 --snapshot-every 2500 \
  --num-envs 1024 --minutes 150 --seed 0

# 5. Run 6-axis + strict physical-stability held-out evaluation (worst-clip s1 selection -> s2+s3)
./bin/py-supermimic pipeline/eval_joint_v3_6axis.py \
  --suite t2 --select-by worst_clip_sr --no-videos \
  --arms t2_v31_s0:runs/stage_b_v31/t2_v31_s0:step_0020000,step_0025000,step_0030000,step_0035000,step_0040000,step_0045000,step_0050000 \
  --out-json runs/eval_v3/reports_v31/t2_v31_6axis.json

# 6. Render 4x5 camera preview grid & complete 20-clip front-view MP4
./bin/py-supermimic pipeline/render_joint_v3_20clips.py --preview-only
./bin/py-supermimic pipeline/render_joint_v3_20clips.py
```
