# HMH End-to-End Video-to-Physics Loco-Manipulation

Connected end-to-end pipeline inside the unified **HMH** repository taking **raw monocular human videos or task video clusters (`*.mp4`)** — via `video_recon/` (`cluster_handoff.json`, powered by **Sol** and **Neon**) — all the way to **zero-teleport dynamically successful 63-DoF AgiBot A3 Ultra trajectories with PBR-textured 3D room & object rendering (`.npz` + `50 Hz .mp4`)**.

---

## Connected Two-Repository Pipeline Architecture

```mermaid
flowchart LR
    V["0a. Raw Video Cluster (*.mp4)\n(full_obj_human-retaget)"] -->|"run_cluster_and_export.py"| H["cluster_handoff.json\n(SMPL-X/MANO + 6D Obj + Room)"]
    H -->|"step0_package_human_task.py"| B["0b. Unified Metric Task\n(task.json + CoACD Hulls)"]
    B -->|"step0b_build_room_scene_agent.py"| R["0c. Scene Agent 3D Room + Object\n(Dual-Layer + Auto-UV PBR + 4 Gates)"]
    R -->|"step1_retarget_stage_a.py"| C["1. Stage A 50 Hz Reference\n(12-Patch Hand + ZMP + BoxQP)"]
    C -->|"step2_prepare_and_gate_stage_b.py"| D["2. Audited ObjWM Clips\n(Start Audit + CUDA Zero Gate)"]
    D -->|"step3_train_and_select_v51.py"| E["3. SuperMimic-ObjWM-A3 v5.1\n(SE(2) WM + Actor EMA + Polish)"]
    E -->|"step4_export_dynamic_success_mp4.py"| F["4. Dynamic-Success Rollout\n(.npz + PBR Clean & Paired .mp4)"]
```

### Unified Pipeline Modules
1. **`video_recon/` (Stage 0: Human -> Meta-Human)**:
   - Reconstructs shared 3D indoor room planes (`shared_environment/scene.json`), metric-registered 6D object trajectories, object meshes, and bimanual SMPL-X / MANO contact tracks from monocular `.mp4` video clusters using **Sol** (`codex`) and **Neon** (`agy`).
   - Emits portable `cluster_handoff.json` (`schema: "obj-human-to-robot-cluster/v1"`) via `video_recon/scripts/run_cluster_and_export.py`.
2. **`src/human2robot/`, `tasks/`, `supermimic/`, `pipeline/` (Stages A & B: Meta-Human -> Humanoid)**:
   - `human2robot/` — Stage 0 & Stage A kinematic/contact retargeting (`tasks/agibot_a3/{hand_retarget, wholebody_retarget, scene_agent}`), including **`scene_agent/object_texturing.py`** (zero-perturbation automatic UV unwrapping for UV-less `.obj` meshes + multi-frame human-occlusion-aware video back-projection & multi-part PBR baking), whole-body support-polygon CoM projection & waist comfort regularization, and 3D prop primitives (`PlanarPanelSpec`, `OrientedBoxSpec`, `CylinderSpec`, `FrustumSpec`).
   - `supermimic/` — Stage B `SuperMimic-ObjWM-A3 v5.2` (`SE(2)` local `GenCoord` world model with 13-slot hand + forbidden lower-body contact awareness, 1-tick delayed replay termination + imagined `term_prob` collision gating, object-frame wrist+palm alignment, `Polyak Actor EMA 0.997`, gentle `6% / 44% / 50%` per-clip stratified `ReturnSampler`, `--video-mode best_success`).
   - `configs/` — Portable `a3_task_template.json`, visual physics priors (`visual_physics_priors.json`), compliant hand-pad material specs, and validated dual-layer PBR room & object packages (`rooms/t2_room_pkg`, `rooms/t3_room_pkg`).
   - `pipeline/` — Modular 7-stage scripts (`step0`, `step0b`, `step1`..`step4`) and master orchestrator `run_e2e_human_to_mp4.py`.

---

## Quick Start

### 0. Cross-Server Data & Checkpoint Setup
Place downloaded 3D reconstruction weights, AgiBot A3 Ultra robot assets, external perception repositories, and optional checkpoints under `${HMH_DATA_ROOT}` according to [`configs/external_manifest.json`](configs/external_manifest.json) (see [REPRODUCE_ON_NEW_SERVER.md](REPRODUCE_ON_NEW_SERVER.md)):
```bash
python3 pipeline/setup_local_paths.py \
  --data-root /path/to/hmh_data \
  --hmh-repo .
source /path/to/hmh_data/activate_hmh_env.sh
```

### 1. Single-Command Full Pipeline (`Raw Monocular Videos -> PBR Dynamic-Success .mp4`)
```bash
python pipeline/run_e2e_human_to_mp4.py \
  --videos /path/to/task_videos/*.mp4 \
  --task-group my_task \
  --family box \
  --mass-kg 0.85 \
  --upstream-code /path/to/full_obj_human-retaget \
  --work-root ./work_my_task \
  --from-stage reconstruct_video \
  --to-stage render_mp4
```

### 2. Run From an Exported `cluster_handoff.json`
```bash
# Step A (in `full_obj_human-retaget`): export `cluster_handoff.json` from reconstructed videos
"$CARI4D_PYTHON" scripts/run_cluster_and_export.py \
  --scan-roots /path/to/runs/my_batch \
  --shared-scene /path/to/shared_environment/scene.json \
  --task-group my_task --family box \
  --out-handoff /path/to/cluster_handoff.json

# Step B (in `human_robot_control`): run packaging + Scene Agent PBR room/object + Stage A + Stage B -> MP4
"$H2R_PYTHON" pipeline/run_e2e_human_to_mp4.py \
  --cluster-handoff /path/to/cluster_handoff.json \
  --work-root ./work_my_task \
  --from-stage package_human \
  --to-stage render_mp4
```

### 3. Stage-by-Stage Execution
```bash
# Stage 0b (`package_human`): Package cluster_handoff.json into unified shared-room metric task.json
"$H2R_PYTHON" pipeline/step0_package_human_task.py \
  --cluster-handoff ./work/cluster_handoff.json \
  --tasks-dir ./work/tasks_shared --no-evidence

# Stage 0c (`build_room`): Automated Scene Agent 3D room + UV/PBR object baking + 4-gate audit
"$H2R_PYTHON" pipeline/step0b_build_room_scene_agent.py \
  --tasks-dir ./work/tasks_shared \
  --rooms-out ./work/rooms --gpu-id 4

# Stage 1 (`retarget_a`): Fast universal 50 Hz 12-patch hand + 30 Hz ZMP gait + 50 Hz BoxQP whole-body retarget
A3_TASKS_DIR=./work/tasks_shared A3_CLUSTER_HANDOFF=./work/cluster_handoff.json \
  "$H2R_PYTHON" pipeline/step1_retarget_stage_a.py \
  --out-root ./work/stage_a_refs --objwm-out ./work/objwm_raw

# Stage 2 (`prepare_b`): FP32 mimic packaging + static-support start audit + 64-world CUDA zero preload gate
A3_E2E_WORK_ROOT=./work A3_TASKS_DIR=./work/tasks_shared \
  "$SM_PYTHON" pipeline/step2_prepare_and_gate_stage_b.py \
  --work-root ./work --stage-a-refs ./work/stage_a_refs --tasks-dir ./work/tasks_shared

# Stage 3 (`train_b`): Multi-GPU SuperMimic-ObjWM-A3 training (Pilot Gate + S1 sweep + Stratified Polish)
A3_E2E_WORK_ROOT=./work A3_TASKS_DIR=./work/tasks_shared \
  "$SM_PYTHON" pipeline/step3_train_and_select_v51.py --work-root ./work

# Stage 4 (`render_mp4`): Verify 0-teleport closed-loop physics & export PBR-dressed .npz + 50 Hz .mp4s
A3_E2E_WORK_ROOT=./work A3_TASKS_DIR=./work/tasks_shared \
  "$SM_PYTHON" pipeline/step4_export_dynamic_success_mp4.py \
  --clips-dir ./work/clips --runs-dir ./work/runs --include-sweep-top-k 3 \
  --out-dir ./work/dynamic_success_mp4
```

---

## Visual PBR Room & Object Reconstruction Previews

| Corrugated Box (`t2_01`, Video-Baked Carton + Corridor PBR) | Sponge Mop (`t3_01`, 3D Microwave, 3D Broom & Clean PVA Mop) |
|---|---|
| ![t2_01 PBR dynamic success](docs/preview_pbr_renders/t2_01_clean_960x720.jpg) | ![t3_01 PBR dynamic success](docs/preview_pbr_renders/t3_01_clean_960x720.jpg) |

| Mop & Wastebasket Corner (`t3_02`, `2.01 cm` Mean Obj Error) | Scene Agent 3D Prop & Object Close-Ups (`t3_room_pkg`) |
|---|---|
| ![t3_02 PBR dynamic success](docs/preview_pbr_renders/t3_02_clean_960x720.jpg) | ![t3 prop details](docs/preview_pbr_renders/t3_prop_details_board.jpg) |

---

## 12-Clip Benchmark Summary (`v4` vs `v5.1`, 64 Worlds/Clip, 0 Mid-Episode Object Writes)

| Suite | `v4` Return (`S2`) | `v4` Uniform Polish (`S2`) | **`v5.1` Phase 1 (`S2`)** | **`v5.1` Stratified Polish (`S2`)** | **`v5.1` Unseen `S3 = 3`** | Episodes w/ Verified Dynamic-Success `.mp4` |
|---|---|---|---|---|---|---|
| **Box (`t2_01..t2_06`)** | 13.80% (53/384) | 34.90% (134/384) | **46.09%** (177/384) | **51.04%** (196/384) | **51.04%** (196/384) | **6 / 6 (100%)** |
| **Mop (`t3_01..t3_06`)** | 65.62% (252/384) | 53.65% (206/384) | **78.39%** (301/384) | **80.73%** (310/384) | **83.33%** (320/384) | **6 / 6 (100%)** |
| **All 12 Clips** | 39.71% (305/768) | 44.27% (340/768) | **62.24%** (478/768) | **65.89%** (506/768) | **67.19%** (516/768) | **12 / 12 (100%)** |
