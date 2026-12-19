# Cross-Server Reproduction Guide (HMH)

This guide explains how to reproduce the unified **HMH** (`Human -> Meta-Human -> Humanoid`) pipeline on a fresh Linux GPU server using Sol (Codex CLI) and/or Neon (Antigravity `agy` CLI), with zero symlinks and zero hardcoded paths.

---

## 1. Clone HMH & Prepare External Data/Weights

```bash
git clone <YOUR_HMH_REPO_URL> HMH
cd HMH
```

Place downloaded model weights, robot assets (AgiBot A3 Ultra, Unitree G1 + X-Hand), SMPL-X models, and cloned external perception repositories according to [`configs/external_manifest.json`](configs/external_manifest.json):
- Weights & robot assets under `${HMH_DATA_ROOT}` (e.g., `./data` or `/path/to/hmh_data`)
- Upstream perception repos (`sam3`, `da3`, `human3r`, `hunyuan2mv`, `dinov2`, `moge`, `hamer`, `sapiens`) under `${HMH_EXTERNAL_ROOT}` (default: `video_recon/external/`)

---

## 2. Install Environments & Bind Local Paths

Install the worker environments (see [`video_recon/environments/README.md`](video_recon/environments/README.md) and [`video_recon/docs/INSTALL.md`](video_recon/docs/INSTALL.md)) plus the optimization/RL environments (`pyproject.toml` and `supermimic/`).

Then run `pipeline/setup_local_paths.py` once to emit `workflow_runtime.local.json` and `activate_hmh_env.sh` (without creating symlinks):

```bash
python3 pipeline/setup_local_paths.py \
  --data-root /path/to/hmh_data \
  --hmh-repo . \
  --cari4d-python /path/to/recon/bin/python \
  --h2r-python /path/to/retarget/bin/python \
  --sm-python /path/to/supermimic/bin/python \
  --torchrun-bin /path/to/supermimic/bin/torchrun

source /path/to/hmh_data/activate_hmh_env.sh
./bin/check-env
```

---

## 3. Three Entry Points for Reproduction

### Entry A — Closed-Loop Physics Evaluation & PBR MP4 Rendering (~2 min on 1 GPU)

Using packaged Stage B clips and a trained `SuperMimic-ObjWM-A3` checkpoint:

```bash
./bin/py-supermimic -m supermimic.scripts.eval_objwm_a3 \
  --run "${HMH_DATA_ROOT}/robot_and_rl_ckpts/supermimic_v51_ckpts/mop_6clip_v5_polish" \
  --clip "${HMH_DATA_ROOT}/raw_and_handoff/stage_b_clips/t3_01/clip.json" \
  --checkpoint step_0002500 --policy learned_ema --seed 2 --num-envs 64 \
  --out "${HMH_WORK_ROOT}/eval_t3_01"

./bin/py-supermimic pipeline/step4_export_dynamic_success_mp4.py \
  --clips-dir "${HMH_DATA_ROOT}/raw_and_handoff/stage_b_clips" \
  --rollout-root "${HMH_WORK_ROOT}/eval_root" \
  --episodes t3_01 \
  --out-dir "${HMH_WORK_ROOT}/mp4_out"
```

### Entry B — Downstream Pipeline from `cluster_handoff.json` (Stage 0b -> Stage 4)

Runs metric shared-room packaging -> Scene Agent PBR room/object build -> Stage A 50 Hz retargeting -> Stage B RL training -> PBR MP4 export:

```bash
./bin/py-retarget pipeline/run_e2e_human_to_mp4.py \
  --cluster-handoff "${HMH_DATA_ROOT}/cluster_handoff_t3.local.json" \
  --work-root "${HMH_WORK_ROOT}/work_t3" \
  --from-stage package_human \
  --to-stage render_mp4
```

### Entry C — Full 7-Stage Pipeline from Raw Monocular `.mp4` Videos (Sol / Neon)

*(Requires `codex` CLI for Sol and/or `agy` CLI for Neon; set `HMH_SOL_MODEL` / `HMH_NEON_MODEL` as needed, or pass `--no-codex` when running Neon-only.)*

```bash
./bin/py-retarget pipeline/run_e2e_human_to_mp4.py \
  --videos /path/to/raw_videos/t3/*.mp4 \
  --task-group t3 --family mop --mass-kg 0.65 \
  --upstream-code "${OBJ_RETARGET_CODE_DIR}" \
  --work-root "${HMH_WORK_ROOT}/work_t3_from_raw" \
  --from-stage reconstruct_video \
  --to-stage render_mp4
```
