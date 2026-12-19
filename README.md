# HMH: Human -> Meta-Human -> Humanoid

[![arXiv](https://img.shields.io/badge/arXiv-2612.23185-b31b1b.svg)](https://arxiv.org/abs/2612.23185)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

> [!NOTE]
> **An Honest Note Before You Start**
>
> This repository was completed **prior to the release of GPT-6.3 Astra**. Built around earlier agent models (**Sol** and **Neon**), this multi-stage harness carries two real drawbacks: **high token consumption** and **long wall-clock runtime**.
>
> With the release of **GPT-6.3 Astra**, this entire harness framework has essentially become a **pure intellectual exercise**. If you actually want **higher-quality 3D reconstructions and physically verified humanoid dynamics data — generated cleanly and in bulk at a fraction of the time and complexity** — skip the heavy orchestration here, launch a fresh **Codex** session (`codex`) with **GPT-6.3 Astra** in a workspace containing your inputs, and run the two universal prompts below directly.

### Quick Alternative: Two Universal Prompts for Codex (GPT-6.3 Astra)

Put your inputs in a clean working directory (no external framework required) and launch Codex with either or both of the prompts below.

#### Stage 1 — Raw Monocular Video Cluster -> Shared 3D Room, Object & SMPL-X Digital Humans

```markdown
Workspace inputs (in the current working directory):
1. A cluster of raw monocular human manipulation videos: `./input/*.mp4`
2. The SMPL-X body model: `./smplx/SMPLX_MALE.pkl` (or your SMPL-X model file)

Key premise:
All videos in `./input/` were captured in the **same real indoor physical environment** interacting with the **same physical object**. Exploit cross-video shared static room geometry, object geometry, and metric scale.

Goal:
Starting completely from scratch using only these videos and the SMPL-X model, reconstruct a **visually realistic, physically realistic, metric-scale (meters)** 3D representation for the entire cluster — paying special attention to the **physical realism of hand-object interaction** — including:
- The shared 3D indoor environment across the cluster;
- The shared 3D moving object geometry (rigid or articulated) and its per-frame 6-DoF (and/or joint) trajectory in every clip;
- Per-frame SMPL-X full-body motion and fine-grained wrist, palm, and finger kinematics, with realistic hand-object contact, envelopment, load-bearing support, and penetration-free interaction.

Deliverables (under `./outputs/`):
1. Shared 3D environment mesh, object mesh, and metric scale calibration in `./outputs/shared/`; per-clip camera parameters, SMPL-X parameters, and per-frame object poses in `./outputs/<clip_id>/`.
2. Synchronized side-by-side comparison videos `./outputs/<clip_id>/comparison.mp4` matching each source clip's frame count and frame rate (left: original video; right: reconstructed room + object + SMPL-X rendered from the same camera; optionally include close-up hand-interaction comparisons `hands_comparison.mp4`), plus an aggregated cluster comparison video `./outputs/cluster_comparison.mp4`.
3. `./outputs/summary.md` summarizing your approach, how shared environment/object structure was leveraged, and your visual/physical self-checks.

Work independently inside the current directory using available Python/PyTorch/CUDA, Blender, and FFmpeg tools. Aim for the highest visual and physical fidelity across every clip, and begin immediately.
```

#### Stage 2 — Human Videos + 3D Digital Humans -> Physically Verified Closed-Loop Humanoid Dynamics Data

```markdown
Workspace inputs (in the current working directory):
1. Robot MJCF/XML model with self-contained meshes loadable directly in MuJoCo: `./robot/<robot>.xml`
2. Original raw human videos: `./raw_videos/*.mp4`
3. Reconstructed 3D digital-human demonstrations and shared 3D indoor environment from Stage 1: `./human_demos/` (`shared/` with room mesh/textures, object mesh, and metric calibration; per-clip SMPL-X full-body + dexterous hand poses, hand-object contact priors, and per-frame object 6-DoF/joint trajectories; plus `./smplx/` if needed).

Core Task Semantic (strictly preserve — never drift or alter):
- Task: `<Describe the exact single shared manipulation semantic of the video cluster, e.g., move the box from its initial location to against the wall / push the chair under the desk>`

Multi-Source Priors:
- **Raw videos (`./raw_videos/`) are the primary ground truth for motion style, naturalness, and inter-clip diversity**: opening/closing posture, body orientation, stepping style, smooth weight transfer, and real differences across clips.
- **3D digital humans (`./human_demos/`) supply three per-frame spatial priors**: (1) whole-body path, heading, torso, and upper-limb motion trends; (2) per-frame dexterous hand-object interaction (wrist-to-object 6-DoF, palm normal, opposable thumb and individual finger articulation); (3) per-frame object trajectory and metric 3D room/object geometry.
- **Lower-body correction rule**: Clean up monocular SMPL-X foot slip/hovering only as needed to establish real bipedal load-bearing contact — never discard per-frame full-body motion, multi-finger hand priors, or object trajectory priors.

Design Priorities (Explicit Trade-off Hierarchy):
1. **Priority 1 (Highest) — Stable, Unhurried Bipedal Gait + Gentle Pre-Shaped Multi-Finger Contact + Strict Task Semantic**:
   - Smooth center-of-mass transitions and clean foot liftoff/landing — no rushed stumbling, heavy foot-stomping, abrupt torso whipping, or phase-switch twitching; keep 30 Hz body and hand angular acceleration/jerk close to human levels.
   - Decelerate and **pre-shape** the hands naturally before contact so fingers establish gentle, stable envelopment/placement without slapping or knocking the object away. Map wrist-object pose, palm orientation, thumb opposition, and individual finger curls from the digital-human hand priors (including relaxed idle-hand posture) — never collapse fingers into a flat paddle or 1–2 DoF binary trigger, and never alter original room/object dimensions to ease grasping.
   - Zero falls, zero wall/furniture collisions, and reliable completion of the core task semantic.
2. **Priority 2 (Bounded Slack in Service of Priority 1)**:
   - **Timing slack**: Allow each trajectory to run naturally at `1.00x–1.20x` the source human duration (up to ~`1.25x` if needed) to buy calm stepping, weight transfer, and pre-contact deceleration — never pad time by standing still.
   - **Object tracking margin**: Preserve initial object pose (unless a verified static penetration or kinematic impossibility requires a minimal documented adjustment) and maintain clean path/orientation control with stable post-release settling, while allowing reasonable tracking tolerance (~`4–8 cm` position, ~`8–12 deg` orientation). Never sacrifice bipedal balance or induce violent wrist/foot impacts just to squeeze object error down to 1 cm.

Two-Phase Deliverables (under `./outputs/`):
- **Phase 1 — 1-to-1 Matched Demonstrations (`./outputs/matched/`)**:
  Reproduce every source clip in closed-loop MuJoCo simulation inside the reconstructed room and render `./outputs/matched_comparison.mp4` (left: raw human video; right: `1x` real-time robot simulation, clearly annotating duration ratio when slightly slower). Preserve genuine clip-to-clip variation (no templated state-machine loop), match `t=0` stance/heading (no reversed facing or pre-crouching), and visually self-inspect both full-body sequential filmstrips (`0%–100%`) and close-up keyframe comparisons of `digital-human hand + object` vs. `robot hand + object` before proceeding.
- **Phase 2 — Large-Scale Same-Semantic Generalization (`./outputs/dataset/`)**:
  Generate `<N>` (e.g., `500`, scalable to `2,000+`) closed-loop verified trajectories preserving the exact core semantic and Phase 1 gait/contact quality across diverse: (1) reachable robot starting positions and headings; (2) object initial poses, scales, masses, and friction coefficients; and (3) manipulation styles/approaches/handedness drawn from the human demonstrations, paired with natural-language instructions and phase annotations in `./outputs/instructions.jsonl`.

Zero-Cheat Physics & Standalone Replay Verification (Non-Negotiable):
- Standard MuJoCo forward stepping (`mj_step` / `mujoco_warp`), gravity `-9.81 m/s^2`, zero weld/adhesion constraints, zero virtual external forces (`xfrc_applied == 0`, `qfrc_applied == 0`), zero mid-rollout `qpos` overrides, and zero edits to original robot masses, inertias, kinematics, or joint/torque limits (at most faithful STL-conforming hand collision proxies verified by assertion).
- Provide a standalone `./outputs/replay_verify.py` (importing no planner or controller) that replays **every** delivered trajectory purely from initial state + recorded `ctrl` via `mj_step` and writes `./outputs/verify_report.json` quantifying: physics pass rate, peak foot-landing & initial-contact forces, torso tilt/angular velocity, 30 Hz jerk vs. human, duration ratios, `t=0` heading & phase alignment, cross-clip diversity vs. human, contact wrist/palm error & active multi-finger PCA dimensionality, object pose RMSE & residual settling velocity, and generalization coverage.
- Also output `./outputs/showcase_grid.mp4`, `./outputs/closeup_hands.mp4`, `./outputs/manifest.json`, and `./outputs/summary.md`.

Work cleanly and independently inside the current directory. Prioritize calm bipedal stability and gentle multi-finger contact in Phase 1, visually verify your results, and then generate the full Phase 2 dataset.
```

---

## About This Repository (Pre-6.3 Sol / Neon Harness)

**HMH** is a unified, end-to-end **Human -> Meta-Human -> Humanoid** video-to-physics loco-manipulation pipeline powered by the **Sol** (Codex CLI) and **Neon** (Antigravity `agy` CLI) agent backends. It transforms raw monocular human manipulation videos (`*.mp4`) into metric 3D digital-human interactions (SMPL-X + 6-DoF object + shared indoor environment + contact targets), retargeted whole-body humanoid references, and closed-loop physically simulated humanoid control policies (`SuperMimic-ObjWM`).

---

## Pipeline Overview

<p align="center">
  <img src="docs/assets/pipeline_overview.png" alt="HMH Pipeline Overview: Human -> Meta-Human -> Humanoid" width="100%">
</p>

### Unified Monorepo Layout

| Directory | Stage | Role |
|---|---|---|
| `video_recon/` | **Human -> Meta-Human** | `obj_retarget` staged reconstruction (`P0–P11`) supporting **Sol** (`codex`) and **Neon** (`agy`) agent backends, shared room registration, 6-DoF object pose refinement, SMPL-X body & dexterous hand fitting, contact audit, `cluster_handoff.json` export, and standalone delivery verification (`video_recon/scripts/delivery_check/`). |
| `src/human2robot/` & `tasks/` | **Meta-Human -> Humanoid (Stage A)** | Whole-body kinematic and contact retargeting for **AgiBot A3** (51-DoF + passive finger mimicry, Stage A V3 block-banded Gauss-Newton TrajOpt + ContactProjection) and **Unitree G1 + RobotEra X-Hand v1.3**, plus Scene Agent dual-layer 3D room & auto-UV PBR object baking. |
| `supermimic/` | **Humanoid Closed-Loop Dynamics (Stage B)** | `SuperMimic-ObjWM` SE(2) object- and contact-aware world model + RL policy training, validation-only selection, and 0-teleport closed-loop MuJoCo-Warp rollout & evaluation. |
| `pipeline/` | **End-to-End Orchestration** | Modular CLI entry points (`step0` through `step4`), unified runner (`run_e2e_human_to_mp4.py`), incremental cluster expansion (`expand_cluster.py`), Stage A V3 + Stage B Universal V3 benchmark scripts, and portable setup (`setup_local_paths.py`). |
| `configs/` | **Portable Configurations** | Task templates, physical priors (`visual_physics_priors.json`), contact material profiles (`materials.*.json`), validated room packages, suite manifests (`suites/{t2,t3,c1_sol,c1_neon}.json`), and `external_manifest.json`. |
| `bin/` & `env.sh` | **Portable Runtime Wrappers** | Relocatable shell entry points (`py-recon`, `py-retarget`, `py-supermimic`, `torchrun-supermimic`, `py-rl`, `check-env`, `ruff-check`, `video-sheets`) configured exclusively via environment variables (`HMH_*`). |

---

## Quick Start

### 1. Configure Local Paths and Environments

HMH commits **zero symlinks** and **zero machine-specific paths**. All data, third-party repositories, and outputs are resolved via environment variables defined in [`env.sh`](env.sh):

| Variable | Default | Purpose |
|---|---|---|
| `HMH_ROOT` | Repo root | Path to this repository |
| `HMH_DATA_ROOT` | `${HMH_ROOT}/data` | Downloaded model weights, SMPL-X, and robot assets (see [`configs/external_manifest.json`](configs/external_manifest.json)) |
| `HMH_WORK_ROOT` | `${HMH_ROOT}/work` | Run outputs, batches, clips, checkpoints, and renders |
| `HMH_EXTERNAL_ROOT` | `${HMH_ROOT}/video_recon/external` | Cloned third-party perception repos (`sam3`, `da3`, `human3r`, `hunyuan2mv`, `dinov2`, `moge`, `hamer`, `sapiens`) |
| `HMH_SOL_MODEL` | `gpt-6.2-sol` | Model identifier for the **Sol** (`codex`) agent backend |
| `HMH_NEON_MODEL` | `gemini-4-neon-high` | Model identifier for the **Neon** (`agy`) agent backend |

Activate the environment and run the sanity check:

```bash
source env.sh
./bin/check-env
```

If you have a pre-packaged local data/checkpoint directory, bind all runtime configs automatically (without creating symlinks):

```bash
python3 pipeline/setup_local_paths.py --data-root /path/to/hmh_data --hmh-repo .
source /path/to/hmh_data/activate_hmh_env.sh
```

### 2. Stage 0: Human -> Meta-Human (`video_recon`, Sol & Neon)

Run monocular video or multi-video cluster reconstruction:

```bash
# Neon (agy) / Sol (codex) unified launcher on raw videos
./bin/py-recon video_recon/scripts/ordinary_launcher.py \
  my_case --videos /path/to/videos/*.mp4 --gpu 0

# Replay P11 per-video fitting with Sol (codex) or Neon (agy)
./bin/py-recon video_recon/scripts/replay_p11_sol.py \
  --parent-batch /path/to/main_prep_batch \
  --episodes clip_01 \
  --out-harness "${HMH_WORK_ROOT}/p11_replay" \
  --video-backend codex   # or: agy

# Export portable cluster_handoff.json for Stage A
./bin/py-recon video_recon/scripts/run_cluster_and_export.py \
  --scan-roots "${HMH_WORK_ROOT}/batches/my_case" \
  --shared-scene /path/to/shared_environment/scene.json \
  --task-group my_task --family box \
  --out-handoff "${HMH_WORK_ROOT}/cluster_handoff.json"
```

### 3. Stages A & B: Meta-Human -> Humanoid (`human2robot` + `supermimic`)

Run the connected end-to-end pipeline from raw videos or an exported `cluster_handoff.json`:

```bash
./bin/py-retarget pipeline/run_e2e_human_to_mp4.py \
  --cluster-handoff "${HMH_WORK_ROOT}/cluster_handoff.json" \
  --work-root "${HMH_WORK_ROOT}/my_task" \
  --from-stage package_human \
  --to-stage render_mp4
```

Or execute the Joint V3 benchmark workflow (Stage A V3 retargeting -> Bridge packing -> Stage B Universal V3 training -> 6-axis held-out evaluation); see [`README_JOINT_V3.md`](README_JOINT_V3.md) and [`E2E_HUMAN2PHYSICS_README.md`](E2E_HUMAN2PHYSICS_README.md).

---

## Testing

```bash
source env.sh
./bin/py-retarget -m pytest tests/ -q
./bin/py-recon -m pytest video_recon/tests/ -q
CUDA_VISIBLE_DEVICES="" ./bin/py-supermimic -m pytest supermimic/tests/ -q
./bin/ruff-check check src tasks pipeline tests supermimic
```

Integration tests that require optional downloaded assets (`SMPLX_MALE.pkl`, robot URDF/MJCF packages, or benchmark clips under `${HMH_DATA_ROOT}`) skip automatically when those assets are not present.

---

## Documentation Index

- **Quick Start & Operations**: [`START.md`](START.md) · [`REPRODUCE_ON_NEW_SERVER.md`](REPRODUCE_ON_NEW_SERVER.md) · [`E2E_HUMAN2PHYSICS_README.md`](E2E_HUMAN2PHYSICS_README.md) · [`README_JOINT_V3.md`](README_JOINT_V3.md)
- **Stage 0 (Human -> Meta-Human)**: [`video_recon/README.md`](video_recon/README.md) · [`video_recon/docs/INSTALL.md`](video_recon/docs/INSTALL.md) · [`video_recon/docs/BATCH.md`](video_recon/docs/BATCH.md) · [`video_recon/docs/design/STAGED_PIPELINE.md`](video_recon/docs/design/STAGED_PIPELINE.md) · [`video_recon/environments/README.md`](video_recon/environments/README.md) · [`video_recon/external/README.md`](video_recon/external/README.md)
- **Stage A (Meta-Human -> Humanoid)**: [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md) · [`docs/INPUTS.md`](docs/INPUTS.md) · [`docs/REWARDS.md`](docs/REWARDS.md) · [`docs/VALIDATION.md`](docs/VALIDATION.md) · [`docs/EXTENDING.md`](docs/EXTENDING.md) · [`tasks/agibot_a3/README.md`](tasks/agibot_a3/README.md)
- **Stage B (SuperMimic-ObjWM)**: [`supermimic/README.md`](supermimic/README.md) · [`supermimic/ARCHITECTURE.md`](supermimic/ARCHITECTURE.md)

---

## Citation

If you find this work useful in your research, please cite:

```bibtex
@misc{shen2026humanmetahumanhumanoidsmall,
      title={Human, Meta-Human, Humanoid: One Small Step Toward Scaling Whole-Body Dexterous Humanoid Data from Third-Person Videos},
      author={Weijie Shen and Yitian Liu and Zhixuan Liang and Yiming Meng and Yusen Qin and Yichao Yan and XiaoKang Yang and Feng Yang and Lei Xu and Xinping Guan and Yao Mu},
      year={2026},
      eprint={2612.23185},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.23185},
}
```

---

## License & Third-Party Notice

Original code and documentation in **HMH** are released under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

HMH does not vendor third-party perception repositories or non-redistributable model weights/robot assets. Upstream repositories (see [`video_recon/external/README.md`](video_recon/external/README.md)) and model/robot assets (see [`configs/external_manifest.json`](configs/external_manifest.json)) must be obtained directly from their respective upstream providers under their original licenses:

- **SMPL-X / MANO** body and hand models (Max Planck Institute for Intelligent Systems license)
- **Robot descriptions** (AgiBot A3 Ultra, Unitree G1, RobotEra X-Hand v1.3)
- **Upstream perception models & repositories** (FoundationPose, AnyHand-WiLoR, SAM 3, Depth Anything 3, Human3R, Hunyuan3D-2mv, DINOv2, MoGe, HaMeR, Sapiens)
