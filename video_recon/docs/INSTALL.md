# Standalone Installation: Video -> Meta-Human (`video_recon`)

Targets Linux x86_64 with Python 3.11. Source code and `uv` environment specs live under `video_recon/`; videos, weights, caches, and outputs resolve from `HMH_DATA_ROOT` / `OBJ_RETARGET_DATA_ROOT` (default: `${HMH_ROOT}/data`). No host-specific symlinks or legacy Conda installations are required.

## 1. System Dependencies & Python Environments

Install `git`, `ffmpeg`, a C/C++ compiler, CMake, Ninja, and EGL/OpenGL runtime libraries (`libglu1-mesa` for asset turntables). Full GPU execution requires an NVIDIA driver and CUDA toolkit (`nvcc`). The main/DA3 environment uses PyTorch 2.6 + CUDA 12.4 wheels; SAM3/Human3R/Hunyuan2mv use PyTorch 2.7.1 + CUDA 12.6 wheels (`OBJ_RETARGET_CUDA_MAIN` / `OBJ_RETARGET_CUDA_HUMAN3R` or `CUDA_HOME` select toolkits at compile time).

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
cd video_recon
export OBJ_RETARGET_DATA_ROOT="${HMH_DATA_ROOT:-$(pwd)/../data}"
uv sync --frozen
uv run obj-retarget-setup --all --link-assets
```

`uv sync --frozen` installs the main environment (PyTorch, SMPL-X, Open3D, MuJoCo). `obj-retarget-setup --all` clones pinned upstream repositories under `${OBJ_RETARGET_EXTERNAL_ROOT}` (default: `video_recon/external/`), runs `uv sync --frozen` for all four workers, applies the bundled Human3R patches, clones pinned DINOv2 locally, and compiles Human3R RoPE plus PyTorch3D/nvdiffrast (`MAX_JOBS=2` by default). For CPU-only/no-compile setup, pass `--no-build` (note: GPU inference and `pytorch3d.transforms` hand decoding require the `--extra cuda` build).

| Environment | Directory | Upstream Source |
|---|---|---|
| Main pipeline & human/hand fitting | `.venv` | `video_recon/` |
| SAM3 masks | `environments/sam3/.venv` | `external/sam3` |
| DA3 depth & cameras | `environments/da3/.venv` | `external/da3` |
| Human3R body trajectories | `environments/human3r/.venv` | `external/human3r` |
| Hunyuan3D-2mv object meshes | `environments/hunyuan2mv/.venv` | `external/hunyuan2mv` |

All lockfiles (`uv.lock`) and pinned revisions (`environments/components.json`) are materialized directly inside `video_recon/environments/` with zero symlinks.

## 2. Model Weights & Licensed Assets

```bash
uv run --no-sync obj-retarget-weights list
uv run --no-sync obj-retarget-weights fetch all
uv run --no-sync obj-retarget-weights verify all
```

`environments/weights.json` pins exact upstream revisions and SHA-256 verification manifests for SAM3, DA3-LARGE-1.1, Human3R, and Hunyuan3D-2mv (SAM3 requires upstream Hugging Face access via your local HF login).

Licensed SMPL-X and Human3R auxiliary assets must be obtained directly from their official distribution portals (never bundled in Git):
- `${OBJ_RETARGET_DATA_ROOT}/models/smplx/SMPLX_MALE.pkl`
- `${OBJ_RETARGET_DATA_ROOT}/models/human3r-assets/smpl_mean_params.npz`

Human3R uses `environments/human3r/male_smplx.patch` and logs `human3r_provenance.json` with verified model SHA-256, gender, 10-D shape, and flat-hand conventions.

## 3. Environment Doctor & Entry Points

```bash
uv run --no-sync obj-retarget-doctor --imports
uv run --no-sync obj-retarget-pipeline --help
```

`doctor` checks interpreters, lockfiles, pinned upstream commits, patches, checkpoints, and licensed assets (`--skip-weights` / `--skip-cuda` check Python setup only). Runtime paths resolve via `${project_root}`, `${external_root}`, and `${data_root}` in `configs/runtime.yaml` or a custom `--runtime` JSON emitted by `pipeline/setup_local_paths.py`.

Standalone Hunyuan2mv multi-view generation:

```bash
uv run --no-sync obj-retarget-hunyuan2mv \
  --cases "${HMH_WORK_ROOT}/example/cases.json" \
  --output "${HMH_WORK_ROOT}/example/asset_generation"
```

## Verification Scope

CPU import and lockfile checks do not replace full GPU inference regression tests. Always verify on an idle GPU: (1) frozen environment syncs, (2) source/import doctor, (3) weight SHA-256 verification, and (4) end-to-end reconstruction + visual review on a test clip.
