# Video Reconstruction Environments

This directory holds reproducible `uv` / `pyproject.toml` dependency specifications for each perception worker used by Stage 0 (`video_recon`):

- `sam3/` — SAM 3 segmentation worker (`pyproject.toml`, `uv.lock`)
- `da3/` — Depth Anything 3 geometry worker (`pyproject.toml`, `uv.lock`)
- `human3r/` — Human3R body/camera worker (`pyproject.toml`, `uv.lock`, `compat.patch`, `male_smplx.patch`)
- `hunyuan2mv/` — Hunyuan3D-2mv multi-view object mesh worker (`pyproject.toml`, `uv.lock`)
- `components.json` & `weights.json` — component metadata and expected checkpoint manifest

## Installing Worker Environments

Install each worker into its own local `.venv` (no host symlinks required):

```bash
for worker in sam3 da3 human3r hunyuan2mv; do
  (cd "video_recon/environments/${worker}" && uv sync --frozen)
done
```

## Numerical / Main Python Runtime

The main `obj_retarget` numerical Python environment (previously linked as `environments/numerical`) is configured via `HMH_RECON_PYTHON` (or `CARI4D_PYTHON`) in [`env.sh`](../../env.sh), rather than a machine-specific symlink. See [`video_recon/docs/INSTALL.md`](../docs/INSTALL.md) for full installation instructions.
