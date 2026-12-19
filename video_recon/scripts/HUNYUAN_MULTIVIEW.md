# Hunyuan3D-2mv Multi-View Object Asset Workflow

These scripts prepare and compare multi-view generated object meshes prior to 6-DoF trajectory refinement. Place model weights under `${HMH_DATA_ROOT}/models/hunyuan2mv` and outputs under `${HMH_WORK_ROOT}`.

## 1. Download & Verify Multi-View Model Weights

The standard FP16 safetensors release (`~4.93 GB`) provides shape generation without needing fast/turbo/ckpt duplicates. `download_modelscope.py` verifies per-file SHA-256 digests and writes `verified_files.json`:

```bash
environments/sam3/.venv/bin/python scripts/download_modelscope.py \
  --model Tencent-Hunyuan/Hunyuan3D-2mv \
  --output "${HMH_DATA_ROOT}/models/hunyuan2mv" \
  --allow 'hunyuan3d-dit-v2-mv/config.yaml' \
          'hunyuan3d-dit-v2-mv/model.fp16.safetensors' \
          'README.md' 'LICENSE' 'NOTICE' 'config.json' 'configuration.json'
```

## 2. Prepare Clean Reference Views

`prepare_asset_references.py` decodes video frames sequentially (never random OpenCV seek) and extracts RGB crops and mask diagnostics from SAM3 masks:

```bash
../bin/py-recon scripts/prepare_asset_references.py \
  --video /path/to/source.mp4 --masks /path/to/masks.h5 \
  --group object --frames 0,96,168 --output "${HMH_WORK_ROOT}/asset_refs"
```

If an image-editing tool is used to remove occluding hands or complete hidden edges, treat completed regions as model hypotheses rather than measurements, and extract clean RGBA cutouts with SAM3:

```bash
CUDA_VISIBLE_DEVICES=0 environments/sam3/.venv/bin/python scripts/sam3_asset_cutouts.py \
  --input "${HMH_WORK_ROOT}/asset_refs/repaired_raw" \
  --output "${HMH_WORK_ROOT}/asset_refs/rgba" \
  --checkpoint "${HMH_DATA_ROOT}/models/sam3/sam3.pt" \
  --prompt 'the manipulated rigid object'
```

Only `*_rgba.png` files are valid model inputs (never pass grayscale `*_alpha.png` or checkerboard composites as RGB references).

## 3. Run Multi-View Generation with Explicit Viewpoint Labels

`cases.json` is a list of `{name, views}` entries where `views` maps only genuinely observed viewpoints (`front`, `left`, `back`, `right`) to absolute transparent RGBA PNG paths. Never fabricate missing views by mirroring or duplicating frames.

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  environments/hunyuan2mv/.venv/bin/python scripts/run_hunyuan_multiview.py \
  --model "${HMH_DATA_ROOT}/models/hunyuan2mv" \
  --cases "${HMH_WORK_ROOT}/asset_refs/cases.json" \
  --output "${HMH_WORK_ROOT}/asset_generation" \
  --steps 50 --resolution 384 --seed 12345
```

Each case records the raw GLB/OBJ, input and script hashes, parameters, wall time, and mesh statistics without mutating geometry, refusing to overwrite existing output folders.

## 4. Visual Geometry Inspection

```bash
PYOPENGL_PLATFORM=egl environments/human3r/.venv/bin/python scripts/render_asset_comparison.py \
  --meshes "${HMH_WORK_ROOT}/asset_generation/single_front/mesh_raw.glb" \
           "${HMH_WORK_ROOT}/asset_generation/two_views/mesh_raw.glb" \
  --labels '2mv: single image' '2mv: two views' \
  --output "${HMH_WORK_ROOT}/asset_preview" --up-axis y
```

Renders six-view comparison boards and H.264 turntable videos (display centering/scaling only; raw geometry stays untouched). Inspect openings, proportions, thickness, and artifacts before selecting an asset for fitting.
