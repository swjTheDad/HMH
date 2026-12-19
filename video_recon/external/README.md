# External Perception Repositories

HMH does not commit symlinks or large third-party model weights into Git.

## Bundled Lightweight Compatibility Shim

- `foundationpose_compat/` — minimal compatibility shim for running upstream FoundationPose inside HMH

## Upstream Repositories to Clone Locally

HMH does not vendor third-party repositories with separate/non-commercial licenses. Clone the required upstream perception repositories into `${HMH_EXTERNAL_ROOT}` (default: `video_recon/external/`) under their respective upstream licenses, as listed in [`configs/external_manifest.json`](../../configs/external_manifest.json):

- `FoundationPose` — NVIDIA FoundationPose (`https://github.com/NVlabs/FoundationPose`; place weights under `${HMH_DATA_ROOT}/models/foundationpose/{2023-10-28-18-33-37,2024-01-11-20-02-45}`)
- `AnyHand-WiLoR` — AnyHand / WiLoR hand estimator (place downloaded weights & MANO data under `${HMH_DATA_ROOT}/models/anyhand_wilor/` and configure via `OBJ_RETARGET_ANYHAND_ROOT` or `workflow_runtime.local.json`)
- `sam3`
- `da3`
- `human3r` (apply `video_recon/environments/human3r/{compat.patch,male_smplx.patch}` if needed)
- `hunyuan2mv`
- `dinov2`
- `moge` (optional depth estimator)
- `hamer` (optional hand estimator; override via `OBJ_RETARGET_HAMER_ROOT`)
- `sapiens` (optional 2D keypoint estimator; override via `OBJ_RETARGET_SAPIENS_ROOT`)

After placing weights under `${HMH_DATA_ROOT}` and cloning upstream repos under `${HMH_EXTERNAL_ROOT}`, run:

```bash
python3 pipeline/setup_local_paths.py --data-root "${HMH_DATA_ROOT}" --hmh-repo .
```
