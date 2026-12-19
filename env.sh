#!/usr/bin/env bash
# Portable environment activation for HMH (Human -> Meta-Human -> Humanoid).
# Override any HMH_* variable before sourcing to match your local installation.

_HMH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HMH_ROOT="${HMH_ROOT:-${_HMH_DIR}}"
export HMH_DATA_ROOT="${HMH_DATA_ROOT:-${HMH_ROOT}/data}"
export HMH_WORK_ROOT="${HMH_WORK_ROOT:-${HMH_ROOT}/work}"
export HMH_EXTERNAL_ROOT="${HMH_EXTERNAL_ROOT:-${HMH_ROOT}/video_recon/external}"
export HMH_BLENDER_STATE="${HMH_BLENDER_STATE:-${HMH_WORK_ROOT}/blender_mcp}"

# Stage Python runtimes (auto-fallback to local .venv or PATH)
_hmh_pick_bin() {
    local current="$1"; shift
    if [[ -n "$current" ]]; then echo "$current"; return; fi
    for cand in "$@"; do
        if [[ -x "$cand" ]]; then echo "$cand"; return; fi
    done
    command -v "${@: -1}" 2>/dev/null || echo "${@: -1}"
}

export HMH_RECON_PYTHON="$(_hmh_pick_bin "${HMH_RECON_PYTHON:-${CARI4D_PYTHON:-}}" \
    "${HMH_ROOT}/video_recon/.venv/bin/python" \
    "${HOME}/miniconda3/envs/cari4d/bin/python" \
    "${HOME}/anaconda3/envs/cari4d/bin/python" \
    "python3")"
export HMH_RETARGET_PYTHON="$(_hmh_pick_bin "${HMH_RETARGET_PYTHON:-${H2R_PYTHON:-}}" \
    "${HMH_ROOT}/.venv/bin/python" \
    "python3")"
export HMH_SUPERMIMIC_PYTHON="$(_hmh_pick_bin "${HMH_SUPERMIMIC_PYTHON:-${SM_PYTHON:-}}" \
    "${HMH_ROOT}/supermimic/.venv/bin/python" \
    "${HMH_ROOT}/.venv-rl/bin/python" \
    "python3")"
export HMH_RL_PYTHON="$(_hmh_pick_bin "${HMH_RL_PYTHON:-${A3_RL_PYTHON:-}}" \
    "${HMH_ROOT}/.venv-rl/bin/python" \
    "${HMH_SUPERMIMIC_PYTHON}" \
    "python3")"
export HMH_TORCHRUN_BIN="$(_hmh_pick_bin "${HMH_TORCHRUN_BIN:-${TORCHRUN_BIN:-}}" \
    "$(dirname "${HMH_SUPERMIMIC_PYTHON}")/torchrun" \
    "torchrun")"
export HMH_RUFF_BIN="$(_hmh_pick_bin "${HMH_RUFF_BIN:-${RUFF_BIN:-}}" \
    "$(dirname "${HMH_RETARGET_PYTHON}")/ruff" \
    "ruff")"

# Agent backends (Sol via Codex CLI, Neon via AGY CLI)
export HMH_SOL_MODEL="${HMH_SOL_MODEL:-${OBJ_RETARGET_CODEX_MODEL:-gpt-6.2-sol}}"
export HMH_SOL_EFFORT="${HMH_SOL_EFFORT:-${OBJ_RETARGET_CODEX_EFFORT:-max}}"
export HMH_NEON_MODEL="${HMH_NEON_MODEL:-${OBJ_RETARGET_AGY_MODEL:-gemini-4-neon-high}}"
export HMH_NEON_EFFORT="${HMH_NEON_EFFORT:-${OBJ_RETARGET_AGY_EFFORT:-high}}"
export OBJ_RETARGET_CODEX_MODEL="${HMH_SOL_MODEL}"
export OBJ_RETARGET_AGY_MODEL="${HMH_NEON_MODEL}"

# Unified stage aliases (consumed by video_recon, human2robot, pipeline, supermimic)
export CARI4D_PYTHON="${HMH_RECON_PYTHON}"
export H2R_PYTHON="${HMH_RETARGET_PYTHON}"
export SM_PYTHON="${HMH_SUPERMIMIC_PYTHON}"
export A3_RL_PYTHON="${HMH_RL_PYTHON}"
export TORCHRUN_BIN="${HMH_TORCHRUN_BIN}"

export A3_V3_ROOT="${HMH_ROOT}"
export A3_WORKSPACE_ROOT="${HMH_ROOT}"
export A3_E2E_REPO_ROOT="${HMH_ROOT}"
export A3_E2E_WORK_ROOT="${HMH_WORK_ROOT}"
export A3_TASKS_DIR="${A3_TASKS_DIR:-${HMH_WORK_ROOT}/tasks_shared}"
export A3_VENDOR_DIR="${A3_VENDOR_DIR:-${HMH_DATA_ROOT}/assets/agibot_a3/vendor}"
export A3_DERIVED_DIR="${A3_DERIVED_DIR:-${HMH_DATA_ROOT}/assets/agibot_a3/derived_v1}"
export H2R_XHAND_PACKAGE="${H2R_XHAND_PACKAGE:-${HMH_DATA_ROOT}/assets/g1_xhand}"
export A3_PHYSICS_PRIORS="${A3_PHYSICS_PRIORS:-${HMH_ROOT}/configs/visual_physics_priors.json}"

export OBJ_RETARGET_CODE_DIR="${OBJ_RETARGET_CODE_DIR:-${HMH_ROOT}/video_recon}"
export OBJ_RETARGET_DATA_ROOT="${OBJ_RETARGET_DATA_ROOT:-${HMH_DATA_ROOT}}"
export OBJ_RETARGET_EXTERNAL_ROOT="${OBJ_RETARGET_EXTERNAL_ROOT:-${HMH_EXTERNAL_ROOT}}"
export OBJ_RETARGET_BATCHES="${OBJ_RETARGET_BATCHES:-${HMH_WORK_ROOT}/batches}"
export OBJ_RETARGET_BLENDER_STATE="${OBJ_RETARGET_BLENDER_STATE:-${HMH_BLENDER_STATE}}"
export OBJ_RETARGET_BLENDER_INSTANCES="${OBJ_RETARGET_BLENDER_INSTANCES:-${HMH_BLENDER_STATE}/instances}"
export HMH_SMPLX_MODEL="${HMH_SMPLX_MODEL:-${HMH_DATA_ROOT}/models/smplx/SMPLX_MALE.pkl}"

export PYTHONPATH="${HMH_ROOT}/src:${HMH_ROOT}:${HMH_ROOT}/supermimic/src:${HMH_ROOT}/pipeline${PYTHONPATH:+:${PYTHONPATH}}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
