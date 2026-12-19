#!/usr/bin/env bash
set -euo pipefail
# Run from the project root; uses independently installed packages in two venvs.
uv_bin=${H2R_UV:-/root/.local/bin/uv}
if [[ ! -f pyproject.toml || ! -d src/human2robot ]]; then
  echo 'Run this script from the human2robot project directory.' >&2
  exit 1
fi
for h2r_env in .venv .venv-rl; do
  if [[ ! -x "$h2r_env/bin/python" ]]; then
    "$uv_bin" venv "$h2r_env" --python 3.11
  fi
  "$uv_bin" pip install --python "$h2r_env/bin/python" 'torch==2.7.1+cu126' --index-url https://download.pytorch.org/whl/cu126
  h2r_lock=optimize
  if [[ "$h2r_env" == .venv-rl ]]; then h2r_lock=rl; fi
  "$uv_bin" pip install --python "$h2r_env/bin/python" -r "environments/$h2r_lock.lock" --index-url https://pypi.org/simple
  "$uv_bin" pip install --python "$h2r_env/bin/python" --no-deps -e .
  if [[ "$h2r_env" == .venv-rl ]]; then
    "$uv_bin" pip install --python "$h2r_env/bin/python" --no-deps -e archive/external/mjlab
  fi
  "$uv_bin" pip check --python "$h2r_env/bin/python"
done
