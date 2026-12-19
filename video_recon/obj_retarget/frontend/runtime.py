"""Resolve host configuration without embedding a developer's installation paths."""
import os
from pathlib import Path
import sys
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _default_cari4d_python() -> str:
    env_py = os.environ.get('CARI4D_PYTHON', '').strip()
    if env_py:
        return env_py
    for cand in (
        Path.home() / 'miniconda3/envs/cari4d/bin/python',
        Path.home() / 'anaconda3/envs/cari4d/bin/python',
    ):
        if cand.is_file():
            return str(cand)
    return sys.executable


def roots():
    default_data = os.environ.get('HMH_DATA_ROOT') or str(PROJECT_ROOT.parent / 'data')
    default_ext = os.environ.get('HMH_EXTERNAL_ROOT') or str(PROJECT_ROOT / 'external')
    return {
        'project_root': str(PROJECT_ROOT),
        'data_root': os.environ.get('OBJ_RETARGET_DATA_ROOT', default_data),
        'external_root': os.environ.get('OBJ_RETARGET_EXTERNAL_ROOT', default_ext),
        'cari4d_python': _default_cari4d_python(),
    }


def load_runtime(path=None):
    values = roots()
    data = yaml.safe_load(Path(path or PROJECT_ROOT/'configs/runtime.yaml').read_text())
    def expand(value):
        if isinstance(value, dict):
            return {key: expand(item) for key, item in value.items()}
        if isinstance(value, list):
            return [expand(item) for item in value]
        if isinstance(value, str):
            for key, replacement in values.items():
                value = value.replace('${'+key+'}', replacement)
            if '${' in value:
                raise ValueError(f'Unresolved runtime variable: {value}')
        return value
    return expand(data)
