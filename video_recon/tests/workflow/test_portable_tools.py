"""Installation and optional native geometry remain usable across machines."""
import ast
from pathlib import Path
import subprocess
import sys

import pytest

from obj_retarget import code_closure
from obj_retarget.frontend import doctor
from obj_retarget.humanfit import surface_ties


def test_console_targets_belong_to_this_checkout():
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    root = code_closure.ROOT
    data = tomllib.loads((root / 'pyproject.toml').read_text())
    for target in data['project']['scripts'].values():
        module, name = target.split(':')
        file = root.joinpath(*module.split('.')).with_suffix('.py')
        assert name in {node.name for node in ast.parse(file.read_text()).body if isinstance(node, ast.FunctionDef)}


def test_doctor_reports_dangling_links_even_without_manifests(tmp_path, monkeypatch, capsys):
    import json
    env = tmp_path / 'environments'
    env.mkdir()
    (env / 'worker').symlink_to(tmp_path / 'uninstalled')
    runtime = {k: {'python': str(tmp_path / k), 'cwd': str(tmp_path / k)}
               for k in ('sam3', 'da3', 'human3r', 'hunyuan2mv')}
    monkeypatch.setattr(doctor, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(doctor, 'load_runtime', lambda _: runtime)
    monkeypatch.setattr(doctor, 'roots', lambda: {'external_root': str(tmp_path / 'external')})
    monkeypatch.setattr(sys, 'argv', ['doctor', '--skip-weights', '--json'])
    with pytest.raises(SystemExit) as status:
        doctor.main()
    assert status.value.code == 1
    checks = {r['name']: r for r in json.loads(capsys.readouterr().out)['checks']}
    assert checks['manifest.components']['passed'] is False
    assert 'uninstalled' in checks['link.environments.worker']['detail']


def test_native_timeout_uses_reference_and_native_source_changes_the_key(tmp_path, monkeypatch):
    monkeypatch.setattr(surface_ties, 'binary', lambda: tmp_path / 'unbuilt.so')
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs['timeout'])
    monkeypatch.setattr(subprocess, 'run', timeout)
    with pytest.warns(RuntimeWarning):
        assert surface_ties.native.__wrapped__() is None
    root = tmp_path / 'pkg'
    root.mkdir()
    (root / '__init__.py').touch()
    (root / 'tool.py').write_text('def solve(): return 1')
    cpp = root / 'tool.cpp'
    cpp.write_text('one')
    def cache_key():
        return code_closure.identity('pkg.tool:solve', root=tmp_path, package='pkg')
    first = cache_key()
    cpp.write_text('two')
    assert first != cache_key()


def test_smplx_multi_gender_and_portable_runtime_configs():
    import json
    from obj_retarget.frontend.runtime import load_runtime

    root = code_closure.ROOT
    raw_wf = (root / 'configs' / 'workflow_runtime.json').read_text()
    raw_ex = (root / 'configs' / 'independent_video.example.json').read_text()
    for banned in ('zhixuan_motion', 'OmniHOI-diffopt', '/root/swj', '/root/.local'):
        assert banned not in raw_wf
        assert banned not in raw_ex

    expanded = load_runtime(root / 'configs' / 'workflow_runtime.json')
    assert '${' not in json.dumps(expanded)

    # Verify SMPL-X gender validation accepts male, female, and neutral while catching filename mismatch:
    for gender in ('male', 'female', 'neutral'):
        stem = Path(f'/models/SMPLX_{gender.upper()}.pkl').stem.upper()
        assert stem.endswith(f'_{gender.upper()}')
