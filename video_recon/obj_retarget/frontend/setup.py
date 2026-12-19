"""Install frozen worker environments and pinned source checkouts in this checkout."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from .runtime import PROJECT_ROOT, roots

WORKERS = ('sam3', 'da3', 'human3r', 'hunyuan2mv')


def run(command, **kwargs):
    print('+', ' '.join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), check=True, **kwargs)


def checkout(name, spec, external):
    destination = external/name
    if not destination.exists():
        run(['git', 'clone', '--filter=blob:none', '--no-checkout', spec['url'], destination])
        run(['git', '-C', destination, 'checkout', '--detach', spec['revision']])
    actual = subprocess.check_output(['git','-C',str(destination),'rev-parse','HEAD'], text=True).strip()
    if actual != spec['revision']:
        raise RuntimeError(f'{destination}: expected {spec["revision"]}, found {actual}; choose a fresh external directory')
    if spec.get('patch'):
        patch = PROJECT_ROOT/spec['patch']
        result = subprocess.run(['git','-C',str(destination),'apply','--reverse','--check',str(patch)], capture_output=True)
        if result.returncode:
            previous = spec.get('previous_patch')
            migrate = previous and subprocess.run(
                ['git','-C',str(destination),'apply','--reverse','--check',str(PROJECT_ROOT/previous)],
                capture_output=True).returncode == 0
            if migrate:
                run(['git','-C',destination,'apply','--reverse',PROJECT_ROOT/previous])
            try:
                run(['git','-C',destination,'apply','--check',patch])
                run(['git','-C',destination,'apply',patch])
            except BaseException:
                if migrate:
                    run(['git','-C',destination,'apply',PROJECT_ROOT/previous])
                raise
    return destination


def link_asset(destination, source):
    if destination.is_symlink() and destination.resolve() == source.resolve(): return
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Will not replace asset: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(source)


def cuda_build_environment(version, profile):
    env = os.environ.copy()
    candidates = [env.get('OBJ_RETARGET_CUDA_' + profile.upper()), env.get('CUDA_HOME'),
                  f'/usr/local/cuda-{version}', '/usr/local/cuda']
    root = next((Path(item) for item in candidates if item and (Path(item)/'bin/nvcc').is_file()), None)
    if root is None and shutil.which('nvcc'):
        root = Path(shutil.which('nvcc')).resolve().parents[1]
    if root is None:
        raise SystemExit(f'{profile}: CUDA toolkit nvcc is required; set OBJ_RETARGET_CUDA_{profile.upper()} or CUDA_HOME, or use --no-build')
    env['CUDA_HOME'] = str(root)
    env['PATH'] = str(root/'bin') + os.pathsep + env.get('PATH', '')
    env.setdefault('MAX_JOBS', '2')
    env.setdefault('TORCH_CUDA_ARCH_LIST', '8.0;8.6;8.9;9.0')
    return env


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--all', action='store_true', help='Install main, all four model workers and CUDA extensions')
    p.add_argument('--workers', nargs='*', choices=WORKERS, default=[])
    p.add_argument('--no-build', action='store_true', help='Install Python environments without compiling CUDA extensions')
    p.add_argument('--link-assets', action='store_true', help='Link already licensed SMPL-X and supplementary assets from the data root')
    a = p.parse_args()
    uv = shutil.which('uv')
    if not uv: raise SystemExit('Install uv first: https://docs.astral.sh/uv/getting-started/installation/')
    paths = roots(); external = Path(paths['external_root']); external.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((PROJECT_ROOT/'environments/components.json').read_text())['components']
    run([uv,'sync','--project',PROJECT_ROOT,'--frozen'])
    selected = WORKERS if a.all else a.workers
    if 'human3r' in selected:
        checkout('dinov2', manifest['dinov2'], external)
    for name in selected:
        source = checkout(name, manifest[name], external)
        envroot = PROJECT_ROOT/'environments'/name
        run([uv,'sync','--project',envroot,'--frozen'])
        if name == 'human3r' and a.link_assets:
            data = Path(paths['data_root'])/'models'
            link_asset(source/'src/models/smplx', data/'smplx')
            link_asset(source/'src/models/smpl_mean_params.npz', data/'human3r-assets/smpl_mean_params.npz')
        if name == 'human3r' and not a.no_build:
            env = cuda_build_environment('12.6', 'human3r')
            run([envroot/'.venv/bin/python','setup.py','build_ext','--inplace'], cwd=source/'src/croco/models/curope', env=env)
    if a.all and not a.no_build:
        env = cuda_build_environment('12.4', 'main'); env['FORCE_CUDA']='1'
        run([uv,'sync','--project',PROJECT_ROOT,'--frozen','--extra','cuda'], env=env)
    print('Setup complete. Run obj-retarget-doctor; model weights and licensed assets are checked separately.')


if __name__ == '__main__': main()
