"""Read-only environment, source revision and model checks; never runs GPU inference."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from .runtime import PROJECT_ROOT, load_runtime, roots


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime'); p.add_argument('--imports',action='store_true',help='Import workers in subprocesses with GPUs hidden')
    p.add_argument('--skip-cuda',action='store_true',help='Skip optional CUDA extension imports; does not establish GPU readiness')
    p.add_argument('--json',action='store_true'); p.add_argument('--skip-weights',action='store_true')
    a=p.parse_args(); runtime=load_runtime(a.runtime); paths=roots()
    checks=[]
    def add(name,passed,detail=''):checks.append(dict(name=name,passed=bool(passed),detail=str(detail)))
    def manifest(name):
        path = PROJECT_ROOT / 'environments' / (name + '.json')
        try:
            value = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            add('manifest.' + name, False, error)
            return {}
        add('manifest.' + name, True, path)
        return value
    components = manifest('components').get('components', {})
    for parent in (PROJECT_ROOT / 'environments', Path(paths['external_root'])):
        if not parent.is_dir():
            add('directory.' + parent.name, False, parent)
            continue
        for link in sorted(parent.iterdir()):
            if link.is_symlink():
                add('link.' + parent.name + '.' + link.name, link.exists(), f'{link} -> {os.readlink(link)}')
    for command in ['git','uv','ffmpeg']:
        add('executable.'+command,shutil.which(command),shutil.which(command) or 'missing')
    add('lock.main',(PROJECT_ROOT/'uv.lock').is_file())
    for name in ['sam3','da3','human3r','hunyuan2mv']:
        spec=runtime[name]; source=Path(spec['cwd']); python=Path(spec['python'])
        add(name+'.python',python.is_file(),python)
        add(name+'.lock',(PROJECT_ROOT/'environments'/name/'uv.lock').is_file())
        if name in components and (source/'.git').exists():
            result=subprocess.run(['git','-C',str(source),'rev-parse','HEAD'],capture_output=True,text=True)
            add(name+'.revision',result.returncode==0 and result.stdout.strip()==components[name]['revision'],result.stdout.strip())
            patch=components[name].get('patch')
            if patch:
                result=subprocess.run(['git','-C',str(source),'apply','--reverse','--check',str(PROJECT_ROOT/patch)],capture_output=True,text=True)
                add(name+'.patch',result.returncode==0,'required compatibility patch')
        else:add(name+'.revision',False,'missing checkout or component pin: ' + str(source))
        if a.imports and name in components and python.is_file() and source.is_dir():
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env.update(spec.get('env', {}));env['PYTHONPATH']=os.pathsep.join([str(PROJECT_ROOT),*spec.get('pythonpath',[])])
            modules=list(components[name]['imports'])
            if name=='human3r' and not a.skip_cuda: modules.append('models.curope')
            code='import importlib; '+ '; '.join(f'importlib.import_module({module!r})' for module in modules)
            result=subprocess.run([str(python),'-c',code],cwd=source,env=env,capture_output=True,text=True,timeout=120)
            add(name+'.imports',result.returncode==0,result.stderr[-1200:] if result.returncode else 'imports succeeded; no inference')
    dino=Path(paths['external_root'])/'dinov2'
    if 'dinov2' in components and (dino/'.git').exists():
        result=subprocess.run(['git','-C',str(dino),'rev-parse','HEAD'],capture_output=True,text=True)
        add('human3r.dinov2_revision',result.returncode==0 and result.stdout.strip()==components['dinov2']['revision'],result.stdout.strip())
    else:add('human3r.dinov2_revision',False,'pinned architecture checkout missing')
    if a.imports:
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=''
        code='import obj_retarget.pipeline; import torch, smplx, open3d, mujoco'
        if not a.skip_cuda: code+='; import pytorch3d.ops; import nvdiffrast.torch'
        result=subprocess.run([sys.executable,'-c',code],env=env,capture_output=True,text=True,timeout=120)
        add('main.imports',result.returncode==0,result.stderr[-1200:] if result.returncode else 'imports succeeded; no inference')
    if not a.skip_weights:
        weights=manifest('weights')
        data=Path(paths['data_root'])
        for name,spec in weights.get('models', {}).items():
            for relative in spec['required_files']:
                path=data/spec['directory']/relative
                add('asset.'+name+'.'+relative,path.is_file(),path)
        for relative in weights.get('licensed_files', []):
            path=data/relative;add('licensed.'+relative,path.is_file(),path)
        body=runtime['human']
        add('human3r.body_gender',body.get('gender','male') in ('male','female','neutral'),body.get('gender','male'))
        add('human3r.body_model',Path(body['smplx_model']).is_file(),body['smplx_model'])
    success=all(row['passed'] for row in checks)
    if a.json:print(json.dumps(dict(passed=success,cuda_extensions_checked=bool(a.imports and not a.skip_cuda),gpu_inference_checked=False,checks=checks),indent=2))
    else:
        for row in checks: print(('OK ' if row['passed'] else 'MISSING ')+row['name']+': '+row['detail'])
    raise SystemExit(0 if success else 1)


if __name__=='__main__':main()
