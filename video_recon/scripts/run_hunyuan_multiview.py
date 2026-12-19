"""Run reproducible Hunyuan3D-2mv asset experiments with explicit view mappings."""
import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--resolution', type=int, default=384)
    p.add_argument('--seed', type=int, default=12345)
    a = p.parse_args()
    cases = json.loads(a.cases.read_text())
    for case in cases:
        if not case['views'] or not set(case['views']).issubset({'front','left','back','right'}):
            raise ValueError('Every case needs explicit supported view labels')
        if (a.output/case['name']).exists():
            raise FileExistsError(a.output/case['name'])
        for path in case['views'].values():
            with Image.open(path) as im:
                if im.mode != 'RGBA' or im.getchannel('A').getextrema() != (0,255):
                    raise ValueError(f'Expected a nonempty RGBA cutout with transparent background: {path}')
    from obj_retarget.frontend.weights import checkpoint_provenance
    provenance = checkpoint_provenance(a.model, (
        'hunyuan3d-dit-v2-mv/config.yaml',
        'hunyuan3d-dit-v2-mv/model.fp16.safetensors',
    ))
    # Check files/hashes before importing or allocating the model on a GPU.
    import torch
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    a.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        str(a.model), subfolder='hunyuan3d-dit-v2-mv',
        use_safetensors=True, variant='fp16', device='cuda', dtype=torch.float16,
    )
    print(f'Model loaded in {time.monotonic()-start:.1f}s; processor={type(pipe.image_processor).__name__}', flush=True)
    if type(pipe.image_processor).__name__ != 'MVImageProcessorV2':
        raise ValueError('The checkpoint is not the multiview model')
    for case in cases:
        dest = a.output/case['name']; dest.mkdir()
        inputs = {view: Image.open(path).convert('RGBA') for view,path in case['views'].items()}
        record = dict(case=case, parameters=dict(steps=a.steps, resolution=a.resolution,
                      seed=a.seed, guidance_scale=5.0, num_chunks=8000),
                      model=str(a.model), checkpoint_sha256=provenance['files'], checkpoint_provenance=provenance,
                      inputs_sha256={view:sha256(path) for view,path in case['views'].items()},
                      script_sha256=sha256(__file__), torch_version=torch.__version__,
                      gpu=torch.cuda.get_device_name(0), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
        (dest/'request.json').write_text(json.dumps(record,indent=2)+'\n')
        print(f'Generating {case["name"]}: {list(inputs)}',flush=True)
        start = time.monotonic(); torch.cuda.reset_peak_memory_stats()
        mesh = pipe(image=inputs, num_inference_steps=a.steps, octree_resolution=a.resolution,
                    guidance_scale=5.0, num_chunks=8000,
                    generator=torch.Generator(device='cuda').manual_seed(a.seed), output_type='trimesh')[0]
        elapsed = time.monotonic()-start
        if mesh is None or len(mesh.faces)==0 or not np.isfinite(mesh.vertices).all():
            raise RuntimeError('Generation produced an invalid mesh')
        mesh.export(dest/'mesh_raw.glb'); mesh.export(dest/'mesh_raw.obj')
        result = dict(seconds=elapsed, vertices=len(mesh.vertices), faces=len(mesh.faces),
                      extents_xyz=mesh.extents.tolist(), is_watertight=bool(mesh.is_watertight),
                      components=len(mesh.split(only_watertight=False)),
                      peak_cuda_gb=torch.cuda.max_memory_allocated()/1e9,
                      mesh_glb=str(dest/'mesh_raw.glb'), mesh_obj=str(dest/'mesh_raw.obj'),
                      mesh_sha256=sha256(dest/'mesh_raw.glb'), postprocess='none')
        (dest/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()
