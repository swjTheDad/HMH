"""Prediction exchange for source-pixel landmarks, metric body/hand joints, and a fixed rigid asset."""
import argparse
from pathlib import Path
import subprocess

import numpy as np

from ..workflow.io import read


def evidence_files(record):
    files = [Path(record).resolve()]
    meta = read(files[0])
    files.append((files[0].parent/str(meta['artifact']['path'])).resolve())
    return files


def load_prediction(path, clip=None):
    from ..common import sha256
    meta_path,artifact = evidence_files(path)
    m = read(meta_path)
    if m.get('schema')!='rigid-interaction-perception/v1' or not m.get('provider') or sha256(artifact)!=m['artifact']['sha256']:
        raise ValueError('Invalid prediction provenance or changed artifact')
    if clip is not None and m.get('video_sha256')!=sha256(clip.video):
        raise ValueError('Prediction belongs to another source video')
    kind = m['kind']
    if kind=='rigid_mesh':
        import trimesh
        mesh = trimesh.load(artifact,force='mesh',process=False)
        if m.get('rigid') is not True or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
            raise ValueError('A finite fixed triangular asset and explicit rigid declaration are required')
        return dict(kind=kind,mesh=str(artifact),faces=len(mesh.faces),watertight=bool(mesh.is_watertight))
    if kind not in ('landmarks_2d','body_joints_3d','hand_joints_3d'):
        raise ValueError('Unknown prediction kind')
    with np.load(artifact,allow_pickle=False) as z:
        points,conf,ids = z['points'],z['confidence'],z['frame_ids']
        labels = list(map(str,z['names']))
        sigma = z['sigma']
    dim = 2 if kind=='landmarks_2d' else 3
    n,j = conf.shape
    if (not np.array_equal(ids,np.arange(n)) or ids.dtype.kind not in 'iu' or points.shape!=(n,j,dim)
            or len(labels)!=j or len(set(labels))!=j or (clip is not None and n!=clip.n)
            or not np.isfinite(conf).all() or np.any((conf<0)|(conf>1))
            or not np.isfinite(points[conf>0]).all() or np.any(sigma<=0) or not np.isfinite(sigma).all()):
        raise ValueError('Invalid named source timeline, coordinates, confidence or positive uncertainty')
    sigma = np.broadcast_to(sigma,(n,j)).copy()
    from smplx.joint_names import JOINT_NAMES
    mapping = m.get('joint_map',{})
    names = [mapping.get(k,k) for k in labels]
    if set(mapping)-set(labels):
        raise ValueError('Joint map refers to missing predicted labels')
    keep = [i for i,k in enumerate(names) if k in JOINT_NAMES]
    if not keep or len({names[i] for i in keep})!=len(keep):
        raise ValueError('Missing or ambiguous SMPL-X joint correspondence')
    if kind=='hand_joints_3d' and (m.get('side') not in ('left','right') or
            any(not names[i].startswith(m['side']+'_') for i in keep)):
        raise ValueError('Anatomical hand side differs from its joint mapping')
    points = np.where(conf[...,None]>0,points,0.)[:,keep].astype(float)
    sigma,conf = sigma[:,keep],conf[:,keep]
    if kind=='landmarks_2d':
        if m.get('space')!='source_pixels' or len(m.get('image_size',[]))!=2 or min(m['image_size'])<=0:
            raise ValueError('Pixel observations need source dimensions')
        if clip is not None:
            if tuple(m['image_size'])!=tuple(clip.frame_size):
                raise ValueError('Source image dimensions changed')
            ratio = np.asarray(clip.size)/np.asarray(clip.frame_size)
            points *= ratio
            sigma = sigma[...,None]*ratio
    else:
        if m.get('space') not in ('camera_metres','world_metres'):
            raise ValueError('Metric predictions require an explicit registered frame')
        if clip is not None:
            if m['space']=='world_metres':
                from ..object_refinement.storage import arrays_key
                if m.get('camera_to_world_sha256')!=arrays_key(clip.c2w):
                    raise ValueError('World-space prior needs the matching camera registration')
                points = np.einsum('nji,nkj->nki',clip.c2w[:,:3,:3],points-clip.c2w[:,None,:3,3]/clip.scale)
            points *= clip.scale
            sigma = sigma[...,None]*clip.scale
    return dict(kind=kind,indices=np.array([JOINT_NAMES.index(names[i]) for i in keep]),points=points,
                sigma=sigma,confidence=conf,provider=m['provider'],mapped=len(keep),unmapped=j-len(keep))


def apply(clip, paths):
    values = [load_prediction(path,clip) for path in paths]
    if any(v['kind']=='rigid_mesh' for v in values):
        raise ValueError('Supply the fixed asset at pipeline init --mesh')
    clip.extra_predictions = values


def generate(request, output, provider, runtime=None):
    """A configured backend receives explicit input and output paths and emits a bound prediction."""
    from ..frontend.runtime import load_runtime
    cfg = load_runtime(runtime).get('perception',{}).get('providers',{}).get(provider)
    if not cfg or not isinstance(cfg.get('argv'),list) or not cfg['argv']:
        raise ValueError('Configure this provider argv in runtime perception.providers')
    request,output = Path(request).resolve(),Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    subprocess.run([str(x).replace('{request}',str(request)).replace('{output}',str(output)) for x in cfg['argv']],check=True)
    result = load_prediction(output)
    actual = read(output)
    if actual['provider']!=provider or actual.get('video_sha256')!=read(request).get('video_sha256'):
        raise ValueError('Prediction belongs to another request or provider')
    return dict(provider=provider,kind=result['kind'],manifest=str(output))


def main():
    import json
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('inspect'); a.add_argument('manifest')
    a=sub.add_parser('run'); a.add_argument('provider'); a.add_argument('request'); a.add_argument('output'); a.add_argument('--runtime')
    args=p.parse_args()
    if args.action=='run':
        info=generate(args.request,args.output,args.provider,args.runtime)
    else:
        info={k:v for k,v in load_prediction(args.manifest).items() if k not in ('indices','points','sigma','confidence')}
    print(json.dumps(info))

if __name__=='__main__':
    main()
