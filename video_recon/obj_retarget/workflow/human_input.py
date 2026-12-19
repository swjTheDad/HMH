"""Select the SAM-reviewed person and explicitly derive isolated missing predictions."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .numerics import rotations
from .io import write
from ..threaded_io import WORKERS, ordered


def stable_identity(motion_path, config, output, *, maximum_bone_change=.08, device='cuda'):
    """Use one robust measured Human3R identity, retaining raw betas/provenance.

    This is an explicit input calibration, not per-frame fitting. Reject a
    shared identity that changes any measured body bone beyond the bound.
    """
    import torch
    from smplx.lbs import blend_shapes, vertices2joints
    from ..human_model import HumanModel
    from .io import read, stamp
    src=dict(np.load(motion_path,allow_pickle=False))
    valid=np.asarray(src.get('human_valid',np.ones(len(src['frame_ids']),bool)),bool)
    measured=np.asarray(src.get('human_measured',valid),bool)&valid
    if not measured.any():raise ValueError('Shared identity requires measured human frames')
    bound=float(maximum_bone_change)
    if not 0<bound<=.08:raise ValueError('Identity bone-change bound must lie in (0,.08]')
    parameters={k:src[k] for k in ('rotvec','shape','expression','transl')}
    model=HumanModel(read(config) if isinstance(config,(str,Path)) else config,parameters,src,device)
    beta=np.median(src['shape'][measured],axis=0).astype(src['shape'].dtype)
    shared=np.broadcast_to(beta,src['shape'].shape).copy()
    body=model.model;T=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    with torch.no_grad():
        old=vertices2joints(body.J_regressor,body.v_template[None]+blend_shapes(T(src['shape']),body.shapedirs))[:,:22]
        new=vertices2joints(body.J_regressor,body.v_template[None]+blend_shapes(T(shared),body.shapedirs))[:,:22]
        parents=body.parents[1:22]
        old_length=(old[:,1:]-old[:,parents]).norm(dim=-1)
        new_length=(new[:,1:]-new[:,parents]).norm(dim=-1)
        change=(new_length/old_length-1).abs().cpu().numpy()
    if change[measured].max()>bound:raise ValueError('Robust shared identity exceeds the declared bone-change bound')
    # Reinitialize the same head-camera gauge using the calibrated identity.
    # Later tools reconstruct precisely this reference from the new handoff.
    result=dict(src,source_shape=src['shape'].copy(),shape=shared)
    calibrated=HumanModel(read(config) if isinstance(config,(str,Path)) else config,
        {k:result[k] for k in parameters},result,device)
    result['vertices_camera'],result['joints_camera']=calibrated.evaluate()
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/'human_motion.npz',**result)
    report=dict(source=stamp(motion_path),method='median of measured valid Human3R betas',
        selected_beta=beta.tolist(),maximum_bone_change=bound,
        achieved_maximum_bone_change=float(change[measured].max()),measured_frames=int(measured.sum()),
        identity_constant=True,scale_preserved=True,visual_acceptance=False)
    write(out/'identity_calibration.json',report)
    return dict(motion=str(out/'human_motion.npz'),report=str(out/'identity_calibration.json'))


def prepare(raw, obs, output, source_review, maximum_gap=15):
    raw=Path(raw);output=Path(output);(output/'smpl').mkdir(parents=True);(output/'camera').mkdir()
    count=len(obs['frame_ids']);rows={};cameras={};missing=[];selected={};overrides=source_review.get('human_subject_indices',{})
    keys=('rotvec','shape','expression','transl','scores')
    def read(f):
        """Frame f's Human3R camera where it is finite (else None), and its people where that camera is (else None)."""
        smpl=raw/f'smpl/{f:06d}.npz';camera=raw/f'camera/{f:06d}.npz';found=d=None
        if camera.exists():
            with np.load(camera,allow_pickle=False) as z:found={k:z[k] for k in ('pose','intrinsics')}
            if any(not np.isfinite(v).all() for v in found.values()):found=None
        if found is not None and smpl.exists():
            with np.load(smpl,allow_pickle=False) as z:d={k:z[k] for k in keys}
        return found,d
    # every frame's two files read by a few threads ahead of the loop: one after the other, the cold reads of 1200 small
    # files on the network filesystem took a minute; the same arrays in the same order (threaded_io.ordered)
    frames=ordered(read,range(count))
    for f,(found,d) in enumerate(frames):
        if found is not None:cameras[f]=found
        if d is None:missing.append(f);continue
        subjects=len(d['rotvec'])
        if not subjects or any(not np.isfinite(d[k]).all() for k in keys):missing.append(f);continue
        if subjects==1:index=0
        elif str(f) in overrides:index=int(overrides[str(f)])
        else:
            # Raw Human3R translation is head-centered in its own image camera.
            # Match it to the reviewed SAM subject, not to an arbitrary array row.
            mask=cv2.resize(obs['people'][f],(d['scores'].shape[1],d['scores'].shape[0]),interpolation=cv2.INTER_NEAREST)
            yy,xx=np.nonzero(mask)
            if not len(xx):raise ValueError(f'Frame {f}: multiple Human3R people without a reviewed SAM subject')
            target=np.array([(xx.min()+xx.max())/2,yy.min()+.12*(yy.max()-yy.min())]);q=d['transl'] @ cameras[f]['intrinsics'].T
            uv=q[:,:2]/q[:,2:];scores=np.linalg.norm(uv-target,axis=1);order=np.argsort(scores)
            if scores[order[1]]-scores[order[0]]<.05*max(1,yy.max()-yy.min()):raise ValueError(f'Frame {f}: ambiguous Human3R subject; provide explicit human_subject_indices')
            index=int(order[0])
        if not 0<=index<subjects:raise ValueError('Invalid Human3R subject index')
        rows[f]={k:(v[index:index+1] if k!='scores' else v) for k,v in d.items()};selected[str(f)]=index
    available=sorted(rows)
    valid=np.ones(count,bool);unsupported=[]
    if not available:
        return dict(raw=str(raw),derived=str(output),subject_indices={},recovered_frames=[],human_valid=[False]*count,
                    unsupported_frames=list(range(count)),applicable=False,acceptance=False)
    recovery=[]
    for f in missing:
        unsupported_frame=not np.any(obs['people'][f])
        left=max((i for i in available if i<f),default=available[0]);right=min((i for i in available if i>f),default=available[-1])
        if max(abs(f-left),abs(right-f))>maximum_gap:unsupported_frame=True
        if unsupported_frame:
            # A neighboring row keeps the NPZ rectangular, but validity=false
            # excludes it from fitting, generated priors and rendered evidence.
            valid[f]=False;unsupported.append(f);left=right=min(available,key=lambda i:abs(i-f))
        alpha=0. if left==right else (f-left)/(right-left);a,b=rows[left],rows[right]
        d={k:a[k].copy() if k=='scores' else (1-alpha)*a[k]+alpha*b[k] for k in keys}
        for j in range(53):
            pair=Rotation.from_rotvec(np.stack([a['rotvec'][0,j],b['rotvec'][0,j]])).as_matrix()
            d['rotvec'][0,j]=Rotation.from_matrix(rotations([0,1],pair,[alpha])[0]).as_rotvec()
        rows[f]=d
        if f not in cameras:
            ca,cb=cameras[left],cameras[right];pose=np.eye(4);pose[:3,:3]=rotations([0,1],np.stack([ca['pose'][:3,:3],cb['pose'][:3,:3]]),[alpha])[0]
            pose[:3,3]=(1-alpha)*ca['pose'][:3,3]+alpha*cb['pose'][:3,3]
            cameras[f]=dict(pose=pose,intrinsics=(1-alpha)*ca['intrinsics']+alpha*cb['intrinsics'])
        recovery.append(dict(frame=f,neighbors=[left,right],basis='inactive storage row; not reconstructed or rendered' if unsupported_frame else 'derived temporal interpolation; not an original network observation'))
    def save(f):
        np.savez(output/f'smpl/{f:06d}.npz',**rows[f]);np.savez(output/f'camera/{f:06d}.npz',**cameras[f])
    # the same files written by a few threads: one after the other, closing each small file on the network filesystem
    # took 25 ms
    with ThreadPoolExecutor(WORKERS) as pool:list(pool.map(save,range(count)))
    report=dict(raw=str(raw),derived=str(output),subject_indices=selected,recovered_frames=recovery,human_valid=valid.tolist(),unsupported_frames=unsupported,applicable=True,
                original_articulation='preserved where available; missing frames explicitly derived',acceptance=False)
    write(output/'provenance.json',report);return report
