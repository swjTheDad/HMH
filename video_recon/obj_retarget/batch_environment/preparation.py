"""Four-model startup followed by camera/mask environment manifest assembly."""
from pathlib import Path
import cv2
import h5py
import numpy as np
from ..adapters.da3 import read as read_da3
from ..adapters.sam3 import read_frame
from ..workflow.io import write, read
from .data import video_info
from .session import sha, identifier, manifest, result, reading, init, board
from .data import image
from ..video_frames import SourceVideo


def scan(directory, output, recursive=False):
    """Cheap input discovery/source boards before any inference or semantic answers."""
    out=Path(output).resolve()
    if out.exists(): raise ValueError('Use a new scan output directory')
    files=sorted(p.resolve() for p in (Path(directory).rglob('*') if recursive else Path(directory).glob('*'))
                 if p.is_file() and p.suffix.lower() in ('.mp4','.mov','.mkv','.avi'))
    if not files: raise ValueError('No videos found')
    out.mkdir(parents=True); rows=[]; tiles=[]
    for i,path in enumerate(files):
        vid=f'clip{i+1:04d}'; row=dict(id=vid,video=str(path),**video_info(path)); rows.append(row)
        for f in np.unique(np.linspace(0,row['frames']-1,3,dtype=int)):
            p=out/f'{vid}_f{f:06d}.png'; cv2.imwrite(str(p),image(row,int(f)))
            tiles.append(dict(video=vid,frame=int(f),path=str(p)))
    boards=[board(out/f'board_{i//4:03d}',tiles[i:i+4],kind='source',context={}) for i in range(0,len(tiles),4)]
    write(out/'inventory.json',dict(videos=rows,boards=boards))
    write(out/'prepare_template.json',dict(scene_group='',reference='',fit_videos=[],
            models=['human3r','sam3','da3','moge3'],gpu=dict(devices='all'),
            videos=[dict(id=r['id'],video=r['video'],moving_object_prompt='') for r in rows]))
    return dict(inventory=str(out/'inventory.json'),boards=boards,prepare_template=str(out/'prepare_template.json'),
                next='View sources, split distinct physical scenes, fill prompts/reference/fit split or attach existing caches')


def prepare(request, output):
    """Fill missing predictions first; assemble only with reviewed SAM3 masks."""
    from .precompute import run as precompute, validate_artifact, validate_mask_review
    from .focal import evidence as focal_evidence, choose as choose_focal, rescaled
    from ..input_checks import checked_digest
    out=Path(output).resolve()
    if (out/'manifest.json').exists():
        if read(out/'prepare_request.json')!=request: raise ValueError('Use a new preparation version for changed inputs')
        return dict(manifest=str(out/'manifest.json'),paths=read(out/'preparation.json')['paths'],cached=True)
    out.mkdir(parents=True,exist_ok=True); rows=[]
    if request.get('precompute_paths'):
        paths=Path(request['precompute_paths']).resolve()
    else:
        progress=precompute(request,out/'precompute'); paths=Path(progress['paths'])
    registry=read(paths); entries={r['id']:r for r in registry['videos']}
    expected=request.get('models',['human3r','sam3','da3','moge3'])
    pending=[]; incomplete=[]
    for job in request['videos']:
        entry=entries.get(job['id'])
        if not entry or checked_digest(job['video'])!=entry['video_sha256']:
            raise ValueError('Precompute paths do not match requested videos')
        incomplete.extend(f"{job['id']}:{m}" for m in expected if m not in entry['inputs'])
        if entry.get('mask_status')!='reviewed_keep': pending.append(job['id'])
    if incomplete or pending:
        return dict(paths=str(paths),status='incomplete' if incomplete else 'needs_mask_review',
                    incomplete=incomplete,mask_review_pending=pending,
                    next='Finish missing inference; view SAM3 boards and use mask-review, then prepare with precompute_paths')
    for job in request['videos']:
        vid=identifier(job['id']); video=Path(job['video']).resolve(); info=video_info(video)
        inputs=entries[vid]['inputs']; da3=inputs.get('da3'); sam=inputs.get('sam3')
        validate_mask_review(entries[vid])
        if not sam: raise ValueError('Environment preparation requires SAM3 inputs')
        validate_artifact('sam3',sam,info)
        if all(job.get(k) for k in ('cameras','observations','camera_size')):
            # Preserve supplied cameras/depth, but rebuild dynamic masks from the
            # reviewed segmentation. Otherwise exclusions would never reach fit.
            with np.load(job['observations']) as z:
                arrays={k:z[k].copy() for k in z.files}
            ids=arrays.get('frame_ids')
            if ids is None: raise ValueError('Existing observations require frame_ids')
            h,w=arrays['masks'].shape[1:]; masks=[]; people=[]
            with h5py.File(sam['masks'],'r') as file:
                for f in ids:
                    obj,person=read_frame(file[sam['group']],int(f),info['size'],[w,h],sam.get('kid',0))
                    masks.append(obj); people.append(person)
            folder=out/vid; folder.mkdir(exist_ok=True)
            arrays.update(masks=np.asarray(masks),people=np.asarray(people))
            np.savez_compressed(folder/'observations.npz',**arrays)
            rows.append(dict(job,video=str(video),observations=str(folder/'observations.npz'),precompute_paths=str(paths)))
            continue
        if not da3: raise ValueError('Missing DA3 inputs for environment cameras')
        validate_artifact('da3',da3,info)
        dep,conf,K,ext=read_da3(da3['dir']); n,h,w=dep.shape
        if n!=info['frames']: raise ValueError('DA3 count differs from video; provide explicit caches with frame_ids for sparse data')
        frames=sorted(Path(da3['rgb_dir']).glob('*.png'))
        if len(frames)!=n: raise ValueError('DA3 source frame count mismatch')
        cap=SourceVideo(str(video)); errors=[]
        try:
            for f in np.unique(np.linspace(0,n-1,min(n,7),dtype=int)):
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(f)); ok,im=cap.read(); source=cv2.imread(str(frames[f]))
                if not ok or source is None: raise ValueError('Cannot verify source frame')
                error=float(np.mean(np.abs(cv2.resize(im,source.shape[1::-1]).astype(float)-source)))
                errors.append(error)
                if error>3: raise ValueError('DA3/video sampled frame content mismatch')
        finally: cap.release()
        # Retain depth as mmap .npy; store only small camera/mask arrays in the NPZ.
        masks=[]; people=[]
        with h5py.File(sam['masks'],'r') as file:
            group=file[sam['group']]
            for f in range(n):
                obj,person=read_frame(group,f,info['size'],[w,h],sam.get('kid',0)); masks.append(obj); people.append(person)
        C=np.tile(np.eye(4),(n,1,1)); C[:,:3]=ext; C=np.linalg.inv(C)
        # The focal length: DA3's and MoGe's estimates and the one used (focal.py; default their geometric mean).
        choice=request.get('focal','geo'); choice=choice.get(vid,'geo') if isinstance(choice,dict) else choice
        found=focal_evidence(K,[w,h],(inputs.get('moge3') or {}).get('index'),C)
        f,how=choose_focal(found,choice); K,factor=rescaled(K,f)
        found.update(chosen=f,how=how,factor_on_da3=factor)
        folder=out/vid; folder.mkdir(exist_ok=True)
        np.savez_compressed(folder/'cameras.npz',K=K,c2w=C,frame_ids=np.arange(n))
        np.savez_compressed(folder/'observations.npz',masks=np.asarray(masks),people=np.asarray(people),frame_ids=np.arange(n))
        row=dict(id=vid,video=str(video),cameras=str(folder/'cameras.npz'),camera_size=[w,h],
                 observations=str(folder/'observations.npz'),depth_dir=str(Path(da3['dir']).resolve()),precompute_paths=str(paths))
        if job.get('registration'): row['registration']=job['registration']
        rows.append(row)
        write(folder/'preparation.json',dict(da3=da3,sam3=sam,source_alignment_sample_mae_max=max(errors),
                                           precompute_paths=str(paths),object_tracking=False,focal=found))
    for row in rows:
        if not row.get('registration'):
            row['registration']=dict(source_to_task_scale=1.,source_to_task_rigid=np.eye(4).tolist(),
                                     status='accepted' if row['id']==request['reference'] else 'needs_registration',episode_id=row['id'])
    m=dict(schema='batch-environment/v1',scene_group=request['scene_group'],reference=request['reference'],
           fit_videos=request['fit_videos'],videos=rows)
    write(out/'prepare_request.json',request); write(out/'preparation.json',dict(paths=str(paths)))
    write(out/'manifest.json',m)
    return dict(manifest=str(out/'manifest.json'),paths=str(paths),videos=len(rows),next='init, overview; register videos still marked needs_registration before fit')


def adopt(root, stage, review_id, output):
    r=result(root,stage); review=reading(root,review_id,'registration')
    if r['request']['kind']!='register' or r['summary']['board'] not in review['boards'] or review['answers'].get('decision')!='pass':
        raise ValueError('Need a passed actual review of this registration candidate')
    m=read(r['summary']['candidate_manifest']); target=r['request']['video']
    row=next(r for r in m['videos'] if r['id']==target); row['registration']['status']='accepted'
    row['registration']['visual_review']=dict(session=str(Path(root).resolve()),reading=review_id)
    out=Path(output).resolve()
    if out.exists(): raise ValueError('Use a new manifest path')
    write(out,m)
    return dict(manifest=str(out),next='init a new session with this manifest; old session remains unchanged')
