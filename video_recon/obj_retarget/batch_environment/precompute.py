"""Resumable four-model preparation; heavy artifacts stay in shared caches."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shutil
import time
import cv2
import h5py
import numpy as np
from ..adapters.sources import execute, extract_frames, model_identity
from ..adapters.moge3 import frame_ids
from ..cache import cache_key, find, fingerprint, implementation, materialize, verify, lock
from ..frontend.runtime import load_runtime
from ..input_checks import checked_digest
from ..workflow.io import read, write
from .data import video_info
from ..video_frames import SourceVideo
from .session import identifier, sha, board
from . import gpu_pool

MODELS = ('human3r', 'sam3', 'da3', 'moge3')
MEMORY_MB = dict(human3r=18000, sam3=16000, da3=20000, moge3=9000)


def validate_artifact(model, artifact, info, wanted=None, digests_checked=False):
    """Check file/schema/frame coverage before declaring a supplied path reusable. digests_checked: the index's
    frame digests were taken from cache manifests verified in this run, so the files are not hashed once more."""
    n = info['frames']
    if model == 'human3r':
        root = Path(artifact['dir'])
        for kind, required in [('smpl', {'rotvec','shape','expression','transl','scores'}), ('camera', {'intrinsics'})]:
            files = sorted((root/kind).glob('*.npz'))
            if [p.stem for p in files] != [f'{f:06d}' for f in range(n)]:
                raise ValueError('Human3R frame coverage mismatch: ' + str(root/kind))
            for p in files:
                with np.load(p, allow_pickle=False) as z:
                    if not required <= set(z.files): raise ValueError('Incomplete Human3R file: ' + str(p))
    elif model == 'sam3':
        with h5py.File(artifact['masks'], 'r') as file:
            group = file[artifact['group']]
            for f in range(n):
                for suffix in ('obj_rend_mask','person_mask'):
                    p = f'{f:06d}-k{artifact.get("kid",0)}.{suffix}.png'
                    if p not in group or group[p].shape != tuple(info['size'][::-1]):
                        raise ValueError('SAM3 frame/grid mismatch: ' + p)
    elif model == 'da3':
        arrays = {k:np.load(Path(artifact['dir'])/(k+'.npy'), mmap_mode='r')
                  for k in ('depth','conf','intrinsics','extrinsics')}
        if (arrays['depth'].ndim != 3 or len(arrays['depth']) != n or
                arrays['conf'].shape != arrays['depth'].shape or
                arrays['intrinsics'].shape != (n,3,3) or arrays['extrinsics'].shape != (n,3,4)):
            raise ValueError('DA3 array/frame mismatch')
        if len(list(Path(artifact['rgb_dir']).glob('*.png'))) != n:
            raise ValueError('DA3 needs the exact complete source rgb_dir')
    elif model == 'moge3':
        index = read(artifact['index']); records = index['frames']
        if [r['frame'] for r in records] != list(wanted if wanted is not None else range(n)):
            raise ValueError('MoGe3 frame coverage mismatch; sparse frames require explicit frame_stride')
        for row in records:
            p = Path(row['path'])
            if row.get('sha256') and not digests_checked and checked_digest(p) != row['sha256']:
                raise ValueError('MoGe3 frame checksum changed: ' + str(p))
            with np.load(p, allow_pickle=False) as z:
                if (not {'points','depth','mask','intrinsics','frame_id'} <= set(z.files) or
                        int(z['frame_id']) != row['frame']):
                    raise ValueError('Incomplete/mismatched MoGe3 NPZ')
    else:
        raise ValueError('Unknown preprocessing model: ' + model)


def spec_for(runtime, model):
    spec = deepcopy(runtime[model])
    if model == 'human3r':
        spec.update(smplx_model=runtime['human']['smplx_model'], gender=runtime['human'].get('gender','male'))
        if spec['gender'] not in ('male', 'female', 'neutral'):
            raise ValueError(f"Unsupported SMPL-X gender: {spec['gender']!r}")
        stem = Path(spec['smplx_model']).stem.upper()
        if stem.startswith('SMPLX_') and stem.split('_', 1)[1].lower() in ('male', 'female', 'neutral'):
            if stem.split('_', 1)[1].lower() != spec['gender']:
                raise ValueError(f"SMPL-X model {spec['smplx_model']} does not match gender {spec['gender']!r}")
    # Device assignment is execution state, never part of a prediction's identity.
    spec.pop('cuda_visible_devices', None)
    spec.get('env', {}).pop('CUDA_VISIBLE_DEVICES', None)
    return spec


def command(model, spec, video, output, frames=None, ids=None, options=None):
    if model == 'human3r':
        return [spec['script'],'--seq_path',video,'--model_path',spec['checkpoint'],
                '--smplx_model',spec['smplx_model'],'--smplx_gender',spec['gender'],
                '--output_dir',output,'--size','512','--save','--no_viewer']
    if model == 'sam3':
        anchor = ['--object_anchors',json.dumps(options['anchors'])] if options.get('anchors') else []
        return [spec['script'],'--video',video,'--human_prompt',options['person'],
                '--object_prompt',options['target'],*anchor,'--output_dir',output,'--checkpoint',spec['checkpoint']]
    if model == 'da3':
        return ['-m','obj_retarget.adapters.da3','--frames',frames,'--output',output,'--model',spec['model']]
    return ['-m','obj_retarget.adapters.moge3','--video',video,'--output',output,
            '--checkpoint',spec['checkpoint'],'--frames',','.join(map(str,ids)),
            '--num-tokens',options['num_tokens'],'--refine-steps',options['refine_steps']]


def _artifact(model, root, job, rgb=None):
    if model == 'sam3':
        video = Path(job['video'])
        name = video.name.replace('.0.color.mp4','') if '.0.color.mp4' in video.name else video.stem
        path=root/f'{name}_masks_k0.h5'
        # Identical video bytes under another filename share the same cache.
        if not path.exists():
            candidates=list(root.glob('*_masks_k0.h5'))
            if len(candidates)!=1: raise ValueError('Ambiguous SAM3 output file')
            path=candidates[0]
            with h5py.File(path,'r') as file:
                if len(file)!=1: raise ValueError('Ambiguous SAM3 output group')
                name=next(iter(file))
        return dict(masks=str(path),group=name,kid=0)
    if model == 'da3': return dict(dir=str(root),rgb_dir=str(rgb))
    return dict(dir=str(root))


def sam3_anchor(anchor, job):
    """One of a video's tracker seeds (sam3_anchors): a frame, the object's pixel box [x0, y0, x1, y1] there and/or
    clicks (points with labels 1 on the object, 0 off it), and notes on what was seen there."""
    w, h = job['size']; frame = anchor.get('frame'); box = anchor.get('box')
    points = anchor.get('points') or []; labels = anchor.get('labels', [1]*len(points))
    if (type(frame) is not int or not 0 <= frame < job['frames'] or not anchor.get('notes') or (box is None and not points)
            or len(labels) != len(points) or not set(labels) <= {0, 1}
            or (box is not None and not (len(box) == 4 and 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h))
            or any(not (0 <= x < w and 0 <= y < h) for x, y in points)):
        raise ValueError('sam3_anchors each need a frame, a pixel box [x0, y0, x1, y1] and/or clicks (points, labels 1 on '
                         'the object / 0 off it) inside the frame, and notes on what was seen: '+job['id'])
    return dict(frame=frame, **({'box': list(box)} if box is not None else {}),
                **({'points': [list(q) for q in points], 'labels': list(labels)} if points else {}))


def disagreements(group, kid, frames, worst=2):
    """Frames where the tracked object and the text detection overlap least (IoU < .5, text found something)."""
    rows = []
    for f in range(frames):
        text = f'{f:06d}-k{kid}.obj_text_mask.png'
        if text not in group: return []
        a, b = group[f'{f:06d}-k{kid}.obj_rend_mask.png'][:] > 0, group[text][:] > 0
        if b.any():
            rows.append((np.count_nonzero(a & b) / np.count_nonzero(a | b), f))
    return [f for iou, f in sorted(rows)[:worst] if iou < .5]


def overlay(original, group, kid, f):
    """The object the tracker followed orange, the person blue, what the text detection alone found a white line."""
    painted = original.copy()
    for suffix, color in [('obj_rend_mask', (0, 160, 255)), ('person_mask', (230, 150, 40))]:
        mask = group[f'{f:06d}-k{kid}.{suffix}.png'][:] > 0
        painted[mask] = (painted[mask]*.45 + np.asarray(color)*.55).astype(np.uint8)
    text = f'{f:06d}-k{kid}.obj_text_mask.png'
    if text in group:
        edge = cv2.morphologyEx((group[text][:] > 0).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0
        painted[edge] = (255, 255, 255)
    return painted


def sampled_frames(video, frame_ids):
    """One forward decode, yielding only requested source frames."""
    source = SourceVideo(video)
    try:
        for f in sorted(frame_ids):
            source.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, original = source.read()
            if not ok:
                raise ValueError(f'Cannot decode source frame {f} of {video}')
            yield f, original
    finally:
        source.release()


def mask_packet(job, raw, output, changes=None):
    """Reviewable source/overlay pairs: the first, middle and last frame, the frames the object was tracked from and
    where the tracked object and the text detection disagree most; and a timeline of the whole video. Orange is the
    object the tracker followed, the white line what the text detection alone found, blue the person. Empty templates
    never assert visual review."""
    out = Path(output); out.mkdir(parents=True, exist_ok=True); tiles=[]; evidence=[]
    info = Path(raw['masks']).with_name('object.json')
    found = read(info) if info.is_file() else {}
    anchors = [a['frame'] for a in found.get('anchors', [])]; kid = raw.get('kid',0)
    with h5py.File(raw['masks'],'r') as file:
        group=file[raw['group']]
        disagree = disagreements(group, kid, job['frames'])
        detail = {0, job['frames']//2, job['frames']-1, *disagree, *anchors}
        if changes:
            detail.update(row['peak_frame'] for row in changes.values() if row['peak_frame'] is not None)
        overview = set(np.linspace(0, job['frames'] - 1, 16).round().astype(int).tolist())
        thumbnails = []
        for f, original in sampled_frames(job['video'], detail | overview):
            painted = overlay(original, group, kid, f)
            if f in overview:
                tile = cv2.resize(painted, (320, max(1, round(320*painted.shape[0]/painted.shape[1]))),
                                  interpolation=cv2.INTER_AREA)
                for colour, thickness in [((0, 0, 0), 4), ((255, 255, 255), 2)]:
                    cv2.putText(tile, f'f{f}', (6, 22), cv2.FONT_HERSHEY_SIMPLEX, .7, colour, thickness)
                thumbnails.append(tile)
            if f not in detail:
                continue
            view='object orange / person blue'+(' / text white' if f'{f:06d}-k{kid}.obj_text_mask.png' in group else '')
            view+=' / anchor' if f in anchors else ' / disagree' if f in disagree else ''
            source=out/f'source_{f:06d}.png'; masks=out/f'masks_{f:06d}.png'
            cv2.imwrite(str(source),original); cv2.imwrite(str(masks),painted)
            tiles.extend([dict(video=job['id'],frame=f,path=str(source),view='source'),
                          dict(video=job['id'],frame=f,path=str(masks),view=view)])
            evidence.append(dict(frame_id=f,path=str(source),sha256=sha(source)))
        line = out/'timeline.jpg'
        thumbnails += [np.zeros_like(thumbnails[0])] * (-len(thumbnails) % 4)
        cv2.imwrite(str(line), np.vstack([np.hstack(thumbnails[i:i+4]) for i in range(0,len(thumbnails),4)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        if 'tracked_area' in found:
            lost = [i for i, area in enumerate(found['tracked_area']) if area == 0]
        else:
            lost = [i for i in range(job['frames']) if not group[f'{i:06d}-k{kid}.obj_rend_mask.png'][:].any()]
    context=dict(masks_sha256=checked_digest(raw['masks']),video_sha256=job['video_sha256'])
    boards=[board(out/f'board_{i//4:03d}',tiles[i:i+4],kind='mask',context=context) for i in range(0,len(tiles),4)]
    tracked=dict(anchors=found.get('anchors'),timeline=str(line),disagree_frames=disagree,lost_frames=lost)
    if changes is not None:
        tracked['last_exclusion']=changes
    write(out/'answer_template.json',dict(video=job['id'],actually_viewed=False,reviewer='',
          decision='',boards=boards,notes='',object=tracked,selection_base=dict(mode='reviewed',sha256=context['masks_sha256']),
          selection=dict(reviewer='assistant_visual',notes='',
          video_sha256=job['video_sha256'],evidence=evidence,regions=[])))
    return dict(boards=boards,answer_template=str(out/'answer_template.json'))


def run(request, output):
    """Run only missing predictions. Repeating the same request resumes its output."""
    out=Path(output).resolve(); out.mkdir(parents=True,exist_ok=True)
    with lock(out/'.precompute.lock'):
        return _run(request,out)


def _run(request, out):
    runtime=load_runtime(request.get('runtime')); cache=Path(runtime['cache_root'])
    models=request.get('models',list(MODELS))
    if not models or len(set(models))!=len(models) or not set(models)<=set(MODELS):
        raise ValueError('models must contain unique supported model names')
    fixed=set(request.get('fixed',[]))                    # models that must not run: supplied or cached only
    if not fixed<=set(models): raise ValueError('fixed must name models of this request')
    videos=deepcopy(request['videos'])
    if not videos or len({v['id'] for v in videos})!=len(videos): raise ValueError('Unique video ids required')
    for job in videos:
        identifier(job['id']); job['video']=str(Path(job['video']).resolve())
        job.update(video_info(job['video']),video_sha256=checked_digest(job['video']))
    identity=dict(request=request,videos=[[j['id'],j['video_sha256']] for j in videos])
    saved=out/'request.json'
    if saved.exists() and read(saved)!=identity: raise ValueError('Preparation inputs changed; use a new version directory')
    if not saved.exists(): write(saved,identity)
    old=read(out/'paths.json') if (out/'paths.json').exists() else {}
    reuse=read(request['reuse_paths']) if request.get('reuse_paths') else {}
    for item in reuse.get('videos',[]):
        current=next((j for j in videos if j['id']==item['id']),None)
        if current and current['video_sha256']!=item['video_sha256']:
            raise ValueError('reuse_paths video content mismatch')
    attempts=out/'attempts'; attempts.mkdir(exist_ok=True)
    attempt=attempts/f'{len(list(attempts.iterdir()))+1:04d}'; attempt.mkdir()
    moge={**dict(num_tokens=2400,refine_steps=3,frame_stride=1,shard_frames=32),**request.get('moge3',{})}
    if type(moge['shard_frames']) is not int or moge['shard_frames']<1: raise ValueError('Positive shard_frames required')
    state=dict(schema='batch-precompute/v1',status='running',models=models,request=str(saved),videos=[],jobs={},
               started=time.time(),gpu_policy='one heavy job per free physical GPU; no chat workers')
    tasks=[]; plans={}; specs={}; keys=set()
    manifests={}                                  # of the cached runs verified here: every file's digest, just checked
    for job in videos:
        row=dict(id=job['id'],video=job['video'],video_sha256=job['video_sha256'],inputs={},models={})
        state['videos'].append(row)
        supplied={}; prior_row={}
        for prior in (reuse,old):
            match=next((r for r in prior.get('videos',[]) if r['id']==job['id'] and r['video_sha256']==job['video_sha256']),{})
            supplied.update(match.get('inputs',{}))
            if match: prior_row=match
        supplied.update(job.get('inputs',{}))
        if prior_row.get('inputs',{}).get('sam3')==supplied.get('sam3'):
            for field in ('mask_status','mask_review','mask_answer'):
                if field in prior_row: row[field]=prior_row[field]
        if supplied.get('sam3_raw'): row['inputs']['sam3_raw']=supplied['sam3_raw']
        for model in models:
            ids=frame_ids(job['frames'],moge['frame_stride']) if model=='moge3' else None
            if model in supplied:
                validate_artifact(model,supplied[model],job,ids)
                row['inputs'][model]=supplied[model]; row['models'][model]=dict(status='reused')
                continue
            if model not in specs:
                spec=spec_for(runtime,model)
                if not Path(spec['python']).is_file() or not Path(spec['cwd']).is_dir():
                    raise ValueError(f'Missing {model} runtime; configure request.runtime')
                specs[model]=(spec,model_identity(spec))
            spec,model_id=specs[model]
            base=dict(video_sha256=job['video_sha256'],code=implementation('adapters/sources.py'))
            key=dict(**base,model=model_id); options={}; rgb=None
            if model=='sam3':
                target=job.get('moving_object_prompt',job.get('target','')).strip()
                if not target: raise ValueError('Inspect source and specify moving_object_prompt for '+job['id'])
                options=dict(target=target,person=job.get('person_prompt','a person'))
                if job.get('sam3_anchors'): options['anchors']=[sam3_anchor(a,job) for a in job['sam3_anchors']]
                key.update(options)
            if model=='da3':
                key['worker']=implementation('adapters/da3.py')
                rgb=cache/'frames'/fingerprint(base)
            if model=='moge3':
                options={k:moge[k] for k in ('num_tokens','refine_steps')}
                key.update(options=options,worker=implementation('adapters/moge3.py'))
            chunks=[ids[i:i+moge['shard_frames']] for i in range(0,len(ids),moge['shard_frames'])] if ids else [None]
            refs=[]
            for chunk in chunks:
                inputs=dict(key,frame_ids=chunk) if chunk is not None else key
                found=find(cache,model,inputs)         # a run of the same inputs, from any checkout
                name=model+'-'+cache_key(inputs); root=found or cache/model/cache_key(inputs)
                refs.append(dict(id=name,root=str(root),frames=chunk))
                if found is not None:
                    manifests[str(root)]=verify(root); state['jobs'][name]=dict(status='cached',output=str(root)); continue
                if model in fixed:
                    raise ValueError(f'{model} is fixed, but {job["id"]} has no cached result {name}: '
                                     'its code, model files or settings differ from the cached run')
                if name in keys: continue
                keys.add(name)
                tasks.append(dict(id=name,model=model,job=job,inputs=inputs,spec=spec,frames=chunk,
                                  options=options,rgb=str(rgb) if rgb else None,
                                  min_free_mb=float(request.get('gpu',{}).get('min_free_mb',{}).get(model,MEMORY_MB[model]))))
                state['jobs'][name]=dict(status='pending',video=job['id'],model=model)
            plans[(job['id'],model)]=dict(refs=refs,rgb=rgb)
    def save():
        write(attempt/'status.json',state)
        compact={k:v for k,v in state.items() if k!='jobs'}
        compact.update(jobs_path=str(attempt/'status.json'),job_counts=dict(Counter(r['status'] for r in state['jobs'].values())))
        write(out/'paths.json',compact)
    save()
    # Extract each required DA3 RGB sequence once, in a bounded CPU pool. GPU
    # workers never duplicate extraction, nor occupy a card while decoding PNGs.
    frame_jobs={str(p['rgb']):next(j for j in videos if j['id']==vid)
                for (vid,model),p in plans.items() if model=='da3'}
    def frames(item):
        _,j=item; base=dict(video_sha256=j['video_sha256'],code=implementation('adapters/sources.py'))
        return materialize(cache,'frames',base,lambda d:extract_frames(j['video'],d))
    with ThreadPoolExecutor(max_workers=max(1,int(request.get('cpu_workers',4)))) as pool:
        list(pool.map(frames,frame_jobs.items()))
    def worker(task,device):
        spec=deepcopy(task['spec']); spec['env']=dict(spec.get('env',{}),CUDA_VISIBLE_DEVICES=device,
                                                    OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
        log=attempt/(task['id']+'.log')
        def build(dest):
            execute(spec,command(task['model'],spec,task['job']['video'],dest,task['rgb'],task['frames'],task['options']),log)
            shutil.copyfile(log,dest/'inference.log')
            if task['model']!='moge3': validate_artifact(task['model'],_artifact(task['model'],dest,task['job'],task['rgb']),task['job'])
        root=materialize(cache,task['model'],task['inputs'],build)
        return str(root)
    def completed(task,value):
        previous=state['jobs'][task['id']]
        state['jobs'][task['id']]=dict(value,video=task['job']['id'],model=task['model'],
                                      started=previous.get('started'),finished=time.time(),log=str(attempt/(task['id']+'.log')))
        save()
    def started(task,device):
        state['jobs'][task['id']].update(status='running',gpu=device,started=time.time(),log=str(attempt/(task['id']+'.log')))
        save()
    g=request.get('gpu',{})
    gpu_pool.run(tasks,worker,requested=g.get('devices','all'),lock_dir=g.get('lock_dir','/tmp/obj-retarget-gpu-locks'),
                 wait_seconds=g.get('wait_seconds',3600),on_result=completed,on_start=started)
    for job,row in zip(videos,state['videos']):
        for model in models:
            if model in row['inputs']: continue
            plan=plans[(job['id'],model)]; refs=plan['refs']
            missing=[r['id'] for r in refs if state['jobs'][r['id']]['status'] not in ('cached','complete')]
            if missing:
                row['models'][model]=dict(status='incomplete',jobs=missing); continue
            if model=='moge3':
                records=[]; known_all=True
                for ref in refs:
                    root=Path(ref['root'])
                    # a frame's digest is in its run's manifest: verified against the file a moment ago (a cached run)
                    # or written when the run was published (one made here). Hashing the frames again read every
                    # depth file a second time: tens of GB per video
                    known=(manifests.get(str(root)) or read(root/'cache.json')).get('files',{})
                    for item in read(root/'index.json')['frames']:
                        p=root/item['file']
                        known_all=known_all and item['file'] in known
                        records.append(dict(frame=item['frame'],path=str(p),sha256=known.get(item['file']) or checked_digest(p)))
                records.sort(key=lambda r:r['frame'])
                index=out/job['id']/'moge3_index.json'
                write(index,dict(schema='moge3-index/v1',video_sha256=job['video_sha256'],frames=records,settings=moge,
                                 intrinsics='normalized',coordinates='per-frame camera; no cross-frame registration'))
                artifact=dict(index=str(index))
            else: artifact=_artifact(model,Path(refs[0]['root']),job,plan['rgb'])
            validate_artifact(model,artifact,job,frame_ids(job['frames'],moge['frame_stride']) if model=='moge3' else None,
                              digests_checked=model=='moge3' and known_all)
            row['inputs'][model]=artifact; row['models'][model]=dict(status='complete')
        sam=row['inputs'].get('sam3')
        if sam:
            if job.get('sam3_selection'):
                from ..mask_selection import select
                sam=row['inputs'].get('sam3_raw',sam)
                selected=select(dict(video=job['video'],masks=sam['masks'],mask_group=sam['group'],mask_kid=sam.get('kid',0)),
                                job['sam3_selection'],cache)
                row['inputs']['sam3_raw']=sam
                row['inputs']['sam3']=dict(sam,masks=selected['masks'])
                row['mask_status']='exclusions_applied_needs_visual_review'
            elif not row.get('mask_status'): row['mask_status']='needs_visual_review'
            if not row.get('mask_review') or job.get('sam3_selection'):
                packet=out/job['id']/('mask_review_'+checked_digest(row['inputs']['sam3']['masks'])[:12])
                if not (packet/'answer_template.json').exists(): mask_packet(job,row['inputs']['sam3'],packet)
                row['mask_review']=str(packet/'answer_template.json')
    state['status']='complete' if all(m in r['inputs'] for r in state['videos'] for m in models) else 'incomplete'
    state['seconds']=time.time()-state['started']; save()
    return dict(paths=str(out/'paths.json'),status=state['status'],videos=len(videos),
                inference_jobs=len(tasks),mask_review_pending=[r['id'] for r in state['videos']
                    if 'sam3' in r['inputs'] and r.get('mask_status')!='reviewed_keep'],
                next='Review SAM3 source/overlay boards; mask-review writes a new corrected paths registry')


def exclusion_source(row, answer, packet):
    current=row['inputs']['sam3']
    raw=row['inputs'].get('sam3_raw',current)
    base=answer.get('selection_base',packet.get('selection_base'))
    if base is None:
        return raw  # Existing packets specify the complete selection on the raw masks.
    if not isinstance(base,dict) or base.get('mode') not in ('reviewed','raw'):
        raise ValueError('Mask selection_base needs a reviewed or raw mode and its sha256')
    source=current if base['mode']=='reviewed' else raw
    if base.get('sha256')!=checked_digest(source['masks']):
        raise ValueError('Mask selection_base refers to a different mask version')
    return source


def exclusion_changes(rows):
    result={}
    for target in ('object','person'):
        counts=np.array([r[target+'_removed_pixels'] for r in rows],dtype=np.int64)
        ids=np.flatnonzero(counts)
        groups=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1) if len(ids) else []
        result[target]=dict(removed_pixels=int(counts.sum()),ranges=[
            [rows[g[0]]['frame_id'],rows[g[-1]]['frame_id']] for g in groups],
            peak_frame=rows[int(counts.argmax())]['frame_id'] if len(ids) else None)
    return result


def validate_mask_answer(row, answer):
    """The keep/exclude contract, shared by stage acceptance and application.

    Only the packet's required boards approve these masks. Extra diagnostic views
    may be recorded too, but need not have the packet's source/mask context.
    """
    from .session import verify_board
    if answer.get('actually_viewed') is not True or not answer.get('reviewer') or not answer.get('notes'):
        raise ValueError('Actual mask viewing, reviewer and notes required')
    if not row or answer.get('video') != row['id'] or 'sam3' not in row['inputs']:
        raise ValueError('Unknown/unready video')
    if answer.get('decision') not in ('keep', 'exclude'):
        raise ValueError('Mask decision must be keep or exclude')
    selection = answer.get('selection')
    if answer['decision'] == 'exclude' and (not isinstance(selection, dict) or not selection.get('regions')):
        raise ValueError('Mask exclusions require explicit selection.regions')
    packet = read(row['mask_review'])
    if answer['decision']=='exclude':
        exclusion_source(row,answer,packet)
    expected = packet['boards']
    if not set(expected) <= set(answer.get('boards', [])):
        raise ValueError('View all source/mask boards for this video')
    if checked_digest(row['video']) != row['video_sha256']:
        raise ValueError('Source video changed')
    context = dict(masks_sha256=checked_digest(row['inputs']['sam3']['masks']), video_sha256=row['video_sha256'])
    for path in expected:
        if verify_board(path)['context'] != context:
            raise ValueError(f'Mask review board belongs to different masks/source: {path}')


def review_masks(paths, answers, output):
    """Apply visually specified exclusions, or record that existing masks are kept.

    Writes a new registry; raw masks, inference artifacts and prior registry stay
    intact. It does not invoke any GPU workers.
    """
    from ..mask_selection import select
    source=Path(paths).resolve(); state=deepcopy(read(source)); out=Path(output).resolve()
    if out.exists(): raise ValueError('Use a new mask-review output directory')
    if isinstance(answers,dict): answers=[answers]                 # one video's answer on its own
    if len({a['video'] for a in answers})!=len(answers): raise ValueError('Duplicate mask-review video')
    rows = {row['id']: row for row in state['videos']}
    for answer in answers:
        validate_mask_answer(rows.get(answer['video']), answer)
    runtime=load_runtime(read(state['request'])['request'].get('runtime'))
    for answer in answers:
        row = rows[answer['video']]
        if answer['decision']=='exclude':
            base=exclusion_source(row,answer,read(row['mask_review']))
            selected=select(dict(video=row['video'],masks=base['masks'],mask_group=base['group'],mask_kid=base.get('kid',0)),answer['selection'],runtime['cache_root'])
            row['inputs'].setdefault('sam3_raw',row['inputs']['sam3'])
            row['inputs']['sam3']=dict(base,masks=selected['masks'])
            row['mask_status']='exclusions_applied_needs_visual_review'
            # Changed masks get fresh boards, so the old overlay cannot approve them.
            packet=out/row['id']/'mask_review'
            changes=exclusion_changes(read(selected['mask_selection'])['changes'])
            mask_packet(dict(row,**video_info(row['video'])),row['inputs']['sam3'],packet,changes)
            row['mask_review']=str(packet/'answer_template.json')
        elif answer['decision']=='keep': row['mask_status']='reviewed_keep'
        else: raise ValueError('Mask decision must be keep or exclude')
        row['mask_answer']=answer
    state['parent_paths']=str(source); state['mask_review_note']='Sampled visual review, not every-frame acceptance'
    write(out/'paths.json',state)
    return dict(paths=str(out/'paths.json'),mask_review_pending=[r['id'] for r in state['videos']
                if 'sam3' in r['inputs'] and r.get('mask_status')!='reviewed_keep'])


def validate_mask_review(row):
    from .session import verify_board
    answer=row.get('mask_answer',{})
    if (row.get('mask_status')!='reviewed_keep' or answer.get('decision')!='keep' or
            answer.get('actually_viewed') is not True or not answer.get('reviewer')):
        raise ValueError('Current SAM3 masks need an actual keep review')
    expected=read(row['mask_review'])['boards']
    if not set(expected)<=set(answer.get('boards',[])): raise ValueError('Incomplete mask review')
    for path in expected:
        meta=verify_board(path)
        if meta['context']!=dict(masks_sha256=checked_digest(row['inputs']['sam3']['masks']),video_sha256=row['video_sha256']):
            raise ValueError('Reviewed masks/source changed')
