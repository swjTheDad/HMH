from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import copy
import json
import sys
import threading
import time
import cv2
import h5py
import numpy as np
import pytest
from obj_retarget.batch_environment import gpu_pool, precompute
from obj_retarget.batch_environment.preparation import prepare
from obj_retarget.adapters.moge3 import frame_ids, pack
from obj_retarget.cache import lock, fingerprint
from obj_retarget.workflow.io import write, read


def inventory(n=8):
    return [dict(index=str(i),uuid=f'GPU-test-{i}',free_mb=24000) for i in range(n)]


def test_all_eight_cards_and_cuda_restriction(tmp_path,monkeypatch):
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES',raising=False)
    barrier=threading.Barrier(8); visited=[]
    def worker(job,device):
        visited.append(device); barrier.wait(timeout=5); return job['id']
    jobs=[dict(id=str(i),min_free_mb=100) for i in range(8)]
    result=gpu_pool.run(jobs,worker,inspect=inventory,lock_dir=tmp_path,poll_seconds=.005)
    assert all(r['status']=='complete' for r in result.values())
    assert len(set(visited))==8
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','2,4')
    assert gpu_pool.devices(inventory())==['GPU-test-2','GPU-test-4']
    with pytest.raises(ValueError): gpu_pool.devices(inventory(),['0'])
    with pytest.raises(ValueError): gpu_pool.devices(inventory(),['2','GPU-test-2'])


def test_busy_cards_and_failures_do_not_cancel_queue(tmp_path,monkeypatch):
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES',raising=False)
    rows=inventory(3); rows[0]['free_mb']=1
    seen=[]
    def work(job,device):
        seen.append(device)
        if job['id']=='bad': raise RuntimeError('synthetic failure')
        return 'ok'
    with lock(tmp_path/'GPU-test-1.lock'):
        result=gpu_pool.run([dict(id='bad',min_free_mb=100),dict(id='good',min_free_mb=100)],work,
            inspect=lambda:rows,lock_dir=tmp_path,poll_seconds=.001,wait_seconds=0)
    assert seen==['GPU-test-2','GPU-test-2']
    assert result['bad']['status']=='failed' and result['good']['status']=='complete'
    result=gpu_pool.run([dict(id='huge',min_free_mb=30000)],work,inspect=lambda:rows,
                        lock_dir=tmp_path,poll_seconds=.001,wait_seconds=0)
    assert result['huge']['status']=='waiting_for_gpu'


@pytest.fixture
def batch(tmp_path,monkeypatch):
    video=tmp_path/'source.mp4'; writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),10,(64,48))
    for f in range(3): writer.write(np.full((48,64,3),80+f*10,np.uint8))
    writer.release()
    checkpoint=tmp_path/'model'; checkpoint.write_bytes(b'synthetic weights')
    script=tmp_path/'worker.py'; script.write_text('# fake worker')
    runtime=dict(cache_root=str(tmp_path/'cache'),human=dict(smplx_model=str(checkpoint),gender='male'))
    for model in precompute.MODELS:
        runtime[model]=dict(python=sys.executable,cwd=str(tmp_path),checkpoint=str(checkpoint),script=str(script))
    runtime['da3']['model']=str(checkpoint)
    monkeypatch.setattr(precompute,'load_runtime',lambda *_:copy.deepcopy(runtime))
    # Production run uses the same queue, only inventory and process inference are synthetic.
    original=gpu_pool.run
    monkeypatch.setattr(gpu_pool,'run',lambda jobs,worker,**kw:original(jobs,worker,inspect=inventory,poll_seconds=.001,**kw))
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES',raising=False)
    calls=[]; failures=set()
    def execute(spec,args,log):
        args=list(map(str,args))
        def arg(name): return args[args.index(name)+1]
        model='moge3' if 'obj_retarget.adapters.moge3' in args else 'da3' if '--model' in args else 'sam3' if '--human_prompt' in args else 'human3r'
        calls.append((model,spec['env']['CUDA_VISIBLE_DEVICES']))
        Path(log).write_text('synthetic worker log')
        if model in failures: raise RuntimeError('synthetic inference failure')
        out=Path(arg('--output') if model in ('da3','moge3') else arg('--output_dir')); out.mkdir(exist_ok=True)
        if model=='human3r':
            (out/'smpl').mkdir(); (out/'camera').mkdir()
            for f in range(3):
                np.savez(out/'smpl'/f'{f:06d}.npz',rotvec=np.zeros((1,55,3)),shape=np.zeros((1,10)),expression=np.zeros((1,10)),transl=np.zeros((1,3)),scores=np.ones(1))
                np.savez(out/'camera'/f'{f:06d}.npz',intrinsics=np.eye(3))
        elif model=='da3':
            for name,array in dict(depth=np.ones((3,24,32)),conf=np.ones((3,24,32)),
                  intrinsics=np.tile(np.eye(3),(3,1,1)),extrinsics=np.tile(np.eye(4)[:3],(3,1,1))).items():
                np.save(out/(name+'.npy'),array)
        elif model=='sam3':
            with h5py.File(out/'source_masks_k0.h5','w') as file:
                group=file.create_group('source')
                for f in range(3):
                    for suffix in ('obj_rend_mask','person_mask'):
                        group.create_dataset(f'{f:06d}-k0.{suffix}.png',data=np.full((48,64),255,np.uint8))
        else:
            records=[]
            for frame in map(int,arg('--frames').split(',')):
                arrays=pack(dict(points=np.ones((48,64,3)),depth=np.ones((48,64)),mask=np.ones((48,64),bool),intrinsics=np.eye(3)),[64,48],frame)
                name=f'{frame:06d}.npz'; np.savez(out/name,**arrays); records.append(dict(frame=frame,file=name))
            write(out/'index.json',dict(frames=records))
    monkeypatch.setattr(precompute,'execute',execute)
    request=dict(scene_group='synthetic',reference='view',fit_videos=['view'],gpu=dict(lock_dir=str(tmp_path/'gpu')),
          moge3=dict(shard_frames=1),videos=[dict(id='view',video=str(video),moving_object_prompt='test object')])
    return request,tmp_path,calls,failures,runtime


def test_four_models_resume_and_partial_failure(batch):
    request,tmp,calls,failures,_=batch; failures.add('human3r')
    first=precompute.run(request,tmp/'out')
    assert first['status']=='incomplete'
    state=read(first['paths']); assert set(state['videos'][0]['inputs'])=={'sam3','da3','moge3'}
    assert len(calls)==6
    failures.clear(); calls.clear()
    second=precompute.run(request,tmp/'out')
    assert second['status']=='complete' and [c[0] for c in calls]==['human3r']
    calls.clear(); third=precompute.run(request,tmp/'out')
    assert third['inference_jobs']==0 and calls==[]
    with pytest.raises(ValueError,match='inputs changed'):
        precompute.run(dict(request,moge3=dict(shard_frames=2)),tmp/'out')


def test_gpu_assignment_does_not_change_prediction_identity(batch):
    _,_,_,_,runtime=batch
    runtime['sam3']['env']={'CUDA_VISIBLE_DEVICES':'0'}
    first=precompute.spec_for(runtime,'sam3')
    runtime['sam3']['env']['CUDA_VISIBLE_DEVICES']='7'
    runtime['sam3']['cuda_visible_devices']='7'
    assert fingerprint(first)==fingerprint(precompute.spec_for(runtime,'sam3'))


def test_successive_exclusions_compose_on_the_reviewed_pixels(batch):
    from obj_retarget.code_closure import files
    request,tmp,_,_,_=batch
    first=precompute.run(request,tmp/'base')
    row=read(first['paths'])['videos'][0]
    def exclusion(row,x):
        answer=read(row['mask_review'])
        answer.update(actually_viewed=True,reviewer='fixture',decision='exclude',notes='Synthetic region')
        answer['selection'].update(notes='Fixture',regions=[dict(range_frame_ids=[0,2],
            polygon_xy=[[x,0],[x+3,0],[x+3,8],[x,8]],targets=['object'],reason='Fixture region')])
        return answer
    a=exclusion(row,1)
    a['selection']['reviewer']='Codex T1'
    second=precompute.review_masks(first['paths'],[a],tmp/'left')
    row2=read(second['paths'])['videos'][0]
    b=exclusion(row2,40)
    info=b['object']['last_exclusion']
    assert info['object']==dict(removed_pixels=108,ranges=[[0,2]],peak_frame=0)
    assert info['person']==dict(removed_pixels=0,ranges=[],peak_frame=None)
    with pytest.raises(ValueError,match='different mask version'):
        precompute.review_masks(second['paths'],[dict(b,selection_base=a['selection_base'])],tmp/'stale')
    third=precompute.review_masks(second['paths'],[b],tmp/'both')
    row3=read(third['paths'])['videos'][0]
    assert row3['inputs']['sam3_raw']['masks']==row['inputs']['sam3']['masks']
    def values(stage):
        m=stage['inputs']['sam3']
        with h5py.File(m['masks'],'r') as h:
            mask=h[m['group']]['000000-k0.obj_rend_mask.png'][:]
            return mask[4,[2,41,55]].tolist()
    assert values(row)==[255,255,255] and values(row2)==[0,255,255] and values(row3)==[0,0,255]
    b['selection_base']=dict(a['selection_base'],mode='raw')
    reset=precompute.review_masks(second['paths'],[b],tmp/'from_raw')
    assert values(read(reset['paths'])['videos'][0])==[255,0,255]
    assert precompute.exclusion_source(row2,{},{})==row['inputs']['sam3']
    assert 'mask_selection.py' in {path.name for path in files('obj_retarget.batch_environment.precompute:review_masks')}


def test_mask_correction_is_versioned_and_reaches_existing_observations(batch):
    request,tmp,calls,_,_=batch
    result=precompute.run(request,tmp/'out'); state=read(result['paths']); row=state['videos'][0]
    raw=row['inputs']['sam3']['masks']; before=Path(raw).read_bytes()
    answer=read(row['mask_review']); answer.update(actually_viewed=True,reviewer='synthetic-test',decision='exclude',notes='synthetic exclusion')
    answer['selection']['notes']='synthetic distractor'
    answer['selection']['regions']=[dict(range_frame_ids=[0,2],polygon_xy=[[0,0],[20,0],[20,47],[0,47]],targets=['object'],reason='synthetic background')]
    corrected=precompute.review_masks(result['paths'],[answer],tmp/'corrected')
    cr=read(corrected['paths']); assert Path(raw).read_bytes()==before
    assert cr['videos'][0]['mask_status']=='exclusions_applied_needs_visual_review'
    with h5py.File(cr['videos'][0]['inputs']['sam3']['masks'],'r') as f:
        assert np.all(f['source']['000000-k0.obj_rend_mask.png'][:,:21]==0)
        assert np.all(f['source']['000000-k0.person_mask.png'][:]==255)
    keep=read(cr['videos'][0]['mask_review'])
    assert Path(keep['object']['timeline']).is_file() and keep['object']['lost_frames'] == []
    keep.update(actually_viewed=True,reviewer='synthetic-test',decision='keep',notes='checked synthetic correction')
    approved=precompute.review_masks(corrected['paths'],[keep],tmp/'approved')
    assert approved['mask_review_pending']==[]
    arrays=dict(masks=np.full((3,24,32),255,np.uint8),people=np.full((3,24,32),255,np.uint8),frame_ids=np.arange(3),depth=np.ones((3,24,32)))
    np.savez(tmp/'old_obs.npz',**arrays); np.savez(tmp/'cam.npz',K=np.eye(3))
    req=copy.deepcopy(request); req['precompute_paths']=approved['paths']
    req['videos'][0].update(cameras=str(tmp/'cam.npz'),observations=str(tmp/'old_obs.npz'),camera_size=[32,24])
    delivery=prepare(req,tmp/'prepared'); m=read(delivery['manifest'])
    with np.load(m['videos'][0]['observations']) as z:
        assert not z['masks'][:,:,:10].any(); assert z['depth'].shape==(3,24,32)
    with np.load(tmp/'old_obs.npz') as z: assert z['masks'].all()
    assert m['videos'][0]['cameras']==str(tmp/'cam.npz')


def test_mask_review_rejects_unseen_or_changed_images(batch):
    request,tmp,_,_,_=batch
    value=precompute.run(request,tmp/'out'); row=read(value['paths'])['videos'][0]; answer=read(row['mask_review'])
    with pytest.raises(ValueError,match='Actual mask'): precompute.review_masks(value['paths'],[answer],tmp/'no')
    answer.update(actually_viewed=True,reviewer='synthetic-test',decision='keep',notes='synthetic')
    b=read(answer['boards'][0]); Path(b['image']).write_bytes(b'changed')
    with pytest.raises(ValueError,match='Board image changed'):
        precompute.review_masks(value['paths'],[answer],tmp/'tampered')


def test_extra_diagnostic_views_do_not_break_mask_application(batch):
    from types import SimpleNamespace
    from obj_retarget.pipeline import accept
    request,tmp,_,_,_=batch
    value=precompute.run(request,tmp/'out'); row=read(value['paths'])['videos'][0]
    answer=read(row['mask_review'])
    answer.update(actually_viewed=True,reviewer='synthetic-test',decision='keep',notes='reviewed source and diagnostics')
    diagnostic=tmp/'diagnostic.json'; write(diagnostic,dict(context=dict(purpose='occlusion review')))
    answer['boards'].append(str(diagnostic))
    path=tmp/'answer.json'; write(path,answer)
    run=SimpleNamespace(state={'stages':{}},outputs=lambda sid:dict(paths=value['paths']))
    assert accept.masks(run,'view',dict(answer=str(path)),[]) == []
    result=precompute.review_masks(value['paths'],[answer],tmp/'approved')
    assert result['mask_review_pending'] == []
    # The extra view cannot stand in for a required board: the agent gets this before apply.
    answer['boards']=answer['boards'][1:]; write(path,answer)
    assert 'View all source/mask boards' in accept.masks(run,'view',dict(answer=str(path)),[])[0]


def test_prepare_stops_for_mask_review_and_reuses_complete_registry(batch):
    request,tmp,calls,_,_=batch
    result=prepare(request,tmp/'prepare')
    assert result['status']=='needs_mask_review' and not (tmp/'prepare'/'manifest.json').exists()
    row=read(result['paths'])['videos'][0]; answer=read(row['mask_review'])
    answer.update(actually_viewed=True,reviewer='synthetic-test',decision='keep',notes='synthetic review')
    approved=precompute.review_masks(result['paths'],[answer],tmp/'approved')
    calls.clear()
    req=dict(request,reuse_paths=approved['paths'])
    result=precompute.run(req,tmp/'reuse')
    assert calls==[] and result['mask_review_pending']==[]
    ready=prepare(dict(request,precompute_paths=result['paths']),tmp/'assembled')
    assert len(read(ready['manifest'])['videos'])==1 and calls==[]


def test_reject_incomplete_supplied_predictions_and_changed_source(batch):
    request,tmp,_,_,_=batch
    value=precompute.run(request,tmp/'out'); state=read(value['paths'])
    path=Path(state['videos'][0]['inputs']['human3r']['dir'])/'smpl'/'000001.npz'; path.unlink()
    with pytest.raises(ValueError,match='coverage mismatch'): precompute.run(request,tmp/'out')
    Path(request['videos'][0]['video']).write_bytes(b'not a video')
    with pytest.raises(ValueError): precompute.run(dict(request,reuse_paths=value['paths']),tmp/'new')


def test_moge_frame_coverage_and_coordinate_metadata():
    assert frame_ids(8,3)==[0,3,6,7]
    with pytest.raises(ValueError): frame_ids(8,0)
    arr=pack(dict(points=np.ones((2,3,3)),depth=np.ones((2,3)),mask=np.ones((2,3)),intrinsics=np.eye(3)),[30,20],7)
    assert arr['intrinsics_normalized'] and int(arr['frame_id'])==7
    assert arr['native_size'].tolist()==[30,20] and arr['image_size'].tolist()==[3,2]
    with pytest.raises(ValueError): pack(dict(depth=np.ones((2,3))),[30,20],7)


def test_the_object_is_one_instance_tracked_from_its_strongest_detection_or_an_explicit_anchor():
    from obj_retarget.frontend.sam3_worker import directions, seed, tracker_prompt
    mask = np.zeros((40, 60), bool); mask[10:30, 20:50] = True
    s = seed(mask)
    assert s['box'] == [20, 10, 50, 30] and s['labels'] == [1] and mask[s['points'][0][1], s['points'][0][0]]
    prompt = tracker_prompt(dict(frame=7, **s), 60, 40)
    assert prompt['frame_index'] == 7 and prompt['obj_id'] == 1 and prompt['point_labels'] == [2, 3, 1]
    assert np.allclose(prompt['points'][:2], [[20 / 60, 10 / 40], [50 / 60, 30 / 40]])
    clicks = tracker_prompt(dict(frame=0, points=[[6, 4], [30, 20]], labels=[1, 0]), 60, 40)
    assert clicks['point_labels'] == [1, 0] and np.allclose(clicks['points'][0], [.1, .1])
    with pytest.raises(ValueError, match='one label each'): tracker_prompt(dict(frame=0, points=[[1, 1]], labels=[]), 60, 40)
    assert [directions(f, 10) for f in (0, 4, 9)] == ['forward', 'both', 'both']


def test_an_explicit_sam3_anchor_reaches_the_worker_and_its_cache_key(batch, monkeypatch):
    request,tmp,calls,_,_=batch; seen=[]; fake=precompute.execute
    monkeypatch.setattr(precompute,'execute',lambda spec,args,log:(seen.append(list(map(str,args))),fake(spec,args,log))[1])
    precompute.run(request,tmp/'plain')
    anchor=dict(frame=1,box=[2,3,40,30],notes='the box is whole and unoccluded in frame 1')
    seen.clear(); job=dict(request['videos'][0],sam3_anchors=[anchor,dict(frame=2,points=[[9,9]],notes='its middle')])
    precompute.run(dict(request,videos=[job]),tmp/'anchored')
    sam=[a for a in seen if '--human_prompt' in a]
    assert len(sam)==1 and json.loads(sam[0][sam[0].index('--object_anchors')+1])==[
        dict(frame=1,box=[2,3,40,30]),dict(frame=2,points=[[9,9]],labels=[1])]
    for i,bad in enumerate((dict(anchor,notes=''),dict(anchor,frame=3),dict(anchor,box=[2,3,70,30]),
                            dict(frame=1,points=[[5,5]],labels=[1,0],notes='x'))):
        with pytest.raises(ValueError,match='sam3_anchors'):
            precompute.run(dict(request,videos=[dict(job,sam3_anchors=[bad])]),tmp/f'bad{i}')


def test_fixed_models_come_only_from_the_cache_and_stop_before_any_inference(batch):
    request,tmp,calls,_,_=batch
    precompute.run(request,tmp/'first'); calls.clear()
    job=dict(request['videos'][0],moving_object_prompt='another object')      # SAM3 changes, the rest is fixed
    again=precompute.run(dict(request,videos=[job],fixed=['human3r','da3','moge3']),tmp/'rerun')
    assert again['status']=='complete' and [c[0] for c in calls]==['sam3']
    jobs=read(read(again['paths'])['jobs_path'])['jobs']
    assert {j['status'] for n,j in jobs.items() if not n.startswith('sam3')}=={'cached'}
    calls.clear()
    with pytest.raises(ValueError,match='moge3 is fixed'):                   # other settings would run MoGe again
        precompute.run(dict(request,moge3=dict(shard_frames=2),fixed=['moge3']),tmp/'changed')
    assert calls==[]
    with pytest.raises(ValueError,match='fixed must name'):
        precompute.run(dict(request,models=['sam3'],fixed=['moge3']),tmp/'outside')

def test_mask_boards_show_the_anchor_and_where_tracking_and_text_detection_disagree(tmp_path):
    n=9; size=(32,24)
    with h5py.File(tmp_path/'v_masks_k0.h5','w') as file:
        group=file.create_group('v')
        for f in range(n):
            tracked=np.zeros(size[::-1],np.uint8); tracked[5:15,5:15]=255
            text=tracked.copy() if f!=6 else np.pad(np.full((4,4),255,np.uint8),((18,2),(26,2)))
            for suffix,mask in (('obj_rend_mask',tracked),('obj_text_mask',text),('person_mask',np.zeros_like(tracked))):
                group.create_dataset(f'{f:06d}-k0.{suffix}.png',data=mask)
    (tmp_path/'object.json').write_text(json.dumps(dict(anchors=[dict(frame=2,source='strongest text detection')],
                                                         tracked_area=[100]*8+[0])))
    with h5py.File(tmp_path/'v_masks_k0.h5','r') as file:
        assert precompute.disagreements(file['v'],0,n)==[6]
    frames=np.zeros((n,size[1],size[0],3),np.uint8)
    video = tmp_path/'synthetic.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10, size)
    for frame in frames:
        writer.write(frame)
    writer.release()
    packet=precompute.mask_packet(dict(id='v',video=str(video),frames=n,video_sha256='x'),
        dict(masks=str(tmp_path/'v_masks_k0.h5'),group='v'),tmp_path/'packet')
    template=read(packet['answer_template'])
    assert [e['frame_id'] for e in template['selection']['evidence']]==[0,2,4,6,8]
    assert template['object']['disagree_frames']==[6] and template['object']['lost_frames']==[8]
    assert cv2.imread(template['object']['timeline']).shape[:2]==(3*240,4*320)


def test_a_model_run_is_found_from_another_checkout(tmp_path):
    """The same model files and settings from a snapshot and from the main tree are one cached run; an entry made
    before keys were portable is found too; different contents are not."""
    import json
    from obj_retarget.cache import cache_key, find, materialize, portable
    checkpoint = tmp_path / 'models' / 'm.pth'; checkpoint.parent.mkdir(); checkpoint.write_bytes(b'weights')

    def inputs(repo):
        return dict(video_sha256='v' * 64, code={'adapters/sources.py': 'c' * 64},
                    model=dict(settings=dict(python=f'{repo}/environments/m/.venv/bin/python', script=f'{repo}/external/m/demo.py',
                                             checkpoint=str(checkpoint), env=dict(ROOT=f'{repo}/external/dinov2')),
                               files={f'{repo}/external/m/demo.py': 'd' * 64, str(checkpoint): 'w' * 64}))
    main, snap = inputs('/root/repo-main'), inputs('/root/snapshot-v9')
    assert portable(main) == portable(snap) and cache_key(main) == cache_key(snap)
    assert portable(dict(p='/tmp/example-cache/x')) == dict(p='/tmp/example-cache/x')        # not a checkout
    cache = tmp_path / 'cache'
    old = cache / 'm' / 'legacy'; old.mkdir(parents=True)                          # made by an older checkout, old key
    (old / 'cache.json').write_text(json.dumps(dict(schema_version=1, stage='m', key='legacy', inputs=main, files={})))
    assert find(cache, 'm', snap) == old
    built = []
    assert materialize(cache, 'm', snap, lambda d: built.append(d)) == old and not built                 # not run again
    other = inputs('/root/snapshot-v9'); other['model']['files'][str(checkpoint)] = 'x' * 64            # other weights
    assert find(cache, 'm', other) is None


def test_depth_frames_of_a_verified_run_are_hashed_once_and_a_changed_one_is_still_refused(batch, monkeypatch):
    """A cached depth run is verified against its manifest when it is found (every file hashed once); the index takes
    the frames' digests from that manifest and its validation does not read the files again. A frame changed in the
    cache is refused where it always was: at that verification."""
    import hashlib
    request,tmp,calls,_,_=batch
    request=dict(request,models=['moge3'])
    first=precompute.run(request,tmp/'out')
    index=read(read(first['paths'])['videos'][0]['inputs']['moge3']['index'])
    assert index['frames'] and all(r['sha256']==hashlib.sha256(Path(r['path']).read_bytes()).hexdigest() for r in index['frames'])
    hashed=[]
    import obj_retarget.cache as cache
    counted=cache.sha256
    monkeypatch.setattr(cache,'sha256',lambda p:hashed.append(str(p)) or counted(p))
    monkeypatch.setattr(precompute,'checked_digest',lambda p:hashed.append('again:'+str(p)) or counted(p))
    second=precompute.run(request,tmp/'again')            # another folder, the same runs: all from the cache
    assert second['inference_jobs']==0
    frames=[r['path'] for r in read(read(second['paths'])['videos'][0]['inputs']['moge3']['index'])['frames']]
    assert read(read(second['paths'])['videos'][0]['inputs']['moge3']['index'])['frames']==index['frames']
    assert all(hashed.count(p)==1 for p in frames) and not [h for h in hashed if h.startswith('again:') and h[6:] in frames]
    Path(frames[0]).write_bytes(b'damaged')
    with pytest.raises(ValueError,match='Cached artifact changed'):
        precompute.run(request,tmp/'third')
