"""CPU contracts for the new ownership graph and durable per-video pipeline."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from obj_retarget.workflow import graph
from obj_retarget.workflow.io import write,read
from obj_retarget.video_task import session,validation
from obj_retarget.video_task.contract import bound,shared_asset,shared_scale
from obj_retarget.video_task.resources import pci_bus_id,lease,pinned_environment


def test_main_stops_before_hand_generation():
    stages=graph.by_name()
    assert {'moge3','human3r','sam3','da3','fp_sam'}<=set(stages)
    assert not {'anyhand','generated_hands','grasp_references','hand_crops'}&set(stages)
    assert 'moge3' in stages['handoff'].dependencies
    assert 'handoff' in graph.descendants('moge3')


@pytest.fixture
def root(tmp_path,monkeypatch):
    p=tmp_path/'source';p.write_text('immutable input')
    h=dict(schema='independent-video-input/v2',video=bound(p),frames=dict(frame_count=4),human={},object_seed={},
           asset={},observations=dict(depth=dict(source='moge3')),scene={},registration={},shared_scale={},runtime='runtime',
           precomputed={k:{} for k in ('human3r','sam3','da3','moge3')},frozen=dict(source=bound(p)))
    hp=tmp_path/'handoff.json';write(hp,h);r=tmp_path/'session';session.init(hp,r)
    # State-machine tests use actual files but synthetic stage adapters.
    monkeypatch.setattr(validation,'validate_stage',lambda root,stage,value:[value['path']])
    return r


def test_a_handoff_with_da3_depth_cannot_start_a_video(tmp_path):
    p=tmp_path/'source';p.write_text('immutable input')
    h=dict(schema='independent-video-input/v2',video=bound(p),frames=dict(frame_count=4),human={},object_seed={},
           asset={},observations={},scene={},registration={},shared_scale={},runtime='runtime',
           precomputed={k:{} for k in ('human3r','sam3','da3','moge3')},frozen=dict(source=bound(p)))
    hp=tmp_path/'handoff.json';write(hp,h)
    with pytest.raises(ValueError,match='DA3 depth'):
        session.init(hp,tmp_path/'session')
    assert not (tmp_path/'session').exists()


def accept(root,stage,version=1):
    path=root/f'{stage}_{version}.txt';path.write_text(stage+str(version))
    return session.record(root,dict(stage=stage,result=dict(path=str(path))))


def test_stage_dependencies_and_local_invalidation(root):
    with pytest.raises(ValueError,match='dependencies'):accept(root,'humanfit')
    accept(root,'semantics');accept(root,'object');accept(root,'active');accept(root,'references');accept(root,'anyhand')
    with pytest.raises(ValueError,match='dependencies'):accept(root,'humanfit')
    accept(root,'baseline');accept(root,'humanfit');accept(root,'render')
    assert session.next_step(root)['next'][0]['stage']=='delivery'
    old=session.result(root,'object')
    accept(root,'baseline',2);v=session.next_step(root)
    assert {'humanfit','render'}<=set(v['stale']) and 'anyhand' in v['complete']
    assert session.result(root,'object')==old
    assert (root/'stages/baseline').is_dir() and len(list((root/'stages/baseline').iterdir()))==2
    accept(root,'references',2)
    assert {'anyhand','humanfit'}<=set(session.next_step(root)['stale'])


def test_baseline_runs_before_the_object(root,monkeypatch,tmp_path):
    from obj_retarget.video_task import operations as ops, baseline
    accept(root,'semantics')
    assert set(ops.operation_inputs(root,dict(op='baseline'))['dependencies'])=={'semantics'}
    monkeypatch.setattr(baseline,'scaled',lambda h,multiplier,path:Path(path).write_text('motion'))
    monkeypatch.setattr(baseline,'board',lambda h,motion,path:str(path))
    out=tmp_path/'op';out.mkdir()
    assert ops.run(root,'baseline',{},out,dict(runtime='runtime'))['scale_multiplier']==1.


def test_humanfit_compares_with_the_current_body_only_pass(root):
    from obj_retarget.video_task import operations as ops
    accept(root,'semantics');accept(root,'baseline')
    assert ops.body_only_motion(root) is None
    m=session.load(root);now={s:m['stages'][s]['id'] for s in ('semantics','baseline')}
    for name,deps in (('humanfit_body_v001',now),('humanfit_body_v002',dict(now,baseline='older'))):
        out=root/'operations'/name;(out/'body').mkdir(parents=True);(out/'body'/'motion.npz').write_bytes(b'motion')
        write(out/'request.json',dict(op='humanfit_body',id=name));write(out/'inputs.json',dict(dependencies=deps,files=[]))
        write(out/'result.json',{})
    assert ops.body_only_motion(root)==str(root/'operations'/'humanfit_body_v001'/'body'/'motion.npz')


def test_the_keys_workbench_places_the_hands_against_the_person_alone(root,tmp_path):
    from obj_retarget.video_task import operations as ops
    accept(root,'semantics');accept(root,'baseline')
    assert ops.OPDEPS['humanfit_keys']==ops.OPDEPS['humanfit']
    with pytest.raises(ValueError,match='humanfit_body first'):
        ops.run(root,'humanfit_keys',{},tmp_path/'op',dict(runtime='runtime'))
    assert set(ops.OPDEPS['handseq'])<=set(ops.OPDEPS['humanfit'])|{'semantics'}  # the hands are decided before the fit
    with pytest.raises(ValueError,match='humanfit_body first'):
        ops.run(root,'handseq',{},tmp_path/'op2',dict(runtime='runtime'))


def test_a_held_object_is_recorded_only_after_its_held_audit(root,monkeypatch,tmp_path):
    from obj_retarget.object_refinement.storage import sha
    accept(root,'semantics');accept(root,'baseline')
    real=session.result
    hands=dict(left=[dict(start=0,end=3,state='free')],right=[dict(start=0,end=1,state='approach'),dict(start=2,end=3,state='hold')])
    monkeypatch.setattr(session,'result',lambda r,stage:dict(hands=hands) if stage=='semantics' else real(r,stage))
    run=tmp_path/'object_session'/'runs'/'best';run.mkdir(parents=True);np.savez(run/'object_motion.npz',poses=np.zeros(1))
    def audited(held):
        folder=tmp_path/'object_session'/'audits'/sha(held)[:8];folder.mkdir(parents=True,exist_ok=True)
        write(folder/'audit.json',dict(run=str(run),motion=dict(sha256=sha(run/'object_motion.npz')),status='clean',
                                       held=dict(path=str(held),sha256=sha(held))))
    def body_only(name,deps):
        out=root/'operations'/name;(out/'body').mkdir(parents=True);(out/'body'/'motion.npz').write_bytes(b'motion')
        (out/'body'/'held_points.npz').write_bytes(name.encode())
        write(out/'request.json',dict(op='humanfit_body',id=name));write(out/'inputs.json',dict(dependencies=deps,files=[]))
        write(out/'result.json',{});return out/'body'/'held_points.npz'
    with pytest.raises(ValueError,match='--held'):validation.held_audit(root,run)
    m=session.load(root);now={s:m['stages'][s]['id'] for s in ('semantics','baseline')}
    old=body_only('humanfit_body_v001',dict(now,baseline='older'));audited(old)
    with pytest.raises(ValueError,match='current semantics and baseline'):validation.held_audit(root,run)
    audited(body_only('humanfit_body_v002',now))
    validation.held_audit(root,run)
    accept(root,'baseline',2);m=session.load(root);now={s:m['stages'][s]['id'] for s in ('semantics','baseline')}
    with pytest.raises(ValueError,match='current semantics and baseline'):validation.held_audit(root,run)
    body_only('humanfit_body_v003',now).write_bytes(b'humanfit_body_v002')  # rerun on the new baseline, the same points:
    validation.held_audit(root,run)                                          # the audit names v002's path
    hands['right'][1]['state']='free'                                        # nothing held: no held audit needed
    (run/'object_motion.npz').write_bytes(b'changed');validation.held_audit(root,run)


def test_anyhand_is_recorded_with_a_decision_on_every_reading(tmp_path,monkeypatch):
    from obj_retarget.video_task import session as S
    root=tmp_path/'session';out=root/'operations'/'anyhand_v001';(out/'readings').mkdir(parents=True)
    write(root/'input.json',dict(frames=dict(frame_count=10)))
    refs,items=[],[]
    for side,frame in (('left',3),('right',5)):
        image=tmp_path/f'{side}.png';image.write_bytes(side.encode());refs.append(dict(side=side,frame=frame,image=str(image)))
        prediction=out/f'{side}.npz';np.savez(prediction,mano_rotation_matrices_canonical=np.repeat(np.eye(3)[None],16,0),side=side,source_frame=frame)
        items.append(dict(side=side,frame=frame,image=str(image),prediction=str(prediction)))
        (out/'readings'/f'{side}_{frame:06d}.jpg').write_bytes(f'board {side}'.encode())
    write(tmp_path/'generated.json',dict(items=refs));write(out/'anyhand_result.json',dict(items=items))
    monkeypatch.setattr(S,'result',lambda r,stage:dict(generated_hands=str(tmp_path/'generated.json')))
    boards=[bound(out/'readings'/f'{n}.jpg') for n in ('left_000003','right_000005')]
    value=dict(path=str(out/'anyhand_result.json'),review=dict(actually_viewed=True,reviewer='synthetic-test',notes='Synthetic boards',images=boards[:1]),
               readings=[dict(name='left_000003',decision='reject',notes='knuckles drawn on the middle joints')])
    with pytest.raises(ValueError,match='right_000005'):validation.validate_stage(root,'anyhand',value)   # a board not opened
    value['review']['images']=boards
    with pytest.raises(ValueError,match='right_000005 needs a decision'):validation.validate_stage(root,'anyhand',value)
    value['readings'].append(dict(name='right_000005',decision='pass',notes='index along the pole as in the reference'))
    validation.validate_stage(root,'anyhand',value)


def test_carry_follows_a_semantics_revision_the_stage_does_not_read(root):
    def semantics(version,priors):
        path=root/f'semantics_{version}.txt';path.write_text(f'hands {version}')
        session.record(root,dict(stage='semantics',result=dict(path=str(path),object_states='states',environment_priors=priors)))
    semantics(1,'priors 1')
    for stage in ('object','active','references','anyhand','baseline','humanfit'):accept(root,stage)
    old=session.result(root,'object')
    semantics(2,'priors 1')                                  # new hand states only
    with pytest.raises(ValueError,match='run it again'):session.carry(root,['humanfit'])
    v=session.carry(root,['baseline','object','active','references','anyhand'])
    assert {'object','active','references','anyhand','baseline'}<=set(v['complete']) and 'humanfit' in v['stale']
    assert session.result(root,'object')==old
    semantics(3,'priors 2')                                  # the object's priors changed: it is solved again
    with pytest.raises(ValueError,match='solve again'):session.carry(root,['object'])


def test_modified_outputs_and_frozen_inputs_are_detected(root):
    accept(root,'semantics');(root/'semantics_1.txt').write_text('changed')
    assert 'semantics' in session.next_step(root)['stale']
    Path(read(root/'input.json')['video']['path']).write_text('changed original')
    with pytest.raises(ValueError,match='Frozen artifact'):session.next_step(root)


def test_same_shared_scale_across_source_gauges(tmp_path):
    mesh=tmp_path/'mesh';mesh.write_text('mesh');scene=tmp_path/'scene';scene.write_text('scene')
    path=tmp_path/'scale.json'
    write(path,dict(status='sampled_visual_acceptance',mesh=bound(mesh),scene=bound(scene),shared_scale=2.,units='shared',
                    videos=[dict(video='a',source_mesh_scale=4.,source_to_shared_scale=.5)]))
    cfg=dict(shared_object_scale=str(path));asset=shared_asset(cfg,'a')
    assert asset['scale']==4 and 'mesh_colors' not in asset
    (tmp_path/'materials.json').write_text('{}')                  # part colours published beside the mesh
    assert shared_asset(cfg,'a')['mesh_colors']==bound(tmp_path/'materials.json')
    assert shared_scale(cfg,'a',asset,dict(source_to_shared=dict(scale=.5)))['shared_scale']==2
    with pytest.raises(ValueError,match='disagree'):shared_scale(cfg,'a',asset,dict(source_to_shared=dict(scale=2.)))


def test_pci_and_gpu_lease_lifetime(tmp_path,monkeypatch):
    assert pci_bus_id('00000000:6D:00.0')=='PCI:109:0:0'
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES',raising=False)
    inspect=lambda:[dict(index='1',uuid='GPU-test',free_mb=24000)]
    with lease(tmp_path/'worker',['1'],inspect=inspect,lock_dir=tmp_path/'locks') as row:
        monkeypatch.setenv('OBJ_RETARGET_GPU_LEASE',row['path']);monkeypatch.setenv('CUDA_VISIBLE_DEVICES','GPU-test')
        assert pinned_environment()['gpu_uuid']=='GPU-test'
        from obj_retarget.cache import lock
        with pytest.raises(BlockingIOError):
            with lock(tmp_path/'locks/GPU-test.lock'):pass
    with pytest.raises(ValueError,match='stale'):pinned_environment()


def test_no_synthetic_visual_acceptance(tmp_path):
    p=tmp_path/'image';p.write_bytes(b'image')
    with pytest.raises(ValueError,match='Actual viewing'):session.visual(dict(images=[bound(p)]))
    v=dict(actually_viewed=True,reviewer='synthetic-test',notes='test evidence',images=[bound(p)])
    session.visual(v);p.write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):session.visual(v)


def test_frozen_handoff_metadata_cannot_change(root):
    p=root/'input.json';h=read(p);h['asset']['scale']=9;write(p,h)
    with pytest.raises(ValueError,match='Frozen artifact'):session.next_step(root)


def test_per_image_cache_recomputes_only_changes(tmp_path):
    from obj_retarget.video_task.inference import cached_batch
    items=[];calls=[]
    for i in range(3):
        im=tmp_path/f'{i}.png';im.write_bytes(bytes([i]))
        items.append(dict(side='left',frame=i,image=str(im),confidence=.8))
    def predict(rows):
        calls.append([r['frame'] for r in rows]);result=[]
        for row in rows:
            path=tmp_path/f"prediction_{len(calls)}_{row['frame']}.npz";path.write_bytes(b'computed')
            result.append(dict(row,prediction=str(path)))
        return result
    def run():return cached_batch(tmp_path,'test',items,dict(model='synthetic'),['prediction'],predict)
    assert run()['inferred']==3 and run()['reused']==3
    Path(items[1]['image']).write_bytes(b'new image')
    r=run();assert r['inferred']==1 and calls==[[0,1,2],[1]]
    Path(r['items'][2]['prediction']).write_bytes(b'changed prediction')
    assert run()['inferred']==1 and calls[-1]==[2]
    items[0]['confidence']=.3
    assert run()['items'][0]['confidence']==.3 and len(calls)==3


@pytest.mark.parametrize('with_ground',[False,True])
def test_prepared_handoff_scales_native_scene_to_each_video(tmp_path,with_ground):
    from obj_retarget.scene import SCHEMA,validate_scene
    from obj_retarget.video_task.contract import prepared_handoff
    from obj_retarget.batch_environment.delivery import source_scene
    from scipy.spatial.transform import Rotation
    scene=dict(schema_version=SCHEMA,coordinates=dict(world_frame='shared',units='m',meters_per_unit=1.,
        scale_status='calibrated',calibration='synthetic unit fixture',up_axis=[0,0,1],
        metric_from_source=dict(rotation=np.eye(3).tolist(),translation_m=[.2,0,0])),
        objects=[],goal_support=None,review=dict(status='needs_scene_review'))
    if with_ground:
        scene['objects']=[dict(name='support',role='support',kind='box',position=[0,0,-.1],
            quaternion_wxyz=[1,0,0,0],geometry=dict(half_size=[2,3,.1]),friction=[.8,.01,.001],
            provenance=dict(evidence=[],assumptions=['Synthetic floor for coordinate conversion test']))]
        scene['goal_support']='support'
    T=np.eye(4);T[:3,:3]=Rotation.from_euler('x',25,degrees=True).as_matrix();T[:3,3]=[1,2,3]
    reg=dict(source_to_task_scale=2.,source_to_task_rigid=T.tolist())
    local=source_scene(scene,reg);validate_scene(local)
    assert local['coordinates']['meters_per_unit']==2. and local['coordinates']['units']=='uncalibrated'
    M=local['coordinates']['metric_from_source'];p=np.array([.3,.6,.8])
    assert np.allclose(2*np.asarray(M['rotation'])@p+M['translation_m'],2*T[:3,:3]@p+T[:3,3]+[.2,0,0])
    def path(name,value):
        p=tmp_path/name
        if isinstance(value,dict):write(p,value)
        else:p.write_text(value)
        return str(p)
    sp=path('scene.json',scene);rp=path('registration.json',reg);mesh=path('mesh.obj','synthetic mesh')
    scale=path('scale.json',dict(status='sampled_visual_acceptance',mesh=bound(mesh),scene=bound(sp),
        shared_scale=4.,units='shared',videos=[dict(video='clip',source_mesh_scale=2.,source_to_shared_scale=2.)]))
    d=dict(asset=dict(mesh=mesh,scale=2.),environment=dict(registration=rp,source_to_shared=dict(scale=2.)),
        human=dict(path=path('human.npz','human'),config=path('human.json',{})),
        fp_sam=dict(path=path('object.npz','object'),method='synthetic FP',initial_frame=0,
                    unobserved_frames=[2],failed_frames=[],wall_seconds=1.,
                    quality='main visual judgment',review={'notes':'main observed offset'},
                    diagnosis='main correction direction',report='/main/visual_review.json'),
        observations=dict(path=path('observations.npz','observations')),
        frames=dict(frame_count=4),source_overview={},**{k:{} for k in ('human3r','sam3','da3','moge3')})
    out=tmp_path/'main/episode/handoff';out.mkdir(parents=True)
    h=prepared_handoff(dict(dependencies=d,episode=dict(episode_id='clip',video=path('video.mp4','video')),
        output=str(out),config=dict(shared_environment=dict(scene=sp),shared_object_scale=scale,runtime='runtime')))
    assert read(h['scene']['path'])==local and h['shared_scale']['source_mesh_scale']==2.
    from obj_retarget.workflow.scene import canonical_scene
    body=read(h['body_scene']['path'])
    assert body==canonical_scene(local,world_frame='episode_source_world')
    assert h['frozen']['body_scene']==h['body_scene']
    if with_ground:
        assert np.allclose(body['ground']['point_world'],T[:3,:3].T@(-T[:3,3])/2)
        assert np.allclose(body['ground']['normal_world'],T[:3,:3].T@np.array([0,0,1]))
        assert np.allclose(body['ground']['half_size_world'],[1,1.5,.05])
    else:
        assert body['ground'] is None
    assert 'anyhand' in h['ownership']['child'] and 'four_models' in h['ownership']['main']
    assert h['object_seed']=={k:d['fp_sam'][k] for k in
        ('path','method','initial_frame','unobserved_frames','failed_frames','wall_seconds')}
    assert d['fp_sam']['review']['notes']=='main observed offset'
    assert 'main correction direction' not in json.dumps(h)


def test_fixed_scale_prior_keeps_honest_status_and_requires_explicit_adoption(tmp_path):
    from obj_retarget.video_task.contract import scale_status
    im=tmp_path/'image';im.write_bytes(b'synthetic evidence')
    old=tmp_path/'old.json';write(old,dict(shared_scale=1.2,mesh=bound(im),scene=bound(im),status='draft'))
    prior=dict(status='adopted_fixed_prior',shared_scale=1.2,mesh=bound(im),scene=bound(im),limitations=['Synthetic unresolved proportion'],
        adoption=dict(decision='use_fixed_prior',actually_viewed=True,reviewer='synthetic-test',notes='Use scalar only',
                      images=[bound(im)],source=bound(old)))
    with pytest.raises(ValueError,match='explicitly adopt'):scale_status({},prior)
    scale_status(dict(shared_scale_policy='fixed_prior'),prior)
    assert prior['status']=='adopted_fixed_prior'
    prior['shared_scale']=1.3
    with pytest.raises(ValueError,match='preserve'):scale_status(dict(shared_scale_policy='fixed_prior'),prior)


def test_an_automatic_shared_size_passes_when_the_correction_was_accepted_or_only_the_size_was_fitted(tmp_path):
    """asset_fit correct's own checks give the shared size: "accept" (corrected and checked) or "uncorrected" (generated
    proportions, the size fitted) both carry a size the video stage can use; a refused correction does not."""
    from obj_retarget.video_task.contract import scale_status
    acc=tmp_path/'acceptance.json'
    for decision,passes in (('accept',True),('uncorrected',True),('reject',False),('unverified',False)):
        write(acc,dict(schema='asset-fit-acceptance/v1',decision=decision,refused=['why']))
        scale=dict(status='automatic_checks',acceptance=bound(acc))
        if passes:scale_status({},scale)
        else:
            with pytest.raises(ValueError,match='did not accept'):scale_status({},scale)


def test_moge_import_reads_headers_and_checks_frame_identity(tmp_path,monkeypatch):
    from obj_retarget.workflow.validation import validate_result
    path=tmp_path/'frame.npz';index=tmp_path/'index.json'
    arrays=dict(points=np.zeros((8,9,3)),depth=np.ones((8,9)),mask=np.ones((8,9),bool),intrinsics=np.eye(3),frame_id=0)
    np.savez_compressed(path,**arrays);write(index,dict(frames=[dict(frame=0,file=path.name)]))
    engine=SimpleNamespace(result=lambda *a:dict(frame_count=1))
    original=np.lib.npyio.NpzFile.__getitem__
    def guarded(z,key):
        if key in ('points','depth','mask'):raise AssertionError('Decompressed an entire geometry array')
        return original(z,key)
    monkeypatch.setattr(np.lib.npyio.NpzFile,'__getitem__',guarded)
    validate_result('moge3',dict(index=str(index)),engine,'clip')
    arrays['frame_id']=1;np.savez_compressed(path,**arrays)
    with pytest.raises(ValueError,match='identity'):validate_result('moge3',dict(index=str(index)),engine,'clip')


def test_humanfit_record_needs_its_inputs_boards_and_finding_decisions(tmp_path,monkeypatch):
    """A humanfit run is recorded only from the current object and baseline, after its boards were opened and every
    finding was fixed or kept with a reason."""
    n=3;root=tmp_path/'session';run=tmp_path/'operations/humanfit_v001/run';(run/'boards').mkdir(parents=True);root.mkdir()
    write(root/'input.json',dict(frames=dict(frame_count=n)))
    obj=tmp_path/'object.npz';base=tmp_path/'baseline.npz'
    for p in (obj,base):p.write_bytes(b'motion')
    np.savez(run/'motion.npz',frame_ids=np.arange(n),fps=10.,rotvec=np.zeros((n,53,3)),shape=np.zeros((n,10)),expression=np.zeros((n,10)),
             camera_root_translation=np.zeros((n,3)),global_scale=1.,joints_camera=np.zeros((n,55,3)),vertices_camera=np.zeros((n,4,3)),
             faces=np.zeros((1,3),int))
    write(run/'summary.json',dict(clip=dict(sources=dict(session=str(root),object_motion=str(obj),baseline=str(base)))))
    write(run/'grips.json',{});write(run/'keys.json',{})
    write(run/'audit.json',dict(status='findings',findings=[dict(id='balance:0-2',route='look at the feet')]))
    for name in ('overview.jpg','hands.jpg','finding_00.jpg'):(run/'boards'/name).write_bytes(name.encode())
    stages=dict(object=dict(motion=str(obj)),baseline=dict(motion=str(base)))
    monkeypatch.setattr(session,'result',lambda r,stage:stages[stage])
    def review(*names):
        return dict(actually_viewed=True,reviewer='synthetic-test',notes='Synthetic boards',images=[bound(run/'boards'/x) for x in names])
    value=dict(run=str(run),motion=str(run/'motion.npz'),review=review('overview.jpg','hands.jpg'),
               findings=[dict(id='balance:0-2',decision='accepted_limitation',notes='hidden feet, inferred')])
    with pytest.raises(ValueError,match='finding_00'):validation.validate_stage(root,'humanfit',value)
    value['review']=review('overview.jpg','hands.jpg','finding_00.jpg')
    assert str(run/'motion.npz') in validation.validate_stage(root,'humanfit',value)
    value['findings']=[]
    with pytest.raises(ValueError,match='balance:0-2'):validation.validate_stage(root,'humanfit',value)
    value['findings']=[dict(id='balance:0-2',decision='fixed',notes='claimed')]
    with pytest.raises(ValueError,match='decision'):validation.validate_stage(root,'humanfit',value)
    value['findings']=[dict(id='balance:0-2',decision='unassessed',notes='feet hidden by the cabinet')]
    write(run/'audit.json',dict(status='findings',findings=[dict(id='balance:0-2',check='balance',route='look at the feet'),
                                                           dict(id='contact:left:1-2',check='contact',route='refit the grip')]))
    value['findings'].append(dict(id='contact:left:1-2',decision='accepted_limitation',notes=''))
    with pytest.raises(ValueError,match='contact:left:1-2'):validation.validate_stage(root,'humanfit',value)   # a reason, always
    value['findings'][-1]['notes']='two frames, the fingertip 4.5 mm off on the board: the hook holds'   # the agent decides
    validation.validate_stage(root,'humanfit',value)
    value['findings'][-1]['decision']='escalated'
    validation.validate_stage(root,'humanfit',value)
    stages['baseline']=dict(motion=str(obj))
    with pytest.raises(ValueError,match='baseline'):validation.validate_stage(root,'humanfit',value)


def test_hands_reference_commands_do_not_wait_for_an_object_operation(tmp_path, monkeypatch):
    """object_solve holds the compute lock for minutes; reading and boarding hand references uses the active
    session's own lock (VIDEO_TASK: active runs beside object)."""
    from contextlib import contextmanager
    from obj_retarget.video_task import hands
    taken = []
    @contextmanager
    def locked(path):
        taken.append(Path(path).name); yield
    monkeypatch.setattr(hands, 'locked', locked)
    monkeypatch.setattr(hands.s, 'result', lambda root, stage: {})
    monkeypatch.setattr(hands, 'active_session', lambda root: 'active')
    monkeypatch.setattr(hands, 'sync', lambda root, active: None)
    monkeypatch.setitem(hands.REFERENCE, 'reference-board', lambda active, payload: 'board')
    assert hands.execute(tmp_path, dict(command='reference-board', request={})) == 'board'
    assert taken == ['.hands.lock']
