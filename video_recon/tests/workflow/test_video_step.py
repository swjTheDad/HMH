"""Transactions preserve native review gates, input invalidation and individual hard failures."""
import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

from obj_retarget.video_task import body_cache, decision, operations, session, step, validation
from obj_retarget.video_task.contract import bound
from obj_retarget.workflow.io import read, write


@pytest.fixture
def root(tmp_path, monkeypatch):
    source=tmp_path/'source';source.write_bytes(b'original')
    h=dict(schema='independent-video-input/v2',video=bound(source),frames=dict(frame_count=4),human={},object_seed={},
           asset={},observations=dict(depth=dict(source='moge3')),scene={},registration={},shared_scale={},runtime='runtime',
           precomputed={k:{} for k in ('human3r','sam3','da3','moge3')},frozen=dict(source=bound(source)))
    hp=tmp_path/'handoff.json';write(hp,h)
    root=tmp_path/'session';session.init(hp,root)
    monkeypatch.setattr(validation,'validate_stage',lambda r,s,v:[v['path']])
    image=tmp_path/'evidence.jpg';image.write_bytes(b'actual image')
    session.record(root,dict(stage='semantics',result=dict(path=str(image),hands={})))
    return root


def test_inline_artifacts_record_and_packet_match_native_record(root,monkeypatch):
    monkeypatch.setattr(step,'defaults',lambda *a:[])
    image=Path(read(root/'stages/semantics'/next((root/'stages/semantics').iterdir()).name/'record.json')['result']['path'])
    payload=dict(advance=False,artifacts=dict(data=dict(value=3)),record=dict(stage='baseline',result=dict(
        path={'$file':'data'},review=dict(actually_viewed=True,reviewer='test',notes='Viewed source',images=[str(image)]))))
    value=step.step(root,payload)
    baseline=session.result(root,'baseline')
    assert read(baseline['path'])=={'value':3}
    assert baseline['review']['images']==[bound(image)]
    assert 'baseline' in value['progress']['complete']
    # the receipt writes paths from $S; a request that uses them gets the absolute ones back
    assert value['packet'].startswith('$S/steps/') and Path(session.absolute(value['packet'],root)).is_file()
    assert session.absolute(dict(a=['$V/work/x.json','$Sx'],b='$S'),root)==dict(a=[str(root.resolve().parent/'work/x.json'),'$Sx'],b=str(root.resolve()))
    original_id=session.load(root)['stages']['baseline']['id']
    session.record(root,dict(stage='baseline',result=baseline))
    assert session.load(root)['stages']['baseline']['id']==original_id


def test_hash_binding_does_not_rewrite_explicit_old_evidence(tmp_path):
    image=tmp_path/'image.jpg';image.write_bytes(b'before')
    ref=bound(image)
    image.write_bytes(b'after')
    review=step.bind_review(dict(actually_viewed=True,reviewer='test',notes='Viewed',images=[ref]))
    with pytest.raises(ValueError,match='changed'):
        session.visual(review)
    with pytest.raises(ValueError,match='Actual viewing'):
        session.visual(step.bind_review(dict(images=[str(image)])))


def test_changed_input_gets_a_new_calculation_even_with_same_stat(root,monkeypatch):
    calls=[]
    def run(r,op,options,out,h):
        calls.append(options['input'])
        path=out/'computed.json';write(path,dict(value=Path(options['input']).read_text()))
        return dict(path=str(path))
    monkeypatch.setattr(operations,'run',run)
    source=root/'mutable.json';source.write_text('one')
    request=dict(op='baseline',options=dict(input=str(source)))
    a=step.compute(root,request)
    assert step.compute(root,request)['cache_hit'] and len(calls)==1
    st=source.stat();source.write_text('two');os.utime(source,ns=(st.st_atime_ns,st.st_mtime_ns))
    b=step.compute(root,request)
    assert len(calls)==2 and read(b['path'])['value']=='two' and a['path']!=b['path']


def test_hard_single_frame_in_group_cannot_be_bulk_accepted():
    findings=[dict(id='mild',side='left',check='finger_crossing',tier='soft',interval=[0,2]),
              dict(id='bone',side='left',check='finger_crossing',tier='contact',interval=[1,1],peak_frame=1)]
    semantics=dict(hands=dict(left=[dict(start=0,end=3,state='hold')]))
    groups=decision.groups(findings,semantics)
    assert len(groups)==1 and groups[0]['individual']==['bone']
    group=dict(id=groups[0]['id'],decision='accepted_limitation',notes='Soft measurement only')
    with pytest.raises(ValueError,match='individual'):
        decision.expand(findings,groups,[group],[])
    rows=decision.expand(findings,groups,[group],[dict(id='bone',decision='escalated',notes='Unresolved crossing')])
    assert {r['id']:r['decision'] for r in rows}==dict(mild='accepted_limitation',bone='escalated')


def test_native_audit_retains_an_isolated_bone_crossing_before_grouping():
    from obj_retarget.humanfit.audit import findings
    n=5
    rows=dict(frames=np.arange(n),keypoint_px=np.zeros(n),iou=np.ones(n),slide_cm=np.zeros(n),
              object_cm=np.zeros(n),acceleration_cm=np.zeros(n),hand_depth_baseline_cm=np.zeros(n))
    for side in ('left','right'):
        for key in ('grip_cm','penetration_mm','digits','tips','tips_needed','stay_mm','reach','local_depth_cm',
                    'held_depth_cm','key_deg','key_finger_deg','key_digit','key_error'):
            rows[f'{side}_{key}']=np.full(n,np.nan)
        rows[f'{side}_foot_cm']=np.zeros(n);rows[f'{side}_planted']=np.zeros(n,bool)
        rows[f'{side}_bend_deg']=np.zeros(n);rows[f'{side}_odd_deg']=np.zeros(n);rows[f'{side}_odd_key_deg']=np.zeros(n)
        rows[f'{side}_swallow_mm']=np.zeros(n);rows[f'{side}_crossing']=np.zeros(n)
    rows['right_crossing'][n//2]=1
    found=findings(rows,np.ones(n,bool))
    assert len(found)==1 and found[0]['interval']==[n//2,n//2] and found[0]['check']=='finger_crossing'
    assert 'humanfit_repair' in found[0]['route']
    grouped=decision.groups(found,dict(hands=dict(right=[dict(start=0,end=n-1,state='hold')])))
    with pytest.raises(ValueError,match='individual'):
        decision.expand(found,grouped,[dict(id=grouped[0]['id'],decision='accepted_limitation',notes='bulk')],[])


@pytest.mark.parametrize('op', ['humanfit', 'humanfit_repair'])
def test_packet_keeps_every_original_board_and_hard_frame(root,tmp_path,op):
    image=tmp_path/'opposite.jpg';image.write_bytes(b'pixels')
    run=tmp_path/'fit';run.mkdir();(run/'boards').mkdir()
    (run/'boards'/'timeline.jpg').write_bytes(b'all time')
    write(run/'audit.json',dict(findings=[dict(id='bone',check='finger_crossing',side='left',tier='contact',
                                             interval=[1,1],peak_frame=1,board=str(image))]))
    # Generic synthetic semantics have no hand timeline: grouping preserves the exact interval.
    packet=decision.make(root,[dict(op=op,result=dict(run=str(run),boards=[str(image)]))],tmp_path/'packet')
    assert {Path(r['path']).name for r in packet['boards']}=={'opposite.jpg','timeline.jpg'}
    assert packet['humanfit']['findings'][0]['peak_frame']==1
    assert 'max-width:none' in Path(packet['overview']).read_text()
    receipt=decision.brief(packet)                 # what the step prints: read once, enough to act on
    assert receipt['boards']['count']==2 and receipt['humanfit']['findings']==1 and 'sha256' not in str(receipt)
    assert session.absolute(receipt['completed'][0]['result']['run'],root)==str(run)   # written from $V, read back whole
    Path(run/'audit.json').write_text('{}')
    with pytest.raises(ValueError,match='changed'):
        decision.decide(root,dict(packet=packet['packet'],groups=[],findings=[],review={}))


def test_fixed_grip_repair_binds_saved_inputs_and_stays_an_unreviewed_candidate(root,monkeypatch):
    from obj_retarget.humanfit import pipeline
    evidence=root/'evidence';evidence.write_bytes(b'viewed')
    for stage in ('object','active','references','anyhand','baseline'):
        session.record(root,dict(stage=stage,result=dict(path=str(evidence))))
    source=root/'saved_run';source.mkdir()
    write(source/'summary.json',{})
    (source/'motion.npz').write_bytes(b'original motion')
    def handoff(r,path):
        write(path,dict(runtime={}));return dict(runtime={})
    monkeypatch.setattr(operations,'child_handoff',handoff)
    calls=[]
    def repair(run,out,settings):
        calls.append((run,settings));out.mkdir()
        # numpy counts, as a repair's flags summed over its proposals once were: the record must still be written
        report=dict(repair=dict(changed=np.bool_(False),proposals=np.int64(3),accepted=np.int64(0)),boards=[])
        write(out/'summary.json',report)
        write(out/'audit.json',dict(status='review',stats={},findings=[]))
        write(out/'separation.json',[])
        (out/'motion.npz').write_bytes(b'repaired motion')
        return report
    monkeypatch.setattr(pipeline,'repair_run',repair)
    request=dict(id='repair',op='humanfit_repair',options=dict(run=str(source),settings=dict(wrist=True)))
    product=operations.execute(root,request)
    assert product['repair']==dict(changed=False,proposals=3,accepted=0) and 'humanfit' not in session.load(root)['stages']
    assert calls==[(str(source),dict(wrist=True))]
    again=operations.execute(root,request)
    assert again['cache_hit'] and len(calls)==1 and again['repair']==dict(changed=False,proposals=3,accepted=0)
    assert session.humanfit_runs(root)[0]['run']==product['run']
    (source/'motion.npz').write_bytes(b'changed motion')
    with pytest.raises(ValueError,match='Upstream changed'):
        operations.execute(root,request)


def test_refused_reference_blocks_default_inference(root,monkeypatch):
    active=root/'active';active.mkdir()
    states={s:dict(status='complete') for s in session.DEPS}
    states['humanfit']['status']='stale'
    states['delivery']['status']='stale'
    states['references']['status']='stale'
    states['anyhand']['status']='stale'
    states['semantics']['id']='current'
    monkeypatch.setattr(session,'load',lambda r:dict(stages=states))
    from obj_retarget.video_task import hands
    monkeypatch.setattr(hands,'active_session',lambda r:active)
    monkeypatch.setattr(hands,'sync',lambda *a:None)
    monkeypatch.setattr(hands,'reference_queue',lambda r:dict(anchors=1,accepted=0))
    called=[]
    def compute(r,q):
        called.append(q['op']);return dict(held_points='points')
    monkeypatch.setattr(step,'compute',compute)
    step.defaults(root,{})
    assert 'references_export' not in called and 'anyhand' not in called


def test_hand_track_directory_is_a_real_input(root,monkeypatch):
    folder=root/'tracks';folder.mkdir();track=folder/'left.json';write(track,dict(version='before'))
    inputs=operations.operation_inputs(root,dict(op='baseline',options=dict(hand_tracks=str(folder))))
    assert str(track) in {r['path'] for r in inputs['files']}
    write(track,dict(version='after'))
    from obj_retarget.workflow.io import unchanged
    assert not unchanged(inputs['files'])


def test_hand_sequence_bundle_renders_flags_and_both_timelines(root,tmp_path,monkeypatch):
    from types import SimpleNamespace
    from obj_retarget.humanfit import keys
    from obj_retarget.humanfit.handseq import boards, checks, run
    bench_dir=tmp_path/'bench';bench_dir.mkdir()
    bench=SimpleNamespace(K=np.zeros((4,3,3)))
    output=tmp_path/'bundle';output.mkdir()
    flags=[dict(who=who,what=who+'_finding',frames=[1,2],ask='Inspect evidence',confirmed=False)
           for who in ('agent','solver')]
    timeline=dict(hands=dict(left=[],right=[dict(span=[0,3],flags=flags)]))
    def solve(folder,lines,track,**options):
        assert folder==str(bench_dir)
        track.mkdir()
        for side in ('left','right'):np.savez_compressed(track/f'{side}.npz',frame_ids=np.arange(4))
        return {}
    def check(folder,lines,track,**options):
        write(track/'timeline.json',timeline)
        return timeline
    def review(loaded,side,first,last,path,tracks,**options):
        assert len(loaded.K)==4 and loaded is bench
        assert all(path.is_file() for path in tracks.values())
        assert all(f['what'] in options['note'] for f in flags)
        path.write_bytes(b'flag board')
    strips=[]
    def strip(loaded,side,path,first,last,track,n,lines):
        assert loaded is bench and (first,last)==(0,3) and track.is_file()
        strips.append(side);path.write_bytes(b'complete timeline')
    monkeypatch.setattr(run,'solve',solve);monkeypatch.setattr(checks,'check',check)
    monkeypatch.setattr(keys,'open_bench',lambda path:({},bench))
    monkeypatch.setattr(boards,'review',review);monkeypatch.setattr(boards,'strip',strip)
    value=operations.run(root,'handseq_solve',dict(bench=str(bench_dir),lines=[]),output,dict(runtime={}))
    assert strips==['left','right']
    assert len(value['boards'])==3 and all(Path(path).is_file() for path in value['boards'])
    windows = read(value['review_index'])
    assert len(windows) == value['review_windows'] == 1
    assert windows[0]['flags'] == [dict(span=[0,3], **flag) for flag in flags]
    assert windows[0]['board'] == Path(value['boards'][0]).name
    assert {flag['who'] for flag in value['flags']}=={'agent','solver'}
    packet = dict(session=str(root), packet=str(output/'packet.json'), progress={},
                  completed=[dict(op='handseq_solve', result=value)])
    summary = decision.brief(packet)['completed'][0]['result']
    assert summary['unresolved_flags'] == 2 and summary['review_windows'] == 1 and 'review_index' in summary


def test_portrait_single_frame_review_keeps_every_neighbor_crop(tmp_path, monkeypatch):
    import cv2
    from types import SimpleNamespace
    from obj_retarget.humanfit.handseq import boards
    k = np.diag([80., 80., 1.])
    bench = SimpleNamespace(K=np.tile(k,(9,1,1)), frames_dir=tmp_path, size=(40,120), frame_size=(40,120),
                            object_vertices=np.array([[0.,0.,2.],[.2,.1,2.],[.1,.3,2.]]),
                            poses=np.tile(np.eye(4),(9,1,1)))
    cv2.imwrite(str(tmp_path/'000004.png'), np.zeros((120,40,3), np.uint8))
    def crops(bench, side, frames, vertices, size, span):
        tiles = [np.full((size,size,3), 20*i, np.uint8) for i in range(1,len(frames)+1)]
        return tiles, tiles
    monkeypatch.setattr(boards,'crops',crops)
    out = tmp_path/'board.jpg'
    boards.review(bench, 'right', 4, 4, out, {}, note='inspection')
    board = cv2.imread(str(out))
    assert board.shape[1] == 6*230 and abs(board[-20,-20,0].item() - 120) < 3


def test_source_crop_includes_both_a_displaced_fit_and_the_visible_source_hand(tmp_path, monkeypatch):
    import cv2
    from types import SimpleNamespace
    from obj_retarget.humanfit import render
    from obj_retarget.humanfit.handseq import boards
    image = np.zeros((120,220,3), np.uint8)
    image[54:67,18:29,2] = 255                            # source hand
    image[54:67,167:178,1] = 255                          # fitted location
    cv2.imwrite(str(tmp_path/'000000.png'), image)
    arm = dict(wrist_visible=np.array([True]), wrist_uv=np.array([[25.,60.]]), tolerance_px=np.array([2.]))
    bench = SimpleNamespace(K=np.eye(3)[None], size=(220,120), frames_dir=tmp_path,
                            poses=np.eye(4)[None], object_vertices=np.zeros((0,3)), object_faces=np.zeros((0,3),int),
                            body=SimpleNamespace(hands=dict(left=SimpleNamespace(whole_faces=[]))), _review_arms=dict(left=arm))
    verts = {0: np.array([[167.,54.,1.],[178.,67.,1.],[170.,65.,1.]])}
    monkeypatch.setattr(render,'render',lambda *args,background,**kwargs:background)
    def view():
        plain, _ = boards.crops(bench, 'left', [0], verts)
        return plain[0][24:]                               # exclude the caption
    both = view()
    assert both[...,2].max() == 255 and both[...,1].max() == 255
    arm['wrist_visible'][0] = False
    hidden = view()
    assert hidden[...,2].max() == 0 and hidden[...,1].max() == 255


def test_body_fit_key_ignores_only_hand_labels(root,tmp_path,monkeypatch):
    config=tmp_path/'model.json';write(config,{})
    h=read(root/'input.json');h['human']['config']=str(config);write(root/'input.json',h)
    base=tmp_path/'base.npz';base.write_bytes(b'baseline')
    semantics=dict(hands=dict(left=[dict(state='hold')]),feet=dict(left=[dict(state='fixed')]),body_support={})
    evidence={}
    def result(r,s):
        return semantics if s=='semantics' else dict(motion=str(base)) if s=='baseline' else evidence[s]
    monkeypatch.setattr(body_cache,'result',result)
    monkeypatch.setattr(body_cache,'load',lambda r:dict(stages=evidence))
    key=body_cache.identity(root,dict(dense=False))
    semantics['hands']['left'][0]['state']='free'
    assert body_cache.identity(root,dict(dense=False))==key
    semantics['feet']['left'][0]['state']='airborne'
    assert body_cache.identity(root,dict(dense=False))!=key
    semantics['feet']['left'][0]['state']='fixed'
    assert body_cache.identity(root,dict(dense={'model':'hamer'}))!=key
    base.write_bytes(b'new baseline')
    assert body_cache.identity(root,dict(dense=False))!=key


def test_body_reexport_preserves_all_motion_arrays(root,tmp_path,monkeypatch):
    source=tmp_path/'body';source.mkdir()
    arrays={f'array_{k}':np.arange(12).reshape(4,3)+k for k in range(15)}
    arrays['human_valid']=np.array([True,False,True,True])
    np.savez_compressed(source/'motion.npz',**arrays)
    data=dict(frames=np.arange(4),scale=1.,gap=.03,sigma=.06)
    for side in ('left','right'):
        data.update({side+'_point_world':np.ones((4,3)),side+'_point_camera':np.ones((4,3)),
                     side+'_holding':np.ones(4,bool),side+'_support':np.ones(4)})
    np.savez_compressed(source/'hands.npz',**data)
    (source/'overview.jpg').write_bytes(b'pixels')
    write(source/'summary.json',dict(options={},boards=[str(source/'overview.jpg')]))
    body_cache.publish(root,'fit',source)
    hand=dict(left=[dict(start=0,end=1,state='hold'),dict(start=2,end=3,state='free')],
              right=[dict(start=0,end=3,state='free')])
    monkeypatch.setattr(body_cache,'result',lambda *a:dict(hands=hand))
    out=tmp_path/'reexport'
    report=body_cache.reuse(root,'fit',out,{})
    assert report['reused_fit']['source']==str(source)
    assert read(out/'summary.json')['clip']['holding']==dict(left=[[0,0]],right=[])
    assert bound(out/'motion.npz')['sha256']==bound(source/'motion.npz')['sha256']
    with np.load(out/'motion.npz',allow_pickle=False) as z:
        assert all(np.array_equal(z[k],v) for k,v in arrays.items())
    with np.load(out/'held_points.npz',allow_pickle=False) as z:
        assert z['frame'].tolist()==[0]
    with np.load(out/'hands.npz',allow_pickle=False) as z:
        assert z['left_holding'].tolist()==[True,False,False,False]
    (source/'motion.npz').write_bytes(b'changed')
    assert body_cache.reuse(root,'fit',tmp_path/'invalid',{}) is None


def test_all_rejected_readings_add_no_evidence_to_the_body_fit(root,tmp_path,monkeypatch):
    config=tmp_path/'model.json';write(config,{})
    h=read(root/'input.json');h['human']['config']=str(config);write(root/'input.json',h)
    base=tmp_path/'base.npz';base.write_bytes(b'baseline')
    semantics=dict(hands={},feet={},body_support={})
    evidence={}
    records=dict(semantics=semantics,baseline=dict(motion=str(base)),active={},references={})
    monkeypatch.setattr(body_cache,'result',lambda r,s:records[s])
    monkeypatch.setattr(body_cache,'load',lambda r:dict(stages=evidence))
    before=body_cache.identity(root,dict(dense=False))
    reading=tmp_path/'reading.json';write(reading,dict(items=[dict(side='left',frame=1)]))
    records['anyhand']=dict(path=str(reading),readings=[dict(name='left_000001',decision='reject')])
    evidence['anyhand']={}
    assert body_cache.identity(root,dict(dense=False))==before
    records['anyhand']['readings'][0]['decision']='pass'
    assert body_cache.identity(root,dict(dense=False))!=before


def test_completed_job_returns_one_packet_and_reattaches(tmp_path,monkeypatch):
    from obj_retarget.batch import jobs
    batch=type('Batch',(),dict(python='python',folder=lambda self,v:tmp_path))()
    called=[]
    def start(b,v,n,c,g):
        called.append(n);d=jobs.folder(b,v,n);d.mkdir(parents=True)
        write(d/'command.json',dict(argv=c));write(d/'status.json',dict(state='done',exit_code=0))
        (d/'log.txt').write_text('runtime chatter\n{"packet":"ready"}\n')
    monkeypatch.setattr(jobs,'start',start)
    first=jobs.run_to_completion(batch,'sample','job',['calculate'])
    assert first['result']==dict(packet='ready')
    assert jobs.run_to_completion(batch,'sample','job',['calculate'])['state']=='done' and called==['job']
    with pytest.raises(ValueError,match='another command'):
        jobs.run_to_completion(batch,'sample','job',['changed'])


def prepared(root, monkeypatch, complete, anchors=1):
    """A session whose named stages are registered, with a hold in its semantics and an object session; the
    operations are recorded, not computed."""
    monkeypatch.setenv('OBJ_RETARGET_COTRACKER_ROOT',str(root/'tracker'))
    states={s:dict(status='complete',id='current') for s in complete}
    monkeypatch.setattr(session,'load',lambda r:dict(stages=states))
    monkeypatch.setattr(session,'result',lambda r,stage:dict(hands=dict(left=[dict(start=1,end=3,state='hold')],right=[])))
    from obj_retarget.video_task import hands
    active=root/'active';active.mkdir(exist_ok=True)
    monkeypatch.setattr(hands,'active_session',lambda r:active if 'active' in states else None)
    monkeypatch.setattr(hands,'sync',lambda *a:None)
    monkeypatch.setattr(hands,'reference_queue',lambda r:dict(anchors=anchors,accepted=anchors if 'references' in states else 0))
    write(root/'object_session.json',dict(session=str(root/'object'),semantics='current'))
    called=[]
    def compute(r,q):
        called.append(q['op']+(':held' if q['options'].get('held_points') else ''))
        return dict(held_points='points',run=q['op']+str(len(called)))
    monkeypatch.setattr(step,'compute',compute)
    monkeypatch.setattr(step,'beside',lambda r,q:called.append('beside:'+q['op']))    # started in a process of its own
    return called


def test_optional_point_tracker_runs_before_the_first_solve_when_installed(root,monkeypatch):
    from obj_retarget.object_refinement.point_tracks import selection
    called=prepared(root,monkeypatch,('semantics','baseline','active'))
    model=root/'tracker'
    predictor=model/'source/cotracker/predictor.py'
    predictor.parent.mkdir(parents=True)
    predictor.touch()
    (model/'scaled_offline.pth').touch()
    step.defaults(root,{})
    assert called==['object_point_track','object_solve','object_compare']
    called.clear()
    step.defaults(root,{'point_tracking':False})
    assert called==['object_solve','object_compare']
    called.clear()
    selected=selection(root/'object')
    selected.parent.mkdir(exist_ok=True)
    selected.touch()
    step.defaults(root,{})
    assert called==['object_solve','object_compare']


def test_the_person_alone_is_fitted_once_its_hand_evidence_is_in_and_the_plain_solve_does_not_wait_for_it(root,monkeypatch):
    # the baseline is registered but the hand readings are not: the plain object solve runs, the person alone waits
    # (fitted now, it would be fitted again when a reading is accepted)
    called=prepared(root,monkeypatch,('semantics','baseline','active'))
    step.defaults(root,{})
    assert called==['object_solve','object_compare']
    # the readings are registered: the plain solve is started beside (it reads neither the person nor the card), the
    # person alone is fitted meanwhile, the plain solve's result is taken, then the held solve
    called=prepared(root,monkeypatch,('semantics','baseline','active','references','anyhand'))
    made=step.defaults(root,{})
    assert called==['beside:object_solve','humanfit_body','object_solve','object_solve:held','object_compare']
    assert [m['op'] for m in made]==['object_solve','humanfit_body','object_solve','object_compare']   # reported in the old order
    # no anchor to read at all: nothing more is coming, the person alone is fitted
    called=prepared(root,monkeypatch,('semantics','baseline','active'),anchors=0)
    step.defaults(root,{})
    assert called==['references_export','anyhand','beside:object_solve','humanfit_body','object_solve','object_solve:held','object_compare']
    assert step.settled_hands(root,dict(stages={}),{'active'}) and not step.settled_hands(root,dict(stages={}),{'baseline'})


def test_a_quick_advance_prepares_what_takes_seconds_and_leaves_the_fits(root,monkeypatch):
    called=prepared(root,monkeypatch,('semantics',))
    (root/'object_session.json').unlink()
    def init(r,q,calls=called):
        calls.append(q['op'])
        if q['op']=='object_init':write(root/'object_session.json',dict(session=str(root/'object'),semantics='current'))
        return dict(static_poses=None,run='r')
    monkeypatch.setattr(step,'compute',init)
    step.defaults(root,dict(asset='/asset'),slow=False)
    assert called==['baseline','active_init','static_poses','object_init']
    del called[:]
    step.defaults(root,dict(asset='/asset'))                    # the background step after it: the minutes-long solve
    assert called==['baseline','active_init','object_solve','object_compare']     # (the fakes keep no state: asked again)
    with pytest.raises(ValueError,match='advance'):
        step.step(root,dict(advance='fast'))


def test_one_request_computed_by_two_callers_is_computed_once(root,monkeypatch):
    """operations.computing: a second caller of the same content-named request waits for the first and takes its result
    (a solve started beside and asked for again), instead of meeting a folder without a result and computing it twice."""
    import threading,time
    ran=[]
    def slow(r,op,options,out,h):
        ran.append(op);time.sleep(.3);return dict(done=True)
    monkeypatch.setattr(operations,'run',slow)
    monkeypatch.setattr(operations,'OPDEPS',dict(operations.OPDEPS,test=[]))
    monkeypatch.setattr(operations,'code_identity',lambda op:'code')
    monkeypatch.setattr(operations,'child_handoff',lambda r,p:{})
    results=[]
    def call():results.append(step.compute(root,dict(op='test',options={})))
    threads=[threading.Thread(target=call) for _ in range(2)]
    # two processes in life; two threads here take the same file lock through separate descriptors, which is what it guards
    monkeypatch.setattr(operations,'_computing',type('PerThread',(set,),dict(
        __contains__=lambda self,key:set.__contains__(self,(threading.get_ident(),key)),
        add=lambda self,key:set.add(self,(threading.get_ident(),key)),
        discard=lambda self,key:set.discard(self,(threading.get_ident(),key))))())
    for t in threads:t.start()
    for t in threads:t.join()
    assert ran==['test'] and sorted(r.get('cache_hit',False) for r in results)==[False,True]
    assert len(list((root/'operations').glob('step_test_*')))==1


def test_object_operations_and_the_persons_use_separate_session_locks_and_a_solve_takes_no_card(root,monkeypatch):
    from contextlib import contextmanager
    from obj_retarget.video_task import resources
    assert operations.group_lock('object_solve')=='.object.lock'==operations.group_lock('static_poses')
    assert operations.group_lock('humanfit_body')=='.compute.lock'==operations.group_lock('anyhand')
    taken=[]
    @contextmanager
    def card():
        taken.append('card');yield
    monkeypatch.setattr(resources,'card',card)
    monkeypatch.setattr(operations,'run',lambda r,op,options,out,h:dict(done=True))
    monkeypatch.setattr(operations,'OPDEPS',dict(operations.OPDEPS,object_solve=[],baseline=[]))
    monkeypatch.setattr(operations,'code_identity',lambda op:'code')
    monkeypatch.setattr(operations,'child_handoff',lambda r,p:{})
    operations.execute(root,dict(id='solve_1',op='object_solve',options={}))
    assert taken==[]
    operations.execute(root,dict(id='baseline_1',op='baseline',options={}))
    assert taken==['card']


def test_a_video_task_job_leaves_the_card_to_its_operations(tmp_path,monkeypatch):
    """batch.jobs.per_operation and resources.card: the job names the card's lock, an operation takes it for its time
    (once, however deep the calls), and without a named lock the block just runs."""
    import fcntl
    from obj_retarget.batch import jobs
    from obj_retarget.video_task import resources
    assert jobs.per_operation(['python','-B','-m','obj_retarget.video_task','step','/s','--json','{}'])
    assert jobs.per_operation(['python','-I','-c','runpy.run_module("obj_retarget.video_task")','/code','run','/s','/r.json'])
    assert not jobs.per_operation(['python','-m','obj_retarget.video_task','next','/s'])
    assert not jobs.per_operation(['python','-m','obj_retarget.humanfit.handseq','solve','B','L','O'])
    monkeypatch.delenv(resources.CARD_LOCK,raising=False)
    with resources.card():pass
    lock=tmp_path/'card.lock';monkeypatch.setenv(resources.CARD_LOCK,str(lock))
    def free():
        with open(lock,'a') as other:
            try:fcntl.flock(other,fcntl.LOCK_EX|fcntl.LOCK_NB);return True
            except BlockingIOError:return False
    with resources.card():
        with resources.card():
            assert not free()
        assert not free()
    assert free()



def test_a_receipt_says_a_result_in_few_characters_and_a_finished_job_prints_it_whole(root,tmp_path):
    boards=[]
    for i in range(6):
        board=root/'operations'/'cmp'/f'sequence_{i}.jpg';board.parent.mkdir(parents=True,exist_ok=True);board.write_bytes(b'x%d'%i)
        boards.append(str(board))
    state=dict(session=str(root/'operations/o/object_session'),best=dict(run=str(root/'operations/o/object_session/runs/r1')),queue=[])
    completed=[dict(command='run',op='object_solve',result=dict(run=str(root/'operations/o/object_session/runs/r1'),
                   motion=bound(boards[0]),after=dict(total=0.32824418540257666),visual_answers_supplied_by_tool=False,log='x')),
               dict(command='run',op='object_compare',result=dict(images=boards,seconds=1.2226026691496372)),
               dict(command='run',op='object_select',result=dict(state,seconds=2.0))]
    packet=decision.make(root,completed,tmp_path/'packet')
    packet['progress']['object']=state
    receipt=decision.brief(packet)
    solve,compare,select=[c['result'] for c in receipt['completed']]
    assert solve==dict(run='$S/operations/o/object_session/runs/r1',motion='$S/operations/cmp/sequence_0.jpg',after=dict(total=0.3282))
    assert compare['images']==dict(count=6,first=['$S/operations/cmp/sequence_%d.jpg'%i for i in range(3)],last='$S/operations/cmp/sequence_5.jpg')
    assert select==dict(same_as='progress.object',seconds=2.0) and receipt['progress']['object']['best']['run'].startswith('$S/')
    assert receipt['boards']['folders']=={'$S/operations/cmp':6} and 'obj_retarget.look new' in receipt['boards']['look']
    assert receipt['S']==str(root.resolve()) and receipt['V']==str(root.resolve().parent)
    beside=str(root.resolve())+'_other/x.json'             # a folder whose name only begins like the session's is not under it
    assert decision.short_paths(dict(a=beside,b=str(root.resolve())),root)==dict(a='$V/'+Path(beside).parent.name+'/x.json',b='$S')
    from obj_retarget.batch import jobs
    job=tmp_path/'job';job.mkdir()
    (job/'log.txt').write_text('noise\n'+json.dumps(receipt)+'\n')
    assert jobs.outcome(job,value=dict(state='done'))['result']==receipt           # not cut down to counts
    long=dict(rows=[dict(a='b'*200) for _ in range(40)])
    (job/'log.txt').write_text(json.dumps(long)+'\n')
    assert jobs.outcome(job,value=dict(state='done'))['result']!=long              # any other result still is
