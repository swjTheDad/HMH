"""Protocol regressions; synthetic evidence here never represents a real review."""
from pathlib import Path
import numpy as np
import pytest
from obj_retarget.object_refinement import work,boards,visual
from obj_retarget.object_refinement.storage import complete
from obj_retarget.workflow.io import read,write


@pytest.fixture
def guided(tmp_path,monkeypatch):
    from obj_retarget.object_refinement import session
    raw=tmp_path/'raw.npz';np.savez(raw,poses_camera=np.array([.6,.6,.6]))
    monkeypatch.setattr(session,'inputs',lambda root:(dict(summary=dict(frames=10)),dict(motion=str(raw))))
    def packet(name,value,frames=(2,4,6)):
        run=tmp_path/'runs'/name;run.mkdir(parents=True)
        np.savez(run/'object_motion.npz',poses_camera=np.array([value]*3))
        write(run/'report.json',dict(rejections=[]))
        write(run/'environment_audit.json',dict(failed_frames=[]))
        complete(run,dict(status='needs_visual_review'),['object_motion.npz','report.json','environment_audit.json'])
        im=run/'synthetic.jpg';im.write_bytes(b'protocol fixture, not a real image')
        p=run/'packet.json';w=work.load(tmp_path)
        write(p,dict(run=str(run),motion_sha256=work.sha(run/'object_motion.npz'),
            best_motion=w['best']['motion'] if w['best'] else work.binding(raw),
            members=[dict(path=str(im),sha256=work.sha(im),frames=list(frames))]))
        return dict(packet=str(p),packet_sha256=work.sha(p),actually_viewed=True,reviewer='synthetic test',
                    viewed_images=[str(im)],decision='adopt',reason='fixture',preservation_check='fixture',
                    issues=[],resolved=[])
    return tmp_path,packet


def issue(answer):
    return dict(answer,issues=[dict(id='head',interval=[2,6],observation='offset',
        hypothesis='translation',next_action='test dx',preserve='orientation')])


def test_best_is_explicit_rejections_do_not_select_and_queue_survives(guided):
    root,packet=guided;a=packet('base',.8);work.select(root,a);work.observe(root,issue(a))
    b=packet('trial',.7);before=work.load(root)
    assert before['best']['run'].endswith('/base')
    for _ in range(2):work.select(root,dict(b,decision='reject',issues=['head']))
    assert work.load(root)['best']==before['best']
    assert 'reobserve' in work.next_step(root)['next']
    work.observe(root,issue(a))
    assert 'reobserve' in work.next_step(root)['next']  # Same evidence cannot reset the retry budget.
    with pytest.raises(ValueError,match='Unresolved'):work.assert_ready(root,root/'runs/base')
    work.select(root,dict(b,issues=['head'],resolved=['head']))
    with pytest.raises(ValueError,match='Audit'):work.assert_ready(root,root/'runs/trial')
    trial=root/'runs/trial'
    write(root/'audits/x/audit.json',dict(run=str(trial),motion=dict(sha256=work.sha(trial/'object_motion.npz')),status='clean',findings=[]))
    work.assert_ready(root,trial)
    assert work.load(root)['baseline']['run'].endswith('/base')


def test_a_failed_first_run_is_rejected_without_a_baseline(guided):
    root,packet=guided;a=packet('failed',.8)
    run=root/'runs/failed';write(run/'environment_audit.json',dict(failed_frames=[88,89]))
    complete(run,dict(status='needs_visual_review'),['object_motion.npz','report.json','environment_audit.json'])
    with pytest.raises(ValueError,match='failures'):work.select(root,a)
    work.select(root,dict(a,decision='reject'))
    w=work.load(root);assert w['best'] is None and w['events'][-1]['request']['decision']=='reject'


def test_stale_best_and_insufficient_temporal_evidence_cannot_resolve(guided):
    root,packet=guided;a=packet('base',.8);work.select(root,a);work.observe(root,issue(a))
    b=packet('one_key',.9,frames=(4,))
    with pytest.raises(ValueError,match='boundaries'):
        work.select(root,dict(b,issues=['head'],resolved=['head']))
    c=packet('new_best',.9);work.select(root,c)
    with pytest.raises(ValueError,match='current best'):work.select(root,b)
    with pytest.raises(ValueError,match='superseded'):work.observe(root,issue(a))


def test_rejected_comparison_can_record_new_evidence_about_displayed_best(guided):
    root,packet=guided;work.select(root,packet('base',.8))
    trial=packet('trial',.7)
    work.observe(root,issue(trial))
    assert work.load(root)['issues']['head']['status']=='open'


def test_cumulative_baseline_catches_regression_hidden_by_new_parent(guided):
    root,packet=guided;work.select(root,packet('baseline',.9))
    class Source:
        def evaluate(self,p):return [dict(iou=float(x)) for x in p]
    opts=dict(max_frame_iou_drop=.1,max_mean_iou_drop=.05)
    checks,windows=work.cumulative(Source(),root,dict(motion=str(root/'raw.npz')),
                                  [dict(iou=.7)]*3,np.ones(3),opts,[])
    assert not checks['raw_seed']['required']
    assert checks['baseline']['required'] and windows[0]['references']==['baseline']


def test_grouped_frames_cover_all_rows_without_faking_more_views(tmp_path):
    import cv2
    rows=[np.full((30,40,3),f,np.uint8) for f in range(7)]
    m=boards.grouped(rows,list(range(7)),tmp_path,3)
    assert len(m)==3 and work.packet_frames(dict(members=m))==set(range(7))
    assert cv2.imread(m[0]['path']).shape==(90,40,3)
    with pytest.raises(ValueError):boards.grouped(rows,[0],tmp_path)
    with pytest.raises(ValueError):boards.grouped(rows,list(range(7)),tmp_path,6)


def test_compact_candidates_require_one_observed_direction():
    with pytest.raises(ValueError,match='observed control'):visual.variants(dict(compact=True))
    rows=visual.variants(dict(compact=True,control=dict(name='rotation',amount=15,axis=2,rotation_frame='object')))
    assert [r['id'] for r in rows]==['current','minus','plus']
    assert [r['steps'][0]['degrees'] for r in rows[1:]]==[-15,15]
    assert all(r['steps'][0]['rotation_frame']=='object' for r in rows[1:])


def test_candidate_movie_does_not_bypass_final_detail_review():
    from obj_retarget.object_refinement.timeline_review import detail_evidence
    d=dict(review=None,candidate_only=True)
    assert detail_evidence(d,require_pass=False)['status']=='final_detail_review_required'
    with pytest.raises(ValueError,match='final detail review'):detail_evidence(d)


def test_physical_failures_block_adoption_and_source_warning_needs_explicit_tradeoff(guided):
    root,packet=guided;a=packet('source_warning',.8);run=root/'runs/source_warning'
    write(run/'report.json',dict(rejections=[],source_review_required=True))
    complete(run,{},['object_motion.npz','report.json','environment_audit.json'])
    with pytest.raises(ValueError,match='Explain source regressions'):work.select(root,a)
    a['source_tradeoff']='Synthetic explicit tradeoff';work.select(root,a)
    b=packet('penetrated',.9);run=root/'runs/penetrated'
    write(run/'environment_audit.json',dict(failed_frames=[4]))
    complete(run,{},['object_motion.npz','report.json','environment_audit.json'])
    with pytest.raises(ValueError,match='Physical'):work.select(root,b)


def test_changing_parent_cannot_erase_temporal_rejection(tmp_path):
    poses=np.tile(np.eye(4),(20,1,1));camera=poses.copy()
    np.savez(tmp_path/'baseline.npz',poses_camera=poses,camera_to_world=camera)
    poses[10,0,3]=.2
    np.savez(tmp_path/'reinitialized.npz',poses_camera=poses,camera_to_world=camera)
    assert work.temporal_regressions(tmp_path/'baseline.npz',tmp_path/'reinitialized.npz',1.)
    assert work.temporal_regressions(tmp_path/'reinitialized.npz',tmp_path/'reinitialized.npz',1.)==[]
    poses[10,0,3]=0.;poses[11,0,3]=.2         # the same jump a frame later is that jump, not a new one
    np.savez(tmp_path/'moved.npz',poses_camera=poses,camera_to_world=camera)
    assert work.temporal_regressions(tmp_path/'reinitialized.npz',tmp_path/'moved.npz',1.)==[]
    poses[11,0,3]=0.;poses[16,0,3]=.2         # five frames on, it is new
    np.savez(tmp_path/'elsewhere.npz',poses_camera=poses,camera_to_world=camera)
    assert work.temporal_regressions(tmp_path/'reinitialized.npz',tmp_path/'elsewhere.npz',1.)


def test_video_task_next_reads_live_queue_without_gpu_or_cached_operation(tmp_path,monkeypatch):
    from obj_retarget.video_task import operations as ops,resources
    monkeypatch.setattr(ops,'operation_inputs',lambda root,request: {})
    monkeypatch.setattr(resources,'pinned_environment',lambda: pytest.fail('Status must not need a GPU'))
    state=dict(open_issues=1)
    monkeypatch.setattr(work,'next_step',lambda root: dict(state))
    request=dict(id='status',op='object_next',options=dict(session=str(tmp_path)))
    assert ops.execute(tmp_path,request)['open_issues']==1
    state['open_issues']=2
    assert ops.execute(tmp_path,request)['open_issues']==2
    assert not (tmp_path/'operations/status').exists()


def test_initialization_cache_ignores_mutable_work_but_protects_frozen_session(tmp_path,monkeypatch):
    from obj_retarget.video_task import operations as ops,resources
    monkeypatch.setattr(resources,'pinned_environment',lambda: None)
    monkeypatch.setattr(ops,'operation_inputs',lambda root,r: dict(dependencies={},files=[]))
    monkeypatch.setattr(ops,'child_handoff',lambda *a: {})
    def initialize(root,op,options,out,h):
        write(out/'object_session/session.json',dict(frozen=True))
        write(out/'object_session/work.json',dict(best=None))
        return dict(session=str(out/'object_session'))
    monkeypatch.setattr(ops,'run',initialize)
    request=dict(id='init_object',op='object_init',options={})
    r=ops.execute(tmp_path,request);folder=Path(r['session'])
    write(folder/'work.json',dict(best='updated'))
    assert ops.execute(tmp_path,request)['cache_hit']
    write(folder/'session.json',dict(frozen=False))
    with pytest.raises(ValueError,match='output changed'):ops.execute(tmp_path,request)


def test_asset_limit_and_empty_issue_queue_cannot_finish_a_trajectory(guided):
    root,packet=guided
    a=packet('baseline',.8);work.select(root,a)
    assert work.next_step(root)['continue_required']
    r=issue(a);r['issues'][0]['status']='asset_limit';work.observe(root,r)
    state=work.next_step(root)
    assert not state['complete'] and state['open_issues']==1
    with pytest.raises(ValueError,match='Unresolved'):work.assert_ready(root,root/'runs/baseline')
    b=packet('fixed',.9);work.select(root,dict(b,issues=['head'],resolved=['head']))
    # Resolving recorded issues is necessary, but the whole clip remains unseen.
    state=work.next_step(root)
    assert state['open_issues']==0 and not state['complete'] and state['continue_required']


def test_batch_cannot_finalize_while_any_requested_trajectory_is_unfinished(tmp_path,monkeypatch):
    from obj_retarget.object_refinement import batch
    manifest=tmp_path/'batch.json';output=tmp_path/'finished.json'
    write(manifest,dict(schema='object-refinement-batch/v1',
                       items=[dict(id=x,session=str(tmp_path/x)) for x in ['a','b']]))
    ready={'a'}
    def progress(root):
        return dict(session=str(root),complete=Path(root).name in ready,best=None,
                    open_issues=0,next='full review',queue=[])
    monkeypatch.setattr(batch,'next_step',progress)
    assert batch.status(manifest)['next_video']=='b'
    with pytest.raises(ValueError,match='Unfinished trajectories: b'):batch.finalize(manifest,output)
    assert not output.exists()
    ready.add('b')
    assert batch.finalize(manifest,output)['complete']
    ready.remove('a')
    assert not batch.status(manifest)['complete']  # A historical report does not override live state.
