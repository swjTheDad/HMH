"""Synthetic regressions for local shape, temporal coverage and upstream routing."""
import copy
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from obj_retarget.object_refinement.diagnostics import depth_extent,local_overlap,review_windows
from obj_retarget.object_refinement.review import selected_frames
from obj_retarget.object_refinement import timeline_review as tr
from obj_retarget.workflow.io import write,read


def test_source_depth_outside_whole_posed_mesh_abstains_without_interior_support():
    vertices = np.array([[-2., -1., -.25], [2., 1., .25]])
    poses = np.repeat(np.eye(4)[None], 7, axis=0)
    poses[:, 2, 3] = 4.
    poses[5, 2, 3] = 0.  # the enclosing box straddles the camera
    poses[6, :3, :3] = Rotation.from_euler('y', 90, degrees=True).as_matrix()
    def sample(values):
        return dict(surface_target=np.r_[values, 1000., np.nan],
                    surface_weight=np.r_[np.ones(len(values)), 0., 1.])
    rows = [sample(np.full(12, value)) for value in (5., 3., 4., 4.3)]
    rows += [sample(np.ones(7)), sample(np.ones(12)), sample(np.full(12, 5.))]
    found = depth_extent(rows, poses, vertices, .03)
    assert found['measured_frames'] == 5
    assert found['conflicting_frames'] == dict(source_nearer=[1], source_farther=[0])
    assert found['examples']['source_farther']['mesh_z_bounds'] == [3.75, 4.25]
    assert found['examples']['source_farther']['source_q25_q75'] == [5., 5.]
    assert found['examples']['source_nearer']['samples'] == 12
    assert not depth_extent([{}], poses[:1], vertices, .03)['examples']


def test_large_matching_region_does_not_hide_small_wrong_part():
    observed=np.zeros((120,120),bool);observed[10:100,50:70]=True;observed[95:105,20:100]=True
    predicted=observed.copy();predicted[95:105,20:100]=False;predicted[95:105,55:65]=True
    assert (observed&predicted).sum()/(observed|predicted).sum()>.7
    rows=local_overlap(observed,predicted)
    assert any(r['suspicious'] and r['box'][1]>=80 for r in rows)
    assert not any(r['suspicious'] for r in local_overlap(observed,observed))
    assert local_overlap(observed*0,predicted)==[]
    with pytest.raises(ValueError):local_overlap(observed,predicted[:10])


def test_rotation_windows_and_preview_budget_preserve_risks_and_cuts():
    world=np.tile(np.eye(4),(80,1,1));angles=np.zeros(80);angles[35:45]=np.linspace(0,90,10);angles[45:]=90
    world[:,:3,:3]=Rotation.from_euler('y',angles,degrees=True).as_matrix()
    rows=[dict(frame=f,iou=.9,local_regions=[]) for f in range(80)]
    windows=review_windows(world,rows,30.)
    assert any(r['interval'][0]<=40<=r['interval'][1] for r in windows)
    report=dict(static=[],review_windows=windows)
    frames=selected_frames(report,dict(after=rows),dict(relations=[]),80,limit=2)
    assert {r['frame'] for r in windows}<=set(frames)
    jump=np.tile(np.eye(4),(10,1,1));jump[5:,:3,:3]=Rotation.from_euler('x',120,degrees=True).as_matrix()
    assert review_windows(jump,[],30.,cuts=[5])==[]


@pytest.fixture
def timeline(tmp_path):
    motion=tmp_path/'object.npz';motion.write_bytes(b'motion')
    video=tmp_path/'comparison.mp4';video.write_bytes(b'video')
    run=tmp_path/'run';run.mkdir();(run/'object_motion.npz').write_bytes(b'motion')
    write(run/'report.json',dict(review_windows=[]))
    image=tmp_path/'detail.jpg';image.write_bytes(b'image')
    packet=tmp_path/'packet.json'
    write(packet,dict(run=str(run),motion_sha256=tr.sha(run/'object_motion.npz'),members=[dict(tr.bound(image),frame=0)]))
    review=tmp_path/'review.json'
    write(review,dict(packet=str(packet),packet_sha256=tr.sha(packet),actually_viewed=True,reviewer='synthetic-test',
                      decision='pass',checks={k:dict(status='pass') for k in tr.CHECKS},viewed_images=[str(image)]))
    definition=tmp_path/'definition.json';write(definition,dict(frames=12,source_motion=str(motion),comparison_video=str(video),
                                                               review=str(review),run=str(run)))
    r=tr.template(definition)
    assert r['actually_viewed'] is False and r['viewed_ranges']==[]
    r.update(actually_viewed=True,reviewer='synthetic-test',evidence=[r['video']],viewed_ranges=[[0,11]],
             decision='pass',notes='Synthetic protocol test',checks={k:dict(status='pass',note='Synthetic check') for k in tr.CHECKS})
    return definition,r


def test_full_timeline_record_and_rejection_routes(timeline):
    definition,r=timeline
    result=tr.record(definition,r)
    assert result['record_request']['result']['timeline_review']==result['review']
    assert tr.record(definition,r)==result
    bad=copy.deepcopy(r);bad.update(decision='needs_work',issues=[dict(interval=[7,9],problem='orientation')])
    result=tr.record(definition,bad)
    assert 'record_request' not in result
    with pytest.raises(ValueError,match='needs revision'):tr.validate(definition,bad)


@pytest.mark.parametrize('change',['coverage','issue','unviewed','changed_video','missing_video','check'])
def test_timeline_cannot_accept_missing_or_stale_evidence(timeline,change):
    definition,r=timeline
    if change=='coverage':r['viewed_ranges']=[[0,3],[9,11]]
    if change=='issue':r['issues']=[dict(interval=[6,8],problem='wrong orientation')]
    if change=='unviewed':r['actually_viewed']=False
    if change=='changed_video':__import__('pathlib').Path(r['video']['path']).write_bytes(b'changed')
    if change=='missing_video':r['evidence']=[r['motion']]
    if change=='check':r['checks']['orientation']['status']='uncertain'
    with pytest.raises(ValueError):tr.validate(definition,r)


def test_delivery_reports_upstream_issue_instead_of_accepting_limitation(tmp_path):
    from obj_retarget.video_task.delivery import validate_review
    image=tmp_path/'image';image.write_bytes(b'evidence')
    r=dict(actually_viewed=True,reviewer='synthetic-test',notes='Object requires revision',
           images=[tr.bound(image)],upstream_issues=[dict(stage='object',interval=[1,2],problem='orientation')])
    with pytest.raises(ValueError,match='Upstream'):validate_review(tmp_path,dict(review=r))


def test_timeline_requires_current_detail_images_and_diagnosed_windows(timeline):
    definition,r=timeline
    run=__import__('pathlib').Path(read(definition)['run'])
    write(run/'report.json',dict(review_windows=[dict(frame=5,interval=[4,6])]))
    with pytest.raises(ValueError,match='diagnosed windows'):tr.validate(definition,r)
    write(run/'report.json',dict(review_windows=[]))
    packet=read(r['details']['packet']['path'])
    __import__('pathlib').Path(packet['members'][0]['path']).write_bytes(b'changed image')
    with pytest.raises(ValueError,match='evidence changed'):tr.validate(definition,r)


def test_cached_export_still_points_to_timeline_review(timeline):
    from obj_retarget.object_refinement.review import export_result
    definition,r=timeline
    result=export_result(definition.parent,True)
    assert result['status']=='awaiting_timeline_review' and result['video']==r['video']['path']
    assert result['timeline_review_template'] is None
    write(definition.parent/'timeline_review.template.json',tr.template(definition))
    assert export_result(definition.parent,True)['timeline_review_template']


def test_candidate_timeline_can_be_inspected_before_detail_acceptance(timeline):
    definition,r=timeline
    detail_path=read(definition)['review'];detail=read(detail_path)
    detail['decision']='needs_work';detail['checks']['contact']['status']='needs_work'
    write(detail_path,detail)
    r.update(tr.template(definition))
    r.update(actually_viewed=True,reviewer='synthetic-test',evidence=[r['video']],
             viewed_ranges=[[0,11]],decision='needs_work',notes='Contact remains unresolved',
             issues=[dict(interval=[4,6],problem='contact')],
             checks={k:dict(status='needs_work',note='Candidate inspection') for k in tr.CHECKS})
    assert tr.record(definition,r)['decision']=='needs_work'
    r.update(decision='pass',issues=[],checks={k:dict(status='pass',note='Claimed pass') for k in tr.CHECKS})
    with pytest.raises(ValueError):tr.record(definition,r)


def test_silhouette_warning_includes_mean_only_regression_and_respects_cuts():
    from obj_retarget.object_refinement.diagnostics import silhouette_warnings
    from obj_retarget.object_refinement.solver import DEFAULTS
    before=[dict(iou=.8)]*6;after=[dict(iou=.79)]*6
    warning=silhouette_warnings(before,after,np.ones(6),DEFAULTS,cuts=[3])
    assert warning['required'] and warning['regression_frames']==[]
    assert [w['interval'] for w in warning['windows']]==[[0,2],[3,5]]
    assert not silhouette_warnings(before,before,np.ones(6),DEFAULTS)['required']
    assert not silhouette_warnings(before,after,np.zeros(6),DEFAULTS)['required']


@pytest.fixture
def silhouette_run(tmp_path,monkeypatch):
    """Synthetic native review/export, with deliberately worse IoU and a new pose."""
    import cv2
    from obj_retarget.object_refinement import review
    from obj_retarget.object_refinement.storage import complete,sha
    n=4;root=tmp_path;run=root/'runs'/'candidate';run.mkdir(parents=True)
    z=dict(poses_camera=np.tile(np.eye(4),(n,1,1)),camera_to_world=np.tile(np.eye(4),(n,1,1)),
           intrinsics=np.tile(np.eye(3),(n,1,1)),scale=np.array(1.),fps=np.array(10.),frame_ids=np.arange(n))
    parent=root/'parent.npz';np.savez(parent,**z)
    z['poses_camera'][:,0,3]=.01;np.savez(run/'object_motion.npz',**z)
    video=root/'source.avi';writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,48))
    for _ in range(n):writer.write(np.full((48,64,3),90,np.uint8))
    writer.release()
    obs=root/'obs.npz';np.savez(obs,masks=np.ones((n,48,64),np.uint8),people=np.zeros((n,48,64),np.uint8))
    render=root/'render.png';cv2.imwrite(str(render),np.full((48,64,4),150,np.uint8))
    paths=dict(motion=str(parent),observations=str(obs),video=str(video),mesh='synthetic_mesh',scene='synthetic_scene')
    monkeypatch.setattr(review,'inputs',lambda _ : ({},paths))
    monkeypatch.setattr(review,'render_frames',lambda root,p,z,frames,environment=False:
                        ({f:render for f in frames},{'cache_hits':len(frames)}))
    window=dict(frame=2,interval=[1,3],reason='silhouette_regression')
    write(run/'report.json',dict(source_passed=False,source_review_required=True,
          silhouette_review_windows=[window],review_windows=[window],rejections=[]))
    write(run/'environment_audit.json',dict(failed_frames=[]))
    write(run/'request.json',dict(motion=str(parent)))
    complete(run,dict(status='candidate_needs_visual_review'),
             ['object_motion.npz','report.json','environment_audit.json','request.json'])
    image=run/'image.jpg';image.write_bytes(b'Synthetic image evidence')
    packet=run/'packet.json'
    write(packet,dict(run=str(run),motion_sha256=sha(run/'object_motion.npz'),
        members=[dict(path=str(image),sha256=sha(image),frame=f) for f in [1,2,3]]))
    answer=dict(packet=str(packet),packet_sha256=sha(packet),actually_viewed=True,reviewer='synthetic-test',
                viewed_images=[str(image)],decision='pass',
                checks={k:dict(status='pass',note='Synthetic protocol check') for k in review.CHECKS})
    return root,run,answer


@pytest.mark.parametrize('cause',['mesh_mismatch','mask_or_occlusion','acceptable_alignment'])
def test_viewed_silhouette_decision_exports_actual_candidate(silhouette_run,cause):
    from pathlib import Path
    from obj_retarget.object_refinement import review
    root,run,answer=silhouette_run
    answer['silhouette_reviews']=[dict(interval=[1,3],cause=cause,decision='pass',
                                      note='Synthetic viewed finding')]
    path=run/'answer.json';write(path,answer)
    assert review.record(root,path)['decision']=='pass'
    result=review.export(root,run);definition=Path(result['delivery'])/'definition.json'
    d=read(definition)
    assert d['accepted'] is False  # Full-timeline actual viewing remains pending.
    assert np.array_equal(np.load(d['source_motion'])['poses_camera'],
                          np.load(run/'object_motion.npz')['poses_camera'])
    assert not np.array_equal(np.load(d['source_motion'])['poses_camera'],
                              np.load(root/'parent.npz')['poses_camera'])
    r=tr.template(definition)
    r.update(actually_viewed=True,reviewer='synthetic-test',evidence=[r['video']],viewed_ranges=[[0,3]],
             decision='pass',notes='Synthetic full-timeline review',
             checks={k:dict(status='pass',note='Synthetic check') for k in tr.CHECKS})
    assert tr.record(definition,r)['record_request']['result']['motion']==d['source_motion']


def test_object_export_preserves_irregular_source_timestamps(silhouette_run,monkeypatch):
    import subprocess
    from pathlib import Path
    from obj_retarget.object_refinement import review
    from obj_retarget.video_task.delivery import timeline,check_video
    root,run,answer=silhouette_run
    _,paths=review.inputs(root)
    source=root/'irregular.mp4'
    subprocess.run(['ffmpeg','-v','error','-i',paths['video'],'-vf',
        'settb=1/100,setpts=N*10+10*gte(N\\,2)','-vsync','0',
        '-enc_time_base','1:100','-video_track_timescale','100',str(source)],check=True)
    paths['video']=str(source)
    monkeypatch.setattr(review,'inputs',lambda _: ({},paths))
    answer['silhouette_reviews']=[dict(interval=[1,3],cause='mesh_mismatch',
        decision='pass',note='Synthetic viewed finding')]
    path=run/'answer.json';write(path,answer);review.record(root,path)
    exported=review.export(root,run);definition=read(Path(exported['delivery'])/'definition.json')
    expected=timeline(source)
    check_video(definition['comparison_video'],expected)
    with np.load(definition['source_motion']) as z:
        assert np.array_equal(z['source_pts'],expected['pts'])
        assert np.array_equal(z['source_time_base'],expected['time_base'])
    assert definition['timestamp_check']['frames']==4


def test_guided_candidate_movie_exports_without_claiming_final_detail_pass(silhouette_run,monkeypatch):
    from pathlib import Path
    from obj_retarget.object_refinement import review,session,work
    root,run,answer=silhouette_run
    paths=review.inputs(root)[1]
    monkeypatch.setattr(session,'inputs',lambda _: (dict(summary=dict(frames=4)),paths))
    answer.update(decision='adopt',issues=[],resolved=[],reason='Synthetic initial selection',
                  preservation_check='Synthetic check',source_tradeoff='Synthetic reviewed warning')
    work.select(root,answer)
    result=review.export(root,run,candidate_only=True)
    definition=Path(result['delivery'])/'definition.json';d=read(definition)
    assert result['status']=='candidate_only_needs_review'
    assert Path(result['delivery']).name=='candidate_delivery'
    assert d['accepted'] is False and d['review'] is None and d['detail_decision']=='not_reviewed'
    assert review.export(root,run,candidate_only=True)['cache_hit']
    r=tr.template(definition)
    r.update(actually_viewed=True,reviewer='synthetic test',evidence=[r['video']],viewed_ranges=[[0,3]],
             decision='pass',notes='Attempted premature acceptance',
             checks={k:dict(status='pass',note='Synthetic check') for k in tr.CHECKS})
    with pytest.raises(ValueError,match='final detail review'):tr.record(definition,r)


@pytest.mark.parametrize('damage',['missing','pose_error','uncertain','empty_note','wrong_interval','physical','temporal','changed_image'])
def test_silhouette_review_keeps_actual_evidence_and_other_gates(silhouette_run,damage):
    from pathlib import Path
    from obj_retarget.object_refinement import review
    from obj_retarget.object_refinement.storage import complete
    root,run,answer=silhouette_run
    row=dict(interval=[1,3],cause='mesh_mismatch',decision='pass',note='Synthetic viewed finding')
    answer['silhouette_reviews']=[row]
    if damage=='missing':answer.pop('silhouette_reviews')
    if damage in ('pose_error','uncertain'):row['cause']=damage
    if damage=='empty_note':row['note']=''
    if damage=='wrong_interval':row['interval']=[0,3]
    if damage=='physical':write(run/'environment_audit.json',dict(failed_frames=[2]))
    if damage=='temporal':
        report=read(run/'report.json');report['rejections']=[dict(kind='new_temporal_jump',frames=[2])]
        write(run/'report.json',report)
    if damage in ('physical','temporal'):
        complete(run,dict(status='candidate'),['object_motion.npz','report.json','environment_audit.json','request.json'])
    if damage=='changed_image':Path(answer['viewed_images'][0]).write_bytes(b'changed image')
    path=run/'answer.json';write(path,answer)
    with pytest.raises(ValueError):review.record(root,path)
