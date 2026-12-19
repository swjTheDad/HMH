"""Timestamp fidelity and self-review without Blender or model files."""
import shutil
import subprocess
from pathlib import Path
import numpy as np
import pytest
from obj_retarget.video_task.delivery import timeline,pts_filter,check_video


@pytest.mark.skipif(not shutil.which('ffmpeg'),reason='ffmpeg required')
def test_variable_frame_timestamps_survive_delivery(tmp_path):
    pts=np.array([0,1,2,4,5,6],np.int64);tb=[1,10];path=tmp_path/'vfr.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=c=blue:size=64x48:rate=10',
        '-frames:v','6','-vf',pts_filter(pts,tb),'-vsync','0','-enc_time_base','1:10',
        '-c:v','libx264','-threads','1','-pix_fmt','yuv420p',str(path)],check=True)
    expected=dict(pts=pts,time_base=tb)
    assert check_video(path,expected)['frames']==6
    measured=timeline(path)
    assert len(measured['pts'])==6
    with pytest.raises(ValueError,match='timestamps'):check_video(path,dict(pts=np.arange(6),time_base=tb))


def test_bad_timestamp_order():
    with pytest.raises(ValueError):pts_filter([0,1,1],[1,30])


@pytest.mark.skipif(not shutil.which('ffmpeg'),reason='ffmpeg required')
def test_result_video_and_review_bind_exact_current_results(tmp_path,monkeypatch):
    from obj_retarget.video_task import session,validation,delivery
    from obj_retarget.video_task.contract import bound
    from obj_retarget.workflow.io import read,write
    from obj_retarget.humanfit import video
    source=tmp_path/'source.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=c=blue:size=64x48:rate=10',
        '-frames:v','6','-c:v','libx264','-threads','1','-pix_fmt','yuv420p',str(source)],check=True)
    def draw(run,out,frames=None,device='cuda',title=None):        # the humanfit renderer needs a real clip and a GPU
        shutil.copy(source,out);return dict(path=str(out))
    monkeypatch.setattr(video,'render',draw)
    n=6;eye=np.repeat(np.eye(4)[None],n,0)
    human=tmp_path/'run/motion.npz';human.parent.mkdir()
    np.savez(human,frame_ids=np.arange(n),fps=10.,joints_camera=np.zeros((n,55,3)),rotvec=np.zeros((n,53,3)))
    obj=tmp_path/'object_motion_source.npz';np.savez(obj,frame_ids=np.arange(n),fps=10.,camera_to_world=eye,poses_camera=eye)
    definition=tmp_path/'definition.json';write(definition,dict(shared_motion=None))
    write(tmp_path/'run/audit.json',dict(status='findings',findings=[dict(id='balance:3-5')]))
    h=dict(video=dict(path=str(source)),frames=dict(frame_count=n),scene=dict(path=str(source)),asset=dict(mesh=str(source)),
           registration=bound(source))
    write(tmp_path/'input.json',h)
    results=dict(object=dict(motion=str(obj),definition=str(definition)),
                 humanfit=dict(run=str(tmp_path/'run'),motion=str(human),findings=[dict(id='balance:3-5',decision='accepted_limitation',notes='x')]))
    monkeypatch.setattr(session,'result',lambda root,stage:results[stage])
    media=delivery.render(tmp_path,h,results['humanfit'],tmp_path/'media')
    m=read(media['manifest']);results['render']=dict(manifest=media['manifest'])
    assert not m['visual_acceptance'] and m['numerical_media_checks']['result']['frames']==n
    with np.load(m['exports']['human']['path']) as z:
        assert len(z['source_pts'])==n and z['joints_world'].shape==(n,55,3)
    validation.validate_stage(tmp_path,'render',results['render'])
    review=dict(actually_viewed=True,reviewer='synthetic-test',notes='Synthetic review contract fixture',
        images=list(m['videos'].values()),viewed_ranges=dict(result=[[0,n-1]]),limitations=[],upstream_issues=[])
    value=dict(render=bound(media['manifest']),review=review)
    with pytest.raises(ValueError,match='limitations'):delivery.validate_review(tmp_path,value)
    review['limitations']=['balance 3-5: centre of mass 12 cm off the feet (synthetic)']
    assert delivery.validate_review(tmp_path,value)
    review['viewed_ranges']['result']=[[0,4]]
    with pytest.raises(ValueError):delivery.validate_review(tmp_path,value)
    review['viewed_ranges']['result']=[[0,n-1]];review['upstream_issues']=[dict(stage='object',interval=[1,2],problem='synthetic')]
    with pytest.raises(ValueError,match='Upstream'):delivery.validate_review(tmp_path,value)
    review['upstream_issues']=[];review['actually_viewed']=False
    with pytest.raises(ValueError,match='Actual viewing'):delivery.validate_review(tmp_path,value)
    Path(m['exports']['human']['path']).write_bytes(b'changed')
    with pytest.raises(ValueError,match='Frozen artifact'):validation.validate_stage(tmp_path,'render',results['render'])


def test_the_delivery_says_what_holding_cost_the_body_and_how_the_object_was_chosen(tmp_path):
    """human_cost: each joint's move from the body-only pass in cm of the person at the delivered motion's own scale
    (valid frames only); object_choices: from the object session's ledger, every run and how it was made, every
    selection in the order it happened, and the run delivered."""
    import json
    from obj_retarget.video_task.delivery import human_cost,object_choices
    run=tmp_path/'run';run.mkdir();body=tmp_path/'body.npz'
    joints=np.zeros((4,127,3));moved=joints.copy();moved[:,21,2]=[.014,.028,.0,.4]  # right wrist, scene units
    valid=np.array([1,1,1,0],bool)                                                 # the last frame has no person
    np.savez(body,joints_camera=joints,human_valid=valid,global_scale=.14,frame_ids=np.arange(4))
    np.savez(run/'motion.npz',joints_camera=moved,human_valid=valid,global_scale=.14,frame_ids=np.arange(4))
    (run/'summary.json').write_text(json.dumps(dict(clip=dict(body_scale=.2),options=dict(body_only=str(body)))))
    (run/'audit.json').write_text(json.dumps(dict(stats=dict(right_wrist_pulled_px=dict(median=1.,p95=9.,max=12.)))))
    cost=human_cost(run)            # .014 units at .14 units per metre: 10 cm (the baseline's .2 would say 7)
    assert cost['joints']['right_wrist']['median']==10.0 and cost['joints']['right_wrist']['max']==20.0
    assert cost['joints']['right_wrist']['worst_frame']==1 and cost['size_ratio']==1.0 and cost['frames']==3
    assert cost['image_pulled_px_p95']=={'right_wrist':9.}
    (run/'summary.json').write_text(json.dumps(dict(clip=dict(body_scale=.2),options={})))
    assert human_cost(run) is None                                                 # no body-only pass named
    import time
    root=tmp_path/'video_task'
    first=root/'operations'/'object_init_v001'/'object_session';(first/'runs'/'r0').mkdir(parents=True)
    (first/'session.json').write_text('{}');(first/'runs'/'r0'/'request.json').write_text('{}')
    (first/'work.json').write_text(json.dumps(dict(events=[dict(kind='select',time=.5,run=str(first/'runs'/'r0'),
                                                               request=dict(decision='reject',reason='wrong end up'))])))
    time.sleep(.01)
    session=root/'operations'/'object_init_v002'/'object_session';(session/'runs').mkdir(parents=True)
    (session/'session.json').write_text('{}')
    for name,request in (('r1',{}),('r2',dict(held_points='h.npz')),('r3',dict(operation='visual_post_polish',motion=str(session/'runs'/'r2'/'object_motion.npz')))):
        (session/'runs'/name).mkdir();(session/'runs'/name/'request.json').write_text(json.dumps(request))
        (session/'runs'/name/'result.json').write_text('{}')
    (session/'work.json').write_text(json.dumps(dict(events=[
        dict(kind='select',time=2.,run=str(session/'runs'/'r3'),request=dict(decision='adopt',reason='the lip edge fits')),
        dict(kind='observe',time=1.5,request=dict(issues=[])),
        dict(kind='select',time=1.,run=str(session/'runs'/'r1'),request=dict(decision='reject',reason='the box floats off the hands'))])))
    (session/'runs'/'r3'/'delivery').mkdir()
    choices=object_choices(root,session/'runs'/'r3'/'delivery'/'object_motion_source.npz')
    older,newer=choices['sessions']                                                # an object_init started again
    import os
    os.utime(first/'session.json',(1e10,1e10))                                    # copied files lose their times:
    assert [c['session'] for c in object_choices(root,session/'runs'/'r3'/'delivery'/'object_motion_source.npz')['sessions']]==\
        [c['session'] for c in choices['sessions']]                                # the ledgers' own times order them
    assert not older['delivered'] and [(c['run'],c['decision']) for c in older['selections']]==[('r0','reject')]
    assert older['runs'][0]['finished'] is False and newer['delivered']
    assert [(r['run'],r['how'],r['held_points'],r['parent']) for r in newer['runs']]==[
        ('r1','solve',False,None),('r2','solve',True,None),('r3','operation visual_post_polish',False,'r2')]
    assert [(c['run'],c['decision']) for c in newer['selections']]==[('r1','reject'),('r3','adopt')]   # by time
    assert choices['delivered_run']=='r3'
