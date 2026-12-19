from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from obj_retarget.video_task import dynamics
from obj_retarget.workflow.io import write, read


def test_nonuniform_rigid_replay_cuts_and_force_limit():
    time=np.array([0.,.06,.16,.31,.46,.62,.81,.99])
    world=np.repeat(np.eye(4)[None],len(time),0)
    world[:,0,3]=1.5*time**2
    world[4:,0,3]+=40
    F=dynamics.required_wrench(world,time,2.,np.diag([.1,.1,.1]),[0,0,-10],[4])
    assert np.isnan(F[[0,3,4,-1]]).all()
    np.testing.assert_allclose(F[[1,2,5,6]],np.tile([6.,0,20.,0,0,0],(4,1)),atol=1e-6)
    gap=dynamics.deficit([[0.,0.,0.]],[[0.,0.,-1.]],['left'],[0,0,20,0,0,0],.5,{'left':5},.1)
    assert gap==pytest.approx(15.)
    assert dynamics.deficit([[0.,0.,0.]],[[0.,0.,-1.]],['left'],[0,0,20,0,0,0],.5,{},.1)<1e-6


def test_joint_torque_requires_source_timing_and_named_limits(tmp_path):
    model=tmp_path/'model.xml'
    model.write_text('<mujoco><worldbody><body><joint name="hinge" axis="0 1 0"/><geom type="sphere" pos="1 0 0" size=".05" mass="1"/></body></worldbody></mujoco>')
    traj=tmp_path/'joints.npz'
    t=np.arange(6)
    np.savez(traj,qpos=np.zeros((6,1)),source_pts=t,source_time_base=[1,10])
    settings=dict(model=str(model),trajectory=str(traj),limits_nm={'hinge':2.})
    timing=dict(pts=t,time_base=[1,10],seconds=t/10)
    check=dynamics.robot_check(settings,timing,[0,0,-10],[])
    assert check['joints']['hinge']['intervals']==[[1,4]]
    with pytest.raises(ValueError,match='timestamps'):
        dynamics.robot_check(settings,dict(timing,pts=t+1),[0,0,-10],[])


def test_fast_export_and_actual_motion_binding(tmp_path,monkeypatch):
    import trimesh
    from obj_retarget.video_task import delivery,session
    from obj_retarget.video_task.contract import bound
    n=5
    source=tmp_path/'video'; source.write_bytes(b'synthetic')
    scene=tmp_path/'scene.json'
    write(scene,dict(objects=[],coordinates=dict(up_axis=[0,0,1], world_frame='episode_source_world')))
    asset=tmp_path/'asset.obj';trimesh.creation.box(extents=[.2,.3,.4]).export(asset)
    states=tmp_path/'states.json';write(states,dict(unsupported_holds=[[0,n-1]]))
    s=dict(hands={side:[dict(start=0,end=n-1,state='hold' if side=='left' else 'free')] for side in dynamics.SIDES},
           object_states=bound(states))
    h=dict(video=bound(source),asset=dict(mesh=str(asset)),source_review=s,scene=bound(scene),frames=dict(frame_count=n),registration={})
    path=tmp_path/'motion.npz'; rig=tmp_path/'obj.npz'
    P=np.repeat(np.eye(4)[None],n,0);P[:,2,3]=1
    np.savez(rig,scale=1.,frame_ids=np.arange(n),camera_to_world=np.repeat(np.eye(4)[None],n,0),poses_camera=P)
    np.savez(path,global_scale=1.,frame_ids=np.arange(n),joints_camera=np.zeros((n,55,3)))
    definition=tmp_path/'definition.json';write(definition,{})
    monkeypatch.setattr(session,'result',lambda root,stage:dict(motion=str(rig),definition=str(definition)))
    monkeypatch.setattr(delivery,'timeline',lambda path:dict(pts=np.arange(n),time_base=[1,30],fps=30.))
    fit=dict(run=str(tmp_path),motion=str(path))
    media=delivery.render(tmp_path,h,fit,tmp_path/'export',dict(fast_dynamics_mode=True))
    manifest=read(media['manifest'])
    assert not manifest['visual_acceptance'] and manifest['videos']=={}
    assert set(manifest['exports'])>={'human','object','contact_semantics','dynamics'}
    assert read(manifest['exports']['dynamics']['path'])['unknown']==[[0,4]]
    with np.load(manifest['exports']['contact_semantics']['path']) as z:
        assert (z['left_hands']=='hold').all() and (z['right_hands']=='free').all()
    support=tmp_path/'support.json'
    write(support,dict(supported_holds=[[0,1]],static_intervals=[[2,3]]))
    h['source_review']=dict(s,object_states=bound(support))
    replay=delivery.render(tmp_path,h,fit,tmp_path/'partial_support',dict(fast_dynamics_mode=True))
    status=read(replay['dynamics'])
    assert status['wrench_status']=='unassessed'
    assert status['reviewed_supported']==[[0,1]] and status['unknown']==status['support_unknown']==[[2,4]]
    np.savez(tmp_path/'different.npz',scale=1.,frame_ids=np.arange(n),camera_to_world=P,poses_camera=P)
    write(tmp_path/'summary.json',dict(clip=dict(sources=dict(object_motion=str(tmp_path/'different.npz')))))
    with pytest.raises(ValueError,match='same object'):
        delivery.render(tmp_path,h,fit,tmp_path/'changed',dict(fast_dynamics_mode=True))


def test_landmark_plugin_validates_provenance_units_and_anatomy(tmp_path):
    from obj_retarget.adapters.perception import load_prediction
    from obj_retarget.video_task.contract import bound
    src=tmp_path/'video';src.write_bytes(b'video')
    out=tmp_path/'landmarks.npz';manifest=tmp_path/'binding.json'
    clip=SimpleNamespace(n=2,video=src,frame_size=(80,60),size=(40,30),scale=1.)
    points=np.array([[[20.,30.]],[[22.,32.]]])
    np.savez(out,points=points,confidence=np.ones((2,1)),frame_ids=np.arange(2),names=['heel'],sigma=2.)
    m=dict(schema='rigid-interaction-perception/v1',provider='synthetic',artifact=bound(out),video_sha256=bound(src)['sha256'],
           kind='landmarks_2d',space='source_pixels',image_size=[80,60],joint_map={'heel':'left_heel'})
    write(manifest,m)
    v=load_prediction(manifest,clip)
    np.testing.assert_allclose(v['points'],points*.5)
    assert (v['sigma']==1.).all() and v['mapped']==1
    write(manifest,dict(m,video_sha256='different'))
    with pytest.raises(ValueError,match='another source'):
        load_prediction(manifest,clip)


def test_replay_and_plugin_transitively_bound():
    from obj_retarget.code_closure import files
    assert {'dynamics.py','object_environment.py'} <= {p.name for p in files('obj_retarget.video_task.delivery:render')}
    assert 'perception.py' in {p.name for p in files('obj_retarget.humanfit.pipeline:run')}

def test_optional_gemini_worker_uses_its_own_session_and_reports_usage(tmp_path):
    import json
    from obj_retarget.pipeline import agents
    config=agents.model('T2',{'T2':dict(backend='agy',model='vision',effort='high')})
    fresh=agents.command('T2','/project','/tmp/result','read task',config=config)
    resumed=agents.command('T2','/project','/tmp/result','continue',thread='mine',config=config)
    assert '--new-project' in fresh and resumed[-2:]==['--conversation','mine']
    assert '--disable-slash-commands' in fresh and '--settings' not in fresh
    path=tmp_path/'events.jsonl'
    path.write_text(json.dumps(dict(event='result',conversation_id='mine',result=dict(status='SUCCESS',response='done',
                    usage=dict(input_tokens=5,cache_read_tokens=11,output_tokens=2,thinking_tokens=4))))+'\n')
    assert agents.outcome(path,'agy')==('mine','completed',None)
    spent=agents.usage(path,'agy')
    assert spent['input']==16 and spent['output']==6
