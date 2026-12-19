import copy
from pathlib import Path
import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from obj_retarget.batch_environment import session
from obj_retarget.batch_environment.data import Clip, frame_index
from obj_retarget.batch_environment.geometry import project, unproject, ray_plane, fit_plane, consensus, line_errors
from obj_retarget.batch_environment.fitting import PlaneContext, PlaneCorrection
from obj_retarget.batch_environment.registration import solve_camera
from obj_retarget.batch_environment.rendering import camera_plan, composite, encode
from obj_retarget.batch_environment.delivery import source_scene, review_coverage
from obj_retarget.workflow.io import write, read
from obj_retarget.scene import validate_scene, quaternion_matrix


@pytest.fixture
def prepared(tmp_path):
    rows=[]
    for i,(w,h) in enumerate(((160,120),(320,180),(160,120))):
        folder=tmp_path/f'clip{i}'; folder.mkdir(); video=folder/'video.mp4'
        writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),10,(w,h))
        for f in range(3): writer.write(np.full((h,w,3),70+i*20+f,np.uint8))
        writer.release(); dh,dw=60,80
        K=np.array([[70.,0,dw/2],[0,70.,dh/2],[0,0,1.]])
        C=np.tile(np.eye(4),(3,1,1)); C[:,0,3]=i*.3
        scale=i+1.; raw=C.copy(); raw[:,:3,3]/=scale
        np.savez(folder/'cameras.npz',K=np.tile(K,(3,1,1)),c2w=raw,frame_ids=np.arange(3))
        np.savez(folder/'obs.npz',depth=np.full((3,dh,dw),4./scale),conf=np.ones((3,dh,dw)),
                 people=np.zeros((3,dh,dw),np.uint8),masks=np.zeros((3,dh,dw),np.uint8),frame_ids=np.arange(3))
        rows.append(dict(id=f'c{i}',video=str(video),cameras=str(folder/'cameras.npz'),observations=str(folder/'obs.npz'),
                         camera_size=[dw,dh],registration=dict(source_to_task_scale=scale,source_to_task_rigid=np.eye(4).tolist())))
    path=tmp_path/'input.json'; write(path,dict(schema='batch-environment/v1',scene_group='synthetic_room',reference='c0',fit_videos=['c0','c1'],videos=rows))
    root=tmp_path/'session'; session.init(root,path)
    o=session.run(root,dict(id='sources',kind='overview'))
    survey=session.record(root,dict(kind='survey',actually_viewed=True,reviewer='synthetic-test',boards=o['boards'],
                                    answers=dict(same_physical_scene=True,required_surfaces=['surface'])))['reading']
    region=dict(video='c0',frame=0,surface='surface',polygon=[[30,30],[130,30],[130,100],[30,100]],purpose='both')
    rd=session.record(root,dict(kind='regions',actually_viewed=True,reviewer='synthetic-test',boards=o['boards'],
                               answers=dict(regions=[region])))['reading']
    request=dict(id='fit',kind='fit',survey=survey,readings=[rd],surfaces=[dict(name='surface',role='obstacle',thickness=.02)],up_axis=[0,-1,0],max_evaluations=80,
                 person_support=None)
    return root,request,o


def test_geometry_units_and_inverse():
    K=np.array([[600.,0,320],[0,600,240],[0,0,1.]])
    C=np.eye(4); C[:3,:3]=Rotation.from_euler('y',15,degrees=True).as_matrix(); C[:3,3]=[1,2,3]
    uv=np.array([[100,200],[500,300.]])
    p=unproject(uv,np.array([2.,3.]),K,C,scale=2.3)
    assert np.allclose(project(p,K,C),uv)
    plane=np.r_[C[:3,2],-C[:3,2]@(C[:3,3]+C[:3,2]*4)]
    q=ray_plane(uv,K,C,plane); assert np.allclose(q@plane[:3]+plane[3],0)
    with pytest.raises(ValueError): ray_plane(uv,K,C,-np.r_[C[:3,2],-C[:3,2]@(C[:3,3]-C[:3,2]*4)])


def test_sparse_frame_ids_and_resolution(prepared):
    root,_,_=prepared; row=session.manifest(root)['videos'][1]; clip=Clip(row)
    K,C=clip.camera(0); assert K[0,0]==280 and K[1,1]==210
    assert C[0,3]==pytest.approx(.3)
    points=clip.sample(0,[[40,20],[270,20],[270,160],[40,160]])
    assert np.allclose(points[:,2],4)
    assert frame_index([0,9,25],25)==2
    with pytest.raises(ValueError): frame_index([0,9,25],2)
    with pytest.raises(ValueError): frame_index([9,9],9)
    clip.close()


def test_plane_consensus_does_not_pool_depth_bias():
    rng=np.random.default_rng(3); p=np.c_[rng.uniform(-1,1,(500,2)),np.full(500,3.)]
    p[:5,2]+=2
    pl=fit_plane(p,[0,0,0]); assert abs(abs(pl[2])-1)<1e-4
    planes=[[-0.,0,-1,3],[0,0,-1,4],[0,0,-1,5]]
    fit=consensus(planes,[[-2,0,3],[0,0,4],[2,0,5]],planes[0])
    assert np.allclose(fit,[0,0,-1,4])
    with pytest.raises(ValueError): fit_plane(np.c_[np.arange(40),np.zeros((40,2))],[0,0,0])


def test_fit_cache_and_heldout(prepared):
    root,request,_=prepared; value=session.run(root,request)
    scene=read(value['scene']); validate_scene(scene); report=read(value['report'])
    assert report['held_out_videos']==['c2'] and report['missing_videos']==[]
    assert max(x['p95_model'] for x in report['depth_metrics'])<1e-5
    assert scene['review']['status']=='needs_scene_review'
    assert session.run(root,request)['cached']
    changed=dict(request,pixel_tolerance=3)
    with pytest.raises(ValueError,match='different inputs'): session.run(root,changed)
    Path(value['scene']).write_text('{}')
    with pytest.raises(ValueError,match='output changed'): session.result(root,'fit')


def test_fit_explicit_frame_selection(prepared):
    root,request,_=prepared
    request=dict(request,sample_frames={'c0':[0,1],'c1':[0,1],'c2':[0,1]})
    value=session.run(root,request)
    report=read(value['report'])
    assert report['missing_videos']==[]
    for i,invalid in enumerate(([9],[],[0,0],[0.5])):
        bad=dict(request,id=f'invalid_frames_{i}',sample_frames={'c0':invalid})
        with pytest.raises(ValueError,match='sample_frames'):
            session.run(root,bad)


def test_review_tamper_and_false_viewing(prepared):
    root,_,o=prepared
    answer=dict(kind='regions',actually_viewed=False,reviewer='test',boards=o['boards'],answers=dict(regions=[]))
    with pytest.raises(ValueError,match='Actual viewing'): session.record(root,answer)
    answer['actually_viewed']=True
    key=session.record(root,answer)['reading']; assert session.record(root,answer)['reading']==key
    b=read(o['boards'][0]); Path(b['members'][0]['path']).write_bytes(b'changed')
    with pytest.raises(ValueError,match='member changed'): session.reading(root,key)


def test_camera_solver_heldout_and_focal():
    rng=np.random.default_rng(7); points=rng.uniform([-1,-.7,3],[1,.7,6],(200,3))
    K=np.array([[520.,0,320],[0,520,240],[0,0,1.]])
    C=np.eye(4); C[:3,3]=[.2,.1,.05]; uv=project(points,K,C)
    solution=solve_camera(points,uv,K)
    assert solution['heldout_p95_px']<1e-3
    assert not set(solution['train_ids'])&set(solution['test_ids'])
    initial=K.copy(); initial[0,0]*=1.1; initial[1,1]*=1.1
    solution=solve_camera(points,uv,initial,refine_focal=True)
    assert solution['K'][0,0]==pytest.approx(520,abs=.05)
    with pytest.raises(ValueError): solve_camera(points[:8],uv[:8],K)


def test_export_source_gauge_and_no_false_acceptance(prepared):
    root,request,o=prepared; value=session.run(root,request); fit=session.result(root,'fit'); scene=read(value['scene'])
    reg=dict(source_to_task_scale=2.5,source_to_task_rigid=np.eye(4).tolist())
    reg['source_to_task_rigid'][0][3]=1.2
    local=source_scene(scene,reg)
    assert np.allclose(np.array(local['objects'][0]['position'])*2.5+[1.2,0,0],scene['objects'][0]['position'])
    assert np.allclose(np.array(local['objects'][0]['geometry']['half_size'])*2.5,scene['objects'][0]['geometry']['half_size'])
    cov=review_coverage(root,fit,scene,[]); assert not cov['accepted'] and len(cov['missing_frames'])==9
    with pytest.raises(ValueError,match='incomplete'): session.run(root,dict(id='bad_export',kind='export',fit_stage='fit'))
    delivery=session.run(root,dict(id='draft',kind='export',fit_stage='fit',draft=True))
    assert delivery['status']=='draft'
    assert session.status(root)['next'].startswith('draft:')


def test_render_plan_uses_exact_endpoints(prepared):
    root,_,_=prepared; clip=Clip(session.manifest(root)['videos'][0])
    clip.ids=np.arange(9); clip.K=np.tile(clip.K[0],(9,1,1)); clip.C=np.tile(clip.C[0],(9,1,1))
    points=np.array([[-1,-1,4],[1,1,4.]])
    plan=camera_plan(clip,list(range(9)),points,.75)
    assert plan['anchors']==[0,4,8] and plan['maximum_sample_error_px']==0
    assert len(camera_plan(clip,list(range(9)),points,0)['anchors'])==9
    clip.C[2,0,3]=1
    assert 2 in camera_plan(clip,list(range(9)),points,.75)['anchors']


def test_overlay_preserves_dynamic_foreground():
    src=np.full((8,8,3),70,np.uint8); rgba=np.full((8,8,4),255,np.uint8); mask=np.zeros((8,8),np.uint8); mask[:4]=1
    overlay,pure=composite(src,rgba,mask)
    assert np.array_equal(overlay[:4],src[:4]) and np.any(overlay[4:]!=src[4:]) and pure.shape==src.shape


def test_bounded_plane_correction_interface():
    initial={'p':np.array([0,0,-1,3.])}; ctx=PlaneContext(initial,2.,{})
    c=PlaneCorrection(); ctx.bind(c.controls(ctx,{})); state=ctx.evaluate([0,0,1])
    assert state['planes']['p'][3]==pytest.approx(3.16)
    assert ctx.audit(state)['finite'] and np.isfinite(ctx.penalty(state)).all()
    obs=dict(rows=[dict(surface='p',points=np.array([[0,0,3.]]),view_count=1)],edges=[],depth_tolerance=.1,pixel_tolerance=2)
    assert len(c.residual(state,obs))==1


def test_video_encoder_counts_frames(tmp_path):
    import shutil
    if not shutil.which('ffmpeg'): pytest.skip('ffmpeg is not installed')
    frames=[np.full((24,32,3),i*25,np.uint8) for i in range(5)]
    assert encode(tmp_path/'clip.mp4',iter(frames),10,(32,24))==5


def test_junction_pixels_and_parallel_failure():
    from obj_retarget.batch_environment.geometry import junction_errors
    K=np.array([[100.,0,50],[0,100,50],[0,0,1.]])
    uv=np.array([[50.,40],[50,60]])
    a=np.array([0.,0,-1,4]); b=np.array([1.,0,0,0])
    assert np.allclose(junction_errors(uv,K,np.eye(4),a,b),0)
    b[3]=-.4
    assert np.allclose(junction_errors(uv,K,np.eye(4),a,b).reshape(-1,2)[:,0],10)
    with pytest.raises(ValueError,match='parallel'): junction_errors(uv,K,np.eye(4),a,a)


def test_board_metadata_cannot_rebind_review(prepared):
    root,request,o=prepared
    r=read(root/'readings'/f"{request['survey']}.json"); b=read(r['boards'][0])
    b['context']={'scene':'a-different-scene'}; write(r['boards'][0],b)
    with pytest.raises(ValueError,match='metadata changed'): session.reading(root,request['survey'])


def test_scan_without_inference(prepared,tmp_path):
    from obj_retarget.batch_environment.preparation import scan
    root,_,_=prepared; directory=Path(session.manifest(root)['videos'][0]['video']).parent
    value=scan(directory,tmp_path/'scan')
    data=read(value['inventory']); assert len(data['videos'])==1
    assert data['videos'][0]['frames']==3 and len(data['boards'])==1
    assert read(value['prepare_template'])['videos'][0]['moving_object_prompt']==''


def test_fake_renderer_review_and_accepted_export(prepared,monkeypatch):
    """Protocol integration only: simulated RGBA is not a real visual-quality test."""
    import obj_retarget.workflow.blender_mcp_render as backend
    class FakeRenderer:
        def __init__(self,*args,**kwargs): Path(kwargs['output']).mkdir()
        def batch(self,jobs,**kwargs):
            for j in jobs:
                w,h=j['size']; rgba=np.zeros((h,w,4),np.uint8); rgba[10:-10,10:-10]=[80,120,180,180]
                cv2.imwrite(j['path'],rgba)
        def close(self): pass
    monkeypatch.setattr(backend,'BlenderMCPRenderer',FakeRenderer)
    root,request,_=prepared; f=session.run(root,request)
    r=session.run(root,dict(id='render',kind='render',fit_stage='fit'))
    assert r['native_renders']==9
    answer=dict(kind='review',actually_viewed=True,reviewer='synthetic-test',boards=r['boards'],answers=dict(checks={'surface':'pass'},notes='Synthetic protocol test'))
    key=session.record(root,answer)['reading']
    delivered=session.run(root,dict(id='accepted',kind='export',fit_stage='fit',render_stage='render',reviews=[key]))
    assert delivered['status']=='accepted_sampled_visual_review'
    assert session.status(root)['next'].startswith('complete:')
    definition=read(delivered['definition']); assert len(definition['episodes'])==3
    validate_scene(read(definition['scene']),require_review=True)


def test_failed_render_reuses_completed_native_batches(prepared,monkeypatch):
    import obj_retarget.workflow.blender_mcp_render as backend
    import obj_retarget.batch_environment.rendering as module
    calls=[]
    class FakeRenderer:
        def __init__(self,*args,**kwargs): Path(kwargs['output']).mkdir()
        def batch(self,jobs,**kwargs):
            calls.extend(j['path'] for j in jobs)
            for j in jobs:
                w,h=j['size']; cv2.imwrite(j['path'],np.full((h,w,4),80,np.uint8))
        def close(self): pass
    monkeypatch.setattr(backend,'BlenderMCPRenderer',FakeRenderer)
    root,request,_=prepared; session.run(root,request)
    original=module.composite
    monkeypatch.setattr(module,'composite',lambda *a,**kw: (_ for _ in ()).throw(RuntimeError('interrupted after native render')))
    req=dict(id='resume_render',kind='render',fit_stage='fit')
    with pytest.raises(RuntimeError,match='interrupted'): session.run(root,req)
    assert len(calls)==9
    monkeypatch.setattr(module,'composite',original)
    done=session.run(root,req)
    assert done['reused_renders']==9 and done['native_renders']==0 and len(calls)==9


def test_task_extension_uses_existing_solver(prepared,tmp_path):
    from obj_retarget.corrections import load_plugin
    path=tmp_path/'task_plugin.py'
    path.write_text('from obj_retarget.batch_environment.fitting import PlaneCorrection\nclass TaskCorrection(PlaneCorrection):\n    pass\n')
    plugin,provenance=load_plugin({'path':str(path),'class':'TaskCorrection'})
    assert isinstance(plugin,PlaneCorrection) and provenance['sha256']==session.sha(path)


def test_shared_delivery_adapter_retains_support_obstacle_and_table_legs(prepared):
    from obj_retarget.workflow.scene import canonical_scene
    root,request,_=prepared; value=session.run(root,request); scene=read(value['scene'])
    obj=scene['objects'][0]; obj['kind']='table'; obj['role']='support_obstacle'
    obj['quaternion_wxyz']=[1,0,0,0]; obj['position']=[0,0,0]
    obj['geometry']=dict(half_size=[.5,.4,.02],top_z=.8,leg_half_width=.02,leg_edge_inset=.05)
    scene['coordinates']['up_axis']=[0,0,1]; validate_scene(scene)
    mapped=canonical_scene(scene,world_frame='shared_task_world')
    assert len(mapped['obstacles'])==5 and len(mapped['support_boxes'])==5
    assert mapped['surfaces'][obj['name']]['point_world']==[0,0,.8]


def test_fit_says_where_the_person_stands():
    from obj_retarget.batch_environment.fitting import person_support
    surfaces = [dict(name='table', role='support', goal_support=True), dict(name='floor', role='support'), dict(name='wall', role='obstacle')]
    with pytest.raises(ValueError, match='Say where the person stands'):
        person_support({}, surfaces)
    assert person_support(dict(person_support=None), surfaces) is None
    assert person_support(dict(person_support='floor'), surfaces) == 'floor'
    for name in ('wall', 'ceiling'):
        with pytest.raises(ValueError, match='support surfaces'):
            person_support(dict(person_support=name), surfaces)


def test_canonical_ground_is_where_the_person_stands():
    """The ground the body fit stands the person on is person_support's, not the goal support's: an object on a table
    with the floor out of view has none. Older scenes (no person_support) keep the goal support. Every support is a
    surface, and the scene carries its up direction into each video."""
    from obj_retarget.workflow.scene import canonical_scene
    from obj_retarget.workflow.shared_environment import instance
    box = lambda name, z: dict(name=name, role='support', kind='box', position=[0, 0, z], quaternion_wxyz=[1, 0, 0, 0],
                               geometry=dict(half_size=[1, 1, .01]), friction=[.8, .005, .0001],
                               provenance=dict(evidence=[dict(frame_id=0, observation='seen', visibility='observed')], assumptions=[]))
    scene = dict(schema_version='task-scene/v1', coordinates=dict(world_frame='w', units='uncalibrated', meters_per_unit=None,
                 scale_status='unknown', calibration='none', up_axis=[0, 0, 1]), objects=[box('table', .8)], goal_support='table',
                 review=dict(status='needs_scene_review'))
    validate_scene(dict(scene, person_support=None))
    with pytest.raises(ValueError, match='person_support'):
        validate_scene(dict(scene, person_support='floor'))
    legacy = canonical_scene(scene, world_frame='w')
    assert legacy['ground']['name'] == 'table' and legacy['person_support'] == 'table'
    alone = canonical_scene(dict(scene, person_support=None), world_frame='w')
    assert alone['ground'] is None and alone['goal_support'] == 'table' and np.allclose(alone['up_world'], [0, 0, 1])
    assert np.isclose(alone['surfaces']['table']['point_world'][2], .81) and alone['support_boxes'][0]['name'] == 'table'
    both = canonical_scene(dict(scene, objects=[box('table', .8), box('floor', -.01)], person_support='floor'), world_frame='w')
    assert both['ground']['name'] == 'floor' and set(both['surfaces']) == {'table', 'floor'}
    turn = np.eye(4); turn[:3, :3] = Rotation.from_euler('x', 90, degrees=True).as_matrix()
    local = instance(alone, dict(source_to_task_scale=2., source_to_task_rigid=turn.tolist()))
    assert np.allclose(local['up_world'], turn[:3, :3].T @ [0, 0, 1]) and local['ground'] is None



def test_a_plane_prior_leans_the_surface_toward_what_other_evidence_says():
    """A floor the depth tilts 6 deg: a prior from other evidence (an object's rests, a rectangle on it, the feet) in a
    video's camera leans it back within its bound; without an evidence note it is refused."""
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation
    from obj_retarget.batch_environment.fitting import angle, plane_priors
    from obj_retarget.corrections import solve
    initial = {'floor': np.array([0., 0., -1., 3.])}
    truth = Rotation.from_euler('x', 6, degrees=True).apply([0., 0., -1.])
    C = np.eye(4); C[:3, :3] = Rotation.from_euler('y', 20, degrees=True).as_matrix()     # the video's camera in the world
    clips = {'v': SimpleNamespace(camera=lambda f: (np.eye(3), C))}
    request = dict(plane_priors=[dict(surface='floor', video='v', frame=3, up_camera=(C[:3, :3].T @ truth).tolist(),
                                      sigma_deg=1.5, evidence='rests.json')])
    ctx = PlaneContext(initial, 2., {}); ctx.priors = plane_priors(request, clips, ['floor'])
    assert angle(ctx.priors[0]['normal'], truth) < 1e-6
    rng = np.random.default_rng(0)                  # depth samples of the biased plane: they place it, the prior turns it
    biased = np.c_[rng.uniform(-1, 1, (300, 2)), np.full(300, 3.)]
    obs = dict(rows=[dict(surface='floor', points=biased, view_count=1)], edges=[], junctions=[], depth_tolerance=.1,
               pixel_tolerance=2, priors=ctx.priors)
    solved = solve(ctx, PlaneCorrection(), obs, max_evaluations=400, keep=1)
    best = (solved['candidates'] or [solved['baseline']])[0]['state']['planes']['floor']
    assert angle(best[:3], truth) < 1.5 and angle(best[:3], initial['floor'][:3]) > 4.
    with pytest.raises(ValueError, match='evidence'):
        plane_priors(dict(plane_priors=[dict(request['plane_priors'][0], evidence='')]), clips, ['floor'])
