"""The independent route must preserve actual visual direction decisions."""
import copy
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from obj_retarget.object_refinement import visual as v
from obj_retarget.workflow.io import read,write


@pytest.fixture
def setup(tmp_path,monkeypatch):
    z=dict(poses_camera=np.tile(np.eye(4),(12,1,1)),camera_to_world=np.tile(np.eye(4),(12,1,1)),
           frame_ids=np.arange(12),scale=np.array(1.),intrinsics=np.tile(np.eye(3),(12,1,1)),fps=np.array(30.))
    z['poses_camera'][:,2,3]=2.;z['poses_world']=z['camera_to_world']@z['poses_camera']
    source=tmp_path/'source.npz';np.savez(source,**z)
    states=tmp_path/'states.json';write(states,dict(static_intervals=[[0,3]],cuts=[]))
    from obj_retarget.object_refinement import polish
    monkeypatch.setattr(polish,'publish',lambda root,z,pc,motion,answers,affected: dict(poses_camera=pc,poses_world=z['camera_to_world']@pc,affected=affected))
    paths=dict(motion=str(source),states=str(states))
    monkeypatch.setattr(v,'inputs',lambda root: (dict(identity='test'),paths))
    folder=tmp_path/'visual'/'one';folder.mkdir(parents=True)
    im=folder/'image.jpg';im.write_bytes(b'Synthetic evidence only')
    pose=z['poses_camera'][2].copy();pose[0,3]=.1
    bp=folder/'bundle.json'
    write(bp,dict(schema='object-visual-candidates/v1',session_identity='test',parent=str(source),parent_sha256=v.sha(source),
        range=[0,11],members=[dict(path=str(im),sha256=v.sha(im))],
        frames={'2':dict(candidates=dict(move=dict(pose_camera=pose.tolist())))}))
    answer=dict(bundle=str(bp),bundle_sha256=v.sha(bp),actually_viewed=True,reviewer='synthetic-test',
                viewed_images=[str(im)],decisions=[dict(frame=2,choice='move',reason='Synthetic displacement')],bridge=True)
    return tmp_path,z,answer,states


def test_apply_preserves_static_world_pose_and_frozen_inputs(setup):
    root,z,a,_=setup;result=v.apply(root,dict(answers=[a]))
    assert np.allclose(result['poses_world'][:4,0,3],.1)
    assert np.array_equal(result['poses_camera'][-2:],z['poses_camera'][-2:])



def test_inner_window_boundary_keeps_its_parent_pose(setup):
    root,z,a,_=setup
    b=read(a['bundle']);b['range']=[0,8];moved=z['poses_camera'][8].copy();moved[0,3]=.1
    b['frames']['8']=dict(candidates=dict(current=dict(pose_camera=z['poses_camera'][8].tolist()),move=dict(pose_camera=moved.tolist())))
    write(a['bundle'],b);a['bundle_sha256']=v.sha(a['bundle'])
    a['decisions'].append(dict(frame=8,choice='current',reason='Synthetic boundary check, kept'))
    result=v.apply(root,dict(answers=[a]))
    assert np.allclose(result['poses_world'][:4,0,3],.1) and np.array_equal(result['poses_camera'][8:],z['poses_camera'][8:])
    a['decisions'][-1]['choice']='move'
    with pytest.raises(ValueError,match='fixed window boundary'):v.apply(root,dict(answers=[a]))


@pytest.mark.parametrize('damage',['image','bundle','unviewed','missing','undisplayed','parent','cross_session'])
def test_selection_rejects_missing_or_stale_visual_evidence(setup,damage):
    root,z,a,_=setup;a=copy.deepcopy(a)
    if damage=='image':Path(a['viewed_images'][0]).write_bytes(b'changed')
    if damage=='bundle':Path(a['bundle']).write_text('{}')
    if damage=='unviewed':a['actually_viewed']=False
    if damage=='missing':a['viewed_images']=[]
    if damage=='undisplayed':a['decisions'][0]['choice']='invented'
    if damage=='parent':np.savez(root/'source.npz',**dict(z,scale=2.))
    if damage=='cross_session':root=root/'other'
    with pytest.raises(ValueError):v.selection(root,a)


def test_current_only_review_preserves_motion_and_changes_invalidate_selection(setup):
    root,z,a,_=setup;a['bridge']=False
    b=read(a['bundle']);b['frames']['2']['candidates']['move']['pose_camera']=z['poses_camera'][2].tolist()
    write(a['bundle'],b);a['bundle_sha256']=v.sha(a['bundle'])
    result=v.apply(root,dict(answers=[a]));assert np.array_equal(result['poses_camera'],z['poses_camera'])



def test_bridge_does_not_cross_cut_and_overlapping_requests_fail(setup):
    root,z,a,states=setup
    with pytest.raises(ValueError,match='Overlapping'):v.apply(root,dict(answers=[a,a]))
    write(states,dict(static_intervals=[],cuts=[6]))
    with pytest.raises(ValueError,match='cuts'):v.apply(root,dict(answers=[a]))


def test_composed_candidates_reuse_camera_and_object_controls():
    r=dict(variants=[dict(id='x',steps=[dict(axis=2,degrees=30,rotation_frame='object'),dict(dx=4)])])
    rows=v.variants(r);assert rows[0]['id']=='current'
    p=np.eye(4);p[:3,:3]=Rotation.from_euler('x',30,degrees=True).as_matrix();p[2,3]=2.
    k=np.diag([100.,100.,1.]);q=p.copy()
    for step in rows[1]['steps']:q=v.delta_pose(q,k,**step)
    assert np.allclose(q[:3,:3],p[:3,:3]@Rotation.from_euler('z',30,degrees=True).as_matrix())
    assert q[0,3]==pytest.approx(.08)
    with pytest.raises(ValueError):v.variants(dict(variants=[dict(id='x',steps=[dict(scale=2)])]))


def test_independent_original_solve_runs_without_visual_selection(monkeypatch):
    from obj_retarget.video_task.operations import run,OPDEPS
    from obj_retarget.object_refinement import session
    assert 'object_candidates' in OPDEPS and 'object_apply' in OPDEPS
    monkeypatch.setattr(session,'solve',lambda root,options: dict(root=root,options=options))
    assert run(None,'object_solve',dict(session='original'),Path('/unused'),dict(runtime='unused'))==dict(root='original',options={},held_points=None,held_points_adopted_in=None)


def test_object_solve_takes_held_points_when_asked_or_adopted(monkeypatch, tmp_path):
    """No held points before the agent adopted a whole-clip held solve; named ones (null = none) always win; once it
    did, later solves and composes keep them and say which adopted run chose them. Adopted refinements (operations,
    interval solves, composes) never change the choice, with or without held points of their own; an adopted
    whole-clip solve without them ends it, from the seed or from a parent motion."""
    import json
    from obj_retarget.video_task import operations
    from obj_retarget.object_refinement import session
    monkeypatch.setattr(session, 'solve', lambda root, options: dict(root=root, options=dict(options)))
    s = tmp_path / 's'; (s / 'runs').mkdir(parents=True)
    solve = lambda **o: operations.run(tmp_path, 'object_solve', dict(session=str(s), **o), Path('/unused'), dict(runtime='unused'))
    got = solve()
    assert got['options'] == {} and got['held_points'] is None              # nothing adopted yet: no default
    got = solve(held_points='/h.npz')
    assert got['options'] == dict(held_points='/h.npz') and got['held_points'] == '/h.npz'
    assert solve(held_points=None)['options'] == {}
    events = []

    def adopt(name, request, t):
        (s / 'runs' / name).mkdir(exist_ok=True); (s / 'runs' / name / 'request.json').write_text(json.dumps(request))
        events.append(dict(kind='select', time=t, run=str(s / 'runs' / name), request=dict(decision='adopt')))
        (s / 'work.json').write_text(json.dumps(dict(events=events)))

    adopt('local', dict(motion='/m.npz', intervals=[[10, 40]], held_points='/h.npz'), .5)
    assert solve()['held_points'] is None                                   # held points for some frames only
    adopt('held', dict(held_points='/h.npz'), 1.)                            # the step-3 comparison chose the held solve
    got = solve()
    assert got['held_points'] == '/h.npz' and got['held_points_adopted_in'] == 'held'
    assert solve(held_points=None)['options'] == {}                         # the agent can still say none
    adopt('polish', dict(operation='visual_post_polish', motion=str(s / 'runs' / 'held' / 'object_motion.npz')), 2.)
    adopt('window', dict(motion='/m.npz', intervals=[[0, 9]]), 3.)          # refinements keep the choice
    assert solve()['held_points'] == '/h.npz'
    from obj_retarget.object_refinement import compose as C
    monkeypatch.setattr(C, 'compose', lambda root, options: dict(options=dict(options)))
    got = operations.run(tmp_path, 'object_compose', dict(session=str(s), run='r'), Path('/unused'), dict(runtime='unused'))
    assert got['options']['held_points'] == '/h.npz' and got['held_points_adopted_in'] == 'held'
    adopt('again', dict(motion='/m.npz'), 4.)                               # a whole-clip solve from a parent, none
    assert solve()['held_points'] is None


def test_a_repeated_solve_request_does_not_return_a_solve_made_with_other_held_points(monkeypatch, tmp_path):
    """The held points a solve takes without naming any are an input: once the adoption changes, the same request is
    upstream-changed instead of a cache hit with the old held points."""
    import json
    from obj_retarget.video_task import operations as O
    from obj_retarget.video_task import resources
    monkeypatch.setattr(O, 'load', lambda root: dict(stages=dict(semantics=dict(id='sem'))))
    monkeypatch.setattr(O, 'result', lambda root, stage: {})
    monkeypatch.setattr(resources, 'pinned_environment', lambda: None)
    monkeypatch.setattr(O, 'child_handoff', lambda root, path: dict(runtime='unused'))
    monkeypatch.setattr(O, 'run', lambda root, op, options, out, h: dict(options=options))
    s = tmp_path / 's'; (s / 'runs' / 'held').mkdir(parents=True)
    held = tmp_path / 'held.npz'; held.write_bytes(b'held')
    request = dict(id='solve_v001', op='object_solve', options=dict(session=str(s)))
    O.execute(tmp_path, request)
    assert O.execute(tmp_path, request)['cache_hit']
    (s / 'runs' / 'held' / 'request.json').write_text(json.dumps(dict(held_points=str(held))))
    (s / 'work.json').write_text(json.dumps(dict(events=[dict(kind='select', time=1., run=str(s / 'runs' / 'held'),
                                                              request=dict(decision='adopt'))])))
    with pytest.raises(ValueError, match='Upstream changed'):
        O.execute(tmp_path, request)
    request2 = dict(request, id='solve_v002')
    O.execute(tmp_path, request2)
    assert O.execute(tmp_path, request2)['cache_hit']
    held.write_bytes(b'other held points')                                    # the adopted file itself changed
    with pytest.raises(ValueError, match='Upstream changed'):
        O.execute(tmp_path, request2)


def test_empty_held_points_are_no_held_evidence(tmp_path):
    import trimesh
    from obj_retarget.object_refinement.session import held_points
    np.savez(tmp_path / 'held.npz', frame=np.zeros(0, np.int64), point_world=np.zeros(0), gap=np.zeros(0),
             sigma=np.zeros(0), weight=np.zeros(0))                          # what the body-only writer leaves
    assert held_points(tmp_path / 'held.npz', trimesh.creation.box(), 1., 10) is None


def test_visual_polish_requires_original_completed_run(tmp_path):
    with pytest.raises(ValueError,match='original solve first'):v.candidates(tmp_path,dict(range=[0,5],frames=[2]))
    with pytest.raises(ValueError,match='Unknown pose hypothesis'):
        v.variants(dict(variants=[dict(id='refit',steps=[],fit_features=True)]))


def test_sparse_rotation_edits_keep_tracker_translation_detail(setup):
    root,z,a,states=setup;write(states,dict(static_intervals=[],cuts=[]))
    z['poses_camera'][:,1,3]=np.sin(np.arange(12))*.01
    z['poses_world']=z['camera_to_world']@z['poses_camera'];np.savez(root/'source.npz',**z)
    b=read(a['bundle']);b['parent_sha256']=v.sha(root/'source.npz')
    pose=z['poses_camera'][2].copy();pose[:3,:3]=Rotation.from_euler('y',20,degrees=True).as_matrix()
    b['frames']['2']['candidates']['move']['pose_camera']=pose.tolist();write(a['bundle'],b);a['bundle_sha256']=v.sha(a['bundle'])
    result=v.apply(root,dict(answers=[a]));after=result['poses_camera']
    assert np.allclose(after[:,:3,3],z['poses_camera'][:,:3,3])
    assert np.array_equal(after[2],pose)



def test_relative_edits_keep_intervening_rotations_and_noop_exact():
    z=dict(poses_camera=np.tile(np.eye(4),(20,1,1)),camera_to_world=np.tile(np.eye(4),(20,1,1)))
    z['poses_camera'][:,:3,:3]=Rotation.from_euler('x',np.sin(np.arange(20))*8,degrees=True).as_matrix()
    z['poses_camera'][:,2,3]=2.
    z['camera_to_world'][:,:3,:3]=Rotation.from_euler('y',np.arange(20),degrees=True).as_matrix()
    anchors={f:z['poses_camera'][f].copy() for f in (5,14)}
    assert np.array_equal(v.relative_bridge(z,[0,19],anchors),z['poses_camera'])
    extra=Rotation.from_euler('z',10,degrees=True).as_matrix()
    for pose in anchors.values():pose[:3,:3]=pose[:3,:3]@extra
    after=v.relative_bridge(z,[0,19],anchors)
    assert np.allclose(after[5:15,:3,:3],z['poses_camera'][5:15,:3,:3]@extra)
    assert np.allclose(after[:,:3,3],z['poses_camera'][:,:3,3])
    assert np.array_equal(after[[0,1,18,19]],z['poses_camera'][[0,1,18,19]])


def test_fitted_local_keys_do_not_erase_intermediate_turns(setup,monkeypatch):
    root,z,a,states=setup
    write(states,dict(static_intervals=[],cuts=[]))
    z['poses_camera'][:,:3,:3]=Rotation.from_euler(
        'y',[0,0,0,5,15,35,20,10,0,0,0,0],degrees=True).as_matrix()
    z['poses_world']=z['camera_to_world']@z['poses_camera']
    np.savez(root/'source.npz',**z)
    b=read(a['bundle']);b['parent_sha256']=v.sha(root/'source.npz')
    b['source_fit']={'move':{'continuous':False}}
    b['frames']['2']['candidates']['move']['pose_camera']=z['poses_camera'][2].tolist()
    write(a['bundle'],b);a['bundle_sha256']=v.sha(a['bundle'])
    from obj_retarget.object_refinement import polish
    monkeypatch.setattr(polish,'publish',lambda root,z,pc,*args,**kw:dict(pc=pc,**kw))
    result=v.apply(root,dict(answers=[a]))
    assert np.array_equal(result['pc'],z['poses_camera'])
    assert result['reconstruction'][0]['propagation']=='relative'
    assert result['reconstruction'][0]['preserve_anchors']
    a['propagation']='reconstruct'
    rebuilt=v.apply(root,dict(answers=[a]))
    assert not np.allclose(rebuilt['pc'][5,:3,:3],z['poses_camera'][5,:3,:3])


def test_environment_gate_distinguishes_barriers_support_and_existing_failures():
    from obj_retarget.object_refinement.polish import environment_regressions as gate
    def row(contact=0.,barrier=0.,collision=0.):
        return dict(box_penetrations=dict(wall=collision),environment_contacts=[
            dict(name='floor',kind='gap',hard=True,violation=contact),
            dict(name='wall',kind='barrier',hard=True,violation=barrier)])
    assert not gate([row(.02)],[row(.01)],.001)
    assert gate([row()],[row(.001)],.001)
    assert gate([row(.02)],[row(.01,barrier=.001)],.001)
    assert gate([row(.02)],[row(.01,collision=.002)],.001)
    assert gate([row(.02)],[row(.021)],.001)


def test_seating_is_small_and_cannot_push_through_another_surface():
    from obj_retarget.object_refinement.polish import seat,bound_change
    class Physics:
        tolerance=.001
        def project_pose(self,f,p,projection):
            q=p.copy();q[2,3]-=.01;return q
        def measure(self,f,p,full):
            return dict(environment_loss=float(abs(p[2,3])),box_penetrations={},environment_contacts=[])
    p=np.eye(4);p[2,3]=1.
    assert seat(Physics(),0,p,1.)[2,3]==pytest.approx(.99)
    assert seat(Physics(),0,p,.1)[2,3]==pytest.approx(.997)
    q=p.copy();q[0,3]=.11
    with pytest.raises(ValueError,match=r'shift up to 0\.110 extent at \[0\].*upstream'):bound_change(p[None],q[None],1.)
    from scipy.spatial.transform import Rotation
    r=p.copy();r[:3,:3]=Rotation.from_euler('z',50,degrees=True).as_matrix()
    with pytest.raises(ValueError,match=r'turn up to 50\.0 deg at \[1\]') as error:bound_change(np.stack([p,p]),np.stack([p,r]),1.)
    assert 'shift' not in str(error.value)


@pytest.mark.parametrize('defect',['penetration','silhouette'])
def test_publish_retains_physical_gate_and_sends_silhouette_to_review(tmp_path,monkeypatch,defect):
    import trimesh
    from obj_retarget.object_refinement import polish
    from obj_retarget.workflow import object_environment
    from obj_retarget import render
    n=8;z=dict(poses_camera=np.tile(np.eye(4),(n,1,1)),camera_to_world=np.tile(np.eye(4),(n,1,1)),
               scale=np.array(1.),fps=np.array(30.),frame_ids=np.arange(n))
    z['poses_camera'][:,2,3]=2.
    paths={k:str(tmp_path/(k+'.json')) for k in ('scene','states','environment_priors')}
    for p in paths.values():write(p,{})
    paths['mesh']=str(tmp_path/'mesh.obj');trimesh.creation.box([1,1,1]).export(paths['mesh'])
    paths['observations']=str(tmp_path/'obs.npz');np.savez(paths['observations'],masks=np.ones((n,4,4)))
    paths['motion']=str(tmp_path/'input.npz');np.savez(paths['motion'],**z)
    frozen={k:dict(sha256=v.sha(p)) for k,p in paths.items()}
    monkeypatch.setattr(polish,'inputs',lambda root:(dict(identity='synthetic',frozen=frozen),paths))
    class Physics:
        tolerance=.001
        def __init__(self,*args):self.cameras=z['camera_to_world'];self.relations=[]
        def project_pose(self,f,p,projection):return p.copy()
        def measure(self,f,p,full=True):
            penetration=float(max(0.,-p[0,3]))
            return dict(environment_loss=penetration**2,physical_valid=penetration<=self.tolerance,
                max_environment_penetration=penetration,box_penetrations=dict(wall=penetration),environment_contacts=[])
    class Source:
        def __init__(self,*args,**kwargs):self.confidence=np.ones(n);self.seconds=0.;self.renders=0
        def evaluate(self,p):return [dict(iou=.6 if q[0,3]>0 else .8,depth_error=0.) for q in p]
    class Renderer:
        def __init__(self,*args):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
    monkeypatch.setattr(object_environment,'EnvironmentPriors',Physics)
    monkeypatch.setattr(render,'Renderer',Renderer);monkeypatch.setattr(polish,'Source',Source)
    changed=z['poses_camera'].copy();changed[:,0,3]=-.01 if defect=='penetration' else .01
    result=polish.publish(tmp_path,z,changed,paths['motion'],[],list(range(n)))
    if defect=='penetration':
        assert not result['applied']
        assert np.array_equal(np.load(result['motion'])['poses_camera'],z['poses_camera'])
        assert any(r['kind']=='collision' for r in result['rejections'])
    else:
        assert result['applied'] and result['status']=='candidate_needs_visual_review'
        assert np.array_equal(np.load(result['motion'])['poses_camera'],changed)
        report=read(Path(result['run'])/'report.json')
        assert report['source_passed'] is False and report['source_review_required']
        assert report['silhouette_review_windows'] and report['accepted'] is False
        assert not result['rejections']
    assert np.array_equal(np.load(Path(result['run'])/'proposal.npz')['poses_camera'],changed)
    assert polish.publish(tmp_path,z,changed,paths['motion'],[],list(range(n)))['cache_hit']
    assert np.array_equal(np.load(paths['motion'])['poses_camera'],z['poses_camera'])


def test_image_region_answers_confirm_window_boundaries_with_current(setup):
    root,z,a,_=setup
    b=read(a['bundle']);b['range']=[0,8];b['target_fit']=True;b['request']=dict(fit_targets=dict(moves=[dict(frame=2)]))
    b['frames']['8']=dict(candidates=dict(current=dict(pose_camera=z['poses_camera'][8].tolist())))
    write(a['bundle'],b);a['bundle_sha256']=v.sha(a['bundle'])
    a=dict(a,anchor_policy='image_regions',decisions=a['decisions']+[dict(frame=8,choice='current',reason='Synthetic boundary, kept')])
    assert set(v.selection(root,a)[3])=={2}  # the boundary is confirmed, not an anchor
    b['frames']['2']['candidates']['current']=dict(pose_camera=z['poses_camera'][2].tolist())
    write(a['bundle'],b);a['bundle_sha256']=v.sha(a['bundle'])
    a['decisions'][0]['choice']='current'
    with pytest.raises(ValueError,match='fitted hypothesis'):v.selection(root,a)
