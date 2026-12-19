import copy
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from obj_retarget.workflow import object_environment as env


@pytest.fixture
def setup(tmp_path, monkeypatch):
    evidence = tmp_path/'source.png'; evidence.write_bytes(b'synthetic evidence')
    scene = tmp_path/'scene.json'; scene.write_text('{}')
    monkeypatch.setattr(env, 'load_scene', lambda p: {'objects': [dict(name='support', kind='box',
        quaternion_wxyz=[1,0,0,0], position=[0,0,-.05], geometry={'half_size':[1,1,.05]})]})
    mesh = trimesh.creation.box(extents=[.1,.1,.1])
    spec = dict(schema='object-environment-priors/v1', units='motion_world', actually_viewed=True,
        reviewer='synthetic-test', evidence=[dict(path=str(evidence),sha256=env.sha256(evidence))],
        scene=str(scene),scene_sha256=env.sha256(scene), groups={}, relations=[dict(name='support',
        kind='gap',basis='synthetic test',intervals=[[0,0]],surface=dict(normal=[0,0,1],point=[0,0,0],
        tangent_u=[1,0,0],bounds_uv=[-1,-1,1,1]),minimum=0.,maximum=.001)])
    camera = np.repeat(np.eye(4)[None],3,0)
    return spec,mesh,camera


def test_box_distance_inside_outside_corner():
    np.testing.assert_allclose(env.signed_box(np.array([[0,0,0],[2,0,0],[2,2,0]]),np.ones(3)),[-1,1,np.sqrt(2)])


def test_box_separation_acceleration_matches_full_vertices_and_keeps_interior_hits(setup):
    spec,mesh,camera=setup
    large=trimesh.creation.box(extents=[3.,3.,3.])
    mesh=trimesh.Trimesh(vertices=np.vstack([large.vertices,[[0.,0.,0.]]]),
                         faces=large.faces,process=False)
    priors=env.EnvironmentPriors(spec,mesh,1.,camera)
    rng=np.random.default_rng(15)
    for center in [[0.,0.,-.05],[0.,0.,4.],*[v.tolist() for v in rng.normal(size=(15,3))]]:
        p=np.eye(4);p[:3,3]=center
        p[:3,:3]=Rotation.random(random_state=rng).as_matrix()
        vertices=priors.vertices@p[:3,:3].T+p[:3,3]
        expected={b['name']:float(max(0.,-env.signed_box(
            (vertices-b['center'])@b['R'],b['half']).min())) for b in priors.boxes}
        assert priors.measure(0,p,full=True)['box_penetrations']==pytest.approx(expected)
    p=np.eye(4);p[2,3]=-.05
    assert priors.measure(0,p,full=True)['max_environment_penetration']==pytest.approx(.05)


def test_patch_distinguishes_flat_support_from_one_corner(setup):
    spec,mesh,camera=setup
    ids=np.flatnonzero(np.asarray(mesh.vertices)[:,2]<0).tolist()
    spec['groups']['base']=ids;spec['relations'][0].update(kind='patch',group='base')
    p=np.eye(4);p[2,3]=.2
    priors=env.EnvironmentPriors(spec,mesh,1,camera)
    flat=priors.project_pose(0,p);assert priors.measure(0,flat)['physical_valid']
    p[:3,:3]=Rotation.from_euler('x',20,degrees=True).as_matrix()
    tilted=priors.project_pose(0,p);report=priors.measure(0,tilted)
    assert not report['physical_valid']
    assert report['environment_contacts'][0]['maximum_gap']>.03
    # Existing gap semantics still permit an edge/point contact when intended.
    spec['relations'][0]['kind']='gap';gap=env.EnvironmentPriors(spec,mesh,1,camera)
    assert gap.measure(0,tilted)['physical_valid']


@pytest.mark.parametrize('projection',['normal','contact_ray'])
def test_parallel_end_support_cannot_walk_pose_when_rotation_is_infeasible(setup,projection):
    from obj_retarget.object_refinement.solver import Constraints
    spec,mesh,camera=setup
    camera[:,:3,:3]=Rotation.from_euler('x',180,degrees=True).as_matrix()
    camera[:,2,3]=1.
    base=spec['relations'][0]
    base.update(projection=projection,intervals=[[0,1]])
    for name,mask in [('left',mesh.vertices[:,0]<0),('right',mesh.vertices[:,0]>0)]:
        spec['groups'][name]=np.flatnonzero(mask).tolist()
        spec['relations'].append(dict(base,name=name,group=name))
    priors=env.EnvironmentPriors(spec,mesh,1.,camera)
    world=np.eye(4);world[:3,:3]=Rotation.from_euler('y',20,degrees=True).as_matrix()
    world[:3,3]=[.4,.2,.2]
    pose=np.linalg.inv(camera[0])@world
    seated=priors.project_pose(0,pose)
    # Translation cannot flatten a tilted pair. Preserve that rotation error
    # for the joint solver instead of repeatedly chasing alternating end rays.
    assert not priors.measure(0,seated,full=True)['physical_valid']
    np.testing.assert_allclose(priors.project_pose(0,seated),seated,atol=1e-9)
    assert np.linalg.norm(seated[:3,3]-pose[:3,3])<.25
    np.testing.assert_allclose(seated[:3,:3],pose[:3,:3],atol=1e-12)
    batch=np.repeat(world[None],3,axis=0)
    projected=Constraints(priors,batch).project(batch)
    np.testing.assert_allclose(projected[:2],np.repeat((camera[0]@seated)[None],2,axis=0),atol=1e-9)
    np.testing.assert_array_equal(projected[2],batch[2])
    world[:3,:3]=np.eye(3)
    flat=priors.project_pose(0,np.linalg.inv(camera[0])@world)
    assert priors.measure(0,flat,full=True)['physical_valid']


def test_region_guided_support_can_correct_an_unmeasured_key_rotation(setup):
    from obj_retarget.object_refinement.solver import timeline
    from obj_retarget.object_refinement.adjust import image_guidance,target_errors
    from obj_retarget.object_refinement.window import condition_support
    spec,mesh,camera=setup
    base=spec['relations'][0];base.update(intervals=[[0,2]])
    for name,mask in [('left',mesh.vertices[:,0]<0),('right',mesh.vertices[:,0]>0)]:
        spec['groups'][name]=np.flatnonzero(mask).tolist()
        spec['relations'].append(dict(base,name=name,group=name))
    priors=env.EnvironmentPriors(spec,mesh,1.,camera)
    world=camera.copy();world[:,2,3]=.1
    world[:,:3,:3]=Rotation.from_euler('y',3,degrees=True).as_matrix()
    world=np.array([priors.project_pose(f,p) for f,p in enumerate(world)])
    z=dict(poses_camera=world,camera_to_world=camera)
    K=np.tile([[200.,0,100],[0,200.,100],[0,0,1.]],(3,1,1))
    # A viewed image region bounds position but does not establish 3D tilt.
    guidance,_=image_guidance(mesh.vertices,mesh.faces,z,
        [dict(frame=1,local_point=[0.,0.,0.],to_box=[95.,95.,105.,105.])],K,np.array([200,200]))
    mapping,second,third=timeline(3)
    result,history=condition_support(world,camera,mapping,second,third,priors,.1,30.,guidance)
    assert history and not priors.audit(result)['failed_frames']
    assert max(target_errors(result,guidance))==pytest.approx(0.,abs=1e-6)
    assert np.degrees(Rotation.from_matrix(result[1,:3,:3]@world[1,:3,:3].T).magnitude())>1.


@pytest.mark.parametrize('angles',[(3,0,0),(0,3,0),(3,-2,1)])
def test_patch_rotation_residual_guides_existing_joint_solver(setup,angles):
    from obj_retarget.object_refinement.solver import Constraints,solve_step,timeline
    spec,mesh,camera=setup
    spec['groups']['base']=np.flatnonzero(np.asarray(mesh.vertices)[:,2]<0).tolist()
    spec['relations'][0].update(kind='patch',group='base',intervals=[[0,2]])
    priors=env.EnvironmentPriors(spec,mesh,1,camera)
    world=camera.copy();world[:,:3,:3]=Rotation.from_euler('xyz',angles,degrees=True).as_matrix();world[:,2,3]=.06
    world=np.array([priors.project_pose(f,p) for f,p in enumerate(world)])
    constraints=Constraints(priors,world)
    assert constraints.residual(world).max()>0
    corr=dict(frame=np.empty(0,int),local=np.empty((0,3)),pixels=np.empty((0,2)),weight=np.empty(0),K=camera[:,:3,:3])
    m,a,j=timeline(3)
    solved,_=solve_step(world,camera,corr,.1,30,m,a,j,constraints,dict(inner_evaluations=40))
    before=priors.measure(0,world[0])['environment_contacts'][0]['violation']
    after=priors.measure(0,solved[0])['environment_contacts'][0]['violation']
    assert after<before*.1
    assert priors.measure(0,solved[0])['physical_valid']


@pytest.mark.parametrize('change',['all','line','outside'])
def test_patch_requires_real_finite_contact_region(setup,change):
    spec,mesh,camera=setup
    spec['groups']['base']=np.flatnonzero(np.asarray(mesh.vertices)[:,2]<0).tolist()
    spec['relations'][0].update(kind='patch',group='base')
    if change=='all':spec['relations'][0]['group']='all'
    if change=='line':spec['groups']['base']=spec['groups']['base'][:2]
    if change!='outside':
        with pytest.raises(ValueError,match='Patch contact'):env.EnvironmentPriors(spec,mesh,1,camera)
    else:
        priors=env.EnvironmentPriors(spec,mesh,1,camera);p=np.eye(4);p[:3,3]=[.98,0,.05]
        assert not priors.measure(0,p)['physical_valid']


def test_seating_changes_only_translation_and_only_active_interval(setup):
    spec,mesh,camera = setup; priors=env.EnvironmentPriors(spec,mesh,1,camera)
    p=np.eye(4);p[:3,3]=[.2,.3,.2]
    q=priors.project_pose(0,p)
    np.testing.assert_allclose(q[:3,3],[.2,.3,.051]);np.testing.assert_array_equal(q[:3,:3],p[:3,:3])
    assert priors.measure(0,q)['physical_valid']
    assert not priors.measure(0,p)['physical_valid']
    np.testing.assert_array_equal(priors.project_pose(1,p),p)


def test_source_camera_gauge_and_fixed_scale(setup):
    spec,mesh,camera=setup
    camera[:,:3,:3]=Rotation.from_euler('x',35,degrees=True).as_matrix();camera[:,:3,3]=[.1,.2,.3]
    world=np.eye(4);world[:3,3]=[.2,.3,.3];p=np.linalg.inv(camera[0])@world
    priors=env.EnvironmentPriors(spec,mesh,2,camera);q=priors.project_pose(0,p)
    np.testing.assert_allclose((camera[0]@q)[:3,3],[.2,.3,.101],atol=1e-12)
    np.testing.assert_array_equal(q[:3,:3],p[:3,:3])
    np.testing.assert_array_equal(priors.project_pose(1,p),p)
    assert priors.measure(0,q)['physical_valid']


def test_contact_ray_preserves_support_extremity_projection(setup):
    spec,mesh,camera=setup;spec['relations'][0]['projection']='contact_ray'
    camera[:,:3,:3]=np.diag([1.,-1.,-1.]);camera[:,2,3]=1
    world=np.eye(4);world[:3,3]=[.2,.3,.2];p=np.linalg.inv(camera[0])@world
    priors=env.EnvironmentPriors(spec,mesh,1,camera);q=priors.project_pose(0,p)
    vertex=np.asarray(mesh.vertices)[np.argmin(np.asarray(mesh.vertices)[:,2])]
    def pixel(p):
        x=p[:3,:3]@vertex+p[:3,3];return x[:2]/x[2]
    np.testing.assert_allclose(pixel(p),pixel(q),atol=1e-12)
    assert priors.measure(0,q)['physical_valid']


def test_measurement_cache_is_exact_and_frame_local(setup):
    spec,mesh,camera=setup
    class Source:
        calls=0
        def measure(self,*args):self.calls+=1;return dict(loss=.3,iou=.7)
    source=Source();wrapped=env.EnvironmentObjective(source,env.EnvironmentPriors(spec,mesh,1,camera))
    p=np.eye(4);p[2,3]=.2
    assert wrapped.measure(None,0,p)==wrapped.measure(None,0,p.copy())
    assert source.calls==1
    q=p.copy();q[0,3]=.01;wrapped.measure(None,0,q);assert source.calls==2
    wrapped.measure(None,1,p);assert source.calls==3


def test_temporal_smoothing_reseats_contact_before_source_guard(setup):
    from obj_retarget.workflow import object_continuity as temporal
    spec,mesh,_=setup;n=31;camera=np.repeat(np.eye(4)[None],n,0)
    spec['relations'][0]['intervals']=[[0,n-1]]
    priors=env.EnvironmentPriors(spec,mesh,1,camera)
    poses=camera.copy();poses[:,2,3]=.051
    poses[15,:3,:3]=Rotation.from_euler('x',18,degrees=True).as_matrix()
    poses=np.array([priors.project_pose(f,p) for f,p in enumerate(poses)])
    def measure(f,p):return dict(loss=.2,iou=.8,depth_error=None,valid_depth_pixels=0,**priors.measure(f,p))
    guard=temporal.EvidenceGuard(measure,[measure(f,p) for f,p in enumerate(poses)],poses,.1,temporal.settings())
    result,report=temporal.cleanup(poses,camera,np.ones(n,bool),30,.1,guard,temporal.settings(),project=priors.project_pose)
    assert any(row['accepted'] for row in report['windows'])
    assert not priors.audit(result)['failed_frames']
    assert np.degrees(Rotation.from_matrix(result[15,:3,:3]).magnitude())<18


def test_finite_support_and_barrier_do_not_extend_beyond_edge(setup):
    spec,mesh,camera=setup;p=np.eye(4);p[:3,3]=[3,0,.2]
    priors=env.EnvironmentPriors(spec,mesh,1,camera)
    assert not priors.measure(0,p)['physical_valid']
    spec['relations'][0].update(kind='barrier',maximum=None)
    priors=env.EnvironmentPriors(spec,mesh,1,camera)
    assert priors.measure(0,p)['physical_valid']


def test_airborne_is_not_seated_and_thin_support_cannot_be_crossed(setup):
    spec,mesh,camera=setup
    spec['relations'][0].update(kind='barrier',intervals=[[0,2]],minimum=0,maximum=None)
    lift=copy.deepcopy(spec['relations'][0]);lift.update(name='air',kind='gap',intervals=[[1,1]],minimum=.02)
    spec['relations'].append(lift);priors=env.EnvironmentPriors(spec,mesh,1,camera)
    p=np.eye(4);p[2,3]=-.2
    q=priors.project_pose(0,p);assert q[2,3]==pytest.approx(.05)
    q=priors.project_pose(1,p);assert q[2,3]==pytest.approx(.07)
    p[2,3]=.2;np.testing.assert_array_equal(priors.project_pose(1,p),p)
    assert priors.audit([q,q,q])['failed_frames']==[]


@pytest.mark.parametrize('change',['evidence','scene','unviewed','interval','group'])
def test_invalid_or_stale_inputs_rejected(setup,change):
    spec,mesh,camera=setup
    if change=='evidence':spec['evidence'][0]['sha256']='wrong'
    if change=='scene':spec['scene_sha256']='wrong'
    if change=='unviewed':spec['actually_viewed']=False
    if change=='interval':spec['relations'][0]['intervals']=[[0,3]]
    if change=='group':spec['groups']={'bad':[99999]}
    with pytest.raises(ValueError):env.EnvironmentPriors(spec,mesh,1,camera)


def test_wrapper_retains_image_depth_measurements(setup):
    spec,mesh,camera=setup
    class Source:
        k='unchanged'
        def measure(self,*args):return dict(loss=.3,iou=.7,depth_error=.02)
    wrapped=env.EnvironmentObjective(Source(),env.EnvironmentPriors(spec,mesh,1,camera))
    p=np.eye(4);p[2,3]=.2;r=wrapped.measure(None,0,p)
    assert r['source_loss']==.3 and r['iou']==.7 and r['depth_error']==.02
    assert r['loss']>.3 and wrapped.k=='unchanged'


def test_projection_cannot_silently_escape_original_image_bounds():
    from obj_retarget.refine import local_search
    class Objective:
        k=np.array([[[100.,0,50],[0,100.,50],[0,0,1]]])
        def project_pose(self,f,p):p=p.copy();p[0,3]=10.;return p
        def measure(self,*args):return dict(loss=0.,valid_depth_pixels=10)
        def require_orientation(self,*args):pass
    p=np.eye(4);p[2,3]=1
    config=dict(passes=1,rotation_step_deg=1,translation_step_px=1,max_rotation_from_initial_deg=10,
                max_translation_from_initial_px=20,depth_step_fraction=0,max_depth_from_initial_fraction=0)
    with pytest.raises(ValueError,match='within source bounds'):
        local_search(None,Objective(),0,p,p,None,config,1.)
    class Alternatives(Objective):
        def project_candidates(self,f,value):return [self.project_pose(f,value),value.copy()]
    result=local_search(None,Alternatives(),0,p,p,None,config,1.)
    np.testing.assert_array_equal(result,p)


