import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from obj_retarget.object_refinement.visual import reference_orientation
from obj_retarget.object_refinement.window import rotation_bridge
from obj_retarget.object_refinement.solver import solve_step,timeline


def motion(n=24):
    z=dict(poses_camera=np.tile(np.eye(4),(n,1,1)),
           camera_to_world=np.tile(np.eye(4),(n,1,1)))
    z['poses_camera'][:,2,3]=2.
    return z


def test_reference_transport_is_rigid_preserves_axis_and_handles_opposite():
    w=motion(3)['poses_camera']
    w[1,:3,:3]=Rotation.from_euler('xyz',[35,10,170],degrees=True).as_matrix()
    w[2,:3,:3]=Rotation.from_euler('x',180,degrees=True).as_matrix()
    for f in [0,1,2]:
        r=reference_orientation(w,f,0,2)
        assert np.allclose(r[:,2],w[f,:3,2])
        assert np.allclose(r@r.T,np.eye(3))
        assert np.linalg.det(r)==pytest.approx(1.)
    with pytest.raises(ValueError):reference_orientation(w,0,4,2)


def test_absolute_curve_removes_intervening_wrong_flip_and_preserves_seams():
    z=motion()
    z['poses_camera'][8:17,:3,:3]=Rotation.from_euler('z',np.linspace(0,180,9),degrees=True).as_matrix()
    anchors={f:np.eye(4) for f in [7,17]}
    for p in anchors.values():p[2,3]=2.
    result=rotation_bridge(z,[4,20],anchors,axis=2)
    assert np.allclose(result[:,:3,:3],np.eye(3))
    assert np.array_equal(result[:6],z['poses_camera'][:6])
    assert np.array_equal(result[19:],z['poses_camera'][19:])
    assert np.array_equal(result[:,:3,3],z['poses_camera'][:,:3,3])


def test_reinitialized_depth_curve_does_not_inherit_parent_excursion():
    z=motion();z['poses_camera'][10:15,2,3]+=0.5
    anchors={f:z['poses_camera'][f].copy() for f in [7,17]}
    out=rotation_bridge(z,[4,20],anchors,absolute_translation=True)
    assert np.allclose(out[:,2,3],2.)
    assert np.array_equal(out[:6],z['poses_camera'][:6])
    assert np.array_equal(out[19:],z['poses_camera'][19:])


def test_image_depth_bridge_preserves_image_reversal_without_bad_parent_depth():
    z=motion()
    ray=np.sin(np.arange(24)*.4)*.03
    z['poses_camera'][10:15,2,3]+=0.5
    z['poses_camera'][:,0,3]=ray*z['poses_camera'][:,2,3]
    anchors={f:z['poses_camera'][f].copy() for f in [7,17]}
    out=rotation_bridge(z,[4,20],anchors,absolute_translation=True,image_translation=True)
    assert np.allclose(out[:,2,3],2.)
    assert np.allclose(out[:,0,3]/out[:,2,3],ray)
    assert np.array_equal(out[:6],z['poses_camera'][:6])
    assert np.array_equal(out[19:],z['poses_camera'][19:])


def test_static_reconstruction_is_world_fixed_with_moving_camera():
    z=motion()
    z['camera_to_world'][:,:3,:3]=Rotation.from_euler('y',np.arange(24),degrees=True).as_matrix()
    original=np.tile(np.eye(4),(24,1,1));original[:,2,3]=2.
    z['poses_camera']=np.linalg.inv(z['camera_to_world'])@original
    p=original[4].copy();p[:3,:3]=Rotation.from_euler('z',110,degrees=True).as_matrix()
    anchors={4:np.linalg.inv(z['camera_to_world'][4])@p,15:z['poses_camera'][15]}
    result=rotation_bridge(z,[0,20],anchors,static=[[0,6]],axis=2)
    assert np.allclose((z['camera_to_world']@result)[:7],p)
    assert np.array_equal(result[19:],z['poses_camera'][19:])
    with pytest.raises(ValueError,match='whole static'):rotation_bridge(z,[2,20],anchors,static=[[0,6]])


def test_projected_contact_is_seen_by_temporal_fit_and_tether():
    n=12;w=motion(n)['poses_camera'];w[:,2,3]=1.;w[3:9,1,3]=.02
    class Ground:
        def project(self,p):
            q=p.copy();q[:,1,3]=0.;return q
        def residual(self,p):return np.zeros((len(p),1))
    cor=dict(frame=np.empty(0,int),local=np.empty((0,3)),pixels=np.empty((0,2)),
             weight=np.empty(0),K=np.tile(np.eye(3),(n,1,1)))
    mapping,a,j=timeline(n)
    out,report=solve_step(w,np.tile(np.eye(4),(n,1,1)),cor,1.,30.,mapping,a,j,Ground(),
                          dict(inner_evaluations=3),pose_reference=w,pose_weights=np.ones((n,6)))
    assert np.allclose(out[:,1,3],0.)
    assert report['variables']==n*6


def test_shared_reference_has_no_unrequested_twist_on_nonplanar_axis_path():
    z=motion(81);w=z['poses_camera'];t=np.linspace(0,2*np.pi,len(w))
    w[:,:3,:3]=Rotation.from_euler('xy',np.c_[55*np.sin(t),65*np.sin(2*t)],degrees=True).as_matrix()
    # Reliable seams and displayed anchors all use this same transported branch.
    expected=np.stack([reference_orientation(w,f,0,2) for f in range(len(w))])
    w[:,:3,:3]=expected
    w[20:65,:3,:3]=w[20:65,:3,:3]@Rotation.from_euler('z',150,degrees=True).as_matrix()
    anchors={f:w[f].copy() for f in [15,35,55,70]}
    for f,p in anchors.items():p[:3,:3]=expected[f]
    out=rotation_bridge(z,[10,75],anchors,axis=2,reference=0)
    assert np.allclose(out[:,:3,:3],expected,atol=1e-10)
    assert np.array_equal(out[:12],w[:12])
    assert np.array_equal(out[74:],w[74:])


def test_shared_static_prior_does_not_grow_with_duration():
    from obj_retarget.object_refinement.window import tether_weights
    for n in [1,10,80]:
        w=tether_weights(np.zeros(n,int),[0])
        assert np.allclose(np.linalg.norm(w,axis=0),[30,30,30,12,12,12])


def test_subframe_sweep_detects_collision_between_clear_endpoints():
    from obj_retarget.object_refinement.window import sweep
    class Physics:
        cameras=np.tile(np.eye(4),(2,1,1));relations=[];tolerance=.001
        def measure(self,f,p,full):
            return dict(max_environment_penetration=max(0.,.1-abs(p[0,3])),environment_contacts=[])
    p=np.tile(np.eye(4),(2,1,1));p[:,0,3]=[-.2,.2]
    assert sweep(Physics(),p,[[0,1]],1.)['maximum_penetration']==pytest.approx(.1)


def test_subframe_sweep_leaves_the_parents_own_playback_to_it():
    from obj_retarget.object_refinement.window import sweep
    class Physics:
        cameras=np.tile(np.eye(4),(4,1,1));relations=[];tolerance=.001
        def measure(self,f,p,full):
            return dict(max_environment_penetration=max(0.,.1-abs(p[0,3])),environment_contacts=[])
    parent=np.tile(np.eye(4),(4,1,1));parent[:,0,3]=[-.2,.2,.45,.6]       # the parent already passes 0 between f0 and f1
    p=parent.copy();p[2,0,3]=.5                                            # the candidate changes f2 only, its window f1-f2
    assert {r['frame'] for r in sweep(Physics(),p,[[1,2]],1.)['failures']}=={0}
    assert sweep(Physics(),p,[[1,2]],1.,parent=parent)['failures']==[]


def test_contact_interior_reserves_playback_margin_without_changing_contract():
    from types import SimpleNamespace
    from obj_retarget.object_refinement.solver import Constraints
    v=np.array([[x,y,z] for x in [0,1] for y in [0,1] for z in [0,1]],float)
    row=dict(name='support',ids=np.arange(8),active=np.ones(2,bool),kind='gap',hard=True,
             minimum=0.,maximum=.006,surface={},normal=np.array([0,1,0.]),offset=0.,sigma=.003,weight=1.)
    p=SimpleNamespace(vertices=v,relations=[row],sampled=np.arange(8),boxes=[])
    poses=np.tile(np.eye(4),(2,1,1));poses[:,1,3]=.006
    assert np.allclose(Constraints(p,poses).project(poses),poses)
    q=Constraints(p,poses,interior_fraction=.2).project(poses)
    assert np.allclose(q[:,1,3],.0048)
    assert row['minimum']==0. and row['maximum']==.006


def test_solver_contact_ray_retains_support_bearing_with_translated_camera():
    from types import SimpleNamespace
    from obj_retarget.object_refinement.solver import Constraints
    vertices=np.array([[0,0,0],[.1,.1,0],[0,.1,.1]],float)
    cameras=np.tile(np.eye(4),(2,1,1));cameras[:,:3,3]=[1.,-1.,0.]
    row=dict(name='support',ids=np.arange(3),active=np.ones(2,bool),kind='gap',hard=True,
             minimum=0.,maximum=0.,surface={},normal=np.array([0,1,0.]),offset=0.,
             sigma=.003,weight=1.,projection='contact_ray')
    p=SimpleNamespace(vertices=vertices,relations=[row],sampled=np.arange(3),boxes=[],cameras=cameras)
    poses=np.tile(np.eye(4),(2,1,1));poses[:,:3,3]=[1.3,.1,2.]
    before=poses[:,:3,3]-cameras[:,:3,3]
    out=Constraints(p,poses).project(poses)
    after=out[:,:3,3]-cameras[:,:3,3]
    assert np.allclose(out[:,1,3],0.)
    assert np.allclose(before/before[:,2:],after/after[:,2:])


def test_support_conditioning_connects_through_unlabelled_transition():
    from types import SimpleNamespace
    from obj_retarget.object_refinement.window import condition_path
    n=12;z=motion(n);z['poses_camera'][:,1,3]=.1
    active=np.ones(n,bool);active[[0,11]]=False
    relation=dict(name='support',ids=np.array([0]),active=np.arange(n)>=8,kind='gap',
                  hard=True,minimum=0.,maximum=0.,surface={},normal=np.array([0.,1.,0.]),
                  offset=0.,sigma=.003,weight=1.)
    def project(f,p):
        out=p.copy()
        if f>=8:out[1,3]=0.
        return out
    p=SimpleNamespace(vertices=np.zeros((1,3)),relations=[relation],sampled=np.array([0]),
                      boxes=[],cameras=z['camera_to_world'],project_pose=project)
    target=z['poses_camera'].copy();target[11,1,3]=0.
    out=condition_path(z,target,[[0,11]],{},p,active,{0,4,11})
    assert np.allclose(out[8:11,1,3],0.)
    assert np.array_equal(out[[0,4,11]],target[[0,4,11]])
    assert 0.<out[6,1,3]<.1
    assert abs(out[8,1,3]-out[7,1,3])<.1


def test_temporal_repair_removes_local_spike_and_keeps_distant_edit():
    from obj_retarget.object_refinement.window import repair_seams
    from obj_retarget.workflow.object_continuity import anomaly_flags, DEFAULTS
    z=motion(45);pc=z['poses_camera'].copy();pc[8,0,3]=.3
    pc[25:35,0,3]=.001
    class Physics:
        cameras=z['camera_to_world'];tolerance=.001
        vertices=np.array([[0.,0.,0.],[1.,1.,1.]])
        relations=[];boxes=[];sampled=np.arange(2)
        def project_pose(self,f,p):return p.copy()
    class Auditor:
        def audit(self,poses):
            return dict(failed_frames=[],rows=[
                dict(frame=f,box_penetrations={},environment_contacts=[])
                for f in range(len(poses))])
    out,report=repair_seams(z,pc,list(range(3,39)),{},Physics(),Auditor(),1.)
    assert len(report['remaining_frames'])<int(anomaly_flags(pc,1.,DEFAULTS).sum())
    assert np.array_equal(out[25:35],pc[25:35])
    assert np.array_equal(out[:3],pc[:3])
    assert np.array_equal(out[39:],pc[39:])


def test_window_cleanup_preserves_viewed_six_dof_key_with_moving_camera():
    from types import SimpleNamespace
    from obj_retarget.object_refinement.window import fit
    n=24;z=motion(n);z['fps']=30.
    z['camera_to_world'][:,:3,:3]=Rotation.from_euler('y',np.arange(n),degrees=True).as_matrix()
    world=np.tile(np.eye(4),(n,1,1));world[:,2,3]=2.
    z['poses_camera']=np.linalg.inv(z['camera_to_world'])@world
    key=world[12].copy();key[:3,3]+=[.02,.01,.015]
    key[:3,:3]=Rotation.from_euler('xyz',[3,-4,6],degrees=True).as_matrix()
    selected=np.linalg.inv(z['camera_to_world'][12])@key
    target=rotation_bridge(z,[3,21],{12:selected})
    vertices=np.array([[x,y,t] for x in [-.2,.3] for y in [-.1,.4] for t in [-.3,.1]])
    def audit(p):
        return dict(failed_frames=[],rows=[dict(frame=f,box_penetrations={},environment_contacts=[])
                                          for f in range(n)])
    physics=SimpleNamespace(vertices=vertices,sampled=np.arange(8),relations=[],boxes=[],
                            cameras=z['camera_to_world'],tolerance=.001,
                            project_pose=lambda f,p:p.copy(),audit=audit)
    obs=dict(K=np.tile(np.eye(3),(n,1,1)))
    source=SimpleNamespace(confidence=np.ones(n),evaluate=lambda p,frames:[
        dict(local=np.empty((0,3)),pixels=np.empty((0,2)),weight=np.empty(0)) for _ in frames])
    out,report=fit(z,target,[[3,21]],{},physics,source,obs,1.,[12],fixed_anchors=[12])
    assert np.array_equal(out[12],target[12])
    assert np.allclose(z['camera_to_world'][12]@out[12],key)
    assert np.array_equal(out[:5],z['poses_camera'][:5])
    assert report['fixed_anchors']==[12]


def test_seam_repair_connects_two_velocities_without_moving_viewed_key():
    from types import SimpleNamespace
    from obj_retarget.object_refinement.window import repair_seams
    from obj_retarget.workflow.object_continuity import anomaly_flags, DEFAULTS
    z=motion(45);z['fps']=30.
    pc=z['poses_camera'].copy();t=np.arange(45)
    pc[:,0,3]=.003*t
    pc[:,2,3]=.8+.003*t-.014*np.maximum(t-22,0)
    priors=SimpleNamespace(cameras=z['camera_to_world'],tolerance=.001,
        vertices=np.array([[0.,0.,0.],[.4,.4,.4]]),sampled=np.arange(2),
        relations=[],boxes=[],project_pose=lambda f,p:p.copy())
    auditor=SimpleNamespace(audit=lambda poses:dict(failed_frames=[],rows=[
        dict(frame=f,box_penetrations={},environment_contacts=[]) for f in range(len(poses))]))
    assert anomaly_flags(pc,.4,DEFAULTS)[22]
    out,report=repair_seams(z,pc,list(range(2,43)),{},priors,auditor,.4,protected=[22])
    assert not report['remaining_frames']
    assert np.array_equal(out[22],pc[22])
    assert np.array_equal(out[:3],pc[:3]) and np.array_equal(out[42:],pc[42:])


def test_window_start_at_static_endpoint_keeps_entire_static_pose_exact():
    from types import SimpleNamespace
    from obj_retarget.object_refinement.window import fit
    n=24;z=motion(n);z['fps']=30.
    z['camera_to_world'][:,:3,:3]=Rotation.from_euler('y',np.arange(n)*.5,degrees=True).as_matrix()
    world=np.tile(np.eye(4),(n,1,1));world[:,2,3]=2.
    z['poses_camera']=np.linalg.inv(z['camera_to_world'])@world
    target=z['poses_camera'].copy()
    selected=world[12].copy();selected[0,3]=.02
    target[12]=np.linalg.inv(z['camera_to_world'][12])@selected
    vertices=np.array([[x,y,t] for x in [-.2,.3] for y in [-.1,.4] for t in [-.3,.1]])
    def audit(poses):
        return dict(failed_frames=[],rows=[dict(frame=f,box_penetrations={},environment_contacts=[])
                                          for f in range(n)])
    physics=SimpleNamespace(vertices=vertices,sampled=np.arange(8),relations=[],boxes=[],
                            cameras=z['camera_to_world'],tolerance=.001,
                            project_pose=lambda f,p:p.copy(),audit=audit)
    obs=dict(K=np.tile(np.eye(3),(n,1,1)))
    source=SimpleNamespace(confidence=np.ones(n),evaluate=lambda poses,frames:[
        dict(local=np.empty((0,3)),pixels=np.empty((0,2)),weight=np.empty(0)) for _ in frames])
    out,report=fit(z,target,[[6,21]],dict(static_intervals=[[0,6]]),
                   physics,source,obs,1.,[12],fixed_anchors=[12])
    assert np.array_equal(out[:7],z['poses_camera'][:7])
    assert np.array_equal(out[21:],z['poses_camera'][21:])
    assert np.array_equal(out[12],target[12])
    assert np.allclose((z['camera_to_world']@out)[:7],world[:7])
