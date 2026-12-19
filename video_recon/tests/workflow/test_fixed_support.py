"""Authored fixed poses and their moving neighbours share support feasibility."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from obj_retarget.object_refinement.solver import Constraints, project_fixed
from obj_retarget.object_refinement.window import condition_path, fit
from obj_retarget.workflow.object_continuity import new_anomalies, DEFAULTS


def fixture(n=41, *, kind='gap', projection='normal'):
    vertices=np.array([[x,y,z] for x in [-.04,.04] for y in [0.,.06] for z in [-.05,.05]])
    row=dict(name='support',ids=np.arange(len(vertices)),active=np.ones(n,bool),kind=kind,hard=True,
             minimum=-.001,maximum=.004,surface={},normal=np.array([0.,1.,0.]),offset=0.,
             sigma=.003,weight=1.,projection=projection)
    if kind=='patch':row['ids']=np.flatnonzero(vertices[:,1]==0.)
    cameras=np.tile(np.eye(4),(n,1,1));cameras[:,1,3]=-.5
    world=np.tile(np.eye(4),(n,1,1));world[:,2,3]=2.;world[:,0,3]=np.linspace(0.,.08,n)
    physics=SimpleNamespace(vertices=vertices,relations=[row],sampled=np.arange(len(vertices)),
                            boxes=[],cameras=cameras,tolerance=.001)
    return physics,world


@pytest.mark.parametrize('kind',['gap','patch'])
@pytest.mark.parametrize('projection',['normal','contact_ray'])
@pytest.mark.parametrize('height',[-.001,.004])
def test_frozen_pose_uses_same_projection_as_active_pose(kind,projection,height):
    p,w=fixture(kind=kind,projection=projection);w[:,1,3]=height
    original=w.copy();keys=[9,20,31]
    expected=Constraints(p,w,interior_fraction=.2).project(w)
    actual=project_fixed(p,w,keys)
    assert np.allclose(actual[keys],expected[keys],atol=1e-12)
    assert np.max(np.linalg.norm(actual[keys,:3,3]-w[keys,:3,3],axis=1))<.005
    assert np.array_equal(actual[:,:3,:3],w[:,:3,:3])
    outside=np.ones(len(w),bool);outside[keys]=False
    assert np.array_equal(actual[outside],w[outside])
    assert np.array_equal(w,original)
    assert np.allclose(project_fixed(p,actual,keys),actual,atol=1e-12)


@pytest.mark.parametrize('rolling',[False,True])
@pytest.mark.parametrize('height',[-.001,.004])
def test_fixed_keys_no_longer_create_position_impulses(rolling,height):
    p,w=fixture();n=len(w);keys=[8,16,24,32]
    if rolling:w[:,:3,:3]=Rotation.from_euler('z',np.linspace(0.,35.,n),degrees=True).as_matrix()
    low=np.min(np.einsum('mj,nij->nmi',p.vertices,w[:,:3,:3])[:,:,1],axis=1)
    w[:,1,3]=height-low
    parent=Constraints(p,w,interior_fraction=.2).project(w)
    target=parent.copy();target[keys]=w[keys]
    z=dict(poses_camera=parent,camera_to_world=np.tile(np.eye(4),(n,1,1)))
    # The scalar outer-band seating formerly left these exact frozen spikes.
    assert np.max(abs(np.diff(target[:,:3,3]-parent[:,:3,3],n=2,axis=0)))==pytest.approx(.002)
    assert new_anomalies(target,parent,.1,DEFAULTS).any()
    fixed=project_fixed(p,target,keys)
    p.cameras=z['camera_to_world']
    p.project_pose=lambda f,pose:Constraints(p,np.repeat(pose[None],n,axis=0)).project(
        np.repeat(pose[None],n,axis=0))[f]
    active=np.ones(n,bool);active[keys]=False
    conditioned=condition_path(z,fixed,[[0,n-1]],{},p,active,set(keys))
    assert np.allclose(conditioned,parent,atol=1e-12)
    assert not new_anomalies(conditioned,parent,.1,DEFAULTS).any()
    assert np.array_equal(conditioned[keys,:3,:3],target[keys,:3,:3])
    assert np.allclose(np.linalg.norm(conditioned[keys,:3,3]-target[keys,:3,3],axis=1),.001)


def test_shared_static_key_satisfies_supports_over_its_whole_interval():
    p,w=fixture(6,projection='contact_ray');w[:,1,3]=.004
    p.cameras[:,0,3]=np.arange(6)*.03
    other=dict(p.relations[0],active=np.arange(6)>=3,minimum=.001,maximum=.005)
    p.relations.append(other)
    # Select an interior static sample, not the interval's old first pose.
    w[2,0,3]=.2
    actual=project_fixed(p,w,[2],static=[(0,5)])
    assert np.allclose(actual,actual[0],atol=1e-12)
    assert np.allclose(Constraints(p,actual,interior_fraction=.2).project(actual),actual,atol=1e-12)
    assert np.array_equal(actual[:,:3,:3],w[:,:3,:3])


def test_no_support_and_observed_flight_are_not_seated():
    p,w=fixture(33);w[:,1,3]=.002
    flight=np.arange(9,24)
    w[flight,1,3]+=.08*np.sin(np.linspace(0.,np.pi,len(flight)))
    p.relations[0]['active'][flight]=False
    # One-sided clearance is still a lower bound, never support attraction.
    p.relations.append(dict(p.relations[0],kind='barrier',active=np.ones(len(w),bool),maximum=None))
    projected=project_fixed(p,w,list(range(len(w))))
    assert np.array_equal(projected,w)
    p.relations=[]
    assert np.array_equal(project_fixed(p,w,list(range(len(w)))),w)


def test_absent_support_does_not_require_projection_geometry():
    # A measurement-only environment may still reject collisions downstream.
    w=np.tile(np.eye(4),(3,1,1));w[:,2,3]=2.
    assert np.array_equal(project_fixed(SimpleNamespace(relations=[]),w,[0,2]),w)


def test_window_entry_seats_raw_fixed_key_before_excluding_it():
    p,w=fixture();n=len(w);w[:,1,3]=.003
    # Keep camera/world identity to isolate the freeze/conditioning boundary.
    cameras=np.tile(np.eye(4),(n,1,1));p.cameras=cameras
    p.project_pose=lambda f,pose:pose.copy()
    p.audit=lambda poses:dict(failed_frames=[],rows=[dict(frame=f,box_penetrations={},
        environment_contacts=[]) for f in range(n)])
    target=w.copy();key=n//2;target[key,1,3]=.004
    source=SimpleNamespace(confidence=np.ones(n),evaluate=lambda poses,frames:[dict(
        local=np.empty((0,3)),pixels=np.empty((0,2)),weight=np.empty(0),iou=1.) for f in frames])
    z=dict(poses_camera=w,camera_to_world=cameras,fps=30.)
    actual,report=fit(z,target,[[0,n-1]],{},p,source,dict(K=cameras[:,:3,:3]),.1,[key],fixed_anchors=[key])
    assert actual[key,1,3]==pytest.approx(.003)
    assert np.array_equal(actual[key,:3,:3],target[key,:3,:3])
    assert not new_anomalies(actual,w,.1,DEFAULTS).any()
    assert np.allclose(report['_conditioned_poses_camera'][key],w[key],atol=1e-12)
    assert report['fixed_anchors']==[key]


def test_seam_repair_seats_boundaries_even_without_a_temporal_flag():
    from obj_retarget.object_refinement.window import repair_seams
    p,w=fixture();n=len(w);w[:,1,3]=.004
    cameras=np.tile(np.eye(4),(n,1,1));p.cameras=cameras
    z=dict(poses_camera=w,camera_to_world=cameras,fps=30.)
    p.project_pose=lambda f,pose:pose.copy()
    p.audit=lambda poses:dict(failed_frames=[],rows=[dict(frame=f,box_penetrations={},
        environment_contacts=[]) for f in range(n)])
    actual,_=repair_seams(z,w,list(range(5,n-5)),{},p,p,.1)
    assert np.allclose(actual[[5,n-6],1,3],.003)
    assert np.array_equal(actual[:5],w[:5])
    assert np.array_equal(actual[n-5:],w[n-5:])


def test_partial_static_boundary_cannot_silently_move_exterior_samples():
    from obj_retarget.object_refinement.window import repair_seams
    p,w=fixture();n=len(w);w[:,1,3]=.004;w[:9]=w[0]
    cameras=np.tile(np.eye(4),(n,1,1));p.cameras=cameras
    z=dict(poses_camera=w,camera_to_world=cameras,fps=30.)
    with pytest.raises(ValueError,match='Expand affected interval'):
        repair_seams(z,w,list(range(5,n)),dict(static_intervals=[[0,8]]),p,None,.1)
