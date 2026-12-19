import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from obj_retarget.workflow import object_continuity as temporal


def poses(n=61):
    p=np.repeat(np.eye(4)[None],n,axis=0);p[:,2,3]=3.
    return p


def measurement(i,p):
    return dict(loss=.2,iou=.8,depth_error=.01,valid_depth_pixels=100)


def guard(p,measure=measurement,extent=1.):
    return temporal.EvidenceGuard(measure,[measurement(i,x) for i,x in enumerate(p)],p.copy(),extent,temporal.settings())


def test_impulsive_translation_and_rotation_are_repaired_without_moving_other_frames():
    p=poses();p[:,0,3]=np.arange(len(p))*.003
    p[30,2,3]+=.12;p[30,:3,:3]=Rotation.from_euler('y',18,degrees=True).as_matrix()
    q,report=temporal.cleanup(p,np.repeat(np.eye(4)[None],len(p),0),np.ones(len(p),bool),30,1,guard(p),temporal.settings())
    assert any(r['accepted'] for r in report['windows'])
    assert np.linalg.norm(np.diff(q[:,:3,3],axis=0),axis=1).max()<.06
    assert np.rad2deg(np.linalg.norm(temporal.angular_steps(q),axis=1)).max()<10
    np.testing.assert_array_equal(p[:20],q[:20]);np.testing.assert_array_equal(p[41:],q[41:])
    np.testing.assert_allclose(q[:,:3,:3]@q[:,:3,:3].transpose(0,2,1),np.broadcast_to(np.eye(3),(len(q),3,3)),atol=1e-12)


def test_actual_smooth_fast_motion_and_camera_motion_are_not_flattened():
    world=poses();t=np.arange(len(world));world[:,0,3]=.0002*t*t
    world[:,:3,:3]=Rotation.from_euler('z',t*4,degrees=True).as_matrix()
    c2w=poses();c2w[:,:3,3]=0;c2w[:,0,3]=.05*np.sin(t)
    c2w[:,:3,:3]=Rotation.from_euler('y',t*2,degrees=True).as_matrix()
    camera=np.linalg.inv(c2w)@world
    out,report=temporal.cleanup(camera,c2w,np.ones(len(t),bool),30,1,guard(camera),temporal.settings())
    np.testing.assert_array_equal(out,camera)
    assert not report['windows']


def test_source_evidence_can_veto_smoothing():
    p=poses();p[30,0,3]=.1
    def measure(f,q):
        r=measurement(f,q)
        if not np.allclose(q,p[f]):r.update(iou=.2,loss=1.4)
        return r
    q,r=temporal.cleanup(p,np.repeat(np.eye(4)[None],len(p),0),np.ones(len(p),bool),30,1,guard(p,measure),temporal.settings())
    np.testing.assert_array_equal(p,q)
    assert all(not x['accepted'] for x in r['windows'])


@pytest.mark.parametrize('frame',[0,29])
def test_automatic_cleanup_repairs_endpoint_without_spreading_its_error(frame):
    p=poses(30);p[frame,0,3]=.12
    p[frame,:3,:3]=Rotation.from_euler('y',20,degrees=True).as_matrix()
    flags=temporal.anomaly_flags(p,1,temporal.settings())
    assert flags[frame]
    q,report=temporal.cleanup(p,np.repeat(np.eye(4)[None],30,0),np.ones(30,bool),30,1,guard(p),temporal.settings())
    assert any(r['accepted'] for r in report['windows'])
    assert np.max(np.abs(q[:,0,3]))<1e-7
    assert np.degrees(Rotation.from_matrix(q[:,:3,:3]).magnitude()).max()<1e-6
    untouched=slice(10,None) if frame==0 else slice(None,20)
    np.testing.assert_array_equal(q[untouched],p[untouched])


def test_quiet_tail_jump_not_hidden_by_noisy_earlier_motion():
    p=poses(160);angle=np.zeros(160);angle[:100]=np.where(np.arange(100)%2,18,-18)
    angle[100:]=np.arange(60)*.5;angle[-2:]+=9
    p[:,:3,:3]=Rotation.from_euler('y',angle,degrees=True).as_matrix()
    flags=temporal.anomaly_flags(p,1,temporal.settings())
    assert flags[-2] and flags[-3]


def test_endpoint_candidate_still_requires_source_support():
    p=poses(30);p[-1,0,3]=.12
    def reject(f,q):return dict(loss=9.,iou=.1,depth_error=.01,valid_depth_pixels=100)
    q,report=temporal.cleanup(p,np.repeat(np.eye(4)[None],30,0),np.ones(30,bool),30,1,guard(p,reject),temporal.settings())
    np.testing.assert_array_equal(q,p)
    assert not any(r['accepted'] for r in report['windows'])


def test_no_filter_across_missing_objects_or_declared_cut():
    p=poses();p[20:,0,3]=.1;visible=np.ones(len(p),bool);visible[19:21]=False
    q,_=temporal.cleanup(p,np.repeat(np.eye(4)[None],len(p),0),visible,30,1,guard(p),temporal.settings())
    np.testing.assert_array_equal(p,q)
    q,_=temporal.cleanup(p,np.repeat(np.eye(4)[None],len(p),0),np.ones(len(p),bool),30,1,guard(p),temporal.settings({'break_frames':[20]}))
    np.testing.assert_array_equal(p,q)


@pytest.mark.parametrize('scale',[.01,1,100])
def test_cleanup_is_invariant_to_source_units(scale):
    p=poses();p[30,2,3]+=.12;p[:,:3,3]*=scale
    q,_=temporal.cleanup(p,np.repeat(np.eye(4)[None],len(p),0),np.ones(len(p),bool),30,scale,guard(p,extent=scale),temporal.settings())
    assert np.max(np.abs(q[:,2,3]/scale-3))<.06


def test_a_slow_frame_rate_does_not_turn_real_motion_into_jumps():
    """An object at rest that is set moving at a quarter of its length a second, filmed at 30 and at 10 frames a second:
    the same start makes three times the step, and nine times less often, at the slower rate. Told the rate, the floors
    follow the frame time and nothing is flagged; read as 30 frames a second, the slower clip's start looks like a jump."""
    def clip(fps):
        t=np.arange(0,2.,1/fps);p=np.repeat(np.eye(4)[None],len(t),0)
        p[:,0,3]=.25*np.maximum(0,t-1)                                          # at rest, then moving steadily
        return p
    config=temporal.settings()
    assert not temporal.anomaly_flags(clip(30.),1.,config,30.).any()
    assert temporal.anomaly_flags(clip(10.),1.,config).any()                    # the old reading: frames of 1/30 s
    assert not temporal.anomaly_flags(clip(10.),1.,config,10.).any()
    jump=clip(60.);jump[70:,0,3]+=.05                                           # a real jump is one at any rate
    assert temporal.anomaly_flags(jump,1.,config,60.)[69:71].any()
    assert np.array_equal(temporal.anomaly_flags(jump,1.,config,60.),temporal.anomaly_flags(jump,1.,config))
