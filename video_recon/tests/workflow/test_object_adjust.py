"""Geometry regressions for directed edits; fixtures are not visual approvals."""
import numpy as np
import pytest
from obj_retarget.object_refinement.adjust import image_guidance, target_errors
from obj_retarget.object_refinement.source import pack
from obj_retarget.object_refinement.solver import solve_step, timeline
from obj_retarget.object_refinement.diagnostics import tracking_windows


def test_static_key_fit_is_independent_of_static_interval_duration():
    from scipy.spatial.transform import Rotation
    from obj_retarget.object_refinement.adjust import pose_reference_weights
    angles=[]
    for n in [4,40]:
        poses=np.tile(np.eye(4),(n,1,1));poses[:,2,3]=2.
        cameras=np.tile(np.eye(4),(n,1,1))
        K=np.tile([[200.,0,100.],[0,200.,100.],[0,0,1.]],(n,1,1))
        points=np.array([[-.3,-.2,0.],[.3,-.2,0.],[.3,.2,0.],[-.3,.2,0.]])
        wanted=points@Rotation.from_euler('z',10,degrees=True).as_matrix().T+[0,0,2.]
        uv=wanted@K[0].T;uv=uv[:,:2]/uv[:,2:]
        guidance=dict(frame=np.zeros(4,int),local=points,pixels=uv,weight=np.ones(4),K=K)
        mapping,second,third=timeline(n,static=[(0,n-1)])
        result,_=solve_step(poses,cameras,guidance,1.,30.,mapping,second,third,
            options=dict(acceleration=0.,jerk=0.,prior=0.,inner_evaluations=50,
                         rotation_step_deg=20.,translation_step=.1),
            pose_reference=poses,pose_weights=pose_reference_weights(mapping))
        angles.append(Rotation.from_matrix(result[0,:3,:3]).as_rotvec()[2])
        assert np.array_equal(result,np.repeat(result[:1],n,axis=0))
    assert angles[0]>.1
    assert angles[0]==pytest.approx(angles[1],abs=1e-5)


def test_subset_correspondences_keep_global_frame_numbers():
    rows=[dict(local=np.array([[0.,0.,1.]]),pixels=np.array([[10.,20.]]),
               weight=np.ones(1),target_depth=np.ones(1)) for _ in range(2)]
    K=np.tile(np.eye(3),(12,1,1));confidence=np.ones(12);confidence[9]=0
    result=pack(rows,K,confidence,frames=[3,9])
    assert result['frame'].tolist()==[3]
    assert len(result['K'])==12


def test_surface_pixel_targets_drive_rigid_pose_and_preserve_exterior():
    vertices=np.array([[-.4,-.4,0],[.4,-.4,0],[.4,.4,0],[-.4,.4,0]])
    faces=np.array([[0,1,2],[0,2,3]])
    camera=np.tile(np.eye(4),(9,1,1));pose=camera.copy();pose[:,2,3]=2.
    z=dict(poses_camera=pose,camera_to_world=camera)
    K=np.tile(np.array([[200.,0,100],[0,200,100],[0,0,1]]),(9,1,1))
    pixels=[[80,80],[120,80],[120,120],[80,120]]
    moves=[dict(frame=4,from_xy=p,to_xy=[p[0]+6,p[1]-3]) for p in pixels]
    guidance,markers=image_guidance(vertices,faces,z,moves,K,np.array([200,200]))
    mapping,second,third=timeline(9,intervals=[[4,4]],halo=0)
    out,_=solve_step(pose,camera,guidance,1.,30.,mapping,second,third,
        options=dict(acceleration=0.,jerk=0.,translation_step=.1,inner_evaluations=20))
    assert max(target_errors(out,guidance))<.1
    assert np.array_equal(out[np.arange(9)!=4],pose[np.arange(9)!=4])
    assert np.allclose(np.linalg.det(out[:,:3,:3]),1.)
    assert all(np.isclose(sum(r['marker']['barycentric']),1.) for r in markers)
    with pytest.raises(ValueError,match='misses'):
        image_guidance(vertices,faces,z,[dict(frame=4,from_xy=[0,0],to_xy=[10,10])],K,np.array([200,200]))


def test_tracking_queue_keeps_missing_evidence_and_recovery_separate():
    frames=[dict(frame=i,status='tracked') for i in range(8)]
    frames[0]['status']=frames[1]['status']='unobserved'
    frames[5]['status']='poor_fit';frames[6]['recovery']=True
    result=tracking_windows(dict(frames=frames))
    assert [r['interval'] for r in result]==[[0,1],[5,5],[6,6]]
    assert result[-1]['reasons']==['recovery']


def test_finite_edge_target_constrains_across_edge_without_inventing_point_identity():
    from obj_retarget.object_refinement.solver import image_residual
    xy=np.array([[7.,3.],[-2.,3.],[12.,3.],[4.,5.]])
    segments=np.array([[[0.,0.],[10.,0.]]]*3+[[[1.,2.],[1.,2.]]])
    result=image_residual(xy,segments.mean(1),segments)
    assert np.allclose(result,[[0,3],[-2,3],[2,3],[3,3]])
    # Rigid translation of the measured image coordinate system is irrelevant.
    shift=np.array([23.,-8.])
    assert np.allclose(image_residual(xy+shift,segments.mean(1)+shift,segments+shift),result)


def test_supporting_line_does_not_shorten_a_partly_occluded_edge():
    from obj_retarget.object_refinement.solver import image_residual
    xy=np.array([[-40.,3.],[70.,3.],[5.,3.]])
    segments=np.tile([[[0.,0.],[10.,0.]]],(3,1,1))
    assert np.allclose(image_residual(xy,segments.mean(1),segments,[True]*3),[[0.,3.]]*3)
    # An identified endpoint remains bounded even beside an unbounded line.
    assert np.allclose(image_residual(xy,segments.mean(1),segments,[True,False,True]),
                       [[0.,3.],[60.,3.],[0.,3.]])


def test_persistent_surface_marker_uses_viewed_reference_not_erroneous_target_pose():
    vertices=np.array([[-.4,-.4,0],[.4,-.4,0],[.4,.4,0],[-.4,.4,0]])
    faces=np.array([[0,1,2],[0,2,3]])
    pose=np.tile(np.eye(4),(2,1,1));pose[:,2,3]=2.;pose[1,0,3]=1.
    K=np.tile(np.array([[200.,0,100],[0,200,100],[0,0,1]]),(2,1,1))
    z=dict(poses_camera=pose)
    move=dict(frame=1,reference_frame=0,from_xy=[80,80],to_xy=[86,77])
    guidance,markers=image_guidance(vertices,faces,z,[move],K,np.array([200,200]))
    assert np.allclose(guidance['local'],[[-.2,-.2,0.]])
    assert guidance['frame'].tolist()==[1] and markers[0]['reference_frame']==0
    # The same pixel misses the displaced target pose: rebinding there would
    # discard the actual cross-time material correspondence.
    with pytest.raises(ValueError,match='misses'):
        image_guidance(vertices,faces,z,[dict(move,reference_frame=1)],K,np.array([200,200]))


def test_interior_model_landmark_does_not_bind_to_visible_surface():
    vertices=np.array([[x,y,z] for x in [-1.,1.] for y in [-1.,1.] for z in [-.2,.2]])
    poses=np.tile(np.eye(4),(2,1,1));poses[:,2,3]=3.
    K=np.tile(np.array([[100.,0,100],[0,100,100],[0,0,1]]),(2,1,1))
    move=dict(frame=1,reference_frame=0,local_point=[0.,0.,0.],to_xy=[100.,100.])
    guidance,records=image_guidance(vertices,np.empty((0,3),int),dict(poses_camera=poses),
                                    [move],K,np.array([200,200]))
    assert records[0]['marker']['kind']=='local_landmark'
    assert np.array_equal(guidance['local'],[[0.,0.,0.]])
    assert target_errors(poses,guidance)==[0.]
    with pytest.raises(ValueError,match='mesh bounds'):
        image_guidance(vertices,np.empty((0,3),int),dict(poses_camera=poses),
                       [dict(move,local_point=[2.,0.,0.])],K,np.array([200,200]))


def test_local_ambiguous_landmark_fit_keeps_unobserved_geometry_near_parent():
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation
    from obj_retarget.object_refinement.adjust import fit_target_keys
    vertices=np.array([[x,y,z] for x in [-.1,.1] for y in [-.02,.02] for z in [-.4,.4]])
    pose=np.eye(4)[None];pose[:,2,3]=2.
    K=np.array([[[200.,0,100],[0,200,100],[0,0,1]]])
    z=dict(poses_camera=pose,camera_to_world=np.eye(4)[None],fps=np.array(30.))
    # One visible point leaves rotation/depth unconstrained. A small image
    # correction must not turn that into a large change to the hidden object.
    guidance,_=image_guidance(vertices,np.empty((0,3),int),z,
        [dict(frame=0,local_point=[0.,0.,0.],to_xy=[105.,103.])],K,np.array([200,200]))
    priors=SimpleNamespace(vertices=vertices,sampled=np.arange(8),relations=[],boxes=[],
        project_pose=lambda f,p,projection:p,
        measure=lambda f,p,full:dict(physical_valid=True))
    result,_=fit_target_keys(z,guidance,priors,.8,local=True)
    assert max(target_errors(result,guidance))<.2
    assert Rotation.from_matrix(result[0,:3,:3]).magnitude()<1e-6
    assert abs(result[0,2,3]-2.)<.01


def test_fitted_key_is_seated_before_becoming_a_displayed_anchor(monkeypatch):
    """A final image step may leave a small feasible translation-only error."""
    from types import SimpleNamespace
    from obj_retarget.object_refinement import adjust as module
    vertices=np.array([[x,y,z] for x in [-.1,.1] for y in [-.1,.1] for z in [-.1,.1]])
    poses=np.tile(np.eye(4),(2,1,1));poses[:,2,3]=2.;poses[:,1,3]=.1
    K=np.tile([[200.,0,100],[0,200.,100],[0,0,1.]],(2,1,1))
    z=dict(poses_camera=poses,camera_to_world=np.tile(np.eye(4),(2,1,1)),fps=np.array(30.))
    guidance,_=image_guidance(vertices,np.empty((0,3),int),z,
        [dict(frame=1,local_point=[0.,0.,0.],to_xy=[100.,110.])],K,np.array([200,200]))
    def project(frame,pose,projection):
        result=pose.copy();result[1,3]=max(.1,result[1,3]);return result
    def measure(frame,pose,full):
        gap=pose[1,3]-.1;error=max(0.,-gap)
        return dict(physical_valid=error<1e-7,environment_loss=error**2,
            box_penetrations={'floor':error},
            max_environment_penetration=error,environment_contacts=[
                dict(name='support',kind='gap',gap=gap,violation=error,hard=True)])
    priors=SimpleNamespace(vertices=vertices,sampled=np.arange(8),relations=[],boxes=[],
                          tolerance=.001,project_pose=project,measure=measure)
    def final_image_step(world,*args,**kwargs):
        result=world.copy();result[1,1,3]=.0997;return result,{}
    monkeypatch.setattr(module,'solve_step',final_image_step)
    result,report=module.fit_target_keys(z,guidance,priors,.2,iterations=1)
    assert np.array_equal(result[0],poses[0])
    assert report['physical'][0]['physical_valid']
    assert result[1,1,3]==pytest.approx(.1)
    assert max(report['errors_pixels'])<1e-7


def test_position_edit_keeps_rotations_and_unselected_frames_exact():
    from scipy.spatial.transform import Rotation
    poses=np.tile(np.eye(4),(7,1,1));poses[:,2,3]=2.
    poses[:,:3,:3]=Rotation.from_euler('xyz',[.3,-.2,.5]).as_matrix()
    cameras=np.tile(np.eye(4),(7,1,1))
    K=np.tile([[200.,0,100],[0,200.,100],[0,0,1.]],(7,1,1))
    point=np.array([[.1,.08,.2]])
    camera_point=point@poses[3,:3,:3].T+poses[3,:3,3]
    uv=camera_point@K[3].T;uv=uv[:,:2]/uv[:,2:]
    guidance=dict(frame=np.array([3]),local=point,pixels=uv+[[5.,-3.]],
                  weight=np.ones(1),K=K)
    mapping,second,third=timeline(7,intervals=[[3,3]],halo=0)
    result,report=solve_step(poses,cameras,guidance,1.,30.,mapping,second,third,
        options=dict(parameter_mask=[True]*3+[False]*3,inner_evaluations=30,
                     acceleration=0.,jerk=0.,translation_step=.1))
    assert report['variables']==3
    assert np.array_equal(result[:,:3,:3],poses[:,:3,:3])
    assert np.array_equal(result[[0,1,2,4,5,6]],poses[[0,1,2,4,5,6]])
    assert target_errors(result,guidance)[0]<.1


def test_admissible_occlusion_box_has_no_invented_target_inside():
    from obj_retarget.object_refinement.solver import image_residual
    xy=np.array([[4.,5.],[7.,8.],[2.,5.],[7.,12.]])
    boxes=np.tile([3.,4.,9.,10.],(4,1))
    residual=image_residual(xy,np.zeros_like(xy),boxes=boxes)
    assert np.array_equal(residual,[[0.,0.],[0.,0.],[-1.,0.],[0.,2.]])
