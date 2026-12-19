import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from obj_retarget.object_refinement.solver import timeline
from obj_retarget.object_refinement.window import condition_support
from obj_retarget.workflow import object_environment as env


@pytest.mark.parametrize('angle,initialization,target_angle,method', [
    (8, False, 0, 'support'), (25, True, 0, 'support'), (25, True, 20, 'support'),
    (25, True, 20, 'keys')])
def test_coupled_support_initialization_seats_both_ends_and_preserves_scope(tmp_path, monkeypatch, angle, initialization, target_angle, method):
    evidence = tmp_path / 'source.png'
    evidence.write_bytes(b'synthetic source evidence')
    scene = tmp_path / 'scene.json'
    scene.write_text('{}')
    monkeypatch.setattr(env, 'load_scene', lambda _: {'objects': []})
    mesh = trimesh.creation.box(extents=[.2, .04, .01])
    groups = {name: np.flatnonzero(sign * mesh.vertices[:, 0] > 0).tolist()
              for name, sign in [('left', -1), ('right', 1)]}
    spec = dict(schema='object-environment-priors/v1', units='motion_world',
                actually_viewed=True, reviewer='synthetic-test',
                evidence=[dict(path=str(evidence), sha256=env.sha256(evidence))],
                scene=str(scene), scene_sha256=env.sha256(scene), groups=groups,
                relations=[dict(name=name, kind='gap', basis='synthetic support',
                    intervals=[[0, 4]], group=name, minimum=0., maximum=.006,
                    surface=dict(normal=[0, 0, 1], point=[0, 0, 1]))
                    for name in groups])
    cameras = np.repeat(np.eye(4)[None], 5, axis=0)
    cameras[:, 0, 3] = np.arange(5) * .01
    priors = env.EnvironmentPriors(spec, mesh, 1., cameras)
    target = np.repeat(np.eye(4)[None], 5, axis=0)
    target[:, 2, 3] = 1.008
    world = target.copy()
    world[:4, :3, :3] = Rotation.from_euler('y', angle, degrees=True).as_matrix()
    for f in range(4):
        world[f] = cameras[f] @ priors.project_pose(f, np.linalg.inv(cameras[f]) @ world[f])
    assert priors.audit(np.linalg.inv(cameras) @ world)['failed_frames']
    K = np.repeat(np.diag([200., 200., 1.])[None], 5, axis=0)
    frames = np.repeat([0, 2, 3], len(mesh.vertices))
    local = np.tile(mesh.vertices, (3, 1))
    desired = np.linalg.inv(cameras) @ target
    desired[:4, :3, :3] = Rotation.from_euler('y', target_angle, degrees=True).as_matrix()
    points = np.einsum('nij,nj->ni', desired[frames, :3, :3], local) + desired[frames, :3, 3]
    pixels = np.einsum('nij,nj->ni', K[frames], points)
    guidance = dict(frame=frames, local=local, pixels=pixels[:, :2]/pixels[:, 2:],
                    weight=np.full(len(frames), 4. if target_angle else .1), K=K)
    if method == 'keys':
        from obj_retarget.object_refinement.adjust import fit_target_keys
        original = np.linalg.inv(cameras) @ world
        result, report = fit_target_keys(dict(poses_camera=original, camera_to_world=cameras,
            fps=np.array(30.)), guidance, priors, .2, iterations=3, local=False)
        assert set(priors.audit(result)['failed_frames']) <= {1}
        assert np.array_equal(result[[1, 4]], original[[1, 4]])
        assert report['accepted'] is False
        return
    mapping, second, third = timeline(5, [[0, 2]], [[0, 3]], halo=0)
    result, history = condition_support(world, cameras, mapping, second, third,
        priors, .2, 30., guidance, initialization=initialization)
    assert history and priors.audit(np.linalg.inv(cameras) @ result)['failed_frames'] == []
    assert np.array_equal(result[4], world[4])
    assert np.array_equal(result[:3], np.repeat(result[:1], 3, axis=0))


@pytest.mark.parametrize('span_angle,shaft_angle,gauge_angle', [(20, 30, 0), (-40, 60, 35)])
def test_viewed_support_seed_recovers_rigid_branch(tmp_path, monkeypatch, span_angle, shaft_angle, gauge_angle):
    from obj_retarget.object_refinement.support_seed import initialize
    evidence = tmp_path / 'source.png'
    evidence.write_bytes(b'synthetic viewed support span and shaft')
    scene = tmp_path / 'scene.json'
    scene.write_text('{}')
    monkeypatch.setattr(env, 'load_scene', lambda _: {'objects': []})
    head = trimesh.creation.box(extents=[.2, .02, .02])
    head.apply_translation([0, 0, -.2])
    mesh = trimesh.util.concatenate([head, trimesh.creation.box(extents=[.015, .015, .4])])
    gauge = np.eye(4)
    gauge[:3, :3] = Rotation.from_euler('xyz', [gauge_angle, 10, -15], degrees=True).as_matrix()
    gauge[:3, 3] = [.2, -.1, .3]
    normal = np.array([0., -1., 0.])
    surface = np.array([0., .4, 0.])
    spec = dict(schema='object-environment-priors/v1', units='motion_world', actually_viewed=True,
        reviewer='synthetic-test', evidence=[dict(path=str(evidence), sha256=env.sha256(evidence))],
        scene=str(scene), scene_sha256=env.sha256(scene), groups=dict(head=list(range(len(head.vertices)))),
        relations=[dict(name='floor', kind='gap', basis='synthetic support', intervals=[[0, 0]],
            group='head', minimum=0., maximum=.006,
            surface=dict(normal=(gauge[:3,:3]@normal).tolist(),
                         point=(gauge[:3,:3]@surface+gauge[:3,3]).tolist()))])
    physics = env.EnvironmentPriors(spec, mesh, 1., gauge[None])
    phi, theta = np.deg2rad([span_angle, shaft_angle])
    span = np.array([np.cos(phi), 0., np.sin(phi)])
    axis = normal*np.cos(theta)+np.cross(span, normal)*np.sin(theta)
    local_basis = np.column_stack([[1.,0,0], [0.,0,1], [0.,-1,0]])
    R = np.column_stack([span, axis, np.cross(span, axis)])@local_basis.T
    centre = np.array([0., 0., -.2])
    height = -np.min((mesh.vertices[:len(head.vertices)]-centre)@R.T@normal)
    midpoint = np.array([0., .4, 1.2])+normal*height
    expected = np.eye(4)
    expected[:3,:3] = R
    expected[:3,3] = midpoint-R@centre
    K = np.array([[500.,0,320], [0,500.,240], [0,0,1.]])
    def project(points):
        uv = (points@R.T+expected[:3,3])@K.T
        return uv[:,:2]/uv[:,2:]
    points = np.array([[-.09,0,-.2], [.09,0,-.2]])
    line = project(np.array([[0.,0,-.05], [0.,0,.1]]))
    seed = dict(local_points=points.tolist(), local_axis=[0.,0,1], relation='floor', groups=['head'],
        samples={'0':dict(span_pixels=project(points).tolist(), axis_line=line.tolist(),
                          axis_direction=(line[1]-line[0]).tolist())})
    before = physics.vertices.copy()
    pose, report = initialize(physics, 0, K, seed)
    assert np.allclose(pose, expected, atol=1e-8)
    assert np.array_equal(physics.vertices, before)
    assert report['physical']['physical_valid']
    assert report['accepted'] is False
    assert abs(report['measured_span']-.18)<1e-8
