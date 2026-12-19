import copy
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from obj_retarget.workflow.shared_environment import instance, prepare, common_scene
from obj_retarget.workflow.io import read, write


def test_similarity_preserves_contacts_and_finite_boxes():
    R = Rotation.from_rotvec([.3, -.7, .4]).as_matrix(); t = np.array([2., -3., .7]); s = 1.4
    scene = dict(ground=dict(point_world=[0, 0, 2], normal_world=[0, 0, 1]),
                 obstacles=[dict(center_world=[2, 1, 3], rotation_world=np.eye(3).tolist(), half_size_world=[1, .1, 2])],
                 surfaces=dict(seat=dict(point_world=[0, 0, 3], normal_world=[0, 0, 1])))
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    original = copy.deepcopy(scene)
    result = instance(scene, dict(source_to_task_scale=s, source_to_task_rigid=T.tolist()))
    assert scene == original
    point = (np.array([.3, .1, 2])-t)@R/s
    assert abs((point-result['ground']['point_world'])@result['ground']['normal_world']) < 1e-12
    box = result['obstacles'][0]
    assert np.allclose(s*(np.asarray(box['center_world'])@R.T)+t, [2, 1, 3])
    assert np.allclose(R@box['rotation_world'], np.eye(3))
    assert np.allclose(s*np.asarray(box['half_size_world']), [1, .1, 2])
    assert np.allclose(s*(np.asarray(result['surfaces']['seat']['point_world'])@R.T)+t, [0, 0, 3])


def test_common_geometry_reused_camera_gauge_required(tmp_path):
    scene = tmp_path/'source.json'; write(scene, dict(ground=dict(point_world=[0, 0, 0], normal_world=[0, 0, 1], confidence=.7), obstacles=[]))
    cameras = tmp_path/'cameras.npz'; obs = tmp_path/'obs.npz'; ids = np.arange(3); c2w = np.tile(np.eye(4), (3, 1, 1))
    K = np.tile([[300., 0, 320], [0, 300, 180], [0, 0, 1]], (3, 1, 1))
    half = K.copy(); half[:, :2] /= 2                                       # the same camera on a half-size grid
    np.savez(cameras, frame_ids=ids, c2w=c2w, K=half); np.savez(obs, frame_ids=ids, c2w=c2w, K=K)
    reg = tmp_path/'registration.json'
    write(reg, dict(episode_id='a', status='accepted', source_to_task_scale=1., source_to_task_rigid=np.eye(4).tolist(), cameras=str(cameras)))
    config = dict(shared_environment=dict(scene=str(scene), registrations={'a':str(reg)}))
    spec = dict(config=config, workflow_root=str(tmp_path/'run'), episode=dict(episode_id='a'),
                dependencies=dict(observations=dict(path=str(obs))), output=str(tmp_path/'output'))
    result = prepare(spec); common = common_scene(config, tmp_path/'run')
    assert result['shared_scene'] == common['path']
    assert len(list((tmp_path/'run/shared_environment').glob('v*'))) == 1
    focal = K.copy(); focal[:, 0, 0] *= 1.1; np.savez(obs, frame_ids=ids, c2w=c2w, K=focal)
    with pytest.raises(ValueError, match='intrinsics'): prepare(spec)
    c2w[1, 0, 3] = .1; np.savez(obs, frame_ids=ids, c2w=c2w, K=K)
    with pytest.raises(ValueError, match='camera gauge'): prepare(spec)
    value = read(scene); value['ground']['point_world'][2] = .555; write(scene, value)
    revised = common_scene(config, tmp_path/'run')
    assert revised['path'] != common['path']
    assert read(common['path'])['ground']['point_world'][2] == 0


def test_observations_take_the_registered_focal_length(tmp_path, monkeypatch):
    from obj_retarget import observations as module
    from obj_retarget.workflow.backend import observations
    ids = np.arange(3); c2w = np.tile(np.eye(4), (3, 1, 1))
    da3 = np.tile([[322., 0, 320], [0, 323, 180], [0, 0, 1]], (3, 1, 1))
    monkeypatch.setattr(module, 'build', lambda c: (dict(K=da3.copy(), c2w=c2w, frame_ids=ids), {}))
    refit = np.tile([[225., 0, 252], [0, 224, 140], [0, 0, 1]], (3, 1, 1))     # on a 504 x 280 grid
    cameras = tmp_path/'cameras.npz'; np.savez(cameras, frame_ids=ids, c2w=c2w, K=refit)
    reg = tmp_path/'registration.json'; write(reg, dict(cameras=str(cameras)))
    spec = dict(config=dict(shared_environment=dict(scene='unused', registrations={'a': str(reg)})),
                episode=dict(episode_id='a', video='v.mp4'), output=str(tmp_path),
                dependencies=dict(mask_review=dict(masks='m.h5', group='g'), da3=dict(dir='d'), frames=dict(frames_dir='f')))
    result = observations(spec)
    assert np.allclose(np.load(result['path'])['K'][2], [[225*640/504, 0, 320], [0, 224*360/280, 180], [0, 0, 1]])
    assert result['intrinsics']['cameras'] == str(cameras.resolve())
    np.savez(cameras, frame_ids=ids, c2w=c2w+.1, K=refit)
    with pytest.raises(ValueError, match='camera gauge'): observations(spec)
    spec['config'] = {}
    assert np.allclose(np.load(observations(spec)['path'])['K'], da3)


def test_shared_scene_edit_invalidates_environment_and_handoff(prepared):
    e, _ = prepared
    scene = e.result('test', 'environment')['shared_scene']
    value = read(scene); value['review']['status'] = 'edited after the handoff'; write(scene, value)
    stale = e.refresh('test')
    assert 'environment' in stale and 'handoff' in stale and 'human' not in stale


# Reuse the existing fully prepared synthetic video fixture, not model outputs.
from test_workflow import prepared
