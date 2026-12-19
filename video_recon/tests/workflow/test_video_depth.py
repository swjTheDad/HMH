"""video_task/depth.py: a handoff gets MoGe depth scaled onto the scene and a seed tracked on it; init needs it."""
import json

import numpy as np
import pytest

from obj_retarget import scene_depth
from obj_retarget.common import sha256
from obj_retarget.video_task import depth, session
from obj_retarget.video_task.contract import SCHEMA, bound
from obj_retarget.workflow.io import read, write
from test_scene_depth import room


@pytest.fixture
def handoff(tmp_path, monkeypatch):
    """A 3-frame video in a room: DA3 observations that put a 2-unit-deep object at 1.2, MoGe at its own scales."""
    boxes = scene_depth.scene_boxes(room())
    monkeypatch.setattr(scene_depth, 'scene_boxes', lambda scene: boxes)
    n, w, h = 3, 160, 120
    K = np.tile(np.array([[100., 0, 80], [0, 100., 60], [0, 0, 1]]), (n, 1, 1))
    c2w = np.tile(np.eye(4), (n, 1, 1))
    truth = np.tile(scene_depth.box_depth(boxes, K[0], c2w[0], (w, h), stride=1)[2].reshape(h, w), (n, 1, 1))
    truth[:, 50:70, 70:90] = 2.
    masks = np.zeros((n, h, w), np.uint8); masks[:, 50:70, 70:90] = 1
    da3 = truth.copy(); da3[:, 50:70, 70:90] = 1.2
    observations = tmp_path / 'observations.npz'
    np.savez(observations, masks=masks, people=np.zeros_like(masks), K=K, c2w=c2w, frame_ids=np.arange(n),
             depth=da3.astype(np.float32), conf=np.ones((n, h, w), np.float32), rgb=np.zeros((n, h, w, 3), np.uint8),
             fps=np.array(30.))
    video = tmp_path / 'video.mp4'; video.write_bytes(b'video')
    rows = []
    for f, factor in enumerate((.5, 1.3, 2.)):
        path = tmp_path / f'shard{f % 2}' / f'{f:06d}.npz'; path.parent.mkdir(exist_ok=True)
        np.savez(path, depth=(truth[f] / factor).astype(np.float32), mask=np.ones((h, w), bool))
        rows.append(dict(frame=f, path=str(path)))
    index = tmp_path / 'moge3_index.json'
    index.write_text(json.dumps(dict(schema='moge3-index/v1', video_sha256=sha256(video), frames=rows)))
    scene = tmp_path / 'scene_source.json'; scene.write_text(json.dumps(room()))
    seed = tmp_path / 'fp_sam' / 'poses.npz'; seed.parent.mkdir()
    np.savez(seed, poses_camera=np.tile(np.eye(4), (n, 1, 1)))
    write(seed.parent / 'request.json', dict(stage='fp_sam', output=str(seed.parent), config=dict(runtime='old'),
                                             dependencies=dict(observations=dict(path=str(observations)), asset={})))
    h = dict(schema=SCHEMA, episode_id='e1', video=bound(video), frames=dict(frame_count=n), human={},
             object_seed=dict(path=str(seed), method='FP on DA3'), asset={}, observations=dict(path=str(observations)),
             scene=dict(path=str(scene)), registration={}, shared_scale={}, runtime='runtime',
             precomputed=dict(human3r={}, sam3={}, da3={}, moge3=dict(index=str(index))),
             frozen=dict(video=bound(video), observations=bound(observations), object_seed=bound(seed)))
    path = tmp_path / 'handoff.json'; write(path, h)
    return path


def fake_fp(calls):
    def track(request, out, runtime):
        calls.append(dict(request=request, runtime=runtime))
        out.mkdir()
        np.savez(out / 'poses.npz', poses_camera=np.tile(np.eye(4), (3, 1, 1)))
        write(out / 'tracking_diagnostics.json', dict(frames=[dict(frame=f, status='tracked', observation_confidence=1.,
                                                                   iou_after=.9) for f in range(3)]))
        return dict(path=str(out / 'poses.npz'), method='FP on MoGe', initial_frame=0, unobserved_frames=[],
                    failed_frames=[], wall_seconds=1., tracking_diagnostics=str(out / 'tracking_diagnostics.json'))
    return track


def test_the_new_handoff_carries_moge_depth_and_a_seed_tracked_on_it(handoff, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(depth, 'track_seed', fake_fp(calls))
    result = depth.derive(handoff, tmp_path / 'out', runtime='runtime.json', board=False)
    new = read(result['handoff'])
    moge = new['observations']['path']
    assert new['observations']['depth']['source'] == 'moge3' and new['frozen']['observations']['sha256'] == sha256(moge)
    assert new['observations']['depth']['replaced']['path'] == str(read(handoff)['observations']['path'])
    with np.load(moge) as z:
        assert np.allclose(z['depth'][:, 55:65, 75:85], 2., rtol=1e-3)           # DA3 had the object at 1.2
    request = calls[0]['request']
    assert request['dependencies']['observations']['path'] == moge and request['config']['runtime'] == 'runtime.json'
    assert request['output'] == str(tmp_path / 'out' / 'fp_sam') and calls[0]['runtime'] == 'runtime.json'
    assert new['object_seed']['tracked_on'] == 'moge3' and new['frozen']['object_seed']['sha256'] == sha256(new['object_seed']['path'])
    assert read(new['object_seed']['tracking_diagnostics'])['frames'][2]['status'] == 'tracked'

    session.init(result['handoff'], tmp_path / 'session')                         # a video can start from it
    with pytest.raises(ValueError, match='DA3 depth'):
        session.init(handoff, tmp_path / 'refused')
    again = depth.derive(result['handoff'], tmp_path / 'again', board=False)   # built on MoGe already (as P6 does now):
    assert len(calls) == 1 and again['built_in'] == 'observations'               # no depth rebuilt, no FP tracked again
    assert read(again['handoff']) == new and again['seed'] == new['object_seed']['path']
    session.init(again['handoff'], tmp_path / 'session_again')


def test_an_index_of_another_video_is_refused(handoff, tmp_path, monkeypatch):
    monkeypatch.setattr(depth, 'track_seed', fake_fp([]))
    index = read(handoff)['precomputed']['moge3']['index']
    value = read(index); value['video_sha256'] = 'other'; write(index, value)
    with pytest.raises(ValueError, match='another video'):
        depth.derive(handoff, tmp_path / 'out', board=False)
    assert not (tmp_path / 'out').exists()


def test_p6_builds_the_observations_on_moge_depth_scaled_onto_the_scene(tmp_path, monkeypatch):
    """P6 by default: the observations every later step reads (the asset's size, the FP seed, the person's scale) carry
    MoGe depth scaled onto the shared scene, DA3's kept beside; with "observation_depth": "da3", or without MoGe or a
    scene to scale onto, DA3's."""
    from obj_retarget import observations as O, scene as SC
    from obj_retarget.batch_environment import delivery
    from obj_retarget.workflow import backend, shared_environment
    boxes = scene_depth.scene_boxes(room())
    monkeypatch.setattr(scene_depth, 'scene_boxes', lambda scene: boxes)
    n, w, h = 3, 160, 120
    K = np.tile(np.array([[100., 0, 80], [0, 100., 60], [0, 0, 1]]), (n, 1, 1))
    c2w = np.tile(np.eye(4), (n, 1, 1))
    truth = np.tile(scene_depth.box_depth(boxes, K[0], c2w[0], (w, h), stride=1)[2].reshape(h, w), (n, 1, 1))
    truth[:, 50:70, 70:90] = 2.
    masks = np.zeros((n, h, w), np.uint8); masks[:, 50:70, 70:90] = 1
    da3 = truth.copy(); da3[:, 50:70, 70:90] = 1.2                                # DA3 pulls the object closer
    arrays = dict(masks=masks, people=np.zeros_like(masks), K=K, c2w=c2w, frame_ids=np.arange(n), depth=da3.astype(np.float32),
                  conf=np.ones((n, h, w), np.float32), rgb=np.zeros((n, h, w, 3), np.uint8), fps=np.array(30.))
    monkeypatch.setattr(O, 'build', lambda request: ({k: v.copy() for k, v in arrays.items()}, {}))
    video = tmp_path / 'video.mp4'; video.write_bytes(b'video')
    rows = []
    for f, factor in enumerate((.5, 1.3, 2.)):
        path = tmp_path / f'{f:06d}.npz'
        np.savez(path, depth=(truth[f] / factor).astype(np.float32), mask=np.ones((h, w), bool))
        rows.append(dict(frame=f, path=str(path)))
    index = tmp_path / 'moge3_index.json'
    index.write_text(json.dumps(dict(schema='moge3-index/v1', video_sha256=sha256(video), frames=rows)))
    registration = tmp_path / 'registration.json'; registration.write_text('{}')
    monkeypatch.setattr(shared_environment, 'registered_camera', lambda config, eid: None)
    monkeypatch.setattr(shared_environment, 'definition', lambda config: dict(scene='shared.json', registrations={'e1': str(registration)}))
    monkeypatch.setattr(SC, 'load_scene', lambda path: room())
    monkeypatch.setattr(delivery, 'source_scene', lambda scene, reg: scene)
    spec = lambda out, moge, depth=None: dict(output=str(out), episode=dict(episode_id='e1', video=str(video)),
                                              config=dict(image_size=[w, h], **({'observation_depth': depth} if depth else {})),
                                  dependencies=dict(mask_review=dict(masks='m', group='g'), da3=dict(dir='d'),
                                                    frames=dict(frames_dir='f'), **(dict(moge3=dict(index=str(index))) if moge else {})))
    (tmp_path / 'p6').mkdir()
    result = backend.observations(spec(tmp_path / 'p6', True))
    assert result['depth']['source'] == 'moge3' and result['path'].endswith('moge/observations.npz')
    assert result['depth']['replaced']['path'] == str((tmp_path / 'p6' / 'observations_da3.npz').resolve())
    with np.load(result['path']) as z:
        assert np.allclose(z['depth'][:, 55:65, 75:85], 2., rtol=1e-3)               # the object where it is
    assert session_depth_source(result) == 'moge3'
    (tmp_path / 'old').mkdir()
    old = backend.observations(spec(tmp_path / 'old', False))                          # no MoGe: DA3 as before
    assert 'depth' not in old and old['path'].endswith('old/observations.npz')
    (tmp_path / 'da3').mkdir()
    da3 = backend.observations(spec(tmp_path / 'da3', True, 'da3'))                    # asked for: DA3's depth
    assert 'depth' not in da3 and da3['path'].endswith('da3/observations.npz')


def session_depth_source(observations):
    from obj_retarget.video_task.contract import scene_depth
    return scene_depth(dict(observations=observations))
