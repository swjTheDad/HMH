"""Runs of one video share the body keypoints of its frames instead of detecting them again."""
import json

import numpy as np

from obj_retarget.humanfit import keypoints


def setup(tmp_path, monkeypatch):
    frames = tmp_path / 'frames'
    frames.mkdir()
    for i in range(3):
        (frames / f'{i:06d}.png').write_bytes(b'x')
    model = tmp_path / 'model.pth'
    model.write_bytes(b'weights')
    runtime = tmp_path / 'runtime.json'
    runtime.write_text(json.dumps(dict(sapiens=dict(python='python', root=str(tmp_path), config=str(model), checkpoint=str(model)))))
    monkeypatch.setattr('obj_retarget.frontend.runtime.load_runtime', lambda path: json.loads(open(path).read()))
    calls = []

    def detect(argv, check=True, **kwargs):
        if argv and argv[0] == 'timeout':
            return type('Res', (), {'returncode': 0, 'stdout': b'x'})()
        calls.append(argv)
        boxes = np.load(argv[3])
        np.savez_compressed(argv[4], keypoints=np.full((len(boxes), 17, 2), float(len(calls))), scores=np.ones((len(boxes), 17)))
    monkeypatch.setattr(keypoints.subprocess, 'run', detect)
    people = np.zeros((3, 8, 8), bool)
    people[:, 2:6, 2:6] = True
    return frames, runtime, people, calls, model


def test_a_second_run_of_the_same_video_copies_the_first_runs_keypoints(tmp_path, monkeypatch):
    frames, runtime, people, calls, model = setup(tmp_path, monkeypatch)
    shared = tmp_path / 'session' / 'geometry_cache'
    first = keypoints.extract(frames, (16, 16), people, tmp_path / 'body', runtime, shared=shared)
    second = keypoints.extract(frames, (16, 16), people, tmp_path / 'fit', runtime, shared=shared)
    assert len(calls) == 1 and second.parent.name == 'fit'
    with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
        assert all(np.array_equal(a[k], b[k]) for k in a.files) and str(b['key']) == str(a['key'])
    assert keypoints.extract(frames, (16, 16), people, tmp_path / 'fit', runtime, shared=shared) == second and len(calls) == 1
    assert not list((shared / 'keypoints').glob('*.part'))


def test_other_boxes_another_model_or_new_frames_are_detected_again(tmp_path, monkeypatch):
    frames, runtime, people, calls, model = setup(tmp_path, monkeypatch)
    shared = tmp_path / 'cache'
    keypoints.extract(frames, (16, 16), people, tmp_path / 'a', runtime, shared=shared)
    moved = people.copy()
    moved[:, 2:6, 2:7] = True                                       # another person mask: other boxes
    keypoints.extract(frames, (16, 16), moved, tmp_path / 'b', runtime, shared=shared)
    assert len(calls) == 2
    model.write_bytes(b'other weights!')                            # the checkpoint was replaced
    keypoints.extract(frames, (16, 16), people, tmp_path / 'c', runtime, shared=shared)
    assert len(calls) == 3
    (frames / '000003.png').write_bytes(b'x')                       # the frames folder changed
    keypoints.extract(frames, (16, 16), np.concatenate([people, people[:1]]), tmp_path / 'd', runtime, shared=shared)
    assert len(calls) == 4
    keypoints.extract(frames, (16, 16), people, tmp_path / 'e', runtime)          # no shared folder: as before
    assert len(calls) == 5 and len(list((shared / 'keypoints').glob('*.npz'))) == 4


def test_keypoints_the_preparation_made_of_these_frames_are_taken_not_detected_again(tmp_path, monkeypatch):
    frames, runtime, people, calls, model = setup(tmp_path, monkeypatch)
    prepared = keypoints.extract(frames, (16, 16), people, tmp_path / 'preparation', runtime)       # the main preparation's
    shared = tmp_path / 'session' / 'geometry_cache'
    first = keypoints.extract(frames, (16, 16), people, tmp_path / 'body', runtime, shared=shared, known=[prepared])
    assert len(calls) == 1
    with np.load(prepared, allow_pickle=False) as a, np.load(first, allow_pickle=False) as b:
        assert all(np.array_equal(a[k], b[k]) for k in a.files)
    keypoints.extract(frames, (16, 16), people, tmp_path / 'fit', runtime, shared=shared)         # and the session shares them on
    assert len(calls) == 1
    moved = people.copy()
    moved[:, 2:6, 2:7] = True                                       # other boxes than the preparation's: detected
    keypoints.extract(frames, (16, 16), moved, tmp_path / 'other', runtime, shared=shared, known=[prepared, tmp_path / 'missing.npz'])
    assert len(calls) == 2
