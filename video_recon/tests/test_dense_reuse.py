"""The whole-body fit reads the hands once, as the person-alone pass did; frozen colour references are readable."""
import json

import numpy as np
import pytest

from obj_retarget.common import sha256
from obj_retarget.humanfit import dense, pipeline
from obj_retarget.humanfit.keys import part_colours


class Clip:
    frames_dir = '/frames'


def fake_boxes(clip, side, options=None):
    return [([0, 0, 10, 10], .3), None] if side == 'left' else [None, ([5, 5, 20, 20], .2)]


def readings(folder, model='hamer'):
    """A finished dense pass in FOLDER/dense for fake_boxes."""
    items = [dict(frame=f, side=side, image=f'/frames/{f:06d}.png', bbox_xyxy=entry[0], confidence=entry[1], basis='source_frame')
             for side in ('left', 'right') for f, entry in enumerate(fake_boxes(None, side)) if entry is not None]
    (folder / 'dense' / 'prediction').mkdir(parents=True)
    (folder / 'dense' / 'items.json').write_text(json.dumps(items, sort_keys=True))
    (folder / 'dense' / 'prediction' / 'anyhand_result.json').write_text(json.dumps(
        dict(reader=model, items=[dict(frame=i['frame'], side=i['side'], joints=[[0, 0, 0]]) for i in items])))


def no_inference(*args, **kwargs):
    raise AssertionError('the readings should have been reused')


def test_predict_reuses_another_runs_readings(tmp_path, monkeypatch):
    monkeypatch.setattr(dense, 'boxes', fake_boxes)
    monkeypatch.setattr('obj_retarget.workflow.backend.model_command', no_inference)
    readings(tmp_path / 'body')
    got = dense.predict(Clip(), tmp_path / 'run', model='hamer', reuse=tmp_path / 'body', log=lambda *a: None)
    assert [(g['frame'], g['side'], g['reader']) for g in got] == [(0, 'left', 'hamer'), (1, 'right', 'hamer')]
    saved = json.loads((tmp_path / 'run' / 'dense' / 'prediction' / 'anyhand_result.json').read_text())
    assert saved['reused_from'].endswith('body/dense')


def test_predict_does_not_reuse_another_model(tmp_path, monkeypatch):
    monkeypatch.setattr(dense, 'boxes', fake_boxes)
    calls = []
    monkeypatch.setattr('obj_retarget.workflow.backend.model_command', lambda *a, **k: calls.append(a) or (_ for _ in ()).throw(RuntimeError('ran')))
    monkeypatch.setattr('obj_retarget.frontend.runtime.load_runtime', lambda path: {})
    readings(tmp_path / 'body', model='anyhand')
    with pytest.raises(RuntimeError, match='ran'):
        dense.predict(Clip(), tmp_path / 'run', model='hamer', reuse=tmp_path / 'body', log=lambda *a: None)
    assert calls


def test_whole_body_inherits_the_person_alone_reader(tmp_path):
    body = tmp_path / 'body'
    body.mkdir()
    (body / 'summary.json').write_text(json.dumps(dict(options=dict(dense=dict(model='hamer')))))
    assert pipeline.body_only_dense(body / 'motion.npz') == dict(model='hamer', reuse=str(body))
    (body / 'summary.json').write_text(json.dumps(dict(options=dict(dense=False))))
    assert pipeline.body_only_dense(body / 'motion.npz') is False
    assert pipeline.body_only_dense(tmp_path / 'elsewhere' / 'motion.npz') == pipeline.DEFAULTS['dense']


def test_part_colours_reads_a_frozen_reference(tmp_path):
    np.save(tmp_path / 'face_ids.npy', np.array([0, 1, 1]))
    manifest = tmp_path / 'materials.json'
    manifest.write_text(json.dumps(dict(face_ids='face_ids.npy', palette=[[1, 0, 0], [0, 1, 0]])))
    ids, palette = part_colours(dict(path=str(manifest), sha256=sha256(manifest)), 3)
    assert ids.tolist() == [0, 1, 1] and palette.shape == (2, 3)
    assert part_colours(str(manifest), 3)[0].tolist() == [0, 1, 1]
    with pytest.raises(ValueError, match='changed'):
        part_colours(dict(path=str(manifest), sha256='0' * 64), 3)


def test_the_runs_of_one_video_read_the_hands_once_in_their_shared_folder(tmp_path, monkeypatch):
    """With a shared folder the reader runs once: its files lie there, and each run's dense folder only names them."""
    monkeypatch.setattr(dense, 'boxes', fake_boxes)
    monkeypatch.setattr('obj_retarget.frontend.runtime.load_runtime', lambda path: {})
    calls = []

    def reader(config, model, argv, dest):
        calls.append(dest)
        items = json.loads((dest / 'request.json').read_text())['dependencies']['generated_hands']['items']
        (dest / 'anyhand_result.json').write_text(json.dumps(dict(items=[dict(i, prediction=str(dest / f"f{i['frame']:06d}_{i['side']}.npz"))
                                                                         for i in items], model='HaMeR')))
    monkeypatch.setattr('obj_retarget.workflow.backend.model_command', reader)
    shared = tmp_path / 'session' / 'geometry_cache'
    first = dense.predict(Clip(), tmp_path / 'body', model='hamer', shared=shared, log=lambda *a: None)
    second = dense.predict(Clip(), tmp_path / 'fit', model='hamer', shared=shared, log=lambda *a: None)
    assert len(calls) == 1 and shared in calls[0].parents
    assert first == second and all(str(shared) in i['prediction'] and i['reader'] == 'hamer' for i in first)
    assert sorted(p.name for p in (tmp_path / 'fit' / 'dense').rglob('*') if p.is_file()) == ['anyhand_result.json', 'items.json']
    dense.predict(Clip(), tmp_path / 'other', model='anyhand', shared=shared, log=lambda *a: None)      # another reader: its own
    assert len(calls) == 2


def test_readings_packed_by_the_reader_make_the_same_keys_as_its_files(tmp_path):
    """dense_keys reads a reader's pack of all its readings (one file) as it reads the per-item files."""
    from types import SimpleNamespace
    from obj_retarget.workflow.hamer_worker import PACK, PACKED
    rng = np.random.default_rng(0)
    clip = SimpleNamespace(frame_size=(64, 48), size=(32, 24), K=np.tile(np.array([[30., 0, 16], [0, 30., 12], [0, 0, 1]]), (3, 1, 1)))
    items, rows = [], {k: [] for k in PACKED}
    for f, side in ((0, 'left'), (1, 'right'), (2, 'left')):
        q = np.linalg.qr(rng.normal(size=(16, 3, 3)))[0].astype(np.float32)
        q *= np.sign(np.linalg.det(q))[:, None, None]
        arrays = dict(mano_rotation_matrices_canonical=q, joints_input_camera=rng.normal(size=(21, 3)) + [0, 0, 5.],
                      projection_K=np.array([[500., 0, 96], [0, 500., 128], [0, 0, 1]]), input_image_size=np.array([192., 256.]),
                      box_center=np.array([20. + f, 10.]))
        path = tmp_path / f'f{f:06d}_{side}.npz'
        np.savez_compressed(path, **arrays, vertices=np.zeros((4, 3)))
        items.append(dict(frame=f, side=side, prediction=str(path), confidence=.3, bbox_xyxy=[0, 0, 8, 8]))
        for k in PACKED:
            rows[k].append(arrays[k])
    from_files = dense.dense_keys(clip, items)
    np.savez_compressed(tmp_path / PACK, names=np.array([f"f{i['frame']:06d}_{i['side']}.npz" for i in items]),
                        **{k: np.stack(v) for k, v in rows.items()})
    assert set(dense.packed(items)) == {i['prediction'] for i in items}
    from_pack = dense.dense_keys(clip, items)
    for a, b in zip(from_files, from_pack):
        assert a.keys() == b.keys()
        assert all(np.array_equal(a[k], b[k]) if isinstance(a[k], np.ndarray) else a[k] == b[k] for k in a)
