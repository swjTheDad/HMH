"""Reader contracts and routing on synthetic CPU inputs; no estimator weights needed."""
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from obj_retarget.humanfit import dense
from obj_retarget.workflow import hamer_worker
from obj_retarget.workflow.io import read, write


class Dataset:
    mean = np.zeros(3)
    std = np.ones(3)

    def __init__(self, cfg, im, boxes, right, rescale_factor):
        self.im = im if right[0] else im[:, ::-1]
        self.box = boxes[0]
        self.rescale = rescale_factor

    def __getitem__(self, index):
        return dict(img=self.im[:, :, ::-1].transpose(2, 0, 1).astype(np.float32),
                    img_size=np.array(self.im.shape[1::-1], np.float32),
                    box_center=(self.box[:2] + self.box[2:]) / 2,
                    box_size=float((self.box[2:] - self.box[:2]).max()) * self.rescale)


class Model:
    mano = SimpleNamespace(faces=np.array([[0, 1, 2], [2, 3, 0]]))
    points = torch.arange(63, dtype=torch.float32).reshape(21, 3) / 100

    def __init__(self):
        self.batches = []

    def __call__(self, batch):
        assert not torch.is_grad_enabled()
        n = len(batch['img'])
        self.batches.append(n)
        rotation = torch.tensor([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        return dict(pred_cam=torch.tensor([2., .1, -.2]).repeat(n, 1),
                    pred_mano_params=dict(global_orient=rotation.repeat(n, 1, 1, 1),
                        hand_pose=rotation.repeat(n, 15, 1, 1), betas=torch.zeros(n, 10)),
                    pred_vertices=self.points.repeat(n, 1, 1), pred_keypoints_3d=self.points.repeat(n, 1, 1))


@pytest.fixture
def request_spec(tmp_path):
    image = np.zeros((24, 32, 3), np.uint8)
    image[:, :8, 0] = 180
    path = tmp_path / 'source.png'
    cv2.imwrite(str(path), image)
    items = [dict(frame=0, side=side, image=str(path), bbox_xyxy=[4, 2, 28, 22],
                  confidence=.25, basis='source_frame', **tag)
             for side, tag in [('right', {}), ('left', {}), ('left', {'tag': 'alternate'})]]
    return dict(output=str(tmp_path / 'prediction'), config=dict(runtime=str(tmp_path / 'runtime.json')),
                export_projection=True, dependencies=dict(generated_hands=dict(items=items)))


def configuration():
    return SimpleNamespace(MODEL=SimpleNamespace(IMAGE_SIZE=256), EXTRA=SimpleNamespace(FOCAL_LENGTH=5000))


@pytest.mark.parametrize('projection', [False, True])
def test_worker_contract_and_anatomical_reflection(request_spec, projection):
    spec = dict(request_spec, export_projection=projection, bbox_rescale=1.5)
    model = Model()
    rows = hamer_worker.predict_items(spec, configuration(), model, Dataset, 'cpu', 2)
    assert model.batches == [2, 1]
    assert len({r['prediction'] for r in rows}) == 3
    base_fields = {'mano_rotation_matrices_canonical', 'mano_betas', 'vertices', 'joints', 'vertices_canonical',
                   'joints_canonical', 'faces', 'source_frame', 'side', 'mirror_x'}
    projection_fields = {'projection_K', 'vertices_input_camera', 'joints_input_camera', 'camera_translation_input',
                         'input_image_size', 'box_center', 'box_size', 'weak_camera'}
    canonical = model.points.numpy()
    for row in rows:
        sign = -1 if row['side'] == 'left' else 1
        reflect = np.array([sign, 1, 1])
        assert row['reader'] == 'hamer'
        assert row['model_input_mirrored'] == (sign == -1)
        crop = cv2.imread(row['model_input'])
        source = cv2.imread(row['image'])
        np.testing.assert_array_equal(crop, source if sign == 1 else source[:, ::-1])
        with np.load(row['prediction'], allow_pickle=False) as z:
            assert set(z.files) == base_fields | (projection_fields if projection else set())
            np.testing.assert_array_equal(z['joints_canonical'], canonical)
            np.testing.assert_allclose(z['joints'], (canonical - canonical[0]) * reflect, atol=1e-7)
            np.testing.assert_array_equal(z['vertices'], z['joints'])
            np.testing.assert_array_equal(z['faces'], model.mano.faces if sign == 1 else model.mano.faces[:, [0, 2, 1]])
            np.testing.assert_array_equal(z['mano_rotation_matrices_canonical'][0], [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
            assert z['mano_rotation_matrices_canonical'].shape == (16, 3, 3)
            assert z['side'] == row['side'] and z['source_frame'] == row['frame']
            assert bool(z['mirror_x']) == (sign == -1)
            if projection:
                focal = 5000 / 256 * 32
                expected_t = [sign * .1, -.2, 2 * focal / (36 * 2)]
                np.testing.assert_allclose(z['camera_translation_input'], expected_t)
                np.testing.assert_allclose(z['joints_input_camera'], canonical * reflect + expected_t, atol=1e-6)
                np.testing.assert_array_equal(z['projection_K'], [[focal, 0, 16], [0, focal, 12], [0, 0, 1]])
                assert z['box_size'] == 36


@pytest.mark.parametrize('change,match', [({'side': 'image_left'}, 'anatomical'),
    ({'bbox_xyxy': [-1, 0, 8, 8]}, 'outside'), ({'bbox_xyxy': [1, 1, 60, 4]}, 'outside'),
    ({'bbox_xyxy': [1, 1, 1, 4]}, 'Invalid'), ({'bbox_xyxy': [0, 0, float('nan'), 4]}, 'Invalid'),
    ({'bbox_xyxy': [1, 2]}, 'Invalid'), ({'image': '/missing/image.png'}, 'Unreadable')])
def test_worker_rejects_invalid_inputs(request_spec, change, match):
    request_spec['dependencies']['generated_hands']['items'][0].update(change)
    with pytest.raises(ValueError, match=match):
        hamer_worker.predict_items(request_spec, configuration(), Model(), Dataset, 'cpu', 2)


@pytest.mark.parametrize('batch_size', [0, -1, 1.5, True])
def test_worker_rejects_invalid_batch_size(request_spec, batch_size):
    with pytest.raises(ValueError, match='batch_size'):
        hamer_worker.predict_items(request_spec, configuration(), Model(), Dataset, 'cpu', batch_size)


def test_worker_entrypoint_runtime_and_empty_result(request_spec, monkeypatch):
    runtime = dict(hamer=dict(device='cpu', batch_size=2, repository='/local/model'))
    write(request_spec['config']['runtime'], runtime)
    def load(actual):
        assert actual == runtime['hamer']
        return configuration(), Model(), Dataset, dict(strict_checkpoint_load=False)
    monkeypatch.setattr(hamer_worker, 'load_model', load)
    request_spec['dependencies']['generated_hands']['items'] = []
    path = Path(request_spec['output']).parent / 'request.json'
    write(path, request_spec)
    hamer_worker.main(['--request', str(path)])
    result = read(Path(request_spec['output']) / 'anyhand_result.json')
    assert result['items'] == [] and result['model'] == 'HaMeR' and result['reader'] == 'hamer'
    assert result['load_seconds'] >= 0 and result['inference_seconds'] >= 0


def test_workbench_borrows_hamer_format_and_reader(request_spec):
    from obj_retarget.humanfit.holds import borrowed_readings
    out = Path(request_spec['output']).parent
    request_spec['output'] = str(out / 'dense/prediction')
    source = request_spec['dependencies']['generated_hands']['items'][0]
    request_spec['dependencies']['generated_hands']['items'] = [dict(source, frame=f) for f in range(4)]
    rows = hamer_worker.predict_items(request_spec, configuration(), Model(), Dataset, 'cpu', 2)
    write(Path(request_spec['output']) / 'anyhand_result.json', dict(model='HaMeR', reader='hamer', items=rows))
    K = np.array([[100., 0, 16], [0, 100., 12], [0, 0, 1]])
    bench = SimpleNamespace(sources=dict(body_only=str(out / 'motion.npz')), K=np.repeat(K[None], 4, 0),
                            size=(32, 24), frame_size=(32, 24))
    keys = borrowed_readings(bench)
    assert len(keys) == 4 and {k['reader'] for k in keys} == {'hamer'}
    assert all(k['dense'] and k['keypoints'].shape == (21, 2) and np.isfinite(k['rows']).all() for k in keys)


@pytest.mark.parametrize('missing', [[], ['backbone.weight']])
def test_loader_uses_runtime_paths_and_checks_checkpoint(monkeypatch, tmp_path, missing):
    runtime = {k: str(tmp_path / k) for k in ('repository', 'model_config', 'mano_dir', 'checkpoint')}
    runtime['device'] = 'cpu'
    cfg = configuration()
    cfg.MODEL.BACKBONE = dict(PRETRAINED_WEIGHTS='unused')
    cfg.MANO = SimpleNamespace()
    cfg.defrost = cfg.freeze = lambda: None
    calls = []
    def get_config(path, update_cachedir):
        assert path == runtime['model_config'] and update_cachedir
        return cfg
    class LoadedModel:
        def __init__(self, config, init_renderer):
            assert config is cfg and not init_renderer
        def load_state_dict(self, state, strict):
            assert state == {'weights': 'local'} and not strict
            return SimpleNamespace(missing_keys=missing, unexpected_keys=['training.extra'])
        def eval(self):
            calls.append('eval')
            return self
        def to(self, device):
            calls.append(device)
            return self
    def checkpoint(path, map_location, weights_only):
        assert path == runtime['checkpoint'] and map_location == 'cpu' and not weights_only
        return dict(state_dict={'weights': 'local'})
    for name, value in {'hamer.configs': SimpleNamespace(get_config=get_config),
                        'hamer.models': SimpleNamespace(HAMER=LoadedModel),
                        'hamer.datasets.vitdet_dataset': SimpleNamespace(ViTDetDataset=Dataset)}.items():
        monkeypatch.setitem(sys.modules, name, value)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setattr(torch, 'load', checkpoint)
    if missing:
        with pytest.raises(ValueError, match='missing model state'):
            hamer_worker.load_model(runtime)
    else:
        _, _, dataset, info = hamer_worker.load_model(runtime)
        assert dataset is Dataset and calls == ['eval', 'cpu']
        assert info['checkpoint_unexpected_keys'] == ['training.extra']
    assert cfg.MANO.MODEL_PATH == cfg.MANO.DATA_DIR == runtime['mano_dir']
    assert cfg.MANO.MEAN_PARAMS == str(Path(runtime['mano_dir']) / 'mano_mean_params.npz')
    assert cfg.MODEL.BBOX_SHAPE == [192, 256] and not cfg.MODEL.BACKBONE


@pytest.fixture
def dense_job(tmp_path, monkeypatch):
    from obj_retarget.workflow import backend
    clip = SimpleNamespace(n=2, frame_size=(100, 80), size=(100, 80), frames_dir=str(tmp_path),
                           keypoints=np.zeros((2, 17, 2)), keypoint_scores=np.ones((2, 17)))
    clip.keypoints[:, [7, 8]] = [20, 20]
    clip.keypoints[:, [9, 10]] = [40, 40]
    runtime = tmp_path / 'runtime.json'
    write(runtime, dict(anyhand={}, hamer={}))
    calls = []
    def command(config, model, args, dest):
        assert model in config and args[:2] == ['-m', f'obj_retarget.workflow.{model}_worker']
        spec = read(args[-1])
        assert spec['export_projection'] and spec['config']['runtime'] == str(runtime)
        calls.append(model)
        write(dest / 'anyhand_result.json', dict(model=dense.MODELS[model], items=spec['dependencies']['generated_hands']['items']))
    monkeypatch.setattr(backend, 'model_command', command)
    return clip, runtime, calls


def test_cache_switches_reader_and_preserves_legacy_anyhand_cache(tmp_path, dense_job):
    clip, runtime, calls = dense_job
    assert {i['reader'] for i in dense.predict(clip, tmp_path, runtime=runtime)} == {'anyhand'}
    result = tmp_path / 'dense/prediction/anyhand_result.json'
    legacy = read(result)
    del legacy['reader']
    for item in legacy['items']:
        del item['reader']
    write(result, legacy)
    dense.predict(clip, tmp_path, runtime=runtime)
    assert calls == ['anyhand']
    for _ in range(2):
        assert {i['reader'] for i in dense.predict(clip, tmp_path, runtime=runtime, model='hamer')} == {'hamer'}
    dense.predict(clip, tmp_path, runtime=runtime)
    assert calls == ['anyhand', 'hamer', 'anyhand']
    dense.predict(clip, tmp_path, runtime=runtime, options=dict(reach=.8))
    assert calls == ['anyhand', 'hamer', 'anyhand', 'anyhand']
    with pytest.raises(ValueError, match='Unknown dense'):
        dense.predict(clip, tmp_path, runtime=runtime, model='unknown')


def test_failed_reader_switch_invalidates_result(tmp_path, dense_job, monkeypatch):
    from obj_retarget.workflow import backend
    clip, runtime, _ = dense_job
    dense.predict(clip, tmp_path, runtime=runtime)
    def failed(*args):
        raise RuntimeError('failed model')
    monkeypatch.setattr(backend, 'model_command', failed)
    with pytest.raises(RuntimeError, match='failed model'):
        dense.predict(clip, tmp_path, runtime=runtime, model='hamer')
    assert not (tmp_path / 'dense/prediction/anyhand_result.json').exists()


@pytest.mark.parametrize('model', ['anyhand', 'hamer'])
def test_pipeline_forwards_reader_and_runtime(tmp_path, monkeypatch, model):
    from obj_retarget.humanfit import pipeline
    calls = []
    def predict(clip, out, **kwargs):
        calls.append(kwargs)
        return []
    monkeypatch.setattr(pipeline, 'predict', predict)
    options = dict(model=model, runtime='/local/runtime.json', weight=.2)
    _, report = pipeline.weak_keys(SimpleNamespace(frame_size=(100, 80)), tmp_path, [], options, log=lambda _: None)
    assert calls[0]['model'] == model and calls[0]['runtime'] == options['runtime']
    assert calls[0]['options'] == dict(weight=.2) and report['model'] == model
    assert options['model'] == model
    assert pipeline.weak_keys(None, tmp_path, [], False) == ([], None)


@pytest.mark.parametrize('command', ['body', 'run'])
@pytest.mark.parametrize('flag', [[], ['--dense-model', 'hamer']])
def test_cli_dense_option(tmp_path, monkeypatch, command, flag):
    from obj_retarget.humanfit import pipeline, __main__
    captured = []
    def execute(out, session, third, options, device):
        captured.append(options)
        return {}
    monkeypatch.setattr(pipeline, 'body_only' if command == 'body' else 'run', execute)
    __main__.main([command, str(tmp_path), '--session', '/session', '--object', '/motion', '--options',
                   '{"dense":{"weight":0.2,"model":"anyhand"}}', *flag])
    assert captured[0]['dense'] == dict(weight=.2, model='hamer' if flag else 'anyhand')


@pytest.mark.parametrize('args', [['body', '--options', '{"dense":false}'], ['keys'], ['review']])
def test_cli_rejects_inapplicable_reader(tmp_path, args):
    from obj_retarget.humanfit.__main__ import main
    with pytest.raises(SystemExit):
        main([args[0], str(tmp_path), *args[1:], '--dense-model', 'hamer'])
