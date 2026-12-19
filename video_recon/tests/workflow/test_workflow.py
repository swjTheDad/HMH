"""Main preparation of one synthetic 3-frame video, up to its handoff (no models, no GPU)."""
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pytest
from obj_retarget.workflow import schema
from obj_retarget.workflow.engine import create, Engine
from obj_retarget.workflow.graph import BY_NAME, descendants
from obj_retarget.workflow.io import write, read, stamps, alive
from obj_retarget.video_task.contract import bound


def unit_scene():
    from obj_retarget.scene import SCHEMA
    return dict(schema_version=SCHEMA, coordinates=dict(world_frame='shared', units='m', meters_per_unit=1.,
        scale_status='calibrated', calibration='synthetic unit fixture', up_axis=[0, 0, 1],
        metric_from_source=dict(rotation=np.eye(3).tolist(), translation_m=[0, 0, 0])),
        objects=[], goal_support=None, review=dict(status='needs_scene_review'))


@pytest.fixture
def prepared(tmp_path):
    return build(tmp_path)


def build(tmp_path, with_scale=True):
    import cv2, h5py
    n = 3; fps = 10.; video = tmp_path/'test.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), fps, (32, 24))
    frames = tmp_path/'frames'; frames.mkdir()
    for i in range(n):
        image = np.full((24, 32, 3), i*40, np.uint8); writer.write(image); cv2.imwrite(str(frames/f'{i:06d}.png'), image)
    writer.release()
    identities = np.repeat(np.eye(4)[None], n, 0); poses = identities.copy(); poses[:, 2, 3] = 2
    K = np.repeat(np.array([[25, 0, 16], [0, 25, 12], [0, 0, 1.]])[None], n, 0)
    obj = tmp_path/'object.npz'
    np.savez(obj, frame_ids=np.arange(n), fps=fps, scale=1., poses_camera=poses, poses_world=poses, intrinsics=K, camera_to_world=identities)
    human = tmp_path/'human.npz'
    np.savez(human, frame_ids=np.arange(n), fps=fps, rotvec=np.zeros((n, 53, 3)), shape=np.zeros((n, 10)), expression=np.zeros((n, 10)),
             camera_root_translation=np.zeros((n, 3)), global_scale=1., joints_camera=np.zeros((n, 55, 3)),
             vertices_camera=np.zeros((n, 4, 3)), faces=np.array([[0, 1, 2], [1, 2, 3]]))
    obs = tmp_path/'observations.npz'
    np.savez(obs, frame_ids=np.arange(n), fps=fps, rgb=np.zeros((n, 24, 32, 3), np.uint8), masks=np.zeros((n, 24, 32), np.uint8),
             depth=np.ones((n, 24, 32)), K=K, c2w=identities)
    mask = tmp_path/'masks.h5'
    with h5py.File(mask, 'w') as f:
        g = f.create_group('target')
        for i in range(n):
            for key in ('obj_rend_mask', 'person_mask'):
                g.create_dataset(f'{i:06d}-k0.{key}.png', data=np.ones((24, 32), np.uint8))
    raw = tmp_path/'raw'
    for kind in ('smpl', 'camera'):
        (raw/kind).mkdir(parents=True)
        for i in range(n):
            np.savez(raw/kind/f'{i:06d}.npz', fixture=np.zeros(1))
    moge = tmp_path/'moge'; moge.mkdir(); rows = []
    for i in range(n):
        np.savez_compressed(moge/f'{i:06d}.npz', points=np.zeros((4, 5, 3)), depth=np.ones((4, 5)), mask=np.ones((4, 5), bool),
                            intrinsics=np.eye(3), frame_id=i)
        rows.append(dict(frame=i, file=f'{i:06d}.npz'))
    write(moge/'index.json', dict(frames=rows))
    mesh = tmp_path/'mesh.obj'; mesh.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
    scene = tmp_path/'shared_scene.json'; write(scene, unit_scene())
    registration = tmp_path/'registration.json'; write(registration, dict(source_to_task_scale=2., source_to_task_rigid=np.eye(4).tolist()))
    scale = tmp_path/'shared_scale.json'
    write(scale, dict(status='sampled_visual_acceptance', mesh=bound(mesh), scene=bound(scene), shared_scale=4., units='shared',
                      videos=[dict(video='test', source_mesh_scale=2., source_to_shared_scale=2.)]))
    instance = tmp_path/'scene_instance.json'; write(instance, dict(ground=None, obstacles=[]))
    environment = dict(mode='shared', path=str(instance), shared_scene=str(scene), immutable_shared=True,
                       registration=str(registration), source_to_shared=dict(scale=2., rigid=np.eye(4).tolist()))
    overview = dict(episode_id='test', frame_count=n, viewed_ranges=[[0, 0]], target='fixture target', task_summary='Sampled synthetic task')
    imports = dict(frames=dict(frame_count=n, fps=fps, size=[32, 24], frames_dir=str(frames)), source_overview=overview,
       sam3=dict(masks=str(mask), group='target'), mask_gallery=dict(gallery=[str(frames/'000000.png')]),
       mask_review=dict(episode_id='test', frame_count=n, viewed_ranges=[[0, n-1]], accepted=True, target_only=True,
                        notes='test-only visual record', evidence=[str(frames/'000000.png')], masks=str(mask), group='target'),
       observations=dict(path=str(obs), image_size=[32, 24]), human3r=dict(dir=str(raw)), moge3=dict(index=str(moge/'index.json')),
       human=dict(path=str(human), config=str(tmp_path/'model.json')), fp_sam=dict(path=str(obj), method='synthetic FP', initial_frame=0,
                  unobserved_frames=[], failed_frames=[], wall_seconds=1.),
       environment=environment)
    write(tmp_path/'model.json', dict(test=True)); write(tmp_path/'runtime.json', dict(test=True))
    root = tmp_path/'run'
    config = dict(gpu_devices=['0'], runtime=str(tmp_path/'runtime.json'), shared_object_scale=str(scale),
                  shared_environment=dict(scene=str(scene), registrations=dict(test=str(registration))),
                  videos=[dict(episode_id='test', video=str(video), imports=imports)])
    if not with_scale:
        del config['shared_object_scale']
    create(root, config)
    engine = Engine(root)
    if not with_scale:
        return engine, dict(scale=str(scale))
    # DA3 output has its own reader; mark it complete with a tiny result instead of model files.
    out = engine.ep('test')/'preparation/da3/v0001'; out.mkdir(parents=True); write(out/'result.json', dict(dir=str(tmp_path/'da3')))
    engine.update_stage('test', 'da3', status='complete', result=str(out/'result.json'), files=stamps([out/'result.json']))
    for stage in BY_NAME:
        if stage in ('da3', 'handoff'):
            continue
        engine.execute('test', stage)
        row = engine.state('test')['stages'][stage]
        assert row['status'] == 'complete', (stage, row)
    from obj_retarget.workflow.backend import handoff
    out = engine.ep('test')/'preparation/handoff/v0001'; out.mkdir(parents=True)
    engine.finish('test', 'handoff', out, handoff(engine.spec('test', 'handoff', out)), 0.)
    return engine, dict(object_path=str(obj), human_path=str(human), video=str(video), n=n, fps=fps, frames=frames, mesh=mesh)


def test_main_preparation_reaches_a_valid_handoff(prepared):
    e, data = prepared
    status = e.status()
    assert status['all_prepared'] and status['episodes'][0]['handoff']
    h = read(status['episodes'][0]['handoff'])
    assert h['asset']['mesh'] == str(data['mesh']) and h['asset']['scale'] == 2.
    assert set(h['precomputed']) == {'human3r', 'sam3', 'da3', 'moge3'}
    assert 'humanfit' in h['ownership']['child'] and 'flying_hands' not in h['ownership']['child']


def test_stages_and_their_dependents(prepared):
    assert 'fp_sam' in BY_NAME['handoff'].dependencies and 'moge3' in BY_NAME['handoff'].dependencies
    assert {'fp_sam', 'human', 'handoff'} <= descendants('mask_review')
    assert not {'anyhand', 'generated_hands', 'grasp_references', 'hand_crops'} & set(BY_NAME)


def test_file_changes_invalidate_only_dependents(prepared):
    e, data = prepared
    path = Path(e.result('test', 'frames')['frames_dir'])/'000001.png'
    with open(e.result('test', 'human')['path'], 'ab') as stream:
        stream.write(b'\0')                                       # an edit to the registered person
    stale = e.refresh('test')
    assert 'human' in stale and 'handoff' in stale
    assert e.state('test')['stages']['fp_sam']['status'] == 'complete' and path.exists()


def test_configuration_needs_shared_inputs_and_cards(prepared, tmp_path):
    e, _ = prepared
    config = dict(read(e.root/'workflow.json')['config'])
    schema.configuration(config)
    with pytest.raises(ValueError, match='gpu_devices'):
        schema.configuration({k: v for k, v in config.items() if k != 'gpu_devices'})
    with pytest.raises(ValueError, match='shared environment'):
        schema.configuration({k: v for k, v in config.items() if k != 'shared_environment'})
    with pytest.raises(ValueError, match='independent_video_v2'):
        schema.configuration(dict(config, interaction_mode='legacy'))


def test_prepare_starts_dependencies_without_slow_wave_barrier(prepared, monkeypatch):
    e, _ = prepared; e.invalidate('test', 'frames'); marks = {}
    task = read(e.root/'workflow.json'); task['config']['max_parallel_compute'] = 3; write(e.root/'workflow.json', task); e = Engine(e.root)
    def execute(episode, stage):
        e.update_stage(episode, stage, status='running'); marks[stage+'_start'] = time.monotonic()
        time.sleep(.35 if stage == 'da3' else .02)
        marks[stage+'_end'] = time.monotonic(); e.update_stage(episode, stage, status='complete')
    monkeypatch.setattr(e, 'execute', execute)
    e.prepare()
    assert marks['sam3_start'] < marks['da3_end']
    assert marks['fp_sam_start'] > marks['da3_end']


def test_human_missing_prediction_recovery_is_explicit(tmp_path):
    from obj_retarget.workflow.human_input import prepare
    raw = tmp_path/'raw'; (raw/'smpl').mkdir(parents=True); (raw/'camera').mkdir()
    original = {}
    for f in (0, 2):
        d = dict(rotvec=np.full((1, 53, 3), f*.01), shape=np.zeros((1, 10)), expression=np.zeros((1, 10)),
                 transl=np.array([[float(f), 0, 2]]), scores=np.ones((24, 32)))
        original[f] = d; np.savez(raw/'smpl'/f'{f:06d}.npz', **d)
        np.savez(raw/'camera'/f'{f:06d}.npz', pose=np.eye(4), intrinsics=np.eye(3))
    result = prepare(raw, dict(frame_ids=np.arange(3), people=np.ones((3, 24, 32), np.uint8)), tmp_path/'derived', {})
    assert [r['frame'] for r in result['recovered_frames']] == [1]
    assert not (raw/'smpl/000001.npz').exists()
    with np.load(tmp_path/'derived/smpl/000001.npz') as z:
        assert np.allclose(z['transl'], [[1, 0, 2]])
    with np.load(tmp_path/'derived/smpl/000000.npz') as z:
        assert np.array_equal(z['rotvec'], original[0]['rotvec'])


def test_unobserved_human_frames_are_explicit(tmp_path):
    from obj_retarget.workflow.human_input import prepare
    raw = tmp_path/'raw'; (raw/'smpl').mkdir(parents=True); (raw/'camera').mkdir()
    d = dict(rotvec=np.zeros((1, 53, 3)), shape=np.zeros((1, 10)), expression=np.zeros((1, 10)), transl=np.array([[0., 0, 2]]),
             scores=np.ones((24, 32)))
    for f in (0, 2):
        np.savez(raw/'smpl'/f'{f:06d}.npz', **d); np.savez(raw/'camera'/f'{f:06d}.npz', pose=np.eye(4), intrinsics=np.eye(3))
    result = prepare(raw, dict(frame_ids=np.arange(3), people=np.zeros((3, 24, 32), np.uint8)), tmp_path/'derived', {})
    assert result['human_valid'] == [True, False, True]
    assert 'inactive storage' in result['recovered_frames'][0]['basis']
    empty = prepare(tmp_path/'empty', dict(frame_ids=np.arange(3), people=np.zeros((3, 24, 32), np.uint8)), tmp_path/'empty_derived', {})
    assert empty['applicable'] is False and empty['human_valid'] == [False]*3


def test_terminate_cleans_child_after_group_leader_exits(tmp_path):
    from obj_retarget.workflow.processes import terminate
    from obj_retarget.workflow.io import process_identity
    pidfile = tmp_path/'child.json'
    script = ('import os,signal,time,json,sys\npid=os.fork()\nif pid==0:\n signal.signal(signal.SIGTERM,signal.SIG_IGN)\n'
              ' open(sys.argv[1],"w").write(str(os.getpid()))\n time.sleep(30)\nelse: time.sleep(30)\n')
    p = subprocess.Popen([sys.executable, '-c', script, str(pidfile)], start_new_session=True)
    try:
        deadline = time.monotonic()+5
        while (not pidfile.exists() or not pidfile.read_text().strip()) and time.monotonic() < deadline:
            time.sleep(.02)
        child = dict(pid=int(pidfile.read_text()), identity=process_identity(int(pidfile.read_text())))
        terminate(dict(pid=p.pid, identity=process_identity(p.pid)), grace=.15); p.wait(timeout=5)
        deadline = time.monotonic()+3
        while alive(child) and time.monotonic() < deadline:
            time.sleep(.02)
        assert not alive(child)
    finally:
        if p.poll() is None:
            p.kill(); p.wait()


def test_empty_person_mask_does_not_create_a_review_gate(prepared):
    import h5py
    from obj_retarget.workflow.validation import validate_result
    e, _ = prepared; r = e.result('test', 'mask_review')
    with h5py.File(r['masks'], 'r+') as z:
        for name in z[r['group']]:
            if 'person_mask' in name:
                z[r['group']][name][:] = 0
    validate_result('mask_review', r, e, 'test')


def test_sam_retry_keeps_overview_and_independent_models(prepared):
    e, _ = prepared; prior = e.result('test', 'source_overview')
    e.invalidate('test', 'sam3'); write(e.ep('test')/'sam3_options.json', dict(person_prompt='person in a gray shirt', notes='Correct missing target person'))
    spec = e.spec('test', 'sam3', e.ep('test')/'retry')
    assert spec['sam3_options']['person_prompt'] == 'person in a gray shirt'
    assert e.result('test', 'source_overview') == prior
    assert e.state('test')['stages']['da3']['status'] == 'complete'
    assert e.state('test')['stages']['human3r']['status'] == 'complete'


def test_mask_review_only_requires_the_samples_actually_viewed(prepared):
    e, _ = prepared; r = e.result('test', 'mask_review'); r['viewed_ranges'] = [[0, 0]]
    schema.mask_review(r, 3, 'test')


def test_main_requests_name_the_main_conversation(prepared):
    from obj_retarget.workflow.requests import main_request
    e, _ = prepared
    request = main_request('mask_review', e.spec('test', 'mask_review', e.ep('test')/'request'))
    assert request['actor'] == 'main_conversation' and 'MAIN_PREP.md' in request['result_schema']


def test_the_shared_size_can_follow_the_observations(tmp_path):
    """A new object: prepare the videos, fit the asset and its shared size on their observations, then set-scale."""
    e, data = build(tmp_path, with_scale=False)
    out = e.ep('test')/'preparation/da3/v0001'; out.mkdir(parents=True); write(out/'result.json', dict(dir=str(tmp_path/'da3')))
    e.update_stage('test', 'da3', status='complete', result=str(out/'result.json'), files=stamps([out/'result.json']))
    for stage in ('frames', 'source_overview', 'sam3', 'mask_gallery', 'mask_review', 'moge3', 'observations', 'asset'):
        e.execute('test', stage)                         # the observations are built on MoGe depth: it comes first
    assert e.state('test')['stages']['asset']['status'] == 'awaiting_main'
    assert 'set-scale' in read(e.state('test')['stages']['asset']['request'])['instruction']
    e.set_scale(data['scale'])
    e = Engine(e.root); e.execute('test', 'asset')
    assert e.result('test', 'asset')['scale'] == 2. and e.config['shared_object_scale'] == data['scale']



def test_records_take_numpy_numbers_as_plain_values(tmp_path):
    write(tmp_path/'r.json', dict(n=np.int64(3), ok=np.bool_(True), x=np.float32(0.5), f=np.float64(1.5), z=np.array(2)))
    assert read(tmp_path/'r.json') == dict(n=3, ok=True, x=0.5, f=1.5, z=2)
    with pytest.raises(ValueError):                       # still no NaN in a record, whatever its type
        write(tmp_path/'nan.json', dict(x=np.float32('nan')))
    for bad in (np.arange(2), object()):                  # an array or any other object is not a number: still refused
        with pytest.raises(TypeError):
            write(tmp_path/'bad.json', dict(x=bad))
    assert not (tmp_path/'nan.json').exists() and not (tmp_path/'bad.json').exists()
