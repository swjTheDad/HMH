"""Resolve supplied predictions or run installed upstream models in isolation."""
import os
import signal
import subprocess
from pathlib import Path
import cv2
from ..cache import files_fingerprint, implementation, materialize
from ..common import write_json
from ..input_checks import checked_digest as sha256


def extract_frames(video, dest):
    cap = cv2.VideoCapture(str(video)); n = 0
    if not cap.isOpened():
        raise ValueError(f'Cannot open video: {video}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if not cv2.imwrite(str(dest/f'{n:06d}.png'), frame):
                raise IOError('Frame write failed')
            n += 1
    finally:
        cap.release()
    if n < 2 or fps <= 0:
        raise ValueError('Need at least two decoded video frames and a valid frame rate')
    write_json(dest/'frames.json', dict(video=str(video), video_sha256=sha256(video), frames=n, fps=fps))


def model_identity(spec):
    paths = [spec['python']]
    if 'script' in spec:
        paths.append(spec['script'])
    if 'smplx_model' in spec:
        paths.append(spec['smplx_model'])
    model = Path(spec.get('checkpoint', spec.get('model', '')))
    from ..input_checks import model_files
    paths.extend(model_files(model) if model.is_dir() else [model])
    return dict(settings=spec, files=files_fingerprint(paths))


def execute(spec, args, log):
    env = os.environ.copy()
    from ..frontend.runtime import roots
    cache = Path(roots()['data_root']) / 'cache'
    env.setdefault('HF_HOME', str(cache / 'huggingface'))
    env.setdefault('TORCH_HOME', str(cache / 'torch'))
    env.setdefault('XDG_CACHE_HOME', str(cache / 'xdg'))
    env.update(spec.get('env', {}))
    repo = str(Path(__file__).resolve().parents[2])
    env['PYTHONPATH'] = os.pathsep.join([repo, *spec.get('pythonpath', []), env.get('PYTHONPATH', '')])
    env.setdefault('MUJOCO_GL', 'egl')
    env.setdefault('CUDA_VISIBLE_DEVICES', str(spec.get('cuda_visible_devices', '0')))
    with Path(log).open('w') as stream:
        process = subprocess.Popen([spec['python'], *map(str, args)], cwd=spec['cwd'], env=env,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=spec.get('timeout_seconds'))
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
    if code:
        tail = Path(log).read_text(errors='replace')[-4000:]
        raise RuntimeError(f'Model command failed ({code}): {tail}')


def resolve(job, runtime):
    video = Path(job['video']).resolve()
    inputs = job.get('inputs', {})
    cache = runtime['cache_root']
    video_hash = sha256(video)
    base = dict(video_sha256=video_hash, code=implementation('adapters/sources.py'))
    if not inputs.get('sam3') and not job.get('target', '').strip():
        frames = materialize(cache, 'frames', base, lambda d: extract_frames(video, d))
        return None, dict(status='needs_target', frame_dir=str(frames),
            message='Inspect extracted original frames and specify one object prompt, then resume the saved job.')
    sources = dict(video=str(video), da3_model='DA3-LARGE-1.1', da3_preprocess='upper_bound_resize')
    resolved = {}
    da3 = inputs.get('da3')
    if da3:
        if not da3.get('rgb_dir'):
            raise ValueError('Existing DA3 predictions require their exact source rgb_dir')
        sources.update(da3_dir=da3['dir'], da3_rgb_dir=da3['rgb_dir'])
    else:
        frames = materialize(cache, 'frames', base, lambda d: extract_frames(video, d))
        spec = runtime['da3']
        def run_da3(d):
            execute(spec, ['-m','obj_retarget.adapters.da3','--frames',frames,'--output',d,
                           '--model',spec['model']], d/'inference.log')
        pred = materialize(cache, 'da3', dict(**base, model=model_identity(spec),
            worker=implementation('adapters/da3.py')), run_da3)
        sources.update(da3_dir=str(pred), da3_rgb_dir=str(frames))
    sam = inputs.get('sam3')
    if sam:
        sources.update(masks=sam['masks'], mask_group=sam['group'], mask_kid=sam.get('kid', 0))
    else:
        target = job.get('target', '').strip()
        if not target:
            return None, dict(status='needs_target', message='Read the reference video frames and specify one target object before SAM3.')
        spec = runtime['sam3']
        person = job.get('person_prompt', 'a person')
        def run_sam(d):
            execute(spec, [spec['script'],'--video',video,'--human_prompt',person,'--object_prompt',target,
                           '--output_dir',d,'--checkpoint',spec['checkpoint']], d/'inference.log')
        pred = materialize(cache, 'sam3', dict(**base, target=target, person=person, model=model_identity(spec)), run_sam)
        name = video.name.replace('.0.color.mp4','') if '.0.color.mp4' in video.name else video.stem
        sources.update(masks=str(pred/f'{name}_masks_k0.h5'), mask_group=name, mask_kid=0)
    if job.get('sam3_selection'):
        from ..mask_selection import select
        sources = select(sources, job['sam3_selection'], cache)
    from .sam3 import diagnose
    diagnosis = diagnose(sources['masks'], sources['mask_group'], sources.get('mask_kid', 0))
    if diagnosis['status'] == 'needs_source_review':
        return None, dict(status='needs_source_review', module='evidence',
            message='SAM3 has fewer than two nonempty object frames. Review the original images and prompt/instance selection; use a new input version for a repair. Raw predictions are preserved.',
            sources=sources, mask_diagnostics=diagnosis)
    human = inputs.get('human3r')
    if human:
        sources['human3r'] = human['dir']
    else:
        spec = dict(runtime['human3r'], smplx_model=runtime['human']['smplx_model'],
                    gender=runtime['human'].get('gender', 'male'))
        if spec['gender'] not in ('male', 'female', 'neutral'):
            raise ValueError(f"Unsupported SMPL-X gender: {spec['gender']!r}")
        stem = Path(spec['smplx_model']).stem.upper()
        if stem.startswith('SMPLX_') and stem.split('_', 1)[1].lower() in ('male', 'female', 'neutral'):
            if stem.split('_', 1)[1].lower() != spec['gender']:
                raise ValueError(f"SMPL-X model {spec['smplx_model']} does not match gender {spec['gender']!r}")
        def run_human(d):
            execute(spec, [spec['script'],'--seq_path',video,'--model_path',spec['checkpoint'],
                           '--smplx_model',spec['smplx_model'],'--smplx_gender',spec['gender'],
                           '--output_dir',d,'--size','512','--save','--no_viewer'], d/'inference.log')
        pred = materialize(cache, 'human3r', dict(**base, model=model_identity(spec)), run_human)
        sources['human3r'] = str(pred)
    if runtime.get('human'):
        from .human3r import validate_body_model
        validate_body_model(sources['human3r'], runtime['human'])
    return sources, resolved
