"""Reuse the person-alone fit; hand-state revisions only change its exported evidence.

This cache does not apply to the final contact-constrained person. Feet, observations,
baseline, accepted hand readings, fitting options and implementation remain inputs.
"""
from pathlib import Path
import shutil

import numpy as np

from ..workflow.io import read, write, stamps
from .contract import bound, verify
from .session import digest, load, result


def bindings(value):
    """Bind explicitly named files, including files below an input directory."""
    paths = set()
    def visit(v):
        if isinstance(v, dict):
            for item in v.values():
                visit(item)
        elif isinstance(v, (list, tuple)):
            for item in v:
                visit(item)
        elif isinstance(v, str) and v.startswith('/'):
            path = Path(v)
            if path.is_file():
                paths.add(path)
            elif path.is_dir():
                paths.update(p for p in path.rglob('*') if p.is_file())
    visit(value)
    return [bound(p) for p in sorted(paths)]


def identity(root, options):
    """Content identity of the numerical fit, deliberately excluding only hand labels."""
    root = Path(root)
    h = read(root / 'input.json')
    semantics = result(root, 'semantics')
    baseline = result(root, 'baseline')
    model = read(h['human']['config']) if h['human'].get('config') else {}
    state = load(root)
    keys = {}
    if options.get('keys', True) and 'anyhand' in state['stages']:
        reading=result(root,'anyhand')
        rejected={r['name'] for r in reading.get('readings',[]) if r.get('decision')=='reject'}
        effective=[r for r in read(reading['path'])['items'] if f"{r['side']}_{int(r['frame']):06d}" not in rejected]
        # A completed review with every reading rejected supplies no hand key,
        # exactly as before there were any readings. Never reuse a rejected key.
        if effective:
            for stage in ('active', 'references', 'anyhand'):
                keys[stage] = result(root, stage)
    fit_options = {k: v for k, v in options.items() if k != 'held'}
    implementation = Path(__file__).resolve().parents[1] / 'humanfit'
    import os
    from ..frontend.runtime import load_runtime
    default_runtime=os.environ.get('OBJ_RETARGET_WORKFLOW_RUNTIME') or (implementation.parent.parent/'configs'/'workflow_runtime.json')
    dense=options.get('dense',{})
    runtime=Path((dense or {}).get('runtime') or default_runtime)
    config=load_runtime(runtime)
    selected={'sapiens':config.get('sapiens',{})}
    if dense is not False:
        reader=(dense or {}).get('model','anyhand')
        selected[reader]=config.get(reader,{})
    weights=[]
    for item in selected.values():
        weights.extend(item[k] for k in ('checkpoint','config','model_config')
                       if item.get(k) and Path(item[k]).is_file())
        if item.get('mano_dir'):
            weights.extend(str(p) for p in Path(item['mano_dir']).glob('*.pkl'))
    frames=Path(h['frames'].get('frames_dir',''))
    frame_inputs=stamps(frames.glob('*.png')) if h['frames'].get('frames_dir') else []
    from ..adapters.perception import evidence_files
    extra = [p for record in options.get('perception',[]) for p in evidence_files(record)]
    return digest(dict(perception=bindings([str(p) for p in extra]), perception_code=bound(implementation.parent/'adapters'/'perception.py'),schema='body-fit-cache/v1', frozen=h['frozen'],
                       frames=h['frames'], human=h['human'], observations=h['observations'],
                       feet=semantics['feet'], body_support=semantics.get('body_support'),
                       baseline=bound(baseline['motion']), options=fit_options, keys=keys,
                       files=bindings([model, h['runtime'], fit_options, keys]),
                       reader_runtime=bound(runtime),readers=selected,weights=stamps(weights),frames_read=frame_inputs,
                       code=[bound(p) for p in sorted(p for p in implementation.rglob('*') if p.suffix in ('.py', '.cpp'))]))


def valid(entry):
    try:
        for item in entry['files']:
            verify(item)
        return True
    except (OSError, ValueError):
        return False


def publish(root, key, folder):
    folder = Path(folder).resolve()
    files = [bound(p) for p in sorted(folder.rglob('*')) if p.is_file()]
    write(Path(root) / 'body_cache' / (key + '.json'), dict(key=key, source=str(folder), files=files))


def reuse(root, key, folder, options):
    entry_path = Path(root) / 'body_cache' / (key + '.json')
    if not entry_path.is_file():
        return None
    entry = read(entry_path)
    if not valid(entry):
        return None
    folder = Path(folder)
    shutil.copytree(entry['source'], folder)
    from ..humanfit.clip import HOLD, GRASP, per_frame, runs
    states = result(root, 'semantics')['hands']
    with np.load(folder / 'hands.npz', allow_pickle=False) as z:
        hands = {name: z[name] for name in z.files}
    n = len(hands['frames'])
    with np.load(folder / 'motion.npz', allow_pickle=False) as z:
        valid_frames = np.asarray(z['human_valid'], dtype=bool)
    masks = {side: per_frame(states[side], n) for side in ('left', 'right')}
    for side in masks:
        hands[side + '_holding'] = np.isin(masks[side], HOLD) & valid_frames
    from ..humanfit.pipeline import HELD
    held = dict(HELD, **options.get('held', {}))
    scale = float(hands['scale'])
    hands.update(gap=held['gap_cm'] / 100 * scale, sigma=held['sigma_cm'] / 100 * scale)
    np.savez_compressed(folder / 'hands.npz', **hands)
    points = [(f, hands[side + '_point_world'][f], hands[side + '_support'][f])
              for side in masks for f in np.flatnonzero(np.isin(masks[side], GRASP) & valid_frames & (hands[side + '_support'] >= .3))]
    np.savez_compressed(folder / 'held_points.npz', frame=np.asarray([p[0] for p in points], int),
                        point_world=np.asarray([p[1] for p in points], float).reshape(-1, 3),
                        weight=np.asarray([p[2] for p in points], float),
                        gap=np.full(len(points), hands['gap']), sigma=np.full(len(points), hands['sigma']))
    report = read(folder / 'summary.json')
    report['clip'] = dict(report.get('clip', {}), holding={side: runs(hands[side + '_holding']) for side in masks})
    report.update(options=dict(report['options'], **options), hands=str(folder / 'hands.npz'), held_points=str(folder / 'held_points.npz'),
                  boards=[str(folder / Path(p).name) for p in report['boards']],
                  reused_fit=dict(source=entry['source'], key=key, motion=bound(folder / 'motion.npz'),
                                  refreshed=['hands.npz', 'held_points.npz']))
    write(folder / 'summary.json', report)
    return report
