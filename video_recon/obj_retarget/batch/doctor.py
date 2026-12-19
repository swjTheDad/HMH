"""What a batch needs on this machine, checked without running any model: its cards and their Blender instances,
the model environments and weights of the runtime, the tools, the code version and the disk.

A card whose Blender instance is not up is no problem by itself: the first job on that card starts it (jobs.run), so
it is a note. start_blender starts every missing instance now (what a run that computes outside jobs wants before its
first stage); only an instance that cannot be started is a problem."""
import shutil
from pathlib import Path

from . import CODE
from .gpus import blender, card, ensure_blender, listening, MCP_PYTHON


def check(batch, runtime=None, start_blender=False):
    from ..frontend.runtime import load_runtime
    problems, notes, cards = [], [], []
    for gpu in batch.data['gpus']:
        try:
            c = card(gpu)
        except ValueError as exc:
            problems.append(str(exc)); continue
        port = blender(c)['BLENDER_PORT']
        up = listening(port)
        if not up and start_blender:
            try:
                ensure_blender(c)
                up = listening(port)
            except Exception as exc:                               # noqa: BLE001 - reported as the card's problem
                problems.append(f'GPU {c["index"]}: its Blender instance (port {port}) cannot be started: '
                                f'{type(exc).__name__}: {str(exc)[-300:]}')
        cards.append(dict(gpu=c['index'], uuid=c['uuid'], blender_port=port, blender='listening' if up else 'not running'))
        if not up and not start_blender:
            notes.append(f'GPU {c["index"]}: no Blender instance on port {port} yet (the first job on that card starts it)')
    import os
    rt = load_runtime(runtime or os.environ.get('OBJ_RETARGET_WORKFLOW_RUNTIME') or (CODE/'configs'/'workflow_runtime.json'))
    need = dict(sam3=('python', 'checkpoint'), da3=('python', 'model'), human3r=('python', 'script', 'checkpoint'),
                moge3=('python', 'checkpoint'), anyhand=('python', 'checkpoint', 'model_config', 'mano_dir'),
                foundationpose=('python', 'repository'), sapiens=('python', 'root', 'config', 'checkpoint'),
                human=('smplx_model',), hunyuan2mv=('python', 'model'))
    models = {}
    for name, keys in need.items():
        missing = [f'{k}={rt.get(name, {}).get(k)}' for k in keys if not rt.get(name, {}).get(k) or not Path(rt[name][k]).exists()]
        models[name] = 'ok' if not missing else missing
        if missing:
            problems.append(f'runtime {name}: missing ' + ', '.join(missing))
    tools = {t: bool(shutil.which(t)) for t in ('ffmpeg', 'ffprobe', 'nvidia-smi', 'blender')}
    tools['blender_mcp_python'] = Path(MCP_PYTHON).exists()
    problems += [f'tool {t} not found' for t, ok in tools.items() if not ok]
    free = shutil.disk_usage(batch.root).free / 2**30
    if free < 50:
        problems.append(f'only {free:.0f} GiB free under {batch.root}')
    return dict(status='ready' if not problems else 'problems', problems=problems, notes=notes, cards=cards, models=models,
                tools=tools, code=batch.data['code'], disk_free_gib=round(free, 1))
