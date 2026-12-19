"""The environment a command of one conversation runs with: its card, that card's Blender instance, the repository.

Every card has its own Blender MCP instance (${HMH_BLENDER_STATE}/instances/<GPU UUID>, port 11000 + card index); the
instance renders on that card. A video's commands use its card (batch.json videos.<id>.gpu); the main
conversation's model runs lease cards from the batch's list themselves."""
import os
import socket
import subprocess
from contextlib import contextmanager
from pathlib import Path

from . import CODE

_DEFAULT_BLENDER_STATE = Path(os.environ.get('HMH_BLENDER_STATE', str(Path.home() / '.cache/hmh/blender-mcp')))
INSTANCES = Path(os.environ.get('OBJ_RETARGET_BLENDER_INSTANCES', str(_DEFAULT_BLENDER_STATE / 'instances')))
PORT_BASE = int(os.environ.get('OBJ_RETARGET_BLENDER_PORT_BASE', '11000'))
LOCKS = Path('/tmp/obj-retarget-gpu-locks')          # the same per-card locks as the workflow's model runs
MCP_PYTHON = str(Path(os.environ.get('OBJ_RETARGET_BLENDER_MCP_ROOT', str(Path.home() / 'tools/blender-mcp'))) / '.venv/bin/python')


def cards():
    """[{index, uuid}] of this machine's GPUs."""
    p = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], capture_output=True, text=True,
                       timeout=20)
    if p.returncode:
        raise RuntimeError('Cannot list GPUs: ' + p.stderr.strip())
    return [dict(index=a.strip(), uuid=b.strip()) for a, b in (line.split(',') for line in p.stdout.splitlines() if line.strip())]


def card(gpu):
    """A card by index or UUID (prefix)."""
    gpu = str(gpu)
    rows = [c for c in cards() if c['index'] == gpu or (gpu.startswith('GPU-') and c['uuid'].startswith(gpu))]
    if len(rows) != 1:
        raise ValueError(f'Unknown GPU {gpu!r}')
    return rows[0]


def blender(c):
    """The Blender MCP environment of card c (pure: no files written)."""
    state = INSTANCES/c['uuid']
    return dict(OBJ_RETARGET_BLENDER_STATE=str(state), OBJ_RETARGET_BLENDER_GRAPHICS=str(state/'graphics.json'),
                BLENDER_HOST='127.0.0.1', BLENDER_PORT=str(PORT_BASE + int(c['index'])))


def listening(port):
    try:
        with socket.create_connection(('127.0.0.1', int(port)), timeout=.3):
            return True
    except OSError:
        return False


def ensure_blender(c):
    """Start or adopt card c's Blender instance and verify launcher ownership (about 0.2s if already running)."""
    env = blender(c)
    if listening(env['BLENDER_PORT']):
        subprocess.run([MCP_PYTHON, str(CODE/'obj_retarget/workflow/blender_instance_launch.py'), '--ensure-only'],
                       env={**os.environ, **env}, check=True, capture_output=True, text=True, timeout=30)
        return False
    from ..video_task.resources import blender_environment
    env = blender_environment(c['uuid'], port_base=PORT_BASE)  # writes that card's X server config
    subprocess.run([MCP_PYTHON, str(CODE/'obj_retarget/workflow/blender_instance_launch.py'), '--ensure-only'],
                   env={**os.environ, **env}, check=True, capture_output=True, text=True, timeout=120)
    return True


@contextmanager
def spare():
    """Another card of this batch that nothing holds right now, held for the time of the block: the environment
    variables that put a process on it (its CUDA device and Blender instance), or None when there is none (no batch
    in the environment, a batch of one card, every other card busy). For work that splits into independent parts
    (the two hands of a sequence solve): the part on the spare card computes what it would have computed here, so a
    command is never slower or different for asking, only sooner when a card is idle."""
    import fcntl
    from .layout import Batch
    found = stream = None
    try:
        batch, mine = os.environ.get('OBJ_RETARGET_BATCH'), os.environ.get('OBJ_RETARGET_GPU_UUID')
        if batch and mine:
            listed = [str(g) for g in Batch(batch).data.get('gpus', [])]
            for c in cards():
                if c['uuid'] == mine or c['index'] not in listed:
                    continue
                LOCKS.mkdir(parents=True, exist_ok=True)
                stream = open(LOCKS/(c['uuid'] + '.lock'), 'a')
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    stream.close(); stream = None
                    continue
                found = dict(blender(c), CUDA_VISIBLE_DEVICES=c['uuid'], OBJ_RETARGET_GPU_UUID=c['uuid'], OBJ_RETARGET_GPU_INDEX=c['index'])
                break
    except Exception:                                      # noqa: BLE001 - no spare card is always a valid answer
        found = None
    try:
        yield found
    finally:
        if stream is not None:
            stream.close()


def environment(batch, vid=None, base=None):
    """os.environ plus: the repository on PYTHONPATH, single-threaded BLAS (several conversations share the CPUs),
    and for a video its card and Blender instance; the main conversation sees every card (its model runs lease them)."""
    env = dict(os.environ if base is None else base)
    env['PYTHONPATH'] = os.pathsep.join([str(CODE)] + [p for p in env.get('PYTHONPATH', '').split(os.pathsep) if p and p != str(CODE)])
    env.update(PYTHONDONTWRITEBYTECODE='1', OBJ_RETARGET_BATCH=str(batch.root), OBJ_RETARGET_VIDEO=vid or 'main')
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        env.setdefault(key, '1')
    env.pop('OBJ_RETARGET_GPU_LEASE', None)
    if vid in (None, 'main'):
        env.pop('CUDA_VISIBLE_DEVICES', None)
        c = card(batch.data['gpus'][0])
    else:
        c = card(batch.video(vid)['gpu'])
        env['CUDA_VISIBLE_DEVICES'] = c['uuid']
    env.update(blender(c), OBJ_RETARGET_GPU_UUID=c['uuid'], OBJ_RETARGET_GPU_INDEX=c['index'])
    return env, c
