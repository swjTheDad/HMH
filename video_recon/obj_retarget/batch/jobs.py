"""Background jobs that outlive the command that started them, for both Claude and Codex.

start returns at once; the job waits for its card (the per-card lock the workflow's model runs use, so two heavy
steps never share a card), runs, and records its state. wait blocks up to a timeout (under the agents' command
limits); call it again until the job is done. What wait prints stays in the caller's context for the rest of its
session, so it is rationed (outcome): the state alone while the job runs; when it is done, its result in brief and
where the whole of it is; the log's tail only when it failed, cut by characters (one log line can be tens of kB).

<folder>/jobs/<name>/  command.json, status.json, log.txt"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from ..workflow.io import read, write
from . import CODE

DONE = ('done', 'failed', 'stopped')
OWNER = 'OBJ_RETARGET_ATTEMPT'   # a pipeline model task's environment names its attempt: its jobs are recorded as its own
KILL_AFTER = 60                  # seconds a job is asked to stop (SIGTERM) before it is killed
RESULT_CHARS, TAIL_CHARS, FAILED_CHARS = 2000, 600, 3000     # what wait prints of a result, of a plain log, of a failure


def folder(batch, vid, name):
    if not name.replace('_', '').replace('-', '').replace('.', '').isalnum():
        raise ValueError('Job names: letters, digits, _ - .')
    return batch.folder(vid)/'jobs'/name


def start(batch, vid, name, command, gpu=True):
    """Start command (argv) as job name of video vid (or 'main'); gpu: hold the video's card while it runs."""
    if not command:
        raise ValueError('Give the command after --')
    d = folder(batch, vid, name)
    if d.exists():
        raise FileExistsError(f'Job {name} exists ({status(d)["state"]}); choose a new name')
    d.mkdir(parents=True)
    command = list(command)
    if command[0] in ('python', 'python3'):
        command[0] = batch.python
    owner = os.environ.get(OWNER)
    write(d/'command.json', dict(argv=command, cwd=str(batch.folder(vid)), video=vid, gpu=bool(gpu) and vid not in (None, 'main'),
                                 batch=str(batch.root), **({'owner': owner} if owner else {})))
    write(d/'status.json', dict(state='queued', created=time.time(), **({'owner': owner} if owner else {})))
    env = {**os.environ, 'PYTHONPATH': str(CODE), 'PYTHONDONTWRITEBYTECODE': '1'}
    with open(d/'log.txt', 'ab') as log:
        subprocess.Popen([batch.python, '-B', '-m', 'obj_retarget.batch.jobs', str(d)], cwd=str(batch.folder(vid)), env=env,
                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    return dict(job=str(d), state='queued', log=str(d/'log.txt'),
                next=f'wait: job wait {name} (repeat until done; nothing to do meanwhile but other work)')


def status(d):
    d = Path(d)
    value = read(d/'status.json')
    if value['state'] in ('queued', 'waiting_for_gpu', 'running') and value.get('runner') and not alive(value['runner']):
        value = (dict(value, state='stopped', error='stopped on request (job stop)') if (d/'stop_requested').exists() else
                 dict(value, state='failed', error='the job runner died (machine restart or kill)'))
    return value


def alive(pid):
    """Running: an exited process its parent has not reaped (a zombie) is not."""
    from ..workflow.io import process_identity
    return process_identity(pid) is not None


def tail(d, lines=30, chars=None):
    """The log's last lines; chars: at most that many characters of them (the end kept, the cut marked)."""
    path = Path(d)/'log.txt'
    if not path.exists():
        return ''
    with open(path, 'rb') as f:
        f.seek(0, 2); size = f.tell(); f.seek(max(0, size - 64 * 1024))
        text = f.read().decode('utf-8', 'replace')
    text = '\n'.join(text.splitlines()[-lines:])
    if chars is not None and len(text) > chars:
        text = f'[... {len(text) - chars} characters before this are in the log]\n' + text[-chars:]
    return text


def brief(value, chars=RESULT_CHARS, keep=3):
    """A JSON value small enough to print: lists longer than `keep` become their count and first items, long strings
    are cut, and when it is still over `chars`, deeper levels become their sizes. What is left out is in the file the
    caller names beside it; nothing here judges what matters."""
    def shrink(v, depth):
        if isinstance(v, dict):
            if depth <= 0:
                return f'{{{len(v)} keys}}'
            return {k: shrink(x, depth - 1) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            if depth <= 0:
                return f'[{len(v)} items]'
            if len(v) > keep:
                return dict(count=len(v), first=[shrink(x, depth - 1) for x in v[:keep]])
            return [shrink(x, depth - 1) for x in v]
        if isinstance(v, str) and len(v) > 300 and not v.startswith('/'):
            return v[:300] + f'... [{len(v)} characters]'
        return v
    for depth in (6, 4, 3, 2, 1):
        out = shrink(value, depth)
        if len(json.dumps(out, ensure_ascii=False)) <= chars:
            return out
    return out


def last_json(d):
    """The value of the log's last non-empty line when it is JSON (video_task prints its result as one final line),
    else None."""
    path = Path(d)/'log.txt'
    last = ''
    if path.exists():
        with path.open(errors='replace') as stream:
            for line in stream:
                if line.strip():
                    last = line.strip()
    try:
        value = json.loads(last) if last[:1] in '{[' else None
    except ValueError:
        value = None
    return value


def outcome(d, lines=30, value=None):
    """What a caller needs of a job, in as few characters as say it. Not finished: its state. Done: the result its
    command printed, in brief (the whole of it is the log's last line; the files it names hold the rest), or the end of
    a plain log. Failed or stopped: the error and the log's tail, cut by characters. value: its status, when the caller
    has just read it."""
    d = Path(d)
    value = status(d) if value is None else value
    out = dict(job=d.name, state=value['state'], log=str(d/'log.txt'),
               **{k: value[k] for k in ('exit_code', 'seconds', 'error', 'gpu') if value.get(k) is not None})
    if value['state'] not in DONE:
        return out
    result = last_json(d)
    if value['state'] != 'done':
        if isinstance(result, dict) and result.get('error'):     # video_task's own one-line error and its log
            out['result'] = brief(result, FAILED_CHARS)
        else:
            out['tail'] = tail(d, lines, FAILED_CHARS)
    elif isinstance(result, dict) and result.get('receipt'):
        out['result'] = result          # a step's receipt is already what its reader needs, at the size it chose
    elif result is not None:
        out['result'] = brief(result)
        if out['result'] != result:
            out['result_in'] = 'the last line of log (JSON); read the fields you need, not the whole line'
    else:
        out['tail'] = tail(d, 5, TAIL_CHARS)
    return out


def wait(d, timeout=540, lines=30):
    """The job's outcome (see outcome) when done, or its state after timeout seconds; None waits until a terminal
    state."""
    if timeout is not None and timeout < 0:
        raise ValueError('Job wait timeout must be nonnegative, or use --until-done')
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        value = status(d)
        if value['state'] in DONE:
            return outcome(d, lines, value)
        if deadline is not None and time.monotonic() >= deadline:
            return dict(outcome(d, lines, value), next='still running: wait again (or go on with other work)')
        time.sleep(2)


def run_to_completion(batch, vid, name, command, gpu=True):
    """One caller invocation; durable background work, followed by its terminal result.

    Reattaching with the identical argv waits on the same job. Interrupted clients
    neither kill it nor start duplicate work. Failures keep their log and exit code.
    """
    d=folder(batch,vid,name)
    argv=list(command)
    if argv and argv[0] in ('python','python3'):argv[0]=batch.python
    if d.exists():
        if read(d/'command.json')['argv']!=argv:
            raise ValueError('Job name already used for another command')
    else:
        start(batch,vid,name,command,gpu)
    return wait(d,None,lines=5)     # video_task prints its result as one final JSON line: outcome gives it in brief


def listing(batch, vid):
    root = batch.folder(vid)/'jobs'
    rows = []
    for d in sorted(root.glob('*/status.json'), key=lambda p: p.stat().st_mtime):
        value = status(d.parent)
        rows.append(dict(name=d.parent.name, state=value['state'], seconds=value.get('seconds'),
                         exit_code=value.get('exit_code')))
    return rows


def stop(d):
    """Ask a job to stop: SIGTERM to its command and its runner; called again KILL_AFTER seconds or more after the
    first request while they still run, SIGKILL."""
    d = Path(d)
    mark = d/'stop_requested'               # whoever records the end next reads it as a stop, not a death
    try:
        asked = float(mark.read_text())
    except (OSError, ValueError):
        asked = time.time()
        mark.write_text(str(asked))
    sent = signal.SIGKILL if time.time() - asked >= KILL_AFTER else signal.SIGTERM
    value = status(d)
    for key in ('pid', 'runner'):
        if value.get(key) and alive(value[key]):
            try:
                os.killpg(int(value[key]), sent)
            except OSError:
                pass
    return dict(job=str(d), state='stopping', signal=sent.name)


def per_operation(argv):
    """Whether a command takes its card per operation instead of for its whole run: the video_task commands that
    compute (run, step, hands). One such command is a chain of operations of which some need no card at all (an
    object solve) and some need it for minutes; held from start to end, the card sat idle under the first and a
    second job of the video waited for the whole chain."""
    words = [str(a) for a in argv]
    return any('obj_retarget.video_task' in a for a in words) and any(a in ('run', 'step', 'hands') for a in words)


def run(d):
    """The job runner (a detached session of its own): wait for the card (unless the command's operations take it
    themselves, per_operation), run, record."""
    from .gpus import LOCKS, ensure_blender, environment
    from .layout import Batch
    d = Path(d); spec = read(d/'command.json')
    batch = Batch(spec['batch']); vid = spec['video']
    started = time.time(); state = read(d/'status.json')
    state.update(runner=os.getpid()); write(d/'status.json', state)
    child = None

    def stopped(signum, frame):
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
        write(d/'status.json', dict(state, state='stopped', ended=time.time(), seconds=round(time.time() - started, 1)))
        sys.exit(1)
    signal.signal(signal.SIGTERM, stopped)
    env, c = environment(batch, vid)
    lock = None
    if spec['gpu'] and per_operation(spec['argv']):
        # the command's operations take the card themselves, each for its own time (video_task.resources.card)
        from ..video_task.resources import CARD_LOCK
        LOCKS.mkdir(parents=True, exist_ok=True)
        env[CARD_LOCK] = str(LOCKS/(c['uuid'] + '.lock'))
    elif spec['gpu']:
        import fcntl
        LOCKS.mkdir(parents=True, exist_ok=True)
        lock = open(LOCKS/(c['uuid'] + '.lock'), 'a')
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if state['state'] != 'waiting_for_gpu':
                    state.update(state='waiting_for_gpu', gpu=c['index']); write(d/'status.json', state)
                time.sleep(2)
    try:
        import fcntl
        LOCKS.mkdir(parents=True, exist_ok=True)
        with open(LOCKS/(c['uuid'] + '.blender.lock'), 'a') as starting:      # two jobs of a card do not both start it
            fcntl.flock(starting, fcntl.LOCK_EX)
            started_blender = ensure_blender(c)
        if started_blender:
            print(f'[job] started the Blender instance of GPU {c["index"]}', flush=True)
        state.update(state='running', gpu=c['index'], started=time.time()); write(d/'status.json', state)
        print(f'[job] {json.dumps(spec["argv"])} on GPU {c["index"]}', flush=True)
        with open(d/'log.txt', 'ab') as log:
            child = subprocess.Popen(spec['argv'], cwd=spec['cwd'], env=env, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            state.update(pid=child.pid); write(d/'status.json', state)
            code = child.wait()
        state.update(state='done' if code == 0 else 'stopped' if (d/'stop_requested').exists() else 'failed', exit_code=code,
                     ended=time.time(), seconds=round(time.time() - started, 1))
    except Exception as exc:                               # noqa: BLE001 - recorded for the agent
        state.update(state='failed', error=f'{type(exc).__name__}: {exc}', ended=time.time(),
                     seconds=round(time.time() - started, 1))
    finally:
        write(d/'status.json', state)
        if lock is not None:
            lock.close()


if __name__ == '__main__':
    run(sys.argv[1])
