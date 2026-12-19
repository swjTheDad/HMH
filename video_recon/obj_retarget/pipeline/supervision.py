"""Read-only process status and exception-driven supervision. No model polling."""
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

from ..batch import jobs
from . import agents, repair
from .orchestrator import Run, read, write


def records(run):
    for sid, entry in run.state.get('stages', {}).items():
        for item, record in entry.get('items', {}).items():
            yield f'{sid}/{item}', item, record
        if entry.get('apply'):
            yield f'{sid}/apply', 'batch', entry['apply']
    for name, case in run.state.get('repairs', {}).items():
        yield f'upstream_review/{name}', case.get('video', 'batch'), case


def runtime(run):
    """Actual liveness, alongside (not in place of) the last recorded stage states."""
    loop = run.state.get('loop', {})
    loop_alive = bool(loop.get('pid') and jobs.alive(loop['pid']))
    active, processes = set(), set()
    for _, item, record in records(run):
        if record.get('status') == 'accepted' or not record.get('attempts'):
            continue
        attempt = record['attempts'][-1]
        for kind in ('agent', 'audit', 'compute'):
            pid = (attempt.get(kind) or {}).get('pid')
            if pid and agents.group_alive(pid):
                processes.add(pid)
        if attempt.get('dir'):
            active.update(str(p) for p in repair.jobs_alive(run.root, item if item in run.videos() else None,
                                                          owner=attempt['dir']))
    loop_job = None
    for path in (run.root / 'main' / 'jobs').glob('*/status.json'):
        value = jobs.status(path.parent)
        if loop.get('pid') and value.get('pid') == loop['pid']:
            loop_job = dict(path=str(path.parent), **value)
            break
    finished = run.state.get('finished')
    if loop_alive:
        state = 'running'
    elif loop_job and loop_job['state'] == 'stopped':
        state = 'stopping' if active or processes else 'stopped'
    elif active or processes:
        state = 'orphaned'
    elif finished:
        state = 'failed' if finished.get('failed') else 'waiting' if (
            finished.get('blocked') or finished.get('waiting') or finished.get('needs_review')) else 'completed'
    else:
        state = 'interrupted' if loop else 'not_started'
    return dict(state=state, loop_alive=loop_alive, loop_job=loop_job, active_jobs=sorted(active),
                active_processes=sorted(processes))


def event(run, live, stale_after=0):
    """One small actionable event, or None while work/recovery proceeds normally."""
    failed = []
    for name, _, record in records(run):
        if record.get('status') != 'failed':
            continue
        attempt = (record.get('attempts') or [{}])[-1]
        problems = attempt.get('problems') or [(attempt.get('agent') or {}).get('error') or 'see attempt log']
        failed.append(dict(stage=name, reason='; '.join(map(str, problems))[:500], attempt=attempt.get('dir')))
    finished = run.state.get('finished') or {}
    waiting = dict(finished.get('waiting') or {})
    waiting.update({k: v.get('waiting_for') for k, v in run.state.get('repairs', {}).items() if v.get('status') == 'waiting'})
    if live['state'] in ('stopped', 'stopping'):
        return None                       # an intentional user stop is not a new failure
    if failed or finished.get('failed'):
        names = sorted({r['stage'] for r in failed} | set(finished.get('failed', [])))
        kind, details = 'failed', dict(failures=failed, failed_items=names)
    elif live['state'] in ('orphaned', 'interrupted'):
        kind, details = 'interrupted', dict(active_jobs=live['active_jobs'], active_processes=live['active_processes'])
    elif waiting or finished.get('blocked') or finished.get('needs_review'):
        kind, details = 'needs_attention', dict(waiting=waiting, blocked=finished.get('blocked', []),
                                              needs_review=finished.get('needs_review', []))
    elif finished and live['state'] == 'completed':
        kind, details = 'completed', dict(note='Pipeline accepted its outputs; supervisor still reviews delivery quality.')
    elif stale_after and live['loop_alive'] and time.time() - run.state.get('updated', time.time()) > stale_after:
        kind, details = 'unresponsive', dict(note='Coordinator has stopped updating its state; inspect before interrupting.',
                                           active_jobs=live['active_jobs'], active_processes=live['active_processes'])
    else:
        return None
    return dict(kind=kind, batch=str(run.root), state_path=str(run.folder / 'state.json'), **details)


def same_event(a, b):
    # Processes can finish while the same interruption is being handled. That is not a new alarm.
    return {k: v for k, v in (a or {}).items() if k not in ('active_jobs', 'active_processes')} == {
        k: v for k, v in (b or {}).items() if k not in ('active_jobs', 'active_processes')}


def dispatch(value, command):
    """JSON on stdin, argv without a shell. A failed receiver is not marked notified."""
    result = subprocess.run(command, input=json.dumps(value, ensure_ascii=False), text=True,
                            capture_output=True, timeout=30)
    if result.returncode:
        raise RuntimeError(f'notification command exited {result.returncode}: {result.stderr[-600:]}')
    return result.stdout.strip()[-1000:]


def watch(batch, command, every=10, once=False, stale_after=0):
    """Cheap local checks; the receiver is called only for new actionable events."""
    if every <= 0 or stale_after < 0 or not command:
        raise ValueError('watch needs --notify COMMAND, a positive --every and nonnegative --stale-after')
    folder = Path(batch).resolve() / 'pipeline'
    with (folder / 'supervision.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = folder / 'supervision.json'
        previous = read(receipt, {})
        while True:
            run = Run(batch)
            live = runtime(run)
            value = event(run, live, stale_after)
            error = None
            if value and not same_event(previous.get('event'), value):
                try:
                    response = dispatch(value, command)
                except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                    error = str(exc)
                    write(folder / 'supervision_error.json', dict(event=value, error=error, at=time.time()))
                    print(error, file=sys.stderr, flush=True)
                else:
                    previous = dict(event=value, delivered_at=time.time(), receiver_response=response)
                    write(receipt, previous)
                    (folder / 'supervision_error.json').unlink(missing_ok=True)
                    print(json.dumps(previous, ensure_ascii=False), flush=True)
            elif value is None and previous and live['state'] == 'running':
                # A genuinely resumed run can report a later recurrence; repeated polls cannot.
                previous = {}
                write(receipt, previous)
            if once or (not error and live['state'] in ('completed', 'failed', 'waiting', 'stopped', 'interrupted')):
                return dict(runtime=live, notified=bool(previous), notification_error=error)
            time.sleep(max(every, 60) if error else every)
