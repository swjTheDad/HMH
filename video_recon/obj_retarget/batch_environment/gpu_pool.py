"""Inference-only multi-GPU queue. No chat agents or model answers are launched."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import os
import subprocess
import time
from ..cache import lock


def inventory():
    p = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.free',
                        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
    if p.returncode:
        raise RuntimeError('Cannot inspect GPUs: ' + p.stderr.strip())
    rows = []
    for line in p.stdout.splitlines():
        index, uuid, free = [x.strip() for x in line.split(',')]
        rows.append(dict(index=index, uuid=uuid, free_mb=float(free)))
    return rows


def devices(rows, requested='all', visible=None):
    """Resolve physical indices/UUIDs, honoring the caller's CUDA restriction."""
    def resolve(tokens):
        found = []
        for token in tokens:
            token = str(token).strip()
            matches = [r for r in rows if token == r['index'] or
                       (token.startswith('GPU-') and r['uuid'].startswith(token))]
            if len(matches) != 1:
                raise ValueError('Unknown/ambiguous physical GPU: ' + token)
            if matches[0]['uuid'] in found:
                raise ValueError('Duplicate GPU aliases')
            found.append(matches[0]['uuid'])
        return found
    visible = os.environ.get('CUDA_VISIBLE_DEVICES') if visible is None else visible
    allowed = resolve(visible.split(',')) if visible not in (None, '', '-1') else (
        [r['uuid'] for r in rows] if visible is None else [])
    selected = allowed if requested == 'all' else resolve(requested if isinstance(requested, list) else requested.split(','))
    if not selected or not set(selected) <= set(allowed):
        raise ValueError('No allowed GPUs, or requested GPUs exceed CUDA_VISIBLE_DEVICES')
    return selected


def run(jobs, worker, *, requested='all', lock_dir='/tmp/obj-retarget-gpu-locks',
        wait_seconds=3600, poll_seconds=2, on_result=None, on_start=None, inspect=inventory):
    """Keep every eligible card occupied, one heavy process per physical UUID.

    Jobs have id/min_free_mb. worker(job, UUID) must set CUDA_VISIBLE_DEVICES.
    A failed job does not cancel independent work. File locks coordinate other
    instances of this queue; live free memory also protects unrelated workloads.
    """
    if not jobs:
        return {}
    if wait_seconds < 0 or poll_seconds <= 0:
        raise ValueError('Invalid GPU waiting budget')
    selected = devices(inspect(), requested)
    pending = list(jobs); active = {}; results = {}; idle_since = time.monotonic()
    def finish(job, value):
        results[job['id']] = value
        if on_result:
            on_result(job, value)
    with ThreadPoolExecutor(max_workers=len(selected)) as pool:
        while pending or active:
            free = {r['uuid']: r['free_mb'] for r in inspect()}
            busy = {v[1] for v in active.values()}
            for device in selected:
                if device in busy:
                    continue
                job = next((j for j in pending if free.get(device, 0) >= j['min_free_mb']), None)
                if job is None:
                    continue
                lease = lock(Path(lock_dir)/(device + '.lock'))
                try:
                    lease.__enter__()
                except BlockingIOError:
                    continue
                pending.remove(job)
                if on_start: on_start(job,device)
                future = pool.submit(worker, job, device)
                active[future] = (job, device, lease, time.monotonic())
            if active:
                done, _ = wait(active, timeout=poll_seconds, return_when=FIRST_COMPLETED)
                for future in done:
                    job, device, lease, started = active.pop(future)
                    try:
                        value = dict(status='complete', output=future.result())
                    except Exception as exc:
                        value = dict(status='failed', error=f'{type(exc).__name__}: {exc}')
                    finally:
                        lease.__exit__(None, None, None)
                    value.update(gpu=device, seconds=time.monotonic()-started)
                    finish(job, value)
                idle_since = time.monotonic()
            elif pending:
                if time.monotonic()-idle_since >= wait_seconds:
                    for job in pending:
                        finish(job, dict(status='waiting_for_gpu', error='No free GPU meets the memory/lease requirement'))
                    pending.clear()
                else:
                    time.sleep(poll_seconds)
    return results
