"""A local receiver sees new failures once, never routine work or deliberate stops."""
import json
import os
import sys

from obj_retarget.pipeline.orchestrator import Run, write
from obj_retarget.pipeline.supervision import event, runtime, watch


def batch(tmp_path):
    root = tmp_path / 'batch'
    (root / 'pipeline').mkdir(parents=True)
    write(root / 'batch.json', dict(videos={'v': {}}))
    write(root / 'pipeline/pipeline.json', dict(schema='pipeline/v1'))
    run = Run(root)
    run.state['loop'] = dict(pid=os.getpid())
    return run


def test_real_process_status_distinguishes_work_stop_and_interruption(tmp_path):
    run = batch(tmp_path)
    assert runtime(run)['state'] == 'running' and event(run, runtime(run)) is None
    # A stale recorded "running" stage must not masquerade as a live process.
    dead = 2 ** 30
    run.state['loop']['pid'] = dead
    run.state['stages'] = dict(mesh=dict(items=dict(batch=dict(status='running', attempts=[]))))
    assert runtime(run)['state'] == 'interrupted'
    assert event(run, runtime(run))['kind'] == 'interrupted'
    job = run.root / 'main/jobs/pipeline'
    job.mkdir(parents=True)
    write(job / 'status.json', dict(state='running', pid=dead, runner=dead))
    (job / 'stop_requested').touch()
    assert runtime(run)['state'] == 'stopped' and event(run, runtime(run)) is None


def test_failed_notification_is_retried_and_success_is_deduplicated(tmp_path):
    run = batch(tmp_path)
    run.state['stages'] = dict(masks=dict(items={}, apply=dict(status='failed', attempts=[dict(
        dir=str(run.root / 'pipeline/stages/masks/apply/1'), problems=['cannot apply selection'])])))
    write(run.folder / 'state.json', run.state)
    failed = watch(run.root, [sys.executable, '-c', 'import sys; sys.exit(7)'], once=True)
    assert failed['notification_error'] and not (run.folder / 'supervision.json').exists()
    inbox = tmp_path / 'inbox.jsonl'
    receiver = [sys.executable, '-c',
                'import sys; open(sys.argv[1], "a").write(sys.stdin.read() + "\\n")', str(inbox)]
    delivered = watch(run.root, receiver, once=True)
    assert delivered['notified'] and not (run.folder / 'supervision_error.json').exists()
    # The loop's final bookkeeping must not send the same failure again.
    run.state['finished'] = dict(failed=['masks/apply'])
    write(run.folder / 'state.json', run.state)
    watch(run.root, receiver, once=True)
    messages = [json.loads(line) for line in inbox.read_text().splitlines()]
    assert len(messages) == 1 and messages[0]['failures'][0]['reason'] == 'cannot apply selection'
    # After actual recovery, a later recurrence is actionable again.
    run.state.pop('finished')
    run.state['stages']['masks']['apply']['status'] = 'running'
    write(run.folder / 'state.json', run.state)
    watch(run.root, receiver, once=True)
    assert len(inbox.read_text().splitlines()) == 1
    run.state['stages']['masks']['apply']['status'] = 'failed'
    write(run.folder / 'state.json', run.state)
    watch(run.root, receiver, once=True)
    assert len(inbox.read_text().splitlines()) == 2
