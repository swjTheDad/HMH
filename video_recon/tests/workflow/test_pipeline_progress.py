"""Limits follow progress, not counts: a send-back, a check round, an apply round or a case edit stops only when it
repeats itself or changes nothing; a per-video reopen redoes that video; a turn that ends on a running job is no
round; stopping has a deadline. Models, jobs and computations are fakes."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from obj_retarget.pipeline import accept, agents, orchestrator, progress, prompts, repair
from obj_retarget.pipeline.decisions import problems
from obj_retarget.pipeline.spec import MAIN_PREP, Point, Stage, table

GONE = 2 ** 22 + 77                                     # no such process


def make(tmp_path, stages, videos=('v1',)):
    root = tmp_path / 'batch'
    (root / 'pipeline').mkdir(parents=True)
    (root / 'batch.json').write_text(json.dumps(dict(videos={v: {} for v in videos}, gpus=['0'])))
    (root / 'pipeline' / 'pipeline.json').write_text(json.dumps(dict(schema='pipeline/v1')))
    run = orchestrator.Run(root, stages)
    run.issue = lambda text: None
    return run


def accepted(run):
    for sid in run.order:
        for record in run.entry(sid)['items'].values():
            record['status'] = 'accepted'


def reopen(run, sid, item, target, k, scope='batch', edits=None, why='seen on the boards'):
    """An accepted attempt of sid/item that carries one reopen decision; returns (record, attempt)."""
    record = run.entry(sid)['items'][item]
    attempt = run.new_attempt(sid, item, record)
    board = run.root / 'board.jpg'
    board.write_bytes(b'pixels')
    value = dict(schema='decision/v1', id=f'reopen{k}', stage=sid, scope=item, point='call', question='?', kind='reopen',
                 policy='agent', reason=why, why=why, target=dict(stage=target, scope=scope), viewed=[dict(path=str(board))])
    if edits is not None:
        value['edits'] = edits
    (Path(attempt['dir']) / 'decisions' / 'reopen.json').write_text(json.dumps(value))
    return record, attempt


REVIEW = (Stage('mesh', 'mesh'), Stage('asset', 'asset', needs=('mesh',)), Stage('seeds', 'seeds', needs=('asset',)),
          Stage('seeds_review', 'review', needs=('seeds',), run='agent', tier='T2', points=(Point('seeds', 'approve'),),
                may_reopen=('mesh', 'asset')))


def opening(run, name, text):
    path = run.root / f'{name}.json'
    path.write_text(json.dumps(dict(schema='asset-opening-request/v1', note=text)))
    return [dict(kind='opening', request=str(path))]


def test_three_reviews_that_each_ask_something_new_are_all_carried_out(tmp_path):
    """A review that finds a real, different fault each round is making progress: no count stops it."""
    run = make(tmp_path, REVIEW)
    accepted(run)
    for k, what in enumerate(('an opening the mesh lacks', 'the object lies on its side at rest', 'a second opening'), 1):
        record, attempt = reopen(run, 'seeds_review', 'batch', 'asset', k, edits=opening(run, f'request{k}', what))
        run.accept('seeds_review', 'batch', record, attempt)
        assert record['status'] == 'pending' and run.state['stages']['asset']['items']['batch']['status'] == 'pending'
        accepted(run)
    assert len(run.state['send_backs']) == 3 and not run.state['warnings']


def test_the_same_request_on_the_same_version_is_refused_at_once(tmp_path, monkeypatch):
    """A computation asked the same thing of the same asset gives the same asset: the second send-back shows no
    progress, whichever attempt folder the asset stands in; the same request in another file is the same request."""
    run = make(tmp_path, REVIEW)
    accepted(run)
    monkeypatch.setattr(accept, 'product', lambda r, sid, item='batch': dict(mesh='unchanged') if sid == 'asset' else None)
    first = opening(run, 'a', 'a hole')
    record, attempt = reopen(run, 'seeds_review', 'batch', 'asset', 1, edits=first)
    run.accept('seeds_review', 'batch', record, attempt)
    accepted(run)
    copy = opening(run, 'a_again', 'a hole')                   # another path, the same content
    record, attempt = reopen(run, 'seeds_review', 'batch', 'asset', 2, edits=copy)
    run.accept('seeds_review', 'batch', record, attempt)
    assert record['status'] == 'failed' and len(run.state['send_backs']) == 1
    assert 'without progress' in run.state['warnings'][-1] and 'same request' in run.state['warnings'][-1]
    assert run.state['stages']['asset']['items']['batch']['status'] == 'accepted'       # nothing was reset


def test_two_redos_that_leave_the_product_unchanged_stop_the_third_request(tmp_path, monkeypatch):
    run = make(tmp_path, REVIEW)
    accepted(run)
    monkeypatch.setattr(accept, 'product', lambda r, sid, item='batch': dict(mesh='unchanged') if sid == 'asset' else None)
    for k in (1, 2, 3):
        record, attempt = reopen(run, 'seeds_review', 'batch', 'asset', k, edits=opening(run, f'r{k}', f'request {k}'))
        run.accept('seeds_review', 'batch', record, attempt)
        if k < 3:
            assert record['status'] == 'pending'
            accepted(run)
    assert record['status'] == 'failed' and 'unchanged' in run.state['warnings'][-1]
    # a product that did change between the rounds is progress: the same three requests pass
    run = make(tmp_path / 'changing', REVIEW)
    accepted(run)
    version = iter(range(9))
    monkeypatch.setattr(accept, 'product', lambda r, sid, item='batch': dict(mesh=next(version)) if sid == 'asset' else None)
    for k in (1, 2, 3):
        record, attempt = reopen(run, 'seeds_review', 'batch', 'asset', k, edits=opening(run, f'r{k}', f'request {k}'))
        run.accept('seeds_review', 'batch', record, attempt)
        assert record['status'] == 'pending'
        accepted(run)


def test_the_wide_bound_and_what_a_request_is(tmp_path):
    rows = [dict(request=f'r{k}', base=f'b{k}') for k in range(orchestrator.MAX_REOPENS)]
    assert progress.stalled(rows[:-1], dict(request='new', base='new'), orchestrator.MAX_REOPENS) is None
    assert 'times already' in progress.stalled(rows, dict(request='new', base='new'), orchestrator.MAX_REOPENS)
    a, b = tmp_path / 'a.json', tmp_path / 'b.json'
    a.write_text('{"x": 1}'); b.write_text('{"x": 1}')
    target = dict(stage='asset', scope='batch')
    same = lambda path, **more: progress.request(dict(target=target, why='w', edits=[dict(kind='opening', request=str(path))], **more))
    assert same(a) == same(b) == same(a, id='another record', reason='told otherwise')   # content, not where it is written
    b.write_text('{"x": 2}')
    assert same(a) != same(b)
    assert progress.request(dict(target=target, why='one reason')) != progress.request(dict(target=target, why='another'))


def test_the_asset_product_is_its_mesh_size_and_poses(tmp_path):
    def asset(folder, mesh, size, pose):
        (folder / 'asset' / 'object').mkdir(parents=True)
        (folder / 'asset' / 'object' / 'asset.json').write_text(json.dumps(dict(mesh_sha256=mesh, source_scale=dict(a=size))))
        (folder / 'scale.json').write_text(json.dumps(dict(shared_scale=size, made=str(folder))))
        (folder / 'calibration.json').write_text(json.dumps(dict(poses=dict(a=pose), seconds=time.time(), boards=[str(folder)])))
        return dict(asset=str(folder / 'asset'), shared_scale=str(folder / 'scale.json'), calibration=str(folder / 'calibration.json'))
    outputs = {}
    run = SimpleNamespace(outputs=lambda sid, item='batch': outputs[sid])
    outputs['asset'] = asset(tmp_path / '1', 'm', .2, [0, 0, 1])
    first = progress.digest(accept.product(run, 'asset'))
    outputs['asset'] = asset(tmp_path / '2', 'm', .2, [0, 0, 1])            # computed again in another folder: the same
    assert progress.digest(accept.product(run, 'asset')) == first
    for changed in (('n', .2, [0, 0, 1]), ('m', .21, [0, 0, 1]), ('m', .2, [0, 1, 0])):
        outputs['asset'] = asset(tmp_path / str(changed), *changed)
        assert progress.digest(accept.product(run, 'asset')) != first
    outputs['timeline'] = dict(anything=1)
    assert accept.product(run, 'timeline') is None                          # a model's judgment is not compared
    outputs['asset'] = {}
    assert accept.product(run, 'asset') is None                             # nothing delivered yet


PER_VIDEO = (Stage('timeline', 't', scope='video', run='agent', tier='T1', points=(Point('timeline', 'describe'),)),
             Stage('perception', 'p', needs=('timeline',)),
             Stage('masks', 'm', scope='video', needs=('perception',), run='agent', tier='T1', points=(Point('mask', 'choose'),),
                   may_reopen=('timeline',)))


def test_a_reopen_that_names_one_video_redoes_that_video_and_counts_for_it_alone(tmp_path):
    videos = ['v1', 'v2', 'v3', 'v4']
    run = make(tmp_path, PER_VIDEO, videos)
    accepted(run)
    for k, v in enumerate(videos[:3], 1):               # three videos each ask for THEIR timeline: none is refused
        record, attempt = reopen(run, 'masks', v, 'timeline', k, scope=v, why=f'{v}: a held segment is called rest')
        run.accept('masks', v, record, attempt)
        timeline = run.state['stages']['timeline']
        assert record['status'] == 'pending' and [i for i, r in timeline['items'].items() if r['status'] == 'pending'] == [v]
        assert all(r['status'] == 'pending' for r in run.state['stages']['masks']['items'].values())   # what reads it: whole
        assert run.state['stages']['perception']['items']['batch']['status'] == 'pending'
        assert timeline['reopened_for'][timeline['reopened'][-1]] == v
        accepted(run)
    assert sorted((s['item'], s['scope']) for s in run.state['send_backs']) == [(v, v) for v in videos[:3]]
    # the redone video is told why; another video's item is not shown a reason that named that video alone
    stage = run.stages['timeline']
    assert 'reopen.json' in prompts.sent_back(run, stage, 'v1') and 'masks/v1' in prompts.sent_back(run, stage, 'v1')
    assert prompts.sent_back(run, stage, 'v4') == ''
    # a scope that is no video of the stage, or a batch stage as target, is the whole stage
    record, attempt = reopen(run, 'masks', 'v4', 'timeline', 9, scope='batch')
    run.accept('masks', 'v4', record, attempt)
    assert all(r['status'] == 'pending' for r in run.state['stages']['timeline']['items'].values())


def test_check_rounds_count_only_when_nothing_was_fixed(tmp_path, monkeypatch):
    """Told what is missing, a task that fixes one gap each round goes on; one that leaves the same gaps fails after
    MAX_ROUNDS in a row; ROUND_LIMIT bounds the rounds whatever they fixed."""
    run = make(tmp_path, (Stage('look', 'look', run='agent', tier='T1'),))
    told = []
    def launch(tier, folder, message, cwd, thread=None, **kw):
        told.append(message)
        return dict(tier=tier, pid=GONE, events='/nonexistent', started=0, thread='t', round=len(told)), None
    monkeypatch.setattr(agents, 'launch', launch)
    monkeypatch.setattr(agents, 'poll', lambda task, proc=None: 'completed')
    gaps = [['a', 'b', 'c'], ['b', 'c'], ['c'], ['c'], ['d'], ['d'], ['d']]
    monkeypatch.setattr(accept, 'problems', lambda r, stage, item, attempt: gaps.pop(0))
    record = run.entry('look')['items']['batch']
    attempt = run.new_attempt('look', 'batch', record)
    record['status'] = 'running'
    attempt['agent'] = dict(tier='T1', pid=GONE, events='/nonexistent', thread='t', prompt='prompt.md', rounds=0, failures=0)
    for expected in (1, 1, 1, 2, 1, 2):
        run.advance('look', 'batch')
        assert record['status'] == 'running' and attempt['agent']['stalled'] == expected
    run.advance('look', 'batch')                        # 'd' a third time in a row: nothing got fixed
    assert record['status'] == 'failed' and '3 rounds that fixed nothing (7 rounds in all)' in run.state['warnings'][-1]
    # the wide bound: a different gap every round is still bounded
    record['status'], attempt['agent'] = 'running', dict(attempt['agent'], rounds=0, stalled=0, lacking=None)
    endless = iter(range(99))
    monkeypatch.setattr(accept, 'problems', lambda r, stage, item, attempt: [f'gap {next(endless)}'])
    for _ in range(orchestrator.ROUND_LIMIT):
        run.advance('look', 'batch')
    assert record['status'] == 'failed' and attempt['agent']['rounds'] == orchestrator.ROUND_LIMIT - 1


def job(root, where, name, owner=None, runner=None):
    folder = root / where / 'jobs' / name
    folder.mkdir(parents=True)
    (folder / 'status.json').write_text(json.dumps(dict(state='running', runner=runner or os.getpid(), created=time.time(),
                                                        **({'owner': owner} if owner else {}))))
    (folder / 'log.txt').write_text('working\n')
    return folder


def finish(folder, **status):
    (folder / 'status.json').write_text(json.dumps(dict(state='done', exit_code=0, seconds=5, **status)))
    (folder / 'log.txt').write_text('working\n' + json.dumps(dict(run='/somewhere/run', audit='findings')) + '\n')


def test_a_turn_that_ends_while_its_job_runs_is_no_round_and_the_task_is_woken(tmp_path, monkeypatch):
    """However the job was started (the video stage: any job of its video), ending the turn on it burns no round: the
    item waits, and when the job has ended the session is woken with its outcome in brief."""
    run = make(tmp_path, (Stage('video', 'video', scope='video', run='agent', tier='TV', summary=False),))
    told = []
    def launch(tier, folder, message, cwd, thread=None, **kw):
        told.append((message, kw.get('env')))
        return dict(tier=tier, pid=GONE, events='/nonexistent', started=0, thread='s1', round=len(told)), None
    monkeypatch.setattr(agents, 'launch', launch)
    monkeypatch.setattr(agents, 'poll', lambda task, proc=None: 'completed')
    record = run.entry('video')['items']['v1']
    attempt = run.new_attempt('video', 'v1', record)
    record['status'] = 'running'
    attempt['agent'] = dict(tier='TV', pid=GONE, events='/nonexistent', thread='s1', prompt='prompt.md', rounds=0, failures=0)
    work = job(run.root, 'videos/v1', 'fit_one')
    for _ in range(5):                                  # five loop steps while the job runs: nothing is told, no round
        run.advance('video', 'v1')
    assert record['status'] == 'running' and attempt['agent']['rounds'] == 0 and not told
    assert attempt['parked']['jobs'] == [str(work)]
    finish(work)
    run.advance('video', 'v1')
    assert len(told) == 1 and '后台作业已经结束' in told[0][0] and 'fit_one' in told[0][0] and '"state": "done"' in told[0][0]
    assert told[0][1] == {orchestrator.ATTEMPT: attempt['dir']}             # its jobs will carry the attempt
    assert attempt['agent']['rounds'] == 0 and 'parked' not in attempt and record['status'] == 'running'
    run.advance('video', 'v1')                          # no job now and still no outputs: this is a check round
    assert attempt['agent']['rounds'] == 1 and '验收还没通过' in told[1][0]
    assert not any('summary.json' in line for line in told[1][0].splitlines())   # the video stage owes no summary


def test_a_main_stage_task_waits_for_the_jobs_it_started_and_no_others(tmp_path, monkeypatch):
    run = make(tmp_path, (Stage('scene', 'scene', run='agent', tier='T2'),))
    monkeypatch.setattr(agents, 'launch', lambda tier, folder, message, cwd, thread=None, **kw:
                        (dict(tier=tier, pid=GONE, events='/nonexistent', started=0, thread='s', round=1), None))
    monkeypatch.setattr(agents, 'poll', lambda task, proc=None: 'completed')
    record = run.entry('scene')['items']['batch']
    attempt = run.new_attempt('scene', 'batch', record)
    record['status'] = 'running'
    attempt['agent'] = dict(tier='T2', pid=GONE, events='/nonexistent', thread='s', prompt='prompt.md', rounds=0, failures=0)
    job(run.root, 'main', 'the_loop_itself')            # another job of the main folder (the loop's own): not this task's
    run.advance('scene', 'batch')
    assert attempt['agent']['rounds'] == 1 and 'parked' not in attempt
    mine = job(run.root, 'main', 'fit_scene', owner=attempt['dir'])
    run.advance('scene', 'batch')
    assert attempt['agent']['rounds'] == 1 and attempt['parked']['jobs'] == [str(mine)]
    assert repair.jobs_alive(run.root, None, owner=attempt['dir']) == [mine]
    attempt['parked']['since'] -= 61 * 60               # parked past the stage's budget: flagged once, never stopped
    run.advance('scene', 'batch'); run.advance('scene', 'batch')
    assert [w for w in run.state['warnings'] if 'waiting for its background jobs' in w and 'fit_scene' in w] and record['status'] == 'running'


def test_a_job_started_by_a_model_task_carries_its_attempt(tmp_path, monkeypatch):
    from obj_retarget.batch import jobs
    monkeypatch.setenv(jobs.OWNER, '/batch/pipeline/stages/scene/batch/1')
    monkeypatch.setattr(jobs.subprocess, 'Popen', lambda *a, **k: None)
    batch = SimpleNamespace(folder=lambda vid: tmp_path, python=sys.executable, root=tmp_path)
    started = jobs.start(batch, 'main', 'fit', ['true'], gpu=False)
    assert json.loads((Path(started['job']) / 'status.json').read_text())['owner'] == '/batch/pipeline/stages/scene/batch/1'
    assert jobs.OWNER == orchestrator.ATTEMPT


def test_apply_rounds_stop_when_a_video_answers_the_same_again(tmp_path, monkeypatch):
    """A video the apply step sends back made progress when it answered something else; the same answer sent back
    twice goes nowhere. Four different answers in a row are four rounds, not a failure."""
    run = make(tmp_path, (Stage('masks', 'masks', scope='video', run='agent', tier='T1'),))
    monkeypatch.setattr(accept, 'APPLY', dict(masks='masks_apply'))
    answers = iter(['reanchor one', 'reanchor two', 'exclude', 'keep', 'keep'])
    redo = iter([['v1'], ['v1'], ['v1'], []])
    record = run.entry('masks')['items']['v1']
    def compute(self, sid, item, attempt, step=None):
        Path(attempt['dir'], 'outputs.json').write_text(json.dumps(dict(redo=next(redo))))
        Path(attempt['dir'], 'exit.json').write_text(json.dumps(dict(code=0)))
        attempt['compute'] = dict(pid=GONE)
    monkeypatch.setattr(orchestrator.Run, 'compute', compute)
    def answer():
        attempt = run.new_attempt('masks', 'v1', record)
        (Path(attempt['dir']) / 'answer.json').write_text(json.dumps(dict(decision=next(answers))))
        (Path(attempt['dir']) / 'outputs.json').write_text(json.dumps(dict(answer=str(Path(attempt['dir']) / 'answer.json'))))
        record['status'] = 'accepted'
    for _ in range(4):
        answer()
        run.advance_apply('masks'); run.advance_apply('masks')
    assert run.accepted('masks') and len(run.state['stages']['masks']['apply']['attempts']) == 4
    run.state['stages']['masks']['apply']['status'] = 'pending'            # now it sends v1 back with the answer it gave
    redo = iter([['v1'], ['v1']])
    for _ in range(2):
        run.advance_apply('masks'); run.advance_apply('masks')
        record['status'] = 'accepted'                                       # the reviewer leaves its answer as it was
    assert run.state['stages']['masks']['apply']['status'] == 'failed'
    assert 'the answers they gave last round' in run.state['warnings'][-1]


def test_stopping_escalates_to_a_kill_with_a_deadline(tmp_path, monkeypatch):
    """A child started with & from a non-interactive shell ignores SIGINT, and one that traps SIGTERM ignores that:
    the group is asked harder as time passes and is gone after the deadline."""
    pidfile = tmp_path / 'pid'
    script = 'trap "" TERM INT; sleep 60 & sleep 60'
    proc = subprocess.Popen(['bash', '-c', 'echo $$ > "$0"; exec "$@"', str(pidfile), 'bash', '-c', script], start_new_session=True)
    try:
        deadline = time.time() + 10
        while not pidfile.exists() and time.time() < deadline:
            time.sleep(.05)
        run = dict(pid=proc.pid)
        assert agents.stop(run, now=1000.) == 'SIGINT' and run['stop_asked'] == 1000.
        time.sleep(.3)
        assert agents.group_alive(proc.pid)                                 # it ignored the interrupt
        assert agents.stop(run, now=1000. + agents.STOP_AFTER[0]) == 'SIGTERM'
        time.sleep(.3)
        assert agents.group_alive(proc.pid)                                 # and the termination
        assert agents.stop(run, now=1000. + agents.STOP_AFTER[1]) == 'SIGKILL'
        deadline = time.time() + 10
        while agents.group_alive(proc.pid) and time.time() < deadline:
            proc.poll(); time.sleep(.05)
        assert not agents.group_alive(proc.pid)
        assert agents.stop(dict(pid=proc.pid), gentle=False, now=5.) == 'SIGTERM'      # a computation: no interrupt first
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        proc.wait()
    # the orchestrator flags the kill once
    run = make(tmp_path, (Stage('look', 'look', run='agent', tier='T1'),))
    monkeypatch.setattr(agents, 'stop', lambda task, gentle=True: 'SIGKILL')
    run.halt(dict(pid=GONE), 'look/batch (agent)'); run.halt(dict(pid=GONE), 'look/batch (agent)')
    assert len([w for w in run.state['warnings'] if 'were killed' in w]) == 1


def test_a_job_that_ignores_the_stop_is_killed_on_a_later_stop(tmp_path, monkeypatch):
    from obj_retarget.batch import jobs
    sent = []
    monkeypatch.setattr(jobs.os, 'killpg', lambda pid, sig: sent.append(sig))
    (tmp_path / 'status.json').write_text(json.dumps(dict(state='running', pid=os.getpid(), runner=os.getpid())))
    assert jobs.stop(tmp_path)['signal'] == 'SIGTERM'
    asked = float((tmp_path / 'stop_requested').read_text())
    assert jobs.stop(tmp_path)['signal'] == 'SIGTERM' and float((tmp_path / 'stop_requested').read_text()) == asked
    (tmp_path / 'stop_requested').write_text(str(asked - jobs.KILL_AFTER))
    assert jobs.stop(tmp_path)['signal'] == 'SIGKILL' and sent[-1] == signal.SIGKILL


def test_a_card_without_its_blender_instance_is_a_note_and_intake_starts_it(tmp_path, monkeypatch):
    from obj_retarget.batch import doctor
    monkeypatch.setattr(doctor, 'card', lambda gpu: dict(index=str(gpu), uuid=f'GPU-{gpu}'))
    up = set()
    monkeypatch.setattr(doctor, 'listening', lambda port: port in up)
    monkeypatch.setattr(doctor.shutil, 'which', lambda tool: '/usr/bin/' + tool)
    real = Path.exists
    monkeypatch.setattr(Path, 'exists', lambda self: True)
    batch = SimpleNamespace(data=dict(gpus=['0', '1'], code={}), root=tmp_path)
    value = doctor.check(batch)
    assert value['status'] == 'ready' and len(value['notes']) == 2 and 'first job' in value['notes'][0]
    def ensure(c):
        if c['index'] == '1':
            raise RuntimeError('no display')
        up.add(doctor.blender(c)['BLENDER_PORT'])
    monkeypatch.setattr(doctor, 'ensure_blender', ensure)
    value = doctor.check(batch, start_blender=True)     # what the pipeline's intake asks: started, or a real problem
    monkeypatch.setattr(Path, 'exists', real)
    assert [c['blender'] for c in value['cards']] == ['listening', 'not running']
    assert value['status'] == 'problems' and 'GPU 1' in value['problems'][0] and 'cannot be started' in value['problems'][0]


def test_intake_names_a_container_that_declares_other_frames_than_it_decodes(tmp_path):
    videos = tmp_path / 'videos.json'
    sheet = tmp_path / 'sheet.jpg'; sheet.write_bytes(b'x')
    videos.write_text(json.dumps(dict(a=dict(frames=120, declared_frames=120), b=dict(frames=118, declared_frames=120),
                                      c=dict(frames=90, declared_frames=0))))
    run = SimpleNamespace(videos=lambda: ['a', 'b', 'c'])
    found = accept.intake(run, 'batch', dict(videos=str(videos), sheets={v: str(sheet) for v in 'abc'}), [])
    assert len(found) == 1 and found[0].startswith('b: ') and '120' in found[0] and '118' in found[0]


def test_the_sheet_records_what_the_container_declares(tmp_path):
    from obj_retarget.pipeline.compute import sheet
    video = tmp_path / 'v.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
    for _ in range(12):
        writer.write(np.full((48, 64, 3), 120, np.uint8))
    writer.release()
    probe = sheet(video, tmp_path / 'sheet.jpg', panels=4)
    assert probe['frames'] == probe['declared_frames'] == 12


def diagnostics(tmp_path, name, statuses):
    path = tmp_path / f'{name}.json'
    path.write_text(json.dumps(dict(frames=[dict(frame=i, status=s, iou_after=.9 if s == 'tracked' else .2,
                                                 observation_confidence=.9) for i, s in enumerate(statuses)])))
    return dict(object_seed=dict(tracking_diagnostics=str(path)))


def test_a_seed_its_own_tracker_lost_is_not_accepted_by_silence(tmp_path):
    good = accept.tracking(diagnostics(tmp_path, 'good', ['tracked'] * 8 + ['poor_fit'] * 2 + ['unobserved'] * 3))
    lost = accept.tracking(diagnostics(tmp_path, 'lost', ['tracked'] * 2 + ['poor_fit'] * 6 + ['weak_observation'] * 2))
    blind = accept.tracking(diagnostics(tmp_path, 'blind', ['unobserved'] * 5))
    assert not good['lost'] and good['longest_poor_fit'] == 2 and good['median_iou'] == .9
    assert lost['lost'] and lost['poor_fit'] == 6 and blind['lost'] and accept.tracking({}) is None
    board = tmp_path / 'board.jpg'; board.write_bytes(b'x')
    approve = dict(schema='decision/v1', id='s1', stage='seeds_review', scope='batch', point='seeds', question='?',
                   kind='approve', policy='agent', reason='looked', checks=dict(ok=True), verdict='accept',
                   viewed=[dict(path=str(board))])
    run = SimpleNamespace(outputs=lambda sid: dict(tracking=dict(a=good, b=lost)) if sid == 'seeds' else {})
    found = accept.seeds_review(run, 'batch', {}, [approve])
    assert len(found) == 1 and found[0].startswith('b: ') and 'seed_tracking' in found[0]
    answered = dict(approve, id='s2', kind='exception', scope='b', failed_checks=['seed_tracking'], why='lost behind the person',
                    impact='the video solves the object from its own keys')
    assert accept.seeds_review(run, 'batch', {}, [approve, answered]) == []


def test_the_video_stage_owes_no_summary_and_is_told_to_check_itself(tmp_path):
    stages = table(MAIN_PREP)
    assert stages['video'].summary is False and all(s.summary for s in MAIN_PREP if s.id != 'video')
    attempt = tmp_path / 'attempt'; (attempt / 'decisions').mkdir(parents=True)
    delivery = tmp_path / 'delivery.json'; delivery.write_text(json.dumps(dict(status='completed_self_reviewed')))
    report = tmp_path / 'report.md'; report.write_text('done')
    (attempt / 'outputs.json').write_text(json.dumps(dict(delivery=str(delivery), report=str(report))))
    run = SimpleNamespace(videos=lambda: ['v'], root=None)
    monkey = accept.current_delivery
    accept.current_delivery = lambda root, item, path: []
    try:
        assert accept.problems(run, stages['video'], 'v', dict(dir=str(attempt))) == []
    finally:
        accept.current_delivery = monkey
    assert any('summary.json' in p for p in accept.problems(run, stages['object'], 'batch', dict(dir=str(attempt))))
    root = tmp_path / 'batch'; (root / 'prompts').mkdir(parents=True)
    (root / 'prompts' / 'v.md').write_text('# the video prompt\n')
    text = prompts.render(SimpleNamespace(root=root), stages['video'], 'v', dict(dir=str(attempt))).read_text()
    assert f'obj_retarget.pipeline check {root} video --item v' in text and 'submit' not in text and 'job.sh run' not in text
    assert 'job.sh start' in text and '不算验收轮数' in text


def test_the_finished_record_lists_deliveries_that_ask_for_review_and_a_send_back_restarts_the_budget(tmp_path):
    run = make(tmp_path, (Stage('prepare', 'prepare'), Stage('video', 'video', scope='video', needs=('prepare',), run='agent',
                                                               tier='TV', summary=False)), ['v1', 'v2'])
    accepted(run)
    for v, status in (('v1', 'needs_review'), ('v2', 'completed_self_reviewed')):
        record = run.entry('video')['items'][v]
        attempt = run.new_attempt('video', v, record)
        delivery = Path(attempt['dir']) / 'delivery.json'
        delivery.write_text(json.dumps(dict(status=status)))
        (Path(attempt['dir']) / 'outputs.json').write_text(json.dumps(dict(delivery=str(delivery))))
    assert run.needs_review() == ['video/v1']
    run.entry('prepare')['started'] = run.entry('video')['started'] = time.time() - 9 * 3600
    run.reopen('prepare', 'redo it')
    assert 'started' not in run.state['stages']['prepare'] and 'started' not in run.state['stages']['video']


def test_non_conflicting_edits_go_in_one_reopen(tmp_path):
    def request(name, schema):
        path = tmp_path / f'{name}.json'
        path.write_text(json.dumps(dict(schema=schema)))
        return str(path)
    board = tmp_path / 'board.jpg'; board.write_bytes(b'x')
    reopen_record = dict(schema='decision/v1', id='r', stage='seeds_review', scope='batch', point='seeds', question='?',
                         kind='reopen', policy='agent', reason='seen', why='seen', target=dict(stage='asset', scope='batch'),
                         viewed=[dict(path=str(board))])
    hole = dict(kind='opening', request=request('hole', 'asset-opening-request/v1'))
    stand = dict(kind='calibration', request=request('stand', 'asset-calibration-request/v1'), why='it stands on its feet')
    plan = dict(kind='plan', plan=request('plan', 'asset-fit-plan/v1'), why='the parts')
    ok = lambda edits: problems(dict(reopen_record, edits=edits))
    assert ok([stand, hole, hole]) == [] and ok([hole, hole]) == [] and ok([stand]) == []
    assert any('written first' in p for p in ok([hole, stand]))            # the openings are carved after the calibration
    assert any('written first' in p for p in ok([stand, stand, hole]))
    assert any('goes alone' in p for p in ok([plan, hole])) and any('goes alone' in p for p in ok([stand, plan]))


def test_a_calibration_with_openings_carves_them_into_the_calibrated_asset(tmp_path, monkeypatch):
    from obj_retarget.pipeline import compute
    base, folder = tmp_path / 'asset' / '1', tmp_path / 'asset' / '2'
    (base / 'asset_v001' / 'object').mkdir(parents=True); folder.mkdir(parents=True)
    (base / 'asset_v001' / 'object' / 'mesh_centered.obj').write_text('o mesh\n')
    (base / 'outputs.json').write_text(json.dumps(dict(asset=str(base / 'asset_v001'), boards=['old.jpg'])))
    for name, schema in (('stand', 'asset-calibration-request/v1'), ('hole', 'asset-opening-request/v1')):
        (tmp_path / f'{name}.json').write_text(json.dumps(dict(schema=schema)))
    edits = [dict(kind='calibration', request=str(tmp_path / 'stand.json'), why='it stands on its feet'),
             dict(kind='opening', request=str(tmp_path / 'hole.json'))]
    decision = tmp_path / 'decisions' / 'reopen.json'; decision.parent.mkdir()
    decision.write_text(json.dumps([dict(kind='reopen', target=dict(stage='asset', scope='batch'), why='both', edits=edits)]))
    for name in ('videos', 'manifest'):
        (tmp_path / f'{name}.json').write_text(json.dumps(dict(v1=dict(video='v.mp4')) if name == 'videos' else dict(videos=[])))
    outputs = dict(intake=dict(videos=str(tmp_path / 'videos.json')), scene=dict(manifest=str(tmp_path / 'manifest.json'), scene='scene.json'),
                   observations=dict(workflow=str(tmp_path / 'workflow')), object=dict(object_prompt='a thing'))
    state = dict(stages=dict(asset=dict(reopened=[str(decision)], items=dict(batch=dict(attempts=[
        dict(n=1, dir=str(base)), dict(n=2, dir=str(folder))])))))
    run = SimpleNamespace(state=state, outputs=lambda sid: outputs[sid], videos=lambda: [], settings=dict(reference='v1'))
    calls = []
    def tool(*args, timeout=None):
        calls.append([str(a) for a in args[1:]])
        if args[1] == 'fixed-shape':
            calibration = folder / 'calibration.json'
            calibration.write_text(json.dumps(dict(boards=[str(folder / 'poses.jpg')])))
            return dict(calibration=str(calibration), acceptance='acceptance.json')
        if args[1] == 'opening':
            out = Path(args[4]); (out / 'opening').mkdir(parents=True)
            (out / 'opening' / 'record.json').write_text('{}')
            return dict(asset=str(out), record=str(out / 'opening' / 'record.json'), board=str(out / 'board.jpg'))
        return dict(acceptance='colors.json', shared_scale='shared.json', audit='audit.json')
    monkeypatch.setattr(compute, 'tool', tool)
    compute.asset(run, 'batch', folder)
    order = [c[0] for c in calls]
    assert order == ['init', 'fixed-shape', 'colors', 'publish', 'opening', 'export-scale', 'audit']
    carved = folder / 'asset_edit_01'
    assert calls[4][1:3] == [str(folder / 'asset_v001'), str(tmp_path / 'hole.json')]     # into the calibrated asset
    assert calls[5][1] == str(carved) and calls[6][1] == str(carved)                      # exported and audited with it
    out = json.loads((folder / 'outputs.json').read_text())
    assert out['asset'] == str(carved) and [e['kind'] for e in out['edits']] == ['calibration', 'opening']
    assert out['boards'] == [str(folder / 'poses.jpg'), str(carved / 'board.jpg')]


def test_a_case_edit_budget_follows_a_retry(tmp_path):
    run = make(tmp_path, (Stage('fix', 'fix', run='agent', tier='T2'),
                          Stage('video', 'video', scope='video', needs=('fix',), run='agent', tier='TV', summary=False)))
    run.state['repairs'] = dict(case1=dict(id='case1', video='v1', issues=[1], blockers=[], attempts=[dict(n=1)], edits=3,
                                           actions=['a', 'b', 'c'], status='waiting', waiting_for='a tool'))
    run.retry()
    case = run.state['repairs']['case1']
    assert case['status'] == 'queued' and case['edit_budget'] == 3 + repair.MAX_EDITS
    assert case['review_budget'] == 1 + repair.MAX_REVIEWS


def test_a_result_made_by_other_code_is_computed_again_or_refused_by_name(tmp_path, monkeypatch):
    """The operation cache knows the code: after the tools change, a step's request is computed again, and a request
    with an id says that the code changed instead of answering from before."""
    from obj_retarget.video_task import operations, session, step, validation
    from obj_retarget.video_task.contract import bound
    from obj_retarget.workflow.io import read, write
    source = tmp_path / 'source'; source.write_bytes(b'original')
    h = dict(schema='independent-video-input/v2', video=bound(source), frames=dict(frame_count=4), human={}, object_seed={},
             asset={}, observations=dict(depth=dict(source='moge3')), scene={}, registration={}, shared_scale={}, runtime='runtime',
             precomputed={k: {} for k in ('human3r', 'sam3', 'da3', 'moge3')}, frozen=dict(source=bound(source)))
    write(tmp_path / 'handoff.json', h)
    root = tmp_path / 'session'
    session.init(tmp_path / 'handoff.json', root)
    monkeypatch.setattr(validation, 'validate_stage', lambda r, s, v: [v['path']])
    session.record(root, dict(stage='semantics', result=dict(path=str(source), hands={})))
    calls = []
    def run(r, op, options, out, handoff):
        calls.append(op)
        write(out / 'computed.json', dict(n=len(calls)))
        return dict(path=str(out / 'computed.json'))
    monkeypatch.setattr(operations, 'run', run)
    code = ['the code as it was']
    monkeypatch.setattr(operations, 'code_identity', lambda op: code[0])
    first = step.compute(root, dict(op='baseline'))
    assert step.compute(root, dict(op='baseline'))['cache_hit'] and len(calls) == 1
    named = operations.execute(root, dict(id='baseline_one', op='baseline', options={}))
    assert operations.execute(root, dict(id='baseline_one', op='baseline', options={}))['cache_hit']
    assert read(root / 'operations' / 'baseline_one' / 'inputs.json')['code'] == 'the code as it was'
    code[0] = 'the code after a fix'
    again = step.compute(root, dict(op='baseline'))
    assert 'cache_hit' not in again and again['path'] != first['path'] and len(calls) == 3
    with pytest.raises(ValueError, match='code of operation baseline changed'):
        operations.execute(root, dict(id='baseline_one', op='baseline', options={}))
    assert read(named['path']) == dict(n=2)                                 # the earlier result stays as evidence
    inputs = root / 'operations' / 'baseline_one' / 'inputs.json'         # a result from before results recorded code
    write(inputs, {k: v for k, v in read(inputs).items() if k != 'code'})
    with pytest.raises(ValueError, match='before results recorded their code'):
        operations.execute(root, dict(id='baseline_one', op='baseline', options={}))


def test_an_operation_identity_follows_its_own_branch_of_the_dispatcher(tmp_path):
    from obj_retarget import code_closure as C
    from obj_retarget.video_task import operations
    files = {'__init__.py': '', 'a.py': 'def one():\n    return 1\n', 'b.py': 'def two():\n    return 2\n',
             'c.py': 'def shared():\n    return 3\n', 'd.py': 'def late():\n    return 4\n',
             'run.py': "GROUP = ('x', 'y')\n\ndef run(op, value):\n    from .c import shared\n    shared()\n"
                       "    if op == 'a':\n        from .a import one\n        return one()\n"
                       "    if op in GROUP:\n        from .b import two\n        if op == 'y':\n            from .d import late\n"
                       "            return late()\n        return two()\n    raise ValueError(op)\n"}
    for name, text in files.items():
        (tmp_path / 'pkg').mkdir(exist_ok=True)
        (tmp_path / 'pkg' / name).write_text(text)
    names = lambda op: {p.name for p in C.files('pkg.run:run', root=tmp_path, package='pkg', select=('op', op))}
    assert names('a') == {'__init__.py', 'run.py', 'c.py', 'a.py'}
    assert names('x') == {'__init__.py', 'run.py', 'c.py', 'b.py'} and names('y') == names('x') | {'d.py'}
    assert {p.name for p in C.files('pkg.run:run', root=tmp_path, package='pkg')} == set(files)
    key = lambda op: C.identity('pkg.run:run', root=tmp_path, package='pkg', select=('op', op))
    before = {op: key(op) for op in 'axy'}
    (tmp_path / 'pkg' / 'b.py').write_text('def two():\n    return 22\n')
    assert key('a') == before['a'] and key('x') != before['x'] and key('y') != before['y']
    # the real dispatcher: reading the source and fitting the person do not share their code
    source, fit = (set(C.files('obj_retarget.video_task.operations:run', select=('op', op))) for op in ('source_package', 'humanfit'))
    assert any(p.name == 'video_frames.py' for p in source) and not any(p.parent.name == 'humanfit' for p in source)
    assert any(p.name == 'pipeline.py' and p.parent.name == 'humanfit' for p in fit) and len(fit) > len(source)
    assert operations.code_identity('source_package') != operations.code_identity('humanfit')
    assert all(operations.code_identity(op) for op in operations.OPDEPS)


def test_what_a_wait_prints_is_rationed(tmp_path):
    from obj_retarget.batch import jobs
    d = tmp_path / 'job'; d.mkdir()
    big = dict(run='/session/operations/fit/run', findings=[dict(id=f'finding_{i}', route='look at the board ' * 20) for i in range(100)],
               boards=[f'/session/operations/fit/run/boards/finding_{i:02d}.jpg' for i in range(40)], next='open the boards')
    (d / 'log.txt').write_text('noise\n' * 2000 + json.dumps(big) + '\n')
    (d / 'status.json').write_text(json.dumps(dict(state='running', runner=os.getpid(), started=time.time())))
    running = jobs.wait(d, timeout=0)
    assert set(running) == {'job', 'state', 'log', 'next'} and len(json.dumps(running)) < 300      # the state alone
    (d / 'status.json').write_text(json.dumps(dict(state='done', exit_code=0, seconds=12)))
    done = jobs.wait(d, timeout=0)
    assert done['result']['run'] == big['run'] and done['result']['findings']['count'] == 100 and 'tail' not in done
    assert done['result']['boards'] == dict(count=40, first=big['boards'][:3]) and 'last line of log' in done['result_in']
    assert len(json.dumps(done, ensure_ascii=False)) < jobs.RESULT_CHARS + 500 < len(json.dumps(big)) / 5
    (d / 'log.txt').write_text('x' * 200000 + '\nTraceback: it broke\n')            # one enormous line, then the error
    (d / 'status.json').write_text(json.dumps(dict(state='failed', exit_code=1, seconds=3)))
    failed = jobs.wait(d, timeout=0)
    assert failed['tail'].endswith('Traceback: it broke') and len(failed['tail']) < jobs.FAILED_CHARS + 100
    (d / 'log.txt').write_text('step one\nwrote /out/result.npz\n')
    (d / 'status.json').write_text(json.dumps(dict(state='done', exit_code=0, seconds=1)))
    assert jobs.wait(d, timeout=0)['tail'] == 'step one\nwrote /out/result.npz'
    assert len(jobs.tail(d, 40, chars=10)) < 80 and jobs.tail(d, 40, chars=10).endswith('result.npz')


def test_a_step_prints_groups_and_paths_and_next_names_what_to_read(tmp_path, monkeypatch):
    from obj_retarget.video_task import decision, session
    findings = [dict(id=f'f{i}', side='left', check='grip', tier='soft', interval=[i, i + 1], message='m' * 400,
                     board=f'/run/boards/finding_{i:02d}.jpg', route='look') for i in range(60)]
    findings += [dict(id=f'bone{i}', side='left', check='finger_crossing', tier='contact', interval=[3, 3], message='crossing')
                 for i in range(7)]
    packet = dict(schema='video-decision/v1', session='/s', packet='/s/steps/x/packet.json', overview='/s/steps/x/overview.html',
                  progress=dict(complete=['semantics']), completed=[dict(command='run', op='humanfit', result=dict(findings=findings))],
                  actions=[dict(command='record', stage='humanfit', guide='g')], dependencies={},
                  humanfit=dict(run='/run', audit=dict(path='/run/audit.json', sha256='0'), findings=findings,
                                groups=decision.groups(findings, dict(hands=dict(left=[dict(start=0, end=99, state='hold')])))),
                  boards=[dict(path=f'/run/boards/finding_{i:02d}.jpg', sha256='0') for i in range(60)], artifacts=[])
    short = decision.brief(packet)
    assert len(json.dumps(short)) < len(json.dumps(packet)) / 10
    causes = {c['cause']: c for c in short['humanfit']['causes']}
    grip = causes['grip']['groups'][0]
    assert causes['grip']['route'] == 'look' and len(causes['grip']['groups']) == 1          # the route once per cause
    assert grip['count'] == 60 and grip['individual'] == [] and grip['example'] == dict(id='f0', tier='soft', interval=[0, 1],
                                                                                        board='finding_00.jpg')
    # the findings to decide one by one are all named, however many: a receipt shortens lists, never these
    assert causes['finger_crossing']['groups'][0]['individual'] == [f'bone{i}' for i in range(7)] and short['humanfit']['findings'] == 67
    assert short['humanfit']['boards_in'] == '/run/boards' and short['humanfit']['groups'] == 2
    assert short['humanfit']['audit'] == '/run/audit.json'                  # a file reference as its path: the tools hash
    assert short['boards']['count'] == 60 and short['boards']['folders'] == {'/run/boards': 60} and 'look new' in short['boards']['look']
    assert short['packet'] == '$S/steps/x/packet.json' and short['S'] == '/s' and short['progress']['complete'] == ['semantics']
    assert short['completed'][0]['result']['findings']['count'] == 67       # a result's long list: its size and ends
    assert short['actions'] == ['humanfit']
    rows = session.reading(['semantics', 'humanfit', 'render', 'delivery'])
    assert [r['section'] for r in rows][:2] == ['semantics', 'humanfit'] and len({(r['file'], r['section']) for r in rows}) == len(rows)
    for r in rows:                                      # each names lines of a document that exist and start at its heading
        lines = Path(r['file']).read_text().splitlines()
        assert lines[r['lines'][0] - 1].lstrip('# ').strip() == r['section'] and r['lines'][1] <= len(lines) and r['chars'] > 0
    whole = len((Path(rows[0]['file'])).read_text())
    assert rows[0]['chars'] < whole / 5                 # one stage's section, not the document
