"""Upstream repair (pipeline/repair.py): a video stage hands a wrong shared input back (blocked) instead of delivering;
the upstream review answers its case; the loop runs the answer. Synthetic stages and fake model tasks."""
import json
import os
import signal
import time
import subprocess
from pathlib import Path

import pytest

from obj_retarget.pipeline import accept, agents, orchestrator, prompts, repair
from obj_retarget.pipeline.decisions import sha256
from obj_retarget.pipeline.spec import Point, Stage


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False))
    return str(path)


def events(path, *rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(''.join(json.dumps(r) + '\n' for r in rows))


def decision(folder, name, **fields):
    viewed = write(Path(folder) / 'viewed' / f'{name}.json', dict(seen=True))
    return write(Path(folder) / 'decisions' / f'{name}.json', dict(
        schema='decision/v1', id=name, stage='upstream_review', scope='batch', question='?', policy='agent', reason='看过证据',
        viewed=[dict(path=viewed)], **fields))


def package(root, video, folder, issue=1, case=None, new=False):
    """A valid blocker for video: its current session (the batch's videos/<video>/video_task on the batch's handoff),
    an issue and evidence (a visual review) in folder."""
    folder = Path(folder)
    handoff = write(folder / 'handoff.json', dict(video=video, at=str(folder)))
    batch = json.loads((Path(root) / 'batch.json').read_text()) if (Path(root) / 'batch.json').is_file() else dict(videos={})
    batch['videos'].setdefault(video, {})['handoff'] = handoff
    write(Path(root) / 'batch.json', batch)
    session = Path(root) / 'videos' / video / 'video_task'
    write(session / 'session.json', dict(input=dict(path=str(Path(handoff).resolve()), sha256=sha256(handoff))))
    write(Path(root) / 'issues' / f'{issue:04d}.json', dict(id=issue, video=video, title='上游错了', state='open'))
    image = folder / 'board.jpg'
    image.write_bytes(b'jpeg')
    review = write(folder / 'review.json', dict(actually_viewed=True, reviewer='test', notes='看了',
                                                 images=[dict(path=str(image), sha256=sha256(image))]))
    problem = dict(issue=issue, requirement='可见结构和接触', frames=[[0, 9]], observed='桌腿对不上',
                   suspected_inputs=['asset', 'object_seed'], evidence_refs=['r1'], resume_checks=['同一组结构点'])
    if case:
        problem['case'] = case
    if new:
        problem['new'] = True
    blocker = write(folder / 'blocker.json', dict(
        schema=repair.SCHEMA, video=video, session=str(session), handoff=dict(path=handoff, sha256=sha256(handoff)),
        stopped_before='object', problems=[problem], evidence=[dict(id='r1', kind='visual_review', path=review, sha256=sha256(review))],
        attempted=[], why_not_attempted='冻结输入本身有错', requested_action='diagnose'))
    report = folder / 'report.md'
    report.write_text('受阻')
    return dict(status='blocked', blocker=blocker, report=str(report))


def test_a_blocker_is_held_to_its_contract(tmp_path):
    root = tmp_path / 'batch'
    out = package(root, 'v1', tmp_path / 'v1')
    assert repair.blocker_problems(root, 'v1', out) == []
    assert any('video' in p for p in repair.blocker_problems(root, 'v2', out))           # another video's package
    assert any('delivery' in p for p in repair.blocker_problems(root, 'v1', dict(out, delivery='x')))
    blocker = json.loads(Path(out['blocker']).read_text())
    Path(blocker['evidence'][0]['path']).write_text('{}')                                 # evidence changed since
    assert any('sha256' in p for p in repair.blocker_problems(root, 'v1', out))
    out = package(root, 'v1', tmp_path / 'v1b', issue=2)
    write(root / 'issues' / '0002.json', dict(id=2, video='v9'))                         # an issue of another video
    assert any('issue' in p for p in repair.blocker_problems(root, 'v1', out))
    out = package(root, 'v1', tmp_path / 'v1c', issue=3)
    value = json.loads(Path(out['blocker']).read_text())
    value['problems'][0]['suspected_inputs'] = ['luck']
    value['handoff']['sha256'] = '0' * 64
    write(out['blocker'], value)
    found = repair.blocker_problems(root, 'v1', out)
    assert any('suspected_inputs' in p for p in found) and any('handoff' in p for p in found)


@pytest.fixture
def repair_batch(tmp_path, monkeypatch):
    """One model stage 'fix' and a video stage that blocks on v1 until 'fix' is redone; the upstream review answers as
    `script['answers']` says, in order."""
    root = tmp_path / 'batch'
    (root / 'pipeline').mkdir(parents=True)
    write(root / 'batch.json', dict(videos={'v1': {}}, gpus=['0']))
    write(root / 'pipeline' / 'pipeline.json', dict(schema='pipeline/v1'))
    stages = (Stage('fix', 'fix', run='agent', tier='T2', points=()),
              Stage('video', 'video', scope='video', needs=('fix',), run='agent', tier='TV'))
    script = dict(answers=['edit'], blocks=1, launched=[], blocked_seen=0)

    def launch(tier, folder, message, cwd, thread=None, **kw):
        folder = Path(folder)
        sid, item = folder.parts[-3], folder.parts[-2]
        script['launched'].append((f'{sid}/{item}', thread is not None, message))
        log = folder / 'agent' / f'events_{len(script["launched"])}.jsonl'
        events(log, dict(type='thread.started', thread_id=f't-{sid}-{item}'), dict(type='turn.completed'))
        if sid == 'fix':
            write(folder / 'outputs.json', dict(done=True))
        elif sid == 'video':
            if script['blocks'] > 0:
                script['blocks'] -= 1
                case = None
                if script.get('cite'):
                    case = script['cite']
                write(folder / 'outputs.json', package(root, 'v1', folder / 'pkg', case=case))
            else:
                write(folder / 'outputs.json', dict(delivery='d.json', report='r.md'))
        elif sid == 'upstream_review':
            answer = script['answers'].pop(0)
            write(folder / 'summary.json', dict(text='诊断过'))
            decision(folder, 'resolution', point='resolution', kind='choose', choice=answer,
                     candidates=[dict(id=e, summary=e) for e in repair.EXITS])
            if answer == 'edit':
                decision(folder, 'reopen', point='resolution', kind='reopen', why='重做 fix：证据见看板',
                         target=dict(stage='fix', scope='batch'))
            elif answer == 'waiting':
                decision(folder, 'waiting', point='waiting', kind='describe', content=dict(waiting_for='需要一个新工具'))
            elif answer == 'resume_video':
                decision(folder, 'resume', point='resume', kind='describe', content=dict(instructions='用已有的 recover 选项'))
        return dict(tier=tier, pid=2 ** 22 + 1, events=str(log), started=0, thread=thread, round=1), None

    def check(run, stage, item, attempt):
        out = json.loads((Path(attempt['dir']) / 'outputs.json').read_text())
        if out.get('status') == 'blocked':
            script['blocked_seen'] += 1
            return repair.blocker_problems(run.root, item, out)
        return []

    monkeypatch.setattr(agents, 'launch', launch)
    monkeypatch.setattr(agents, 'RETRY_MINUTES', (0, 0, 0))
    monkeypatch.setattr(accept, 'problems', check)
    monkeypatch.setattr(orchestrator.Run, 'issue', lambda self, text: None)
    monkeypatch.setattr(prompts, 'render', lambda run, stage, item, attempt: Path(attempt['dir']) / 'prompt.md')
    monkeypatch.setattr(prompts, 'render_review', lambda run, case, attempt: Path(attempt['dir']) / 'prompt.md')

    def run(steps=60, fresh=False):
        r = orchestrator.Run(root, stages)
        for _ in range(steps):
            r.step()
            finished, failed = r.done()
            if finished:
                return r, failed
            if fresh:                                   # a restart after every step: everything from the saved state
                r = orchestrator.Run(root, stages)
        raise AssertionError('did not finish')
    return run, script, root


def test_a_blocked_video_is_reviewed_its_edit_redoes_the_stage_and_the_video_delivers(repair_batch):
    run, script, root = repair_batch
    r, failed = run()
    assert failed == [] and all(r.accepted(s) for s in r.order), r.state
    case = r.state['repairs']['case1']
    assert case['status'] == 'resolved' and case['edits'] == 1 and case['issues'] == [1] and len(case['actions']) == 1
    assert len(r.state['stages']['fix']['items']['batch']['attempts']) == 2          # sent back by the edit
    assert len(r.state['stages']['video']['items']['v1']['attempts']) == 2           # a new attempt on the new input
    folder = root / 'pipeline' / 'stages' / 'upstream_review' / 'case1'
    assert (folder / 'blocker_1.json').is_file() and (folder / 'issue_0001_1.json').is_file()
    keys = [k for k, _, _ in script['launched']]
    assert keys.count('upstream_review/case1') == 1
    assert [t for k, t, _ in script['launched'] if k == 'video/v1'] == [False, False]   # never pushed to deliver


def test_a_restart_after_every_step_files_one_case_and_runs_one_edit(repair_batch):
    run, script, root = repair_batch
    r, failed = run(fresh=True)
    assert failed == [] and list(r.state['repairs']) == ['case1'] and r.state['repairs']['case1']['edits'] == 1
    assert len(r.state['stages']['fix']['items']['batch']['attempts']) == 2


def test_waiting_stops_the_loop_without_failing_and_retry_queues_the_case_again(repair_batch):
    run, script, root = repair_batch
    script['answers'] = ['waiting', 'edit']
    r, failed = run()
    assert failed == [] and r.state['repairs']['case1']['status'] == 'waiting'
    assert r.state['stages']['video']['items']['v1']['status'] == 'blocked' and not r.accepted('video')
    assert r.state['repairs']['case1']['waiting_for'] == '需要一个新工具'
    r.retry()                                                                          # after a fix of the code
    assert r.state['repairs']['case1']['status'] == 'queued'
    r, failed = run()
    assert failed == [] and r.accepted('video') and r.state['repairs']['case1']['status'] == 'resolved'


def test_resume_video_continues_the_blocked_session(repair_batch):
    run, script, root = repair_batch
    script['answers'] = ['resume_video']
    r, failed = run()
    assert failed == [] and r.accepted('video') and r.state['repairs']['case1']['status'] == 'resolved'
    assert len(r.state['stages']['video']['items']['v1']['attempts']) == 1           # the same attempt and session
    resumed = [m for k, t, m in script['launched'] if k == 'video/v1' and t]
    assert len(resumed) == 1 and 'case1' in resumed[0]


def test_a_case_refuses_the_same_edit_request_a_third_time(repair_batch):
    run, script, root = repair_batch
    script['answers'], script['blocks'], script['cite'] = ['edit'] * 6, 3, 'case1'
    r, failed = run(steps=80)                 # the same request twice did not unblock the video: a third is no progress;
    case = r.state['repairs']['case1']        # told so each round, the review runs out of rounds
    assert failed == ['upstream_review/case1'] and case['edits'] == 2 < repair.MAX_EDITS
    assert len(set(case['actions'])) == 2 and len(set(case['requests'])) == 1
    assert r.state['stages']['video']['items']['v1']['status'] == 'blocked'
    found, _ = repair.review_problems(r, case, case['attempts'][-1])
    assert any('连续执行了两次' in p for p in found)
    case['edits'] = case['edit_budget'] = repair.MAX_EDITS                  # the wide bound, whatever was asked
    assert any('上限' in p for p in repair.review_problems(r, case, case['attempts'][-1])[0])


def test_the_same_reopen_of_the_same_base_runs_once(repair_batch, tmp_path):
    run, script, root = repair_batch
    r, _ = run()
    case = r.state['repairs']['case1']
    reopen = json.loads(Path(case['applied'][0]['decision']).read_text())
    assert repair.action(r, reopen) != case['actions'][0]                             # the stage has a new attempt: a new base
    case['actions'].append(repair.action(r, reopen))
    case['edits'] = 0
    found, _ = repair.review_problems(r, case, case['attempts'][-1])
    assert any('已经在同一版输入上执行过' in p for p in found)


def test_quiesce_waits_for_the_work_that_reads_the_input_to_stop(repair_batch):
    run, script, root = repair_batch
    r = orchestrator.Run(root, (Stage('fix', 'fix', run='agent', tier='T2', points=()),
                                Stage('video', 'video', scope='video', needs=('fix',), run='agent', tier='TV')))
    proc = subprocess.Popen(['sleep', '30'], start_new_session=True)
    entry = r.entry('video')
    entry['items']['v1'] = dict(status='running', attempts=[dict(n=1, dir=str(root), agent=dict(pid=proc.pid))])
    assert r.quiesce('fix') is False                       # told to stop; not yet known to have stopped
    proc.wait(timeout=10)
    assert r.quiesce('fix') is True


def test_an_edit_applies_to_the_asset_its_review_saw(tmp_path, monkeypatch):
    """The repair binds its edit to the asset attempt the review looked at (repair_apply.json): a later attempt with an
    asset (a candidate no review accepted) is not what the opening is carved into."""
    from types import SimpleNamespace
    from obj_retarget.pipeline import compute
    seen, later, folder = (tmp_path / 'asset' / str(n) for n in (1, 2, 3))
    for d, name in ((seen, 'asset_seen'), (later, 'asset_later')):
        write(d / 'outputs.json', dict(asset=str(tmp_path / name), boards=[]))
    folder.mkdir(parents=True)
    request = write(tmp_path / 'opening.json', dict(schema='asset-opening-request/v1', name='hole'))
    review = tmp_path / 'upstream_review' / 'case1' / '1'
    decision = write(review / 'decisions' / 'reopen.json', [dict(kind='reopen', target=dict(stage='asset', scope='batch'),
                                                                  why='hole', edits=[dict(kind='opening', request=request)])])
    write(review / 'repair_apply.json', dict(schema='pipeline-repair-apply/v1', base=[str(seen)], decision=decision))
    state = dict(stages=dict(asset=dict(reopened=[decision], items=dict(batch=dict(attempts=[
        dict(n=1, dir=str(seen)), dict(n=2, dir=str(later)), dict(n=3, dir=str(folder))])))))
    run = SimpleNamespace(state=state, outputs=lambda sid: dict(scene=str(tmp_path / 'scene.json')))
    calls = []

    def fake_tool(*args, timeout=None):
        calls.append([str(a) for a in args[1:]])
        if args[1] == 'opening':
            out = Path(args[4])
            write(out / 'opening' / 'hole' / 'record.json', {})
            return dict(asset=str(out), record=str(out / 'opening' / 'hole' / 'record.json'), board=str(out / 'board.jpg'))
        return dict(shared_scale='shared.json') if args[1] == 'export-scale' else dict(audit='audit.json')

    monkeypatch.setattr(compute, 'tool', fake_tool)
    compute.asset(run, 'batch', folder)
    assert calls[0][1] == str(tmp_path / 'asset_seen')


def test_a_new_handoff_gets_a_new_video_folder_and_the_old_session_stays(tmp_path):
    from obj_retarget.batch.layout import SCHEMA, Batch
    from obj_retarget.batch.prompts import revise
    from obj_retarget.video_task.contract import bound
    root = tmp_path / 'b'
    first, second = write(tmp_path / 'h1.json', dict(n=1)), write(tmp_path / 'h2.json', dict(n=2))
    write(root / 'batch.json', dict(schema=SCHEMA, name='b', videos=dict(v1=dict(video='v.mp4', handoff=first, gpu='0')),
                                    gpus=['0'], main={}))
    batch = Batch(root)
    assert batch.folder('v1') == root / 'videos' / 'v1' and revise(batch, 'v1') is False      # no session yet
    write(batch.session('v1') / 'session.json', dict(input=bound(first)))
    assert revise(batch, 'v1') is False                                                     # its session's handoff
    batch.update(lambda d: d['videos']['v1'].update(handoff=second))
    assert revise(batch, 'v1') is True and batch.folder('v1') == root / 'videos' / 'v1' / 'r2'
    assert (root / 'videos' / 'v1' / 'video_task' / 'session.json').is_file()               # the first session kept
    assert revise(batch, 'v1') is False                                                     # r2 has no session yet


def test_the_review_prompt_lists_the_case_and_a_plan_may_not_drop_openings(repair_batch):
    run, script, root = repair_batch
    script['answers'] = ['waiting']
    r, _ = run()
    case = r.state['repairs']['case1']
    from obj_retarget.pipeline import prompts as real
    import importlib
    text = importlib.reload(real).render_review(r, case, case['attempts'][-1]).read_text()
    assert 'case1' in text and case['blockers'][0]['path'] in text and '#1' in text and '{' not in text.split('## 出口')[0]
    # a plan edit of an asset with openings would drop them: refused
    stages = (Stage('asset', 'asset', run='compute'), Stage('video', 'video', scope='video', needs=('asset',), run='agent', tier='TV'))
    r2 = orchestrator.Run(root, stages)
    asset_dir = root / 'asset_out'
    write(asset_dir / 'outputs.json', dict(asset='a', edits=[dict(kind='opening', request='r.json')]))
    r2.state['stages']['asset'] = dict(items=dict(batch=dict(status='accepted', attempts=[dict(n=1, dir=str(asset_dir))])))
    folder = Path(case['attempts'][-1]['dir'])
    for p in (folder / 'decisions').glob('*.json'):
        p.unlink()
    plan = write(root / 'plan.json', dict(schema='asset-fit-plan/v1'))
    decision(folder, 'resolution', point='resolution', kind='choose', choice='edit', candidates=[dict(id='edit')])
    decision(folder, 'reopen', point='resolution', kind='reopen', why='比例', target=dict(stage='asset', scope='batch'),
             edits=[dict(kind='plan', plan=plan, why='桌腿短')])
    found, _ = repair.review_problems(r2, dict(case, edits=0, actions=[]), case['attempts'][-1])
    assert any('开口' in p for p in found)


STAGES = (Stage('fix', 'fix', run='agent', tier='T2', points=()),
          Stage('video', 'video', scope='video', needs=('fix',), run='agent', tier='TV'))


def bare_run(tmp_path, videos=('v1',)):
    root = tmp_path / 'b'
    write(root / 'batch.json', dict(videos={v: {} for v in videos}, gpus=['0']))
    write(root / 'pipeline' / 'pipeline.json', dict(schema='pipeline/v1'))
    return root, orchestrator.Run(root, STAGES)


def test_only_the_current_session_and_a_readable_package_are_taken(tmp_path):
    root = tmp_path / 'batch'
    out = package(root, 'v1', tmp_path / 'v1')
    old = package(tmp_path / 'other_batch', 'v1', tmp_path / 'old')                  # another batch's session of v1
    assert any('当前的会话' in p for p in repair.blocker_problems(root, 'v1', old))
    batch = json.loads((root / 'batch.json').read_text())
    batch['videos']['v1']['handoff'] = write(tmp_path / 'newer_handoff.json', dict(n=2))  # the batch moved on
    write(root / 'batch.json', batch)
    assert any('当前的 handoff' in p for p in repair.blocker_problems(root, 'v1', out))
    Path(out['blocker']).write_text('{"schema":')                                     # a broken file: a problem, no crash
    assert any('JSON' in p for p in repair.blocker_problems(root, 'v1', out))


def test_a_delivery_counts_only_finalized_in_the_current_session(tmp_path, monkeypatch):
    """The delivery is the one the current session's (still valid) delivery record names; a stale session, another file
    in it, or a file with a status alone is refused."""
    from types import SimpleNamespace
    from obj_retarget.video_task import session as vt
    root = tmp_path / 'batch'
    package(root, 'v1', tmp_path / 'pkg')
    session = root / 'videos' / 'v1' / 'video_task'
    report = tmp_path / 'report.md'; report.write_text('ok')
    real = write(session / 'deliveries' / 'd1' / 'delivery.json', dict(status='completed_self_reviewed'))
    other = write(session / 'deliveries' / 'd2' / 'delivery.json', dict(status='completed_self_reviewed'))
    fake = write(tmp_path / 'fake.json', dict(status='completed_self_reviewed'))
    run = SimpleNamespace(root=root)
    records = {}

    def result(where, stage):
        if Path(where).resolve() != session.resolve() or stage not in records:
            raise ValueError('Stage not current: ' + stage)
        return records[stage]
    monkeypatch.setattr(vt, 'result', result)
    assert any('有效的交付' in p for p in accept.video(run, 'v1', dict(delivery=real, report=str(report)), []))   # stale/none
    records['delivery'] = dict(manifest=real)
    assert accept.video(run, 'v1', dict(delivery=real, report=str(report)), []) == []
    for wrong in (other, fake):
        assert any('登记的那份' in p for p in accept.video(run, 'v1', dict(delivery=wrong, report=str(report)), []))
    Path(session / 'session.json').write_text('{"schema":')                 # a truncated session: a problem, no crash
    assert accept.video(run, 'v1', dict(delivery=real, report=str(report)), [])


def test_an_edit_supersedes_the_other_cases_and_a_resume_needs_its_video_still_blocked(tmp_path):
    root, r = bare_run(tmp_path, ('v1', 'v2'))
    for sid in ('fix', 'video'):
        for item, rec in r.entry(sid)['items'].items():
            rec.update(status='accepted' if sid == 'fix' else 'blocked', attempts=[dict(n=1, dir=str(root / sid / item))])
    decision_path = decision(root / 'review', 'reopen', point='resolution', kind='reopen', why='重做',
                             target=dict(stage='fix', scope='batch'))
    r.state['repairs'] = dict(
        case1=dict(id='case1', video='v1', stage='video', status='quiescing', edits=0, actions=[], attempts=[], issues=[1],
                   blockers=[], pending=dict(target='fix', decision=decision_path, action='a1', review=1)),
        case2=dict(id='case2', video='v2', stage='video', status='queued', edits=0, actions=[], attempts=[], issues=[2], blockers=[]))
    r.apply_edit(r.state['repairs']['case1'])
    assert r.state['repairs']['case1']['status'] == 'applied' and r.state['repairs']['case2']['status'] == 'superseded'
    assert r.state['stages']['video']['items']['v2']['status'] == 'pending'
    case2 = r.state['repairs']['case2']
    case2['status'] = 'resumed'
    r.resume_video(case2, dict(dir=str(root / 'review'), choice='resume_video'))
    assert case2['status'] == 'superseded' and r.state['stages']['video']['items']['v2']['status'] == 'pending'


def test_quiesce_stops_a_running_computation_and_the_target_itself(tmp_path):
    root, r = bare_run(tmp_path)
    proc = subprocess.Popen(['sleep', '30'], start_new_session=True)
    r.entry('fix')['items']['batch'] = dict(status='running', attempts=[dict(n=1, dir=str(root), compute=dict(pid=proc.pid))])
    assert r.quiesce('fix') is False                       # the target's own computation, told to stop
    proc.wait(timeout=10)
    assert r.quiesce('fix') is True


def test_a_review_whose_inputs_changed_is_done_again(repair_batch):
    run, script, root = repair_batch
    script['answers'] = ['waiting']
    r, _ = run()
    case = r.state['repairs']['case1']
    folder = Path(case['attempts'][-1]['dir'])
    for f in (folder / 'decisions').glob('*.json'):
        f.unlink()
    decision(folder, 'resolution', point='resolution', kind='choose', choice='resume_video', candidates=[dict(id='resume_video')])
    decision(folder, 'resume', point='resume', kind='describe', content=dict(instructions='用已有的工具'))
    case['status'] = 'reviewing'
    r.state['stages']['fix']['items']['batch']['attempts'].append(dict(n=9, dir=str(root / 'newer')))   # changed meanwhile
    r.watch_review(case)
    assert case['status'] == 'queued'


def test_attempt_numbers_pass_the_folders_a_stopped_loop_left(tmp_path):
    root, r = bare_run(tmp_path)
    (root / 'pipeline' / 'stages' / 'fix' / 'batch' / '1').mkdir(parents=True)        # started, never saved
    record = r.entry('fix')['items']['batch']
    assert r.new_attempt('fix', 'batch', record)['n'] == 2


def test_a_video_blocked_again_continues_its_answered_case_and_brings_new_evidence(tmp_path):
    root, r = bare_run(tmp_path)
    out = package(root, 'v1', tmp_path / 'p1', issue=1)
    attempt = dict(n=1, dir=str(tmp_path / 'a1')); write(Path(attempt['dir']) / 'outputs.json', out)
    case = repair.file_case(r, 'v1', attempt, out)
    case['status'], case['edits'] = 'resumed', 2
    again = json.loads(Path(out['blocker']).read_text())
    again['problems'][0]['issue'] = 7                                                   # a new issue number, same problem
    write(root / 'issues' / '0007.json', dict(id=7, video='v1'))
    write(out['blocker'], dict(again, notes='reworded'))
    assert repair.matching_case(r, 'v1', again) is case                                 # its budget is not reset
    attempt2 = dict(n=2, dir=str(tmp_path / 'a1'))
    assert any('新的证据' in p for p in repair.repeat_problems(r, 'v1', attempt2))      # nothing it has not seen
    assert repair.matching_case(r, 'v1', dict(problems=[dict(issue=7, new=True)])) is None
    case['status'], case['attempts'] = 'queued', [{}] * repair.MAX_REVIEWS
    r.advance_repairs()
    assert case['status'] == 'waiting'                                                  # reviewed often enough


def test_an_earlier_stage_redone_keeps_the_assets_plan_and_lists_what_cannot_carry(tmp_path):
    from types import SimpleNamespace
    from obj_retarget.pipeline import compute
    old = tmp_path / 'asset' / '1'
    write(old / 'task.json', dict(mesh=str(tmp_path / 'mesh.obj')))
    plan = dict(kind='plan', plan=str(tmp_path / 'plan.json'), why='腿短')
    opening = dict(kind='opening', request=str(tmp_path / 'hole.json'), board='b.jpg')
    write(old / 'outputs.json', dict(asset=str(old / 'asset_v001'), plan_edit=plan, edits=[opening]))
    state = dict(stages=dict(asset=dict(items=dict(batch=dict(attempts=[dict(n=1, dir=str(old)), dict(n=2, dir=str(tmp_path / 'asset' / '2'))])))))
    run = SimpleNamespace(state=state)
    had, dropped = compute.inherited_edits(run, 'batch', tmp_path / 'asset' / '2', tmp_path / 'mesh.obj')
    assert had == [plan, opening] and dropped == []
    had, dropped = compute.inherited_edits(run, 'batch', tmp_path / 'asset' / '2', tmp_path / 'new_mesh.obj')
    assert had == [] and len(dropped) == 2 and all('redone' in d['why'] for d in dropped)
    review = SimpleNamespace(outputs=lambda sid: dict(dropped_edits=dropped))
    approve = dict(point='seeds', kind='approve', verdict='accept', viewed=[])
    assert any('dropped_edits' in p for p in accept.seeds_review(review, 'batch', {}, [approve]))
    assert accept.seeds_review(review, 'batch', {}, [approve, dict(point='dropped_edits', kind='describe')]) == []


def test_a_given_mesh_stays_unless_a_reopen_names_the_mesh(tmp_path):
    root = tmp_path / 'b'
    write(root / 'batch.json', dict(videos={'v1': {}}, gpus=['0']))
    write(root / 'pipeline' / 'pipeline.json', dict(schema='pipeline/v1', mesh=str(tmp_path / 'given.obj')))
    r = orchestrator.Run(root, (Stage('mesh', 'mesh', run='agent', tier='T2', points=()),))
    r.state['stages']['mesh'] = dict(items=dict(batch=dict(status='pending', attempts=[])))
    scene = decision(tmp_path / 'r1', 'r', point='p', kind='reopen', why='x', target=dict(stage='scene', scope='batch'))
    r.state['stages']['mesh']['reopened'] = [scene]
    assert not r.reopened_itself('mesh')
    mesh = decision(tmp_path / 'r2', 'r', point='p', kind='reopen', why='比例', target=dict(stage='mesh', scope='batch'))
    r.state['stages']['mesh']['reopened'].append(mesh)
    assert r.reopened_itself('mesh')


def test_a_redone_mesh_carries_over_a_later_reset_by_an_earlier_stage(tmp_path):
    root = tmp_path / 'b'
    write(root / 'batch.json', dict(videos={'v1': {}}, gpus=['0']))
    given, redone = tmp_path / 'm0.obj', tmp_path / 'm1.obj'
    given.write_text('v 0 0 0'); redone.write_text('v 1 1 1')
    write(root / 'pipeline' / 'pipeline.json', dict(schema='pipeline/v1', mesh=str(given)))
    r = orchestrator.Run(root, (Stage('mesh', 'mesh', run='agent', tier='T2', points=()),))
    first = write(tmp_path / 'a1' / 'outputs.json', dict(mesh=str(given), given=True))
    second = write(tmp_path / 'a2' / 'outputs.json', dict(mesh=str(redone)))
    record = dict(status='pending', attempts=[dict(n=1, dir=str(tmp_path / 'a1'), finished=1.),
                                              dict(n=2, dir=str(tmp_path / 'a2'), finished=2.), dict(n=3, dir=str(tmp_path / 'a3'))])
    assert r.kept_mesh(record)['mesh'] == str(redone)                       # the latest accepted, not the one init gave
    record['attempts'][1].pop('finished')                                   # had the redo failed: the given one
    assert r.kept_mesh(record)['mesh'] == str(given)


def test_a_review_saved_while_starting_is_taken_over_or_started_once(repair_batch):
    run, script, root = repair_batch
    script['answers'] = ['waiting', 'waiting']
    r, _ = run()
    case = r.state['repairs']['case1']
    attempt = dict(n=2, dir=str(root / 'pipeline' / 'stages' / 'upstream_review' / 'case1' / '2'), launching=True, inputs=repair.inputs(r))
    (Path(attempt['dir']) / 'decisions').mkdir(parents=True)
    case['attempts'].append(attempt); case['status'] = 'reviewing'
    before = len(script['launched'])
    assert r.adopt_review(case, attempt) and len(script['launched']) == before + 1     # no launch record: started now
    attempt['launching'] = True
    assert r.adopt_review(case, attempt) and len(script['launched']) == before + 1     # its record: taken over, not again


def test_a_group_is_alive_while_a_child_runs_after_its_leader(tmp_path):
    from obj_retarget.pipeline import agents
    marker = tmp_path / 'child.pid'
    leader = subprocess.Popen(['bash', '-c', f'(trap "" TERM; sleep 30) & echo $! > {marker}; wait'], start_new_session=True)
    for _ in range(50):
        if marker.is_file() and marker.read_text().strip():
            break
        import time; time.sleep(.1)
    child = int(marker.read_text())
    import os, signal
    os.kill(leader.pid, signal.SIGKILL); leader.wait(timeout=10)
    assert agents.group_alive(leader.pid)                                    # the leader gone, its child still there
    os.kill(child, signal.SIGKILL)                                           # its own child (sleep) is still there too
    assert agents.group_alive(leader.pid)
    os.killpg(leader.pid, signal.SIGKILL)
    for _ in range(50):
        if not agents.group_alive(leader.pid):
            break
        import time; time.sleep(.1)
    assert not agents.group_alive(leader.pid)


def test_retry_gives_a_waiting_case_new_reviews(tmp_path):
    root, r = bare_run(tmp_path)
    r.state['repairs'] = dict(case1=dict(id='case1', video='v1', stage='video', status='waiting', edits=0, actions=[],
                                         attempts=[{}] * repair.MAX_REVIEWS, issues=[1], blockers=[]))
    r.retry()
    case = r.state['repairs']['case1']
    assert case['status'] == 'queued' and case['review_budget'] == 2 * repair.MAX_REVIEWS


def test_malformed_packages_and_checks_are_the_attempts_problem(tmp_path):
    root = tmp_path / 'batch'
    out = package(root, 'v1', tmp_path / 'p')
    value = json.loads(Path(out['blocker']).read_text())
    value['evidence'].append(None); value['problems'].append('text'); value['handoff'] = 'h.json'
    write(out['blocker'], value)
    assert repair.blocker_problems(root, 'v1', out)                          # problems, no exception


def test_an_opening_replay_keeps_the_plan_and_the_unaddressed_dropped_edits(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from obj_retarget.pipeline import compute
    base_dir, folder = tmp_path / 'asset' / '1', tmp_path / 'asset' / '2'
    plan = dict(kind='plan', plan='p.json', why='比例')
    dropped = [dict(kind='opening', request='old_hole.json', why='mesh redone')]
    write(base_dir / 'outputs.json', dict(asset=str(tmp_path / 'asset_v001'), plan_edit=plan, dropped_edits=dropped, boards=[]))
    folder.mkdir(parents=True)
    request = write(tmp_path / 'hole.json', dict(schema='asset-opening-request/v1', name='hole'))
    review = tmp_path / 'review'
    decision_path = write(review / 'decisions' / 'reopen.json', [dict(kind='reopen', target=dict(stage='asset', scope='batch'),
                                                                     why='hole', edits=[dict(kind='opening', request=request)])])
    state = dict(stages=dict(asset=dict(reopened=[decision_path], items=dict(batch=dict(attempts=[
        dict(n=1, dir=str(base_dir)), dict(n=2, dir=str(folder))])))))
    run = SimpleNamespace(state=state, outputs=lambda sid: dict(scene=str(tmp_path / 'scene.json')))

    def fake_tool(*args, timeout=None):
        if args[1] == 'opening':
            out = Path(args[4]); write(out / 'opening' / 'hole' / 'record.json', {})
            return dict(asset=str(out), record=str(out / 'opening' / 'hole' / 'record.json'), board=str(out / 'board.jpg'))
        return dict(shared_scale='shared.json') if args[1] == 'export-scale' else dict(audit='audit.json')
    monkeypatch.setattr(compute, 'tool', fake_tool)
    compute.asset(run, 'batch', folder)
    out = json.loads((folder / 'outputs.json').read_text())
    assert out['plan_edit'] == plan and out['dropped_edits'] == dropped and not out['dropped_edits'][0].get('addressed_by')
    write(review / 'decisions' / 'dropped.json', dict(point='dropped_edits', kind='describe'))      # the review answered them
    compute.asset(run, 'batch', folder)
    assert json.loads((folder / 'outputs.json').read_text())['dropped_edits'][0]['addressed_by'] == decision_path


def test_a_stage_attempt_saved_while_starting_is_taken_over_or_started_once(repair_batch):
    run, script, root = repair_batch
    r, _ = run()
    record = r.entry('fix')['items']['batch']
    attempt = r.new_attempt('fix', 'batch', record)
    attempt['launching'], record['status'] = True, 'running'
    before = len(script['launched'])
    assert r.adopt('fix', 'batch', attempt) and len(script['launched']) == before + 1        # nothing started: start it
    attempt['launching'] = True
    assert r.adopt('fix', 'batch', attempt) and len(script['launched']) == before + 1        # its launch record: take over
    assert not r.adopt('fix', 'batch', attempt)


def test_a_computation_is_finished_when_its_whole_group_is_and_quiesce_sees_accepted_groups(tmp_path):
    import os, signal, time
    from obj_retarget.pipeline import agents
    root, r = bare_run(tmp_path)
    marker = tmp_path / 'child.pid'
    leader = subprocess.Popen(['bash', '-c', f'(sleep 30) & echo $! > {marker}; exit 0'], start_new_session=True)
    leader.wait(timeout=10)
    for _ in range(50):
        if marker.is_file() and marker.read_text().strip():
            break
        time.sleep(.1)
    attempt = dict(n=1, dir=str(tmp_path / 'a'), compute=dict(pid=leader.pid))
    write(Path(attempt['dir']) / 'exit.json', dict(code=0))
    assert r.finished_compute('fix', 'batch', attempt) is None                 # the leader done, its child still at work
    r.entry('fix')['items']['batch'] = dict(status='accepted', attempts=[attempt])
    assert r.quiesce('fix') is False                                           # accepted, yet its group still runs
    for _ in range(50):
        if not agents.group_alive(leader.pid):
            break
        time.sleep(.1)
    assert r.quiesce('fix') is True and r.finished_compute('fix', 'batch', attempt) == 0


def test_an_agent_that_registered_before_acting_is_adopted_not_doubled(tmp_path):
    from obj_retarget.pipeline import agents
    folder = tmp_path / 'attempt'
    (folder / 'agent').mkdir(parents=True)
    write(folder / 'agent' / 'launch_1.json', dict(tier='T2', model='m', effort='e', events=str(folder / 'agent' / 'events_1.jsonl'),
                                                   started=__import__('time').time(), thread=None, round=1))
    assert agents.started_run(folder) == 'starting'                            # its intent fresh, no pid yet: wait
    (folder / 'agent' / 'pid_1').write_text('4242')
    assert agents.started_run(folder)['pid'] == 4242                           # it registered: take it over
    old = json.loads((folder / 'agent' / 'launch_1.json').read_text()); old['started'] -= 600
    write(folder / 'agent' / 'launch_1.json', old); (folder / 'agent' / 'pid_1').unlink()
    assert agents.started_run(folder) is None                                  # long ago and never started: start it


def test_a_rebuild_carries_the_edits_still_owed(tmp_path):
    from types import SimpleNamespace
    from obj_retarget.pipeline import compute
    base_dir, folder = tmp_path / 'asset' / '1', tmp_path / 'asset' / '2'
    owed = [dict(kind='opening', request='old_hole.json', why='mesh redone')]
    write(base_dir / 'outputs.json', dict(asset=str(tmp_path / 'a'), dropped_edits=owed))
    folder.mkdir(parents=True)
    run = SimpleNamespace(state=dict(stages=dict(asset=dict(items=dict(batch=dict(attempts=[dict(n=1, dir=str(base_dir)),
                                                                                          dict(n=2, dir=str(folder))]))))))
    assert compute.outstanding(run, 'batch', folder, None) == owed
    decision_path = write(tmp_path / 'review' / 'decisions' / 'reopen.json', dict(kind='reopen'))
    assert compute.outstanding(run, 'batch', folder, decision_path)[0].get('addressed_by') is None
    write(tmp_path / 'review' / 'decisions' / 'dropped.json', dict(point='dropped_edits', kind='describe'))
    assert compute.outstanding(run, 'batch', folder, decision_path)[0]['addressed_by'] == decision_path


def test_a_malformed_decision_never_crashes_a_send_back(tmp_path):
    from types import SimpleNamespace
    from obj_retarget.pipeline.spec import MAIN_PREP, table
    attempt = tmp_path / 'attempt'; (attempt / 'decisions').mkdir(parents=True)
    (attempt / 'decisions' / 'a.json').write_text('[null, 3, {"kind": "reopen", "target": "asset"}]')
    me = SimpleNamespace(stages=table(MAIN_PREP))
    assert orchestrator.Run.reopen_requests(me, 'seeds_review', dict(dir=str(attempt))) == []


def test_an_approval_that_rejects_does_not_pass(tmp_path):
    from obj_retarget.pipeline.spec import MAIN_PREP, table
    from types import SimpleNamespace
    stages = table(MAIN_PREP)
    folder = tmp_path / 'mesh' / '1'
    write(folder / 'summary.json', {}); write(folder / 'outputs.json', dict(mesh='x.obj'))
    for point, kind, extra in (('views', 'choose', dict(candidates=[dict(id='a')], choice='a')),
                               ('mesh', 'approve', dict(checks=dict(shape=False), verdict='reject'))):
        decision(folder, point, point=point, kind=kind, **extra)
    run = SimpleNamespace(videos=lambda: ['v1'], root=tmp_path)
    found = accept.problems(run, stages['mesh'], 'batch', dict(dir=str(folder)))
    assert any('verdict 是 reject' in p for p in found)


def test_an_edit_whose_stage_cannot_complete_goes_back_to_review_with_the_stage_restored(repair_batch, monkeypatch):
    run, script, root = repair_batch
    script['answers'] = ['edit', 'waiting']
    real = accept.problems

    def check(r, stage, item, attempt):
        if stage.id == 'fix' and int(Path(attempt['dir']).name) >= 2:
            return ['这次重做过不了']                                     # the reopened stage cannot be redone
        return real(r, stage, item, attempt)
    monkeypatch.setattr(accept, 'problems', check)
    r, failed = run(steps=80)
    case = r.state['repairs']['case1']
    assert failed == [] and case['status'] == 'waiting' and case['failed_edits'][0]['stage'] == 'fix'
    fix = r.state['stages']['fix']['items']['batch']
    assert fix['status'] == 'accepted' and fix['attempts'][-1]['dir'] == fix['attempts'][0]['dir']       # the folder whole
    assert fix['attempts'][-1]['restored_after'] == fix['attempts'][-2]['dir']
    assert len(case['attempts']) == 2                                        # reviewed again with what failed
    video = r.state['stages']['video']['items']['v1']
    assert video['status'] == 'blocked' and len(video['attempts']) == 1      # back to where it blocked, not redone
    assert [name for name, *_ in script['launched']].count('video/v1') == 1


def test_a_queued_case_waiting_for_the_main_preparation_does_not_hold_a_failed_run_open(tmp_path):
    root, r = bare_run(tmp_path)
    r.entry('fix')['items']['batch'].update(status='failed')
    r.entry('video')['items']['v1'].update(status='blocked')
    r.state['repairs'] = dict(case1=dict(id='case1', video='v1', stage='video', status='queued', edits=0, actions=[],
                                         attempts=[], issues=[1], blockers=[]))
    finished, failed = r.done()
    assert finished and failed == ['fix/batch']


def test_a_video_under_review_waits_and_a_review_waits_for_a_settled_main_preparation(tmp_path):
    root, r = bare_run(tmp_path)
    r.entry('fix')['items']['batch'].update(status='pending')
    r.entry('video')['items']['v1'].update(status='pending')
    r.state['repairs'] = dict(case1=dict(id='case1', video='v1', stage='video', status='queued', edits=0, actions=[],
                                         attempts=[], issues=[1], blockers=[]))
    assert r.held('video', 'v1') and not r.settled()
    r.advance_repairs()
    assert r.state['repairs']['case1']['status'] == 'queued'                 # the main preparation is not at rest yet
    r.state['stages']['fix']['items']['batch']['status'] = 'accepted'
    assert r.settled()
    r.state['repairs']['case1']['status'] = 'waiting'                        # waiting for the upstream: it stays put,
    assert r.held('video', 'v1') and not r.startable() and r.done()[0]       # and the run ends awaiting it
    r.state['repairs']['case1']['status'] = 'superseded'
    assert not r.held('video', 'v1') and r.startable()


def test_a_restore_redoes_what_ran_since_and_everything_after_it(tmp_path):
    from obj_retarget.pipeline.spec import Stage
    root = tmp_path / 'b'
    write(root / 'batch.json', dict(videos={'v1': {}}, gpus=['0']))
    write(root / 'pipeline' / 'pipeline.json', dict(schema='pipeline/v1'))
    stages = (Stage('a', 'a', run='agent', tier='T2', points=()), Stage('b', 'b', needs=('a',), run='agent', tier='T2', points=()),
              Stage('c', 'c', needs=('b',), run='agent', tier='T2', points=()),
              Stage('video', 'video', scope='video', needs=('c',), run='agent', tier='TV'))
    r = orchestrator.Run(root, stages)
    for sid, status in (('a', 'accepted'), ('b', 'accepted'), ('c', 'accepted')):
        r.entry(sid)['items']['batch'].update(status=status, attempts=[dict(n=1, dir=str(tmp_path / sid))])
    r.entry('video')['items']['v1'].update(status='blocked', attempts=[dict(n=1, dir=str(tmp_path / 'v'))])
    kept = r.versions(['b', 'c', 'video'])
    r.reset(['b', 'c', 'video'], 'edit')
    r.restore(['b', 'c', 'video'], kept, 'failed')                            # nothing ran since: all back
    assert [r.entry(s)['items'][i]['status'] for s, i in (('b', 'batch'), ('c', 'batch'), ('video', 'v1'))] == \
        ['accepted', 'accepted', 'blocked']
    r.reset(['b', 'c', 'video'], 'edit')
    r.entry('b')['items']['batch']['attempts'].append(dict(n=2, dir=str(tmp_path / 'b2')))   # b ran on the edit
    r.entry('b')['items']['batch']['status'] = 'accepted'
    r.restore(['b', 'c', 'video'], kept, 'failed')
    assert r.entry('c')['items']['batch']['status'] == 'pending' and r.entry('video')['items']['v1']['status'] == 'pending'


def test_an_edit_supersedes_a_waiting_case_of_another_video_and_a_resume_on_new_inputs_goes_to_a_new_session(tmp_path):
    root, r = bare_run(tmp_path, videos=('v1', 'v2'))
    r.entry('fix')['items']['batch'].update(status='accepted', attempts=[dict(n=1, dir=str(tmp_path / 'fix1'))])
    for v in ('v1', 'v2'):
        r.entry('video')['items'][v].update(status='blocked', attempts=[dict(n=1, dir=str(tmp_path / v))])
    base = dict(edits=0, actions=[], attempts=[], issues=[1], blockers=[dict(path='b.json')], stage='video')
    r.state['repairs'] = dict(case1=dict(base, id='case1', video='v1', status='quiescing',
                                         pending=dict(target='fix', decision='d.json', action='x')),
                              case2=dict(base, id='case2', video='v2', status='waiting', waiting_for='a tool'))
    r.apply_edit(r.state['repairs']['case1'])
    assert r.state['repairs']['case2']['status'] == 'superseded'             # v2 starts again on the new inputs
    case = r.state['repairs']['case1']
    case['status'] = 'resumed'
    r.entry('fix')['items']['batch']['status'] = 'accepted'                   # redone, and the review saw it
    r.resume_video(case, dict(dir=str(tmp_path / 'review3')))                # v1 is pending: no old session to continue
    assert case['fresh'] == str(tmp_path / 'review3') and r.entry('video')['items']['v1']['status'] == 'pending'
    assert str(tmp_path / 'review3') in prompts.repaired(r, 'v1')


def test_quiesce_stops_an_accepted_model_task_whose_group_still_runs(tmp_path):
    root, r = bare_run(tmp_path)
    proc = subprocess.Popen(['sleep', '30'], start_new_session=True)       # a child left behind by an accepted agent
    r.entry('fix')['items']['batch'] = dict(status='accepted', attempts=[dict(n=1, dir=str(root), agent=dict(pid=proc.pid))])
    assert r.quiesce('fix') is False
    proc.wait(timeout=10)
    assert r.quiesce('fix') is True


def test_an_edited_stage_the_audit_rejects_twice_goes_back_to_review(tmp_path, monkeypatch):
    root, r = bare_run(tmp_path)
    old = tmp_path / 'fix1'; (old / 'decisions').mkdir(parents=True); write(old / 'outputs.json', dict(done=True))
    new = tmp_path / 'fix2'; (new / 'audit' / 'decisions').mkdir(parents=True)
    record = r.entry('fix')['items']['batch']
    record.update(status='auditing', attempts=[dict(n=1, dir=str(old), finished=1.),
                                               dict(n=2, dir=str(new), audits_rejected=1, audit=dict(pid=None))])
    r.entry('fix')['reopened'] = ['d.json']                                   # as the edit's reopen left it
    r.entry('video')['items']['v1'].update(status='pending', attempts=[dict(n=1, dir=str(tmp_path / 'v'))])
    r.state['repairs'] = dict(case1=dict(id='case1', video='v1', stage='video', status='applied', edits=1, actions=['a'],
                                         attempts=[], issues=[1], blockers=[], applied=[dict(target='fix', decision='d.json',
                                         before=dict(video=dict(items=dict(v1=dict(status='blocked', attempts=1)), apply=None)))]))
    monkeypatch.setattr(orchestrator.Run, 'watch_agent', lambda self, *a: 'done')
    monkeypatch.setattr(accept, 'audit_verdict', lambda folder: ('reject', ['还是不对']))
    monkeypatch.setattr(orchestrator.Run, 'send_back', lambda self, *a: False)
    r.advance('fix', 'batch')
    assert record['status'] == 'accepted' and record['attempts'][-1]['dir'] == str(old)
    assert r.state['repairs']['case1']['status'] == 'queued' and r.entry('video')['items']['v1']['status'] == 'blocked'


# ---- cross-case recovery and binding (from Codex's R14 probes, asserting the fixed behaviour)
def two_video_run(root):
    from obj_retarget.pipeline.spec import Stage
    write(root / 'batch.json', dict(videos={'v1': {}, 'v2': {}}, gpus=['0']))
    write(root / 'pipeline' / 'pipeline.json', dict(schema='pipeline/v1'))
    return orchestrator.Run(root, [Stage('asset'), Stage('seeds', needs=('asset',)),
                                   Stage('video', scope='video', needs=('seeds',), run='agent', tier='TV')])


def made(r, sid, status='accepted', item='batch'):
    row = r.entry(sid)['items'][item]
    a = r.new_attempt(sid, item, row)
    row['status'] = status
    if status in ('accepted', 'blocked'):
        a['finished'] = time.time()
        write(Path(a['dir']) / 'outputs.json', dict(value=f"{sid}/{a['n']}"))
    return row, a


def open_case(root, i, status):
    return dict(id=f'case{i}', video=f'v{i}', stage='video', status=status, edits=0, actions=[], issues=[i],
                blockers=[dict(path='b.json')], attempts=[], waiting_for='a capability',
                pending=dict(target='asset', decision=write(root / f'decision{i}.json', []), action=f'edit{i}', review=1))


def test_a_failed_edit_gives_back_the_case_it_made_moot(tmp_path):
    r = two_video_run(tmp_path / 'b')
    made(r, 'asset'); made(r, 'seeds')
    made(r, 'video', 'blocked', 'v1'); v2, _ = made(r, 'video', 'blocked', 'v2')
    c1, c2 = open_case(tmp_path, 1, 'quiescing'), open_case(tmp_path, 2, 'waiting')
    r.state['repairs'] = dict(case1=c1, case2=c2)
    r.apply_edit(c1)
    assert c2['status'] == 'superseded' and v2['status'] == 'pending'
    asset, bad = made(r, 'asset', 'running')
    assert r.edit_failed('asset', 'batch', asset, bad, ['the edit cannot complete'])
    assert v2['status'] == 'blocked' and c2['status'] == 'waiting' and r.held('video', 'v2')


def test_the_failed_edit_belongs_to_the_case_that_made_it(tmp_path):
    r = two_video_run(tmp_path / 'b')
    made(r, 'asset'); made(r, 'seeds'); made(r, 'video', 'blocked', 'v1'); made(r, 'video', 'accepted', 'v2')
    c1 = open_case(tmp_path, 1, 'quiescing'); r.state['repairs'] = dict(case1=c1); r.apply_edit(c1)
    made(r, 'asset'); made(r, 'seeds'); made(r, 'video', 'accepted', 'v1'); made(r, 'video', 'blocked', 'v2')
    c2 = open_case(tmp_path, 2, 'quiescing'); r.state['repairs']['case2'] = c2
    time.sleep(.01); r.apply_edit(c2)
    asset, bad = made(r, 'asset', 'running')
    assert r.edit_failed('asset', 'batch', asset, bad, ['second edit failed'])
    assert c2['status'] == 'queued' and c2['failed_edits'][-1]['attempt'] == bad['dir'] and c1['status'] == 'applied'
    assert r.entry('video')['items']['v2']['status'] == 'blocked' and r.entry('seeds')['items']['batch']['status'] == 'accepted'


def test_a_restore_redoes_the_stage_that_ran_on_the_edit(tmp_path):
    r = two_video_run(tmp_path / 'b')
    made(r, 'asset'); seeds, _ = made(r, 'seeds'); made(r, 'video', 'blocked', 'v1'); made(r, 'video', 'blocked', 'v2')
    kept = r.versions(['seeds', 'video']); r.reset(['seeds', 'video'], 'edit'); made(r, 'seeds')
    r.restore(['seeds', 'video'], kept, 'failed')
    assert seeds['status'] == 'pending' and r.entry('video')['items']['v1']['status'] == 'pending'


def test_an_approved_edit_runs_as_approved(tmp_path):
    """A review's child that rewrites its reopen after approval: the group is stopped before the edit applies, and what
    runs is the frozen copy; a later change of it, or of a file its edits name, stops the stage."""
    from obj_retarget.pipeline.compute import asset_edits
    r = two_video_run(tmp_path / 'b')
    made(r, 'asset'); made(r, 'seeds'); made(r, 'video', 'blocked', 'v1'); made(r, 'video', 'accepted', 'v2')
    c1 = open_case(tmp_path, 1, 'reviewing'); c1.pop('pending'); r.state['repairs'] = dict(case1=c1)
    folder = tmp_path / 'review'
    plan1 = write(tmp_path / 'plan1.json', dict(schema='asset-fit-plan/v1', parts=[]))
    plan2 = write(tmp_path / 'plan2.json', dict(schema='asset-fit-plan/v1', parts=[]))
    decision(folder, 'choice', point='resolution', kind='choose', choice='edit', candidates=[dict(id=e) for e in repair.EXITS])
    marker = Path(decision(folder, 'reopen', point='resolution', kind='reopen', target=dict(stage='asset', scope='batch'),
                           why='重做', edits=[dict(kind='plan', plan=plan1, why='部件')]))
    write(folder / 'summary.json', dict(text='诊断过'))
    child = subprocess.Popen(['sleep', '30'], start_new_session=True)       # the review's group, still alive
    events = folder / 'events.jsonl'; events.write_text(json.dumps(dict(type='turn.completed')) + '\n')
    c1['attempts'] = [dict(n=1, dir=str(folder), inputs=repair.inputs(r),
                           agent=dict(pid=child.pid, tier='T2', events=str(events), failures=0, rounds=0))]
    try:
        r.watch_review(c1)
        assert c1['status'] == 'reviewing' and 'pending' not in c1           # the reviewer's group quiet first
        child.wait(timeout=10)
        r.watch_review(c1)                                                    # then read and bound, nobody writing
        assert c1['status'] == 'applied'
        rows = json.loads(marker.read_text()); rows['edits'][0]['plan'] = plan2; marker.write_text(json.dumps(rows))
        edits, path = asset_edits(r)
        assert edits[0]['plan'] == plan1 and Path(path).name == 'reopen.json' and Path(path).parent.name == 'frozen'
        Path(plan1).write_text(json.dumps(dict(schema='asset-fit-plan/v1', parts=[dict(name='other')])))
        with pytest.raises(RuntimeError, match='no longer holds'):
            asset_edits(r)
    finally:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_a_seeds_review_may_send_the_scene_back_with_what_it_found(tmp_path):
    from types import SimpleNamespace
    run = SimpleNamespace(outputs=lambda sid: {})
    scene = dict(kind='reopen', target=dict(stage='scene', scope='batch'), why='几个静止片段都要求地面朝另一个方向：平面先验见附件')
    asset = dict(kind='reopen', target=dict(stage='asset', scope='batch'), edits=[dict(kind='calibration', request='r.json')])
    assert accept.seeds_review(run, 'batch', {}, [scene]) == []
    assert accept.seeds_review(run, 'batch', {}, [scene, asset])                      # one upstream stage per round
    assert accept.seeds_review(run, 'batch', {}, [dict(scene, why='')])                # with what it saw
    from obj_retarget.pipeline.spec import MAIN_PREP, table
    assert table(MAIN_PREP)['seeds_review'].may_reopen == ('scene', 'mesh', 'asset', 'seeds')


def test_a_failure_after_another_reopen_belongs_to_no_old_edit(tmp_path):
    """case1 edited the asset (still applied); the scene was redone since (it reset the asset): a failure of that fresh
    asset is not case1's edit (Codex R15-5)."""
    r = two_video_run(tmp_path / 'b')
    made(r, 'asset'); made(r, 'seeds'); made(r, 'video', 'blocked', 'v1'); made(r, 'video', 'accepted', 'v2')
    c1 = open_case(tmp_path, 1, 'quiescing'); r.state['repairs'] = dict(case1=c1); r.apply_edit(c1)
    r.reopen('asset', str(tmp_path / 'scene_decision.json'))                 # something else reopened it since
    asset, bad = made(r, 'asset', 'running')
    assert not r.edit_failed('asset', 'batch', asset, bad, ['a fresh rebuild failed'])
    assert c1['status'] == 'applied'


def test_bind_freezes_what_was_validated(tmp_path):
    """The reopen file rewritten between validation and binding: the frozen copy is the validated record (R15-6)."""
    r = two_video_run(tmp_path / 'b')
    made(r, 'asset')
    folder = tmp_path / 'review'
    plan1 = write(tmp_path / 'plan1.json', dict(schema='asset-fit-plan/v1', parts=[]))
    validated = dict(schema='decision/v1', id='reopen', kind='reopen', target=dict(stage='asset', scope='batch'),
                     edits=[dict(kind='plan', plan=plan1, why='部件')])
    write(folder / 'decisions' / 'reopen.json', dict(validated, edits=[dict(kind='plan', plan='other.json', why='x')]))
    case = dict(id='case1', video='v1', actions=[])
    pending = repair.bind(r, case, dict(n=1, dir=str(folder), inputs=repair.inputs(r)),
                          dict(target='asset', reopen=validated))
    assert json.loads(Path(pending['decision']).read_text())['edits'][0]['plan'] == plan1


def test_a_restore_redoes_a_downstream_that_already_delivered(tmp_path):
    """seeds ran on the edit and a video delivered on those seeds: both are redone (R15-7)."""
    r = two_video_run(tmp_path / 'b')
    made(r, 'asset'); made(r, 'seeds'); made(r, 'video', 'blocked', 'v1'); made(r, 'video', 'blocked', 'v2')
    kept = r.versions(['seeds', 'video']); r.reset(['seeds', 'video'], 'edit')
    made(r, 'seeds'); made(r, 'video', 'accepted', 'v1')
    r.restore(['seeds', 'video'], kept, 'failed')
    assert r.entry('seeds')['items']['batch']['status'] == 'pending'
    assert {i: x['status'] for i, x in r.entry('video')['items'].items()} == dict(v1='pending', v2='pending')


def test_a_third_reanchor_of_one_video_is_refused(tmp_path):
    """Two reanchor rounds that did not settle a mask: the next answer keeps (naming what is left) or excludes."""
    from types import SimpleNamespace
    attempts = []
    for n, decision in enumerate(('reanchor', 'reanchor', 'reanchor'), 1):
        folder = tmp_path / str(n); folder.mkdir()
        answer = write(folder / 'answer.json', dict(video='v1', decision=decision, anchors=[dict(frame=0, box=[0, 0, 10, 10])]))
        write(folder / 'outputs.json', dict(answer=answer))
        attempts.append(dict(n=n, dir=str(folder)))
    run = SimpleNamespace(state=dict(stages=dict(masks=dict(items=dict(v1=dict(attempts=attempts))))))
    found = accept.masks(run, 'v1', json.loads((tmp_path / '3' / 'outputs.json').read_text()), [])
    assert found and '重框两轮' in found[0]


def test_a_retried_apply_counts_its_rounds_anew(tmp_path):
    root, r = bare_run(tmp_path)
    r.entry('fix')['apply'] = dict(status='failed', attempts=[dict(n=i, dir=str(tmp_path / f'a{i}')) for i in range(1, 4)])
    r.state['loop'] = dict(pid=None)
    r.retry()
    assert r.entry('fix')['apply']['status'] == 'pending' and r.entry('fix')['apply']['rounds_from'] == 3
