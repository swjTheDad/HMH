"""A long model task as a chain of sessions (pipeline/legs.py): legs, the context budget, the notes hand-over."""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from obj_retarget.pipeline import accept, agents, legs, orchestrator, prompts
from obj_retarget.pipeline.spec import MAIN_PREP, Leg, Stage, table


def claude_log(path, context=None, session='s1', done=True, subagent_after=None):
    """A Claude Code stream-json log: one request of `context` tokens on the main thread (then, optionally, a
    subagent's request of another size), and the turn's result."""
    rows = [dict(type='system', subtype='init', session_id=session)]
    if context is not None:
        usage = dict(input_tokens=2, cache_read_input_tokens=context - 1002, cache_creation_input_tokens=1000)
        rows.append(dict(type='assistant', message=dict(id='m1', usage=usage, content=[]), parent_tool_use_id=None, session_id=session))
        rows.append(dict(type='user', message=dict(content=[dict(type='tool_result', content='x' * 3000)]), session_id=session))
    if subagent_after is not None:
        usage = dict(input_tokens=1, cache_read_input_tokens=subagent_after, cache_creation_input_tokens=0)
        rows.append(dict(type='assistant', message=dict(id='m2', usage=usage, content=[]), parent_tool_use_id='toolu_1', session_id=session))
    if done:
        rows.append(dict(type='result', subtype='success', is_error=False, result='done', session_id=session))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text('\n'.join(json.dumps(r, separators=(',', ':')) for r in rows) + '\n')
    return str(path)


def test_context_is_the_last_request_of_the_tasks_own_thread(tmp_path):
    log = claude_log(tmp_path / 'events_1.jsonl', context=180_000, subagent_after=20_000)
    assert agents.context_tokens(log, 'claude') == 180_000          # the subagent's later, smaller request is not it
    assert agents.context_tokens(log, 'codex') is None              # a Codex log reports turns, not requests
    assert agents.context_tokens(tmp_path / 'none.jsonl', 'claude') is None
    assert agents.context_tokens(claude_log(tmp_path / 'events_2.jsonl'), 'claude') is None   # nothing asked yet
    big = tmp_path / 'events_3.jsonl'                              # an image result of megabytes after the request
    big.write_text(Path(log).read_text() + json.dumps(dict(type='user', message=dict(content='y' * (3 << 20)))) + '\n')
    assert agents.context_tokens(big, 'claude') == 180_000


def test_limits_come_from_the_batch_and_can_be_switched_off():
    assert legs.limits({}) == (legs.BUDGET, legs.STOP)
    assert legs.limits(dict(context=dict(budget=120_000, stop=300_000))) == (120_000, 300_000)
    assert legs.limits(dict(context=dict(budget=0, stop=None))) == (None, None)
    with pytest.raises(ValueError, match='stop'):
        legs.limits(dict(context=dict(budget=200_000, stop=150_000)))


def test_the_video_stage_is_cut_into_legs_whose_products_are_its_sessions_stages():
    stage = table(MAIN_PREP)['video']
    assert [g.id for g in stage.legs] == ['understand', 'object', 'hands', 'body', 'deliver']
    named = [name for g in stage.legs for name in g.done]
    from obj_retarget.video_task.session import DEPS
    assert set(named) - {'hand_tracks'} == set(DEPS)                # every stage of a video session ends some leg
    assert legs.current(stage, dict(leg='hands')).title and legs.current(stage, {}) is None
    assert legs.following(stage, stage.legs[0]).id == 'object' and legs.last(stage, stage.legs[-1])
    for g in stage.legs:                                            # each leg has its words
        assert (legs.HERE / f'video.{g.id}.md').is_file()
    with pytest.raises(ValueError, match='legs'):
        table((Stage('a', legs=(Leg('x', 'x'),)),))                 # a computation has no sessions to cut


def video_run(tmp_path, stages=None, revision=1):
    root = tmp_path / 'batch'
    session = root / 'videos' / 'v1' / ('' if revision == 1 else f'r{revision}') / 'video_task'
    session.mkdir(parents=True, exist_ok=True)
    (root / 'batch.json').write_text(json.dumps(dict(videos=dict(v1=dict(revision=revision)))))
    if stages is not None:
        (session / 'session.json').write_text(json.dumps(dict(stages={k: dict(status=v) for k, v in stages.items()})))
    return SimpleNamespace(root=root, stages=table(MAIN_PREP), settings={}), session


def test_a_videos_leg_is_done_when_its_stages_are_registered_and_current(tmp_path):
    run, session = video_run(tmp_path)
    stage = run.stages['video']
    by = {g.id: g for g in stage.legs}
    assert 'init' in legs.gaps(run, 'video', 'v1', by['understand'])[0]            # no session yet
    run, session = video_run(tmp_path, dict(semantics='complete', baseline='complete', active='complete', references='stale'))
    found = legs.gaps(run, 'video', 'v1', by['understand'])
    assert len(found) == 2 and 'references 已失效' in found[0] and 'anyhand 还没有登记' in found[1]
    run, session = video_run(tmp_path, {k: 'complete' for k in by['understand'].done})
    assert legs.gaps(run, 'video', 'v1', by['understand']) == []
    assert legs.gaps(run, 'video', 'v1', by['object']) == ['object 还没有登记']
    # the hands leg ends when a whole-body fit that follows a chosen hand sequence has been asked for
    assert 'hand_tracks' in legs.gaps(run, 'video', 'v1', by['hands'])[0]
    tracks = tmp_path / 'hands_v002'
    tracks.mkdir()
    job = session.parent / 'jobs' / 'humanfit_v001'                # just started in the background: no operation folder yet
    job.mkdir(parents=True)
    asked = json.dumps(dict(op='humanfit', options=dict(hand_tracks=str(tracks))))
    (job / 'command.json').write_text(json.dumps(dict(argv=['python', '-B', '-m', 'obj_retarget.video_task', 'step', str(session), '--json', asked])))
    assert legs.gaps(run, 'video', 'v1', by['hands']) == []
    (job / 'command.json').write_text(json.dumps(dict(argv=['python', '-m', 'obj_retarget.video_task', 'step', str(session), '--json', '{}'])))
    assert legs.gaps(run, 'video', 'v1', by['hands'])              # another job says nothing about the hands
    request = tmp_path / 'humanfit_request.json'                   # ... or the request in a file
    request.write_text(json.dumps(dict(actions=[dict(op='humanfit', options=dict(hand_tracks=str(tracks)))])))
    (job / 'command.json').write_text(json.dumps(dict(argv=['python', '-m', 'obj_retarget.video_task', 'step', str(session), str(request)])))
    assert legs.gaps(run, 'video', 'v1', by['hands']) == []
    (job / 'command.json').unlink()
    op = session / 'operations' / 'humanfit_v001'
    op.mkdir(parents=True)
    (op / 'request.json').write_text(json.dumps(dict(op='humanfit', options=dict(hand_tracks=str(tracks)))))
    assert legs.gaps(run, 'video', 'v1', by['hands']) == []
    (op / 'request.json').unlink()
    (session / 'step_settings.json').write_text(json.dumps(dict(hand_tracks=str(tracks))))
    assert legs.gaps(run, 'video', 'v1', by['hands']) == []
    assert legs.notes(run, 'video', 'v1') == session.parent / 'notes.md'
    run2, session2 = video_run(tmp_path / 'again', {}, revision=2)                 # a redone handoff: the newer folder
    assert legs.notes(run2, 'video', 'v1') == session2.parent / 'notes.md' and session2.parent.name == 'r2'


def test_a_legs_prompt_names_its_scope_the_notes_and_how_it_ends(tmp_path):
    run, session = video_run(tmp_path, {})
    (run.root / 'prompts').mkdir()
    (run.root / 'prompts' / 'v1.md').write_text('# video v1 prompt\n')
    run.state = {}
    attempt = tmp_path / 'attempt'
    attempt.mkdir()
    stage = run.stages['video']
    first = prompts.render(run, stage, 'v1', dict(dir=str(attempt), leg='understand'))
    text = first.read_text()
    assert first.name == 'prompt.understand.md' and text.startswith('# video v1 prompt')
    assert '第 1/5 段' in text and str(session.parent / 'notes.md') in text and '只做上面"本会话的范围"那一段' in text
    assert '"delivery": "S/deliveries' not in text                 # an earlier leg does not deliver
    assert f'约 {legs.BUDGET // 1000}K tokens' in text
    final = prompts.render(run, stage, 'v1', dict(dir=str(attempt), leg='deliver')).read_text()
    assert '第 5/5 段' in final and '"delivery": "S/deliveries' in final and str(attempt / 'outputs.json') in final
    whole = prompts.render(run, stage, 'v1', dict(dir=str(attempt)))               # an attempt from before legs
    assert whole.name == 'prompt.md' and '本会话的范围' not in whole.read_text() and '"delivery"' in whole.read_text()
    blocked = '受阻是合法的结束（在哪一段都可以）'
    assert blocked in text and blocked in final


@pytest.fixture
def chain(tmp_path, monkeypatch):
    """One video and one model stage of three legs; the model is a fake whose sessions write Claude Code logs of a
    scripted context size, the legs' products and the stage's check are scripted too."""
    root = tmp_path / 'batch'
    (root / 'pipeline').mkdir(parents=True)
    (root / 'batch.json').write_text(json.dumps(dict(videos={'v1': {}}, gpus=['0'])))
    (root / 'pipeline' / 'pipeline.json').write_text(json.dumps(dict(schema='pipeline/v1', context=dict(legs=True))))
    stages = (Stage('count', 'count'),
              Stage('work', 'work', scope='video', needs=('count',), run='agent', tier='TV', summary=False,
                    legs=(Leg('a', 'first', done=('one',)), Leg('b', 'second', done=('two',)), Leg('c', 'third', done=('three',)))))
    script = dict(launched=[], lacking={}, turns={}, context=[], jobs=[], missing=0, outputs=False)

    def launch(tier, folder, message, cwd, thread=None, **kw):
        import re
        n = len(script['launched']) + 1
        script['launched'].append(dict(thread=thread, message=message, env=kw.get('env')))
        leg = re.search(r'prompt\.(\w+)\.md', message).group(1)       # every message names the leg's prompt
        script['turns'][leg] = script['turns'].get(leg, 0) + 1
        log = Path(folder) / 'agent' / f'events_{n}.jsonl'
        claude_log(log, context=script['context'].pop(0) if script['context'] else 30_000, session=thread or f's{n}')
        (log.parent / f'launch_{n}.json').write_text(json.dumps(dict(backend='claude', told=message[:400])))    # as agents.launch does
        if script['outputs']:
            (Path(folder) / 'outputs.json').write_text('{}')
        return dict(tier=tier, backend='claude', model='m', effort='max', pid=2 ** 22 + 1, events=str(log), started=0,
                    thread=thread, round=n), None

    def gaps(run, item, leg):       # a leg's product exists once its sessions have had lacking[leg] + 1 turns
        there = script['turns'].get(leg.id, 0) > script['lacking'].get(leg.id, 0)
        return [] if there else [f'{name} 还没有登记' for name in leg.done]

    def check(run, stage, item, attempt):
        if stage.id != 'work':
            return []
        left, script['missing'] = script['missing'], max(script['missing'] - 1, 0)
        return ['A/outputs.json 缺'] * bool(left)

    def compute(self, sid, item, attempt, step=None):
        Path(attempt['dir'], 'exit.json').write_text(json.dumps(dict(code=0)))
        attempt['compute'] = dict(pid=2 ** 22 + 2)

    def render(run, stage, item, attempt):
        return Path(attempt['dir']) / f"prompt.{attempt.get('leg', 'whole')}.md"

    monkeypatch.setattr(agents, 'launch', launch)
    monkeypatch.setitem(legs.GAPS, 'work', gaps)
    monkeypatch.setattr(legs, 'notes', lambda run, sid, item: root / 'videos' / item / 'notes.md')
    monkeypatch.setattr(accept, 'problems', check)
    monkeypatch.setattr(orchestrator.Run, 'compute', compute)
    monkeypatch.setattr(orchestrator.Run, 'issue', lambda self, text: None)
    monkeypatch.setattr(orchestrator.Run, 'jobs_at_work', lambda self, sid, item, attempt: list(script['jobs']))
    monkeypatch.setattr(prompts, 'render', render)
    monkeypatch.setattr(prompts, 'backend_rules', lambda prompt, backend: None)

    def run(steps=40, until=None):
        r = orchestrator.Run(root, stages)
        for _ in range(steps):
            r.step()
            if until and until(r):
                return r, None
            finished, failed = r.done()
            if finished:
                return r, failed
        if until:
            raise AssertionError('never got there')
        raise AssertionError('did not finish')
    return run, script, root


def test_each_leg_runs_in_a_session_of_its_own_and_the_last_ends_on_the_stages_check(chain):
    run, script, root = chain
    script['lacking'] = dict(a=1)          # the first leg's first turn ends before its product: told, same session
    script['missing'] = 1                  # the last leg's first turn leaves the stage's check a gap: told, same session
    r, failed = run()
    assert failed == [] and r.accepted('work')
    sessions = [(row['thread'], row['message'].split('\n')[0]) for row in script['launched']]
    assert [t for t, _ in sessions] == [None, 's1', None, None, 's4']          # a, a again, b, c, c again
    assert '「first」这一段还没做完' in script['launched'][1]['message'] and 'one 还没有登记' in script['launched'][1]['message']
    assert sessions[2][1].endswith('prompt.b.md，严格按其中的要求执行') and sessions[3][1].endswith('prompt.c.md，严格按其中的要求执行')
    assert '这一阶段的验收还没通过' in script['launched'][4]['message']
    attempt = r.state['stages']['work']['items']['v1']['attempts'][-1]
    assert [row['leg'] for row in attempt['legs']] == ['a', 'b', 'c'] and all(row['sessions'] == 1 for row in attempt['legs'])
    assert 'finished' in attempt['legs'][0] and attempt['agent']['rounds'] == 1      # rounds count per leg
    assert json.loads((Path(attempt['dir']) / 'legs' / 'a.json').read_text())['missing'] == []
    assert all(row['env'] == {orchestrator.ATTEMPT: attempt['dir']} for row in script['launched'])


def test_a_session_over_its_budget_hands_its_leg_to_a_new_session_without_a_check_round(chain):
    run, script, root = chain
    script['lacking'] = dict(a=3)                                  # three turns before the first leg's product
    script['context'] = [legs.BUDGET + 5_000, legs.BUDGET + 9_000, 40_000]
    r, failed = run()
    assert failed == [] and r.accepted('work')
    first = script['launched'][:4]
    assert [row['thread'] for row in first] == [None, None, None, 's3']     # two hand-overs, then a turn in the session
    assert '上一个会话的上下文到了预算' in first[1]['message'] and 'notes.md' in first[1]['message']
    assert 'one 还没有登记' in first[1]['message'] and first[1]['message'].startswith('读取 ')
    attempt = r.state['stages']['work']['items']['v1']['attempts'][-1]
    assert attempt['legs'][0]['sessions'] == 3
    # the same gaps three turns in a row would fail a task that claimed to be done (MAX_ROUNDS); hand-overs are not rounds
    assert orchestrator.MAX_ROUNDS == 3


def test_a_session_over_its_budget_is_handed_on_while_its_jobs_still_run(chain, tmp_path):
    """The session ended for its budget, not to wait: the new one starts at once and is told the jobs that still run.
    A turn within the budget that ends on running jobs waits for them, as before."""
    run, script, root = chain
    script['lacking'] = dict(a=2)
    script['context'] = [legs.BUDGET + 5_000, 40_000]
    script['jobs'] = [tmp_path / 'jobs' / 'solve_v001']
    attempt = lambda r: (r.state['stages'].get('work', {}).get('items', {}).get('v1', {}).get('attempts') or [{}])[-1]
    r, _ = run(until=lambda r: attempt(r).get('parked'))
    assert [row['thread'] for row in script['launched']] == [None, None]         # the second session did not wait
    second = script['launched'][1]['message']
    assert '上一个会话的上下文到了预算' in second and '这些后台作业还在跑：solve_v001' in second and '不要重新提交' in second
    assert attempt(r)['legs'][0]['sessions'] == 2 and attempt(r)['parked']['jobs'] == [str(script['jobs'][0])]
    script['jobs'] = []                                            # its own turn (within budget) ended on the job: woken
    r, failed = run()
    assert failed == [] and script['launched'][2]['thread'] == 's2' and '后台作业已经结束' in script['launched'][2]['message']


def test_a_leg_that_fills_session_after_session_fails(chain, monkeypatch):
    run, script, root = chain
    monkeypatch.setattr(orchestrator, 'MAX_SESSIONS', 3)
    script['lacking'] = dict(a=99)
    script['context'] = [legs.BUDGET + 1] * 20
    r, failed = run()
    assert failed == ['work/v1'] and len(script['launched']) == 3
    assert any('filled 3 sessions' in w for w in r.state['warnings'])


def test_the_next_leg_starts_when_the_jobs_the_finished_one_left_have_ended(chain, tmp_path):
    run, script, root = chain
    job = tmp_path / 'jobs' / 'solve_v001'
    job.mkdir(parents=True)
    (job / 'status.json').write_text(json.dumps(dict(state='done', exit_code=0, seconds=12.5)))
    (job / 'log.txt').write_text('{"run": "/x/run"}\n')
    script['jobs'] = [job]
    r, _ = run(until=lambda r: (r.state['stages'].get('work', {}).get('items', {}).get('v1', {}).get('attempts') or [{}])[-1].get('parked'))
    assert len(script['launched']) == 1                             # leg a is done; its job still runs: nothing starts
    script['jobs'] = []
    r, failed = run()
    assert failed == [] and [row['thread'] for row in script['launched']] == [None, None, None]
    second = script['launched'][1]['message']
    assert '上一个会话结束时还在跑的后台作业已经结束' in second and '"job": "solve_v001"' in second and '"state": "done"' in second


def test_a_task_that_writes_its_outputs_early_is_checked_as_a_whole(chain):
    run, script, root = chain
    script['outputs'] = True               # blocked (or delivered) in its first leg: the stage's check, not the leg's
    script['lacking'] = dict(a=5)
    r, failed = run()
    assert failed == [] and r.accepted('work') and len(script['launched']) == 1


@pytest.mark.parametrize('context', [None, dict(legs=False)])
def test_a_task_runs_as_one_session_unless_the_batch_asks_for_legs(chain, context):
    run, script, root = chain
    (root / 'pipeline' / 'pipeline.json').write_text(json.dumps(dict(schema='pipeline/v1', **({'context': context} if context else {}))))
    r, failed = run()
    assert failed == [] and len(script['launched']) == 1 and script['launched'][0]['message'].endswith('prompt.whole.md，严格按其中的要求执行')


def test_a_running_session_is_told_once_it_is_over_budget_and_ended_past_the_stop(tmp_path, monkeypatch):
    stage = Stage('work', 'work', scope='video', run='agent', tier='TV', legs=(Leg('a', 'first'), Leg('b', 'second')))
    notes = tmp_path / 'notes.md'
    monkeypatch.setattr(legs, 'notes', lambda run, sid, item: notes)
    run = SimpleNamespace(stages=dict(work=stage), settings=dict(context=dict(budget=100_000, stop=250_000)))
    folder = tmp_path / 'attempt'
    folder.mkdir()
    log = claude_log(folder / 'agent' / 'events_1.jsonl', context=60_000, done=False)
    attempt = dict(dir=str(folder), leg='a', agent=dict(events=log, backend='claude'))
    env = {legs.ATTEMPT: str(folder)}
    assert legs.watch(run, 'work', 'v1', attempt, now=1000.) is None and legs.notice(now=1000., environ=env) is None
    claude_log(log, context=130_000, done=False)
    assert legs.watch(run, 'work', 'v1', attempt, now=1010.) is None       # looked at a minute ago: not yet again
    assert not (folder / 'context.json').exists()
    assert legs.watch(run, 'work', 'v1', attempt, now=1100.) is None and attempt['agent']['context'] == 130_000
    told = legs.notice(now=1100., environ=env)
    assert told and '130K' in told and str(notes) in told and '结束本轮' in told
    assert legs.notice(now=1200., environ=env) is None                     # not on every command
    assert legs.notice(now=1100. + legs.TELL_EVERY, environ=env)           # again while it goes on
    assert legs.notice(now=5000., environ={}) is None                      # a command outside a pipeline task
    claude_log(log, context=260_000, done=False)
    assert legs.watch(run, 'work', 'v1', attempt, now=1200.) == 'stop'
    legs.clear(attempt)                                                    # a new session starts within its budget
    assert legs.notice(now=9000., environ=env) is None
    single = dict(attempt, leg=None, agent=dict(events=log, backend='claude'))
    claude_log(log, context=legs.ADVISE - 1, done=False)
    assert legs.watch(run, 'work', 'v1', single, now=9999.) is None        # one session: never cut,
    assert legs.notice(now=9999., environ=env) is None                     # and nothing to say while it is small
    claude_log(log, context=legs.ADVISE + 60_000, done=False)
    single['agent']['context_checked'] = 0
    assert legs.watch(run, 'work', 'v1', single, now=10100.) is None
    told = legs.notice(now=10100., environ=env)                            # past ADVISE it is told its size and what to hand over
    assert told and '260K' in told and 'docs/LOOK.md' in told and '结束本轮' not in told
    assert legs.notice(now=10200., environ=env) is None and legs.notice(now=10100. + legs.TELL_EVERY, environ=env)
    codex = dict(dir=str(folder), leg='a', agent=dict(events=log, backend='codex'))
    assert legs.watch(run, 'work', 'v1', codex, now=9999.) is None and not legs.over(run, codex)


def test_a_turn_past_the_stop_is_ended_and_its_leg_goes_on_in_a_new_session(chain, monkeypatch):
    run, script, root = chain
    r = orchestrator.Run(root, (Stage('work', 'work', scope='video', run='agent', tier='TV', summary=False,
                                      legs=(Leg('a', 'first', done=('one',)), Leg('b', 'second', done=('two',)))),))
    halted, state = [], dict(status='running')
    monkeypatch.setattr(agents, 'poll', lambda task, proc=None: state['status'])
    monkeypatch.setattr(orchestrator.Run, 'halt', lambda self, task, name, gentle=True: halted.append(name))
    script['context'] = [legs.STOP + 1, 20_000]
    script['lacking'] = dict(a=1)
    r.step()                                                     # leg a starts; its session is already past the stop
    r.step()
    attempt = r.state['stages']['work']['items']['v1']['attempts'][-1]
    assert halted == ['work/v1 (over its context stop)'] and attempt['agent']['cut']
    r.step()                                                     # asked again until its processes are gone
    assert len(halted) == 2 and len(script['launched']) == 1
    state['status'] = 'failed'                                   # the turn ended without a result: no interface error
    r.step()
    assert len(script['launched']) == 2 and script['launched'][1]['thread'] is None
    assert '上一个会话的上下文到了预算' in script['launched'][1]['message']
    assert 'cut' not in r.state['stages']['work']['items']['v1']['attempts'][-1]['agent']


def test_the_command_wrappers_carry_the_notice_on_stderr(tmp_path, monkeypatch, capsys):
    from obj_retarget.batch.__main__ import budget_notice
    folder = tmp_path / 'attempt'
    folder.mkdir()
    (folder / 'context.json').write_text(json.dumps(dict(over=True, tokens=210_000, budget=200_000, notes='/v/notes.md')))
    monkeypatch.setenv(legs.ATTEMPT, str(folder))
    budget_notice()
    said = capsys.readouterr()
    assert said.out == '' and '上下文已经到预算' in said.err and '/v/notes.md' in said.err
    budget_notice()                                                 # the next command: nothing again so soon
    assert capsys.readouterr().err == ''
    monkeypatch.delenv(legs.ATTEMPT)
    budget_notice()
    assert capsys.readouterr().err == ''
    # the caller merged stderr into the pipe it parses (2>&1 | ...): no line of its own; a command that prints one
    # JSON value carries the text inside it, any other says nothing and leaves the telling to the next command
    import obj_retarget.batch.__main__ as cli
    monkeypatch.setenv(legs.ATTEMPT, str(folder))
    (folder / 'context_told').unlink()
    monkeypatch.setattr(cli, 'one_stream', lambda: True)
    assert budget_notice() is None and capsys.readouterr().err == '' and not (folder / 'context_told').exists()
    inside = budget_notice(structured=True)
    assert inside and '上下文已经到预算' in inside and capsys.readouterr().err == ''
    assert budget_notice(structured=True) is None                   # told: not again so soon


def test_pipeline_check_answers_for_the_leg_a_task_is_on(tmp_path):
    from obj_retarget.pipeline.__main__ import check, status
    run, session = video_run(tmp_path, dict(semantics='complete', baseline='complete', active='complete',
                                            references='complete', anyhand='complete'))
    root = run.root
    (root / 'pipeline').mkdir()
    (root / 'pipeline' / 'pipeline.json').write_text(json.dumps(dict(schema='pipeline/v1')))
    attempt = root / 'pipeline' / 'stages' / 'video' / 'v1' / '1'
    attempt.mkdir(parents=True)
    row = dict(n=1, dir=str(attempt), started=time.time(), leg='understand', legs=[dict(leg='understand', started=0, sessions=2)])
    state = dict(schema='pipeline-state/v1', batch=str(root), warnings=[],
                 stages=dict(video=dict(items=dict(v1=dict(status='running', attempts=[row])), started=time.time())))
    (root / 'pipeline' / 'state.json').write_text(json.dumps(state))
    answer = check(root, 'video', 'v1')
    assert answer['leg'] == 'understand' and answer['ok'] and '结束本轮' in answer['then']
    row['leg'] = 'object'
    (root / 'pipeline' / 'state.json').write_text(json.dumps(state))
    answer = check(root, 'video', 'v1')
    assert answer['leg'] == 'object' and answer['missing'] == ['object 还没有登记']
    shown = next(r for r in status(root)['stages'] if r['stage'] == 'video')
    assert shown['legs'] == dict(v1='object (session 2)')
    row['leg'] = 'deliver'                                          # the last leg: the stage's own acceptance
    (root / 'pipeline' / 'state.json').write_text(json.dumps(state))
    answer = check(root, 'video', 'v1')
    assert 'leg' not in answer and answer['missing'] == ['A/outputs.json 缺']


def request(i, read, written, at, parent=None, short=0):
    usage = dict(input_tokens=2, cache_read_input_tokens=read, cache_creation_input_tokens=written,
                 cache_creation=dict(ephemeral_5m_input_tokens=short, ephemeral_1h_input_tokens=written - short))
    stamp = time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(1_800_000_000 + at)) + '.000Z'
    return dict(type='assistant', message=dict(id=f'm{i}', usage=usage, content=[]), parent_tool_use_id=parent, timestamp=stamp)


def test_a_sessions_profile_counts_its_context_and_the_cache_it_wrote_twice(tmp_path):
    from obj_retarget.pipeline.sessions import RATIO, listing, profile
    image = dict(type='user', message=dict(content=[dict(type='tool_result', content=[dict(type='image', source=dict(data='AAAA'))])]),
                 parent_tool_use_id=None, tool_use_result=dict(type='image'))
    rows = [request(1, 0, 20_000, 0), image,
            request(2, 20_000, 80_000, 10), request(2, 20_000, 80_000, 11),       # one message, two content blocks
            request(3, 100_000, 100_000, 20),
            request(9, 5_000, 0, 25, parent='toolu_1'),                           # a subagent's request: not the context
            request(4, 10_000, 150_000, 30),            # the client edited the history: 160K left, all but 10K rewritten
            request(5, 160_000, 5_000, 40),
            request(6, 0, 165_000, 40 + 4000),          # after more than the cache's hour: written again
            dict(type='result', subtype='success', is_error=False, session_id='s', duration_ms=1,
                 model_usage_since_last_result={'claude-x': dict(inputTokens=14, cacheReadInputTokens=295_000, outputTokens=10_000,
                     cacheCreationInputTokens=520_000, cacheCreationEphemeral5mInputTokens=0, thinkingTokens=6_000, costUSD=11.0)})]
    log = tmp_path / 'pipeline' / 'stages' / 'video' / 'v1' / '1' / 'agent' / 'events_1.jsonl'
    log.parent.mkdir(parents=True)
    log.write_text('\n'.join(json.dumps(r, separators=(',', ':')) for r in rows) + '\n')
    p = profile(log, 'claude', budget=150_000)
    assert (p['requests'], p['subagent_requests'], p['images']) == (6, 1, 1)
    assert p['peak_context'] == 200_002 and p['mean_context'] == round((20_002 + 100_002 + 200_002 + 160_002 + 165_002 + 165_002) / 6)
    assert p['rewrites'] == 2 and p['rewritten_tokens'] == 315_000 and p['cost_usd'] == 11.0
    assert p['flags'] == ['over its context budget', '2 cache rewrites (cache expired x1, history edited x1)']
    units = 14 + 295_000 * RATIO['cache_read'] + 520_000 * RATIO['write_1h'] + 10_000 * RATIO['output']
    assert p['cost']['rewrites'] == round(315_000 * RATIO['write_1h'] * 11.0 / units, 2)          # priced by the log's own total
    assert abs(sum(p['cost'][k] for k in ('read', 'write', 'output', 'input')) - 11.0) < .02
    assert profile(log, 'codex') is None and profile(tmp_path / 'none.jsonl') is None
    (log.parent / 'launch_1.json').write_text(json.dumps(dict(backend='claude', told='读取 /b/pipeline/stages/video/v1/1/prompt.object.md，严格按其中的要求执行')))
    listed = listing(tmp_path / 'pipeline', budget=150_000)
    assert len(listed) == 1 and listed[0]['leg'] == 'object' and (listed[0]['stage'], listed[0]['item'], listed[0]['process']) == ('video', 'v1', 1)


def test_launch_records_what_a_process_was_told(tmp_path, monkeypatch):
    monkeypatch.setattr(agents.subprocess, 'Popen', lambda *a, **k: SimpleNamespace(pid=4242))
    run, _ = agents.launch('TV', tmp_path, '读取 /x/prompt.hands.md，严格按其中的要求执行', tmp_path,
                           config=dict(backend='claude', model='m', effort='high'))
    saved = json.loads((tmp_path / 'agent' / 'launch_1.json').read_text())
    assert saved['told'].startswith('读取 /x/prompt.hands.md') and saved['backend'] == 'claude' and run['pid'] == 4242


def test_a_leg_may_run_on_a_model_of_its_own(chain, tmp_path):
    run, script, root = chain
    claude = dict(backend='claude', model='big', effort='max')
    settings = dict(schema='pipeline/v1', tiers=dict(TV=claude), stage_agents={'work.b': dict(effort='high'), 'work.c': dict(model='small', effort='medium')})
    (root / 'pipeline' / 'pipeline.json').write_text(json.dumps(settings))
    r = orchestrator.Run(root, (Stage('work', 'work', scope='video', run='agent', tier='TV', summary=False,
                                      legs=(Leg('a', 'first'), Leg('b', 'second'), Leg('c', 'third'))),))
    r.check_models()
    assert r.agent_model('work', 'agent', 'TV', leg='a') == claude
    assert r.agent_model('work', 'agent', 'TV', leg='b') == dict(claude, effort='high')
    assert r.agent_model('work', 'agent', 'TV', leg='c') == dict(backend='claude', model='small', effort='medium')
    assert r.agent_model('work', 'audit', 'T3', leg='c') is None                  # an audit follows its tier
    settings['stage_agents']['work.z'] = dict(effort='low')
    (root / 'pipeline' / 'pipeline.json').write_text(json.dumps(settings))
    with pytest.raises(ValueError, match='no such stage or leg'):
        orchestrator.Run(root, r.stages.values()).check_models()


def test_a_task_taken_up_again_starts_at_the_first_leg_not_done(chain):
    run, script, root = chain
    done = {'a', 'b'}                                              # an earlier attempt got through two legs
    import obj_retarget.pipeline.legs as L
    L.GAPS['work'] = lambda r, item, leg: [] if leg.id in done else ['缺']
    script['lacking'] = {}
    r = orchestrator.Run(root, (Stage('work', 'work', scope='video', run='agent', tier='TV', summary=False,
                                      legs=(Leg('a', 'first', done=('one',)), Leg('b', 'second', done=('two',)),
                                            Leg('c', 'third', done=('three',)), Leg('d', 'fourth'))),))
    r.step()
    attempt = r.state['stages']['work']['items']['v1']['attempts'][-1]
    assert attempt['leg'] == 'c' and script['launched'][0]['message'].endswith('prompt.c.md，严格按其中的要求执行')
    done.update('cd')                                              # everything there: the last leg, the stage's check
    r2 = orchestrator.Run(root, r.stages.values())
    assert L.first_open(r2, 'work', 'v1').id == 'd' and L.first_open(r2, 'work', 'v1', after=r2.stages['work'].legs[0]).id == 'd'


def test_a_finished_run_lists_the_sessions_that_went_over_budget(chain):
    run, script, root = chain
    script['context'] = [legs.BUDGET + 50_000]                      # the first leg's one session ends far over budget
    r, failed = run()
    assert failed == []
    flagged = r.flagged_sessions()
    assert len(flagged) == 1 and flagged[0].startswith('work/v1/') and 'over its context budget' in flagged[0]
    r.settings = dict(context=dict(budget=0, stop=0))               # no budget: nothing to be over
    assert r.flagged_sessions() == []


def test_a_videos_computations_are_counted_by_kind_with_what_ran_again(tmp_path):
    from obj_retarget.pipeline.sessions import compute
    video = tmp_path / 'videos' / 'v1'
    def operation(name, op, seconds, at):
        folder = video / 'video_task' / 'operations' / name
        folder.mkdir(parents=True)
        (folder / 'request.json').write_text(json.dumps(dict(op=op)))
        if seconds is not None:
            (folder / 'result.json').write_text(json.dumps(dict(seconds=seconds)))
        import os
        os.utime(folder / 'request.json', (at, at))
    def job(name, argv, seconds, state='done', created=0):
        folder = video / 'jobs' / name
        folder.mkdir(parents=True)
        (folder / 'command.json').write_text(json.dumps(dict(argv=argv)))
        (folder / 'status.json').write_text(json.dumps(dict(state=state, created=created, started=1000, ended=1000 + seconds)))
    operation('solve_a', 'object_solve', 1500, 10)
    operation('solve_b', 'object_solve', 600, 20)
    operation('body', 'humanfit_body', 1620, 30)
    operation('crashed', 'humanfit_repair', None, 40)               # no result: its job's failure counts it
    job('step_1', ['python', '-B', '-m', 'obj_retarget.video_task', 'step', '/s', '--json', '{}'], 2100)      # the operations' own job
    job('repair', ['python', '-B', '-m', 'obj_retarget.video_task', 'step', '/s', '--json', '{"op":"humanfit_repair"}'], 3000, state='failed')
    job('hs_1', ['python', '-B', '-m', 'obj_retarget.humanfit.handseq', 'solve', '/b', '/l', '/o'], 720, created=1)
    job('hs_2', ['python', '-B', '-m', 'obj_retarget.humanfit.handseq', 'solve', '/b', '/l', '/o2'], 780, created=2)
    job('hs_check', ['python', '-B', '-m', 'obj_retarget.humanfit.handseq', 'check', '/b', '/l', '/o2'], 60, created=3)
    got = compute(video)
    assert got['kinds']['object_solve'] == dict(runs=2, minutes=35.0, repeated_minutes=10.0)
    assert got['kinds']['handseq solve'] == dict(runs=2, minutes=25.0, repeated_minutes=13.0)
    assert got['kinds']['humanfit_body']['repeated_minutes'] == 0 and 'video_task' not in ' '.join(got['kinds'])
    assert (got['minutes'], got['repeated_minutes'], got['failed_minutes']) == (88.0, 23.0, 50.0)
    assert list(got['kinds'])[0] == 'object_solve'                  # the largest first
    assert compute(tmp_path / 'videos' / 'none') == dict(minutes=0, repeated_minutes=0, failed_minutes=0.0, kinds={})


def test_a_compaction_is_counted_apart_from_a_rewrite_and_what_filled_the_context_is_reported(tmp_path):
    from obj_retarget.pipeline.sessions import LATE_CONTEXT, profile
    def said(n, text, thinking=0, call=None, parent=None):
        blocks = ([dict(type='thinking', thinking='')] if thinking else []) + [dict(type='text', text=text)] + \
                 ([dict(type='tool_use', id=f't{n}', name=call[0], input=call[1])] if call else [])
        return dict(type='assistant', message=dict(id=f'm{n}', content=blocks), parent_tool_use_id=parent)
    def looked(count, parent=None):
        return dict(type='user', parent_tool_use_id=parent, message=dict(content=[dict(type='tool_result', content=[
            dict(type='image', source=dict(data='AAAA')) for _ in range(count)])]))
    rows = [request(1, 0, 30_000, 0), dict(type='system', subtype='thinking_tokens', estimated_tokens_delta=400),
            said(1, 'x' * 360, thinking=1, call=('Agent', dict(prompt='look at the boards'))),
            request(7, 17_000, 3_000, 5, parent='t1'), looked(3, parent='t1'),           # a viewer opens three boards
            request(2, 30_000, LATE_CONTEXT + 60_000, 10), looked(2),                    # the main thread, late, two more
            dict(type='user', parent_tool_use_id=None, message=dict(content=[dict(type='tool_result', content='y' * 3600)])),
            dict(type='system', subtype='compact_boundary', compact_metadata=dict(trigger='auto', pre_tokens=290_000, post_tokens=21_000)),
            request(3, 12_000, 40_000, 20),              # after the summary: 52K, most of it written, and that is not a rewrite
            request(4, 52_000, 2_000, 30),
            dict(type='result', subtype='success', is_error=False, session_id='s', duration_ms=1,
                 model_usage_since_last_result={'claude-x': dict(inputTokens=10, cacheReadInputTokens=111_000, outputTokens=2_000,
                     cacheCreationInputTokens=335_000, cacheCreationEphemeral5mInputTokens=3_000, thinkingTokens=400, costUSD=3.0)})]
    log = tmp_path / 'events_1.jsonl'
    log.write_text('\n'.join(json.dumps(r, separators=(',', ':')) for r in rows) + '\n')
    p = profile(log, 'claude')
    assert p['requests'] == 4 and p['compactions'] == 1 and p['compacted_from'] == [290_000] and p['compacted_to'] == [52_002]
    assert p['rewrites'] == 0 and p['flags'] == []
    assert (p['images'], p['late_images'], p['subagents'], p['subagent_images'], p['subagent_requests']) == (2, 2, 1, 3, 1)
    assert p['content']['thinking'] == 400 and p['content']['text'] == 150 and p['content']['results'] == 1500
    assert p['content']['images'] > 0 and p['content']['calls'] > 20 and p['subagent_input_usd'] > 0
    assert profile(log, 'claude', compact_at=300_000)['flags'] == []          # compacted where it was to be
    late = profile(log, 'claude', compact_at=200_000)['flags']                # 290K reached on a 200K setting: it did not take
    assert len(late) == 1 and 'compact it at 200K' in late[0]


def test_a_one_session_task_is_compacted_by_its_client_at_the_stages_size(chain, monkeypatch):
    run, script, root = chain
    stage = Stage('work', 'work', scope='video', run='agent', tier='TV', compact=300_000)
    plain = Stage('plain', 'plain', run='agent', tier='T2')
    assert legs.compact_at({}, stage) == 300_000 and legs.compact_at({}, plain) is None
    assert legs.compact_at(dict(context=dict(compact_at=400_000)), stage) == 400_000
    assert legs.compact_at(dict(context=dict(compact_at=400_000)), plain) is None       # a number: for the stages that have one
    assert legs.compact_at(dict(context=dict(compact_at=dict(plain=250_000))), plain) == 250_000
    assert legs.compact_at(dict(context=dict(compact_at=dict(plain=250_000))), stage) == 300_000
    assert legs.compact_at(dict(context=dict(compact_at=0)), stage) is None and legs.compact_at(dict(context=dict(compact_at=None)), stage) is None
    with pytest.raises(ValueError, match='outside'):
        legs.compact_at(dict(context=dict(compact_at=50_000)), stage)
    (root / 'pipeline' / 'pipeline.json').write_text(json.dumps(dict(schema='pipeline/v1')))
    r = orchestrator.Run(root, (Stage('work', 'work', scope='video', run='agent', tier='TV', summary=False, compact=300_000),))
    for _ in range(6):
        r.step()
    assert script['launched'] and script['launched'][0]['env'][legs.COMPACT_ENV] == '300000'
    assert script['launched'][0]['env'][legs.ATTEMPT]
    from obj_retarget.pipeline.spec import MAIN_PREP
    sized = {stage.id: stage.compact for stage in MAIN_PREP if stage.compact}
    assert sized == dict(video=400_000)                 # the long task; the short model stages keep the client's default
    monkeypatch.undo()
    monkeypatch.setattr(agents.subprocess, 'Popen', lambda *a, **k: SimpleNamespace(pid=4242))
    made, _ = agents.launch('TV', root / 'x', 'm', root, config=dict(backend='claude', model='m', effort='max'),
                            env={legs.COMPACT_ENV: '400000'})
    assert made['compact_at'] == 400_000 and json.loads((root / 'x' / 'agent' / 'launch_1.json').read_text())['compact_at'] == 400_000


def test_a_large_one_session_task_is_told_when_its_summary_comes(tmp_path, monkeypatch):
    stage = Stage('video', 'video', scope='video', run='agent', tier='TV', compact=300_000)
    monkeypatch.setattr(legs, 'notes', lambda run, sid, item: tmp_path / 'notes.md')
    run = SimpleNamespace(stages=dict(video=stage), settings={})
    folder = tmp_path / 'attempt'
    folder.mkdir()
    log = claude_log(folder / 'agent' / 'events_1.jsonl', context=legs.ADVISE + 30_000, done=False)
    attempt = dict(dir=str(folder), agent=dict(events=log, backend='claude'))
    assert legs.watch(run, 'video', 'v1', attempt, now=1000.) is None
    told = legs.notice(now=1000., environ={legs.ATTEMPT: str(folder)})
    assert '230K' in told and '300K' in told and str(tmp_path / 'notes.md') in told and 'docs/LOOK.md' in told
    claude_log(log, context=59_000, done=False)                    # its client compacted it
    attempt['agent']['context_checked'] = 0
    assert legs.watch(run, 'video', 'v1', attempt, now=3000.) is None
    assert legs.notice(now=3000., environ={legs.ATTEMPT: str(folder)}) is None
