"""Model task backends: Codex (`codex exec`) and Claude Code (`claude -p`) look the same to the orchestrator. Event
logs under agent_events/ are trimmed copies of recorded runs (free text and paths replaced)."""
import json
import os
import shutil
import stat
import time
from pathlib import Path

import pytest

from obj_retarget.batch.cost import analyze
from obj_retarget.pipeline import agents, prompts
from obj_retarget.pipeline.orchestrator import Run
from obj_retarget.pipeline.spec import MAIN_PREP, TIERS, table

LOGS = Path(__file__).parent / 'agent_events'
CLAUDE = {'backend': 'claude', 'model': 'claude-opus-5-5', 'effort': 'max'}
GONE = 2 ** 22 + 4321                                    # no such process: it has ended


def test_command_lines_of_both_backends():
    codex = agents.command('T1', '/repo', '/x/last.md', 'go')
    assert codex[:4] == ['codex', 'exec', '-m', TIERS['T1']['model']] and codex[codex.index('-C') + 1] == '/repo'
    assert '--dangerously-bypass-approvals-and-sandbox' in codex
    assert codex[codex.index('-o') + 1] == '/x/last.md' and codex[-1] == 'go'
    codex_resumed = agents.command('T1', '/repo', '/x/last.md', 'go', 't9')
    assert codex_resumed[-3:] == ['resume', 't9', 'go'] and '--dangerously-bypass-approvals-and-sandbox' in codex_resumed
    claude = agents.command('T1', '/repo', '/x/last.md', 'go', config=agents.model('T1', {'T1': CLAUDE}))
    assert claude == ['claude', '-p', 'go', '--model', 'claude-opus-5-5', '--effort', 'max', '--output-format', 'stream-json',
                      '--verbose', '--permission-mode', 'auto']
    resumed = agents.command('T1', '/repo', '/x/last.md', 'go', 'sid', tiers={'T1': CLAUDE})
    assert resumed[-2:] == ['--resume', 'sid'] and '-C' not in resumed and 'bypassPermissions' not in resumed
    agy_cfg = dict(backend='agy', model='gemini-4-neon-high', effort='high')
    agy_fresh = agents.command('T1', '/repo', '/x/last.md', 'go', config=agy_cfg, add_dirs=['/batch'])
    assert agy_fresh[1:5] == ['-p', 'go', '--model', 'gemini-4-neon-high'] and agy_fresh[-1] == '--new-project'
    assert '--dangerously-skip-permissions' in agy_fresh and '--add-dir' in agy_fresh and '--settings' not in agy_fresh
    agy_resumed = agents.command('T1', '/repo', '/x/last.md', 'go', 'conv-1', config=agy_cfg, add_dirs=['/batch'])
    assert agy_resumed[-2:] == ['--conversation', 'conv-1']


def test_backend_model_and_effort_stage_over_tier_over_default():
    assert agents.model('T2') == TIERS['T2'] and TIERS['T2']['backend'] == 'codex'
    tiers = {t: CLAUDE for t in ('T1', 'T2', 'T3', 'TV')}
    stages = {'mesh': {'backend': 'codex', 'model': 'gpt-6-astra', 'effort': 'xhigh'}, 'scene': {'effort': 'high'}}
    assert agents.model('T2', tiers, 'mesh', stages) == dict(backend='codex', model='gpt-6-astra', effort='xhigh')
    assert agents.model('T2', tiers, 'object', stages) == CLAUDE
    assert agents.model('T2', tiers, 'scene', stages) == dict(CLAUDE, effort='high')
    assert agents.model('T2', {'T2': {'model': 'gpt-x'}}) == dict(TIERS['T2'], model='gpt-x')    # a Codex model only
    with pytest.raises(ValueError):
        agents.model('T2', tiers, 'mesh', {'mesh': {'backend': 'codex'}})     # a model belongs to one backend
    with pytest.raises(ValueError):
        agents.model('T1', {'T1': dict(CLAUDE, backend='other')})


def test_claude_logs_completed_failed_and_what_one_process_spent():
    fresh, resumed = LOGS / 'claude_fresh.jsonl', LOGS / 'claude_resumed.jsonl'
    sid = 'df1f38c3-528d-4da8-86dc-ec44e6af333d'
    assert agents.outcome(fresh, 'claude') == (sid, 'completed', None)
    assert agents.outcome(resumed, 'claude') == (sid, 'completed', None)            # resumed under the same id
    limit = agents.outcome(LOGS / 'claude_usage_limit.jsonl', 'claude')            # is_error under subtype success
    assert limit[1] == 'failed' and 'limit' in limit[2]
    assert agents.outcome(LOGS / 'claude_stopped.jsonl', 'claude')[1:] == ('failed', 'error_during_execution')
    # total_cost_usd counts the session's earlier processes; a process spent what came since its session's last result
    assert agents.usage(fresh, 'claude')['cost_usd'] == pytest.approx(0.102087, abs=1e-6)
    assert agents.usage(resumed, 'claude')['cost_usd'] == pytest.approx(0.006935, abs=1e-6)
    assert agents.usage(LOGS / 'claude_usage_limit.jsonl', 'claude')['cost_usd'] == 0         # restored, not spent
    woken = agents.usage(LOGS / 'claude_woken.jsonl', 'claude')                    # two results, counted once
    assert woken['cost_usd'] == pytest.approx(47.7365518) and woken['input'] == 818 + 133614619 + 1770965
    one = agents.usage(fresh, 'claude')
    assert one['input'] == one['cache_read'] + one['cache_write'] + 2 and one['output'] == 119
    codex = LOGS / 'codex_completed.jsonl'
    assert agents.outcome(codex) == ('01a1b8cc-40f7-79c2-b904-353d3dc8eab0', 'completed', None)
    assert agents.usage(codex) == dict(input=6404453, cache_read=6289920, cache_write=0, output=25744, cost_usd=None,
                                       backend='codex')
    assert agents.usage(LOGS / 'missing.jsonl', 'claude') is None and agents.usage(LOGS / 'missing.jsonl') is None


class Live:
    """A process stub: running until ended."""
    def __init__(self, running=True):
        self.running = running

    def poll(self):
        return None if self.running else 0


def test_a_claude_process_finishes_when_it_exits_on_its_last_result(tmp_path):
    """A Claude process woken by its own background task goes on after a result: completed only once it has exited."""
    log = tmp_path / 'agent' / 'events_1.jsonl'
    log.parent.mkdir()
    shutil.copy(LOGS / 'claude_woken.jsonl', log)
    run = dict(backend='claude', pid=GONE, events=str(log))
    proc = Live()
    assert agents.poll(run, proc) == 'running' and run['thread'] == 'f5eea136-38a0-47ef-880b-706db32b2520'
    assert not (log.parent / 'last_message.md').exists()
    proc.running = False
    assert agents.poll(run, proc) == 'completed' and (log.parent / 'last_message.md').read_text() == '已交付。'
    assert run['usage']['cost_usd'] == pytest.approx(47.7365518)
    failed = dict(backend='claude', pid=GONE, events=str(LOGS / 'claude_usage_limit.jsonl'))
    assert agents.poll(failed) == 'failed' and 'limit' in failed['error'] and failed['thread']
    codex = dict(pid=GONE, events=str(LOGS / 'codex_completed.jsonl'))        # a run record from before backends
    assert agents.poll(codex, Live()) == 'completed' and codex['usage']['backend'] == 'codex'


def fake_claude(tmp_path, monkeypatch):
    """A `claude` on PATH that records its working directory, arguments and environment, then prints a recorded log
    (the fresh one, or the resumed one when given --resume)."""
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    script = bin_dir / 'claude'
    script.write_text('#!/bin/bash\npwd > "$FAKE_DIR/cwd"; printf "%s\\n" "$@" > "$FAKE_DIR/argv"; env > "$FAKE_DIR/env"\n'
                      'case " $* " in *" --resume "*) cat "$FAKE_RESUMED";; *) cat "$FAKE_FRESH";; esac\n')
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv('PATH', f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv('FAKE_DIR', str(tmp_path))
    monkeypatch.setenv('FAKE_FRESH', str(LOGS / 'claude_fresh.jsonl'))
    monkeypatch.setenv('FAKE_RESUMED', str(LOGS / 'claude_resumed.jsonl'))
    monkeypatch.setenv('CLAUDECODE', '1')                    # the Claude Code session that started the loop
    monkeypatch.setenv('CLAUDE_CODE_SESSION_ID', 'the-parent')


def finish(run, proc):
    for _ in range(200):
        status = agents.poll(run, proc)
        if status != 'running':
            return status
        time.sleep(0.05)
    return 'timeout'


def test_launch_runs_claude_in_its_cwd_as_a_session_of_its_own_and_resumes_it(tmp_path, monkeypatch):
    fake_claude(tmp_path, monkeypatch)
    repo, folder = tmp_path / 'repo', tmp_path / 'stage'
    repo.mkdir()
    config = agents.model('T1', {'T1': CLAUDE})
    run, proc = agents.launch('T1', folder, '读取 prompt.md', repo, config=config,
                             env={'CLAUDE_CODE_DISABLE_AUTO_MEMORY': '0'})  # task overrides must not enable shared memory
    assert finish(run, proc) == 'completed' and run['thread'] == 'df1f38c3-528d-4da8-86dc-ec44e6af333d'
    assert (tmp_path / 'cwd').read_text().strip() == str(repo)                 # no -C: the process's directory
    env = dict(line.split('=', 1) for line in (tmp_path / 'env').read_text().splitlines() if '=' in line)
    assert env.get('CLAUDE_CODE_DISABLE_AUTO_MEMORY') == '1' and 'CLAUDECODE' not in env and 'CLAUDE_CODE_SESSION_ID' not in env
    # a subagent still running when the turn ends gets hours, not print mode's default 10 minutes, and the wait is bounded
    assert 3600_000 <= int(env.get('CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS', 0)) < 24 * 3600_000
    assert (folder / 'agent' / 'last_message.md').read_text().startswith('没有')
    record = json.loads((folder / 'agent' / 'launch_1.json').read_text())
    assert record['backend'] == 'claude' and record['model'] == 'claude-opus-5-5' and run['usage']['cost_usd'] > 0.1
    again, proc = agents.launch('T1', folder, '继续', repo, run['thread'], config=config)
    assert finish(again, proc) == 'completed' and again['thread'] == run['thread'] and again['round'] == 2
    argv = (tmp_path / 'argv').read_text().split('\n')
    assert argv[:2] == ['-p', '继续'] and argv[argv.index('--resume') + 1] == run['thread']
    assert argv[argv.index('--permission-mode') + 1] == 'auto'
    assert (folder / 'agent' / 'last_message.md').read_text().startswith('我上一轮')


@pytest.mark.parametrize('thread', [None, '01a1b8cc-40f7-79c2-b904-353d3dc8eab0'])
def test_codex_launch_disables_personal_memory_on_fresh_and_resumed_processes(tmp_path, monkeypatch, thread):
    """Exercise the launched process, not only command(): memory settings must reach new and resumed workers."""
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    script = bin_dir / 'codex'
    script.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$FAKE_ARGV"\ncat "$FAKE_EVENTS"\n')
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv('PATH', f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv('FAKE_ARGV', str(tmp_path / 'argv'))
    monkeypatch.setenv('FAKE_EVENTS', str(LOGS / 'codex_completed.jsonl'))
    repo = tmp_path / 'repo'
    repo.mkdir()
    run, proc = agents.launch('T1', tmp_path / 'stage', 'go', repo, thread=thread)
    assert proc.wait(timeout=5) == 0
    assert agents.poll(run, proc) == 'completed'
    argv = (tmp_path / 'argv').read_text().splitlines()
    settings = dict(argv[i + 1].split('=', 1) for i, arg in enumerate(argv) if arg == '-c')
    assert settings['features.memories'] == settings['memories.use_memories'] == 'false'
    assert settings['memories.generate_memories'] == settings['features.external_agent_memory_import'] == 'false'
    assert argv[argv.index('-C') + 1] == str(repo)
    if thread:
        assert argv[-3:] == ['resume', thread, 'go'] and run['thread'] == thread
    else:
        assert 'resume' not in argv and argv[-1] == 'go'


def engine(tmp_path, settings):
    run = object.__new__(Run)
    run.root, run.folder, run.settings, run.procs = tmp_path, tmp_path / 'pipeline', settings, {}
    run.stages, run.order = table(MAIN_PREP), [s.id for s in MAIN_PREP]
    run.state = dict(stages={}, warnings=[])
    return run


MIXED = dict(tiers={t: CLAUDE for t in ('T1', 'T2', 'T3', 'TV')},
             stage_agents={'mesh': {'backend': 'codex', 'model': 'gpt-6-astra', 'effort': 'xhigh'}})


def test_stages_take_their_backend_and_a_session_keeps_its_own(tmp_path, monkeypatch):
    launched = []
    monkeypatch.setattr(agents, 'launch', lambda tier, folder, message, cwd, thread=None, **kw: launched.append(
        (tier, thread, message, kw.get('config'))) or (dict(tier=tier, thread=thread, **(kw.get('config') or {})), None))
    r = engine(tmp_path, MIXED)
    r.check_models()
    attempt = dict(dir=str(tmp_path / 'a'))
    Path(attempt['dir']).mkdir()
    prompt = Path(attempt['dir']) / 'prompt.md'
    prompt.write_text('# 目标\n')
    r.agent('object', 'batch', attempt, 'T2', prompt)
    assert launched[-1][3] == CLAUDE and prompt.read_text().rstrip().endswith(prompts.CLAUDE_RULES.strip().splitlines()[-1])
    assert '/root/.claude' in prompt.read_text()
    assert prompts.ISOLATION_RULES.strip() in prompt.read_text()
    r.agent('object', 'batch', attempt, 'T2', prompt, thread='s1', message='补上')
    assert launched[-1][1:] == ('s1', '补上', CLAUDE) and prompt.read_text().count('Claude Code 的规则') == 1
    mesh = Path(attempt['dir']) / 'mesh.md'
    mesh.write_text('# 网格\n')
    r.agent('mesh', 'batch', dict(dir=attempt['dir']), 'T2', mesh)
    assert (launched[-1][3] or agents.model('T2'))['backend'] == 'codex' and 'Claude Code' not in mesh.read_text()
    assert prompts.ISOLATION_RULES.strip() in mesh.read_text() and prompts.CODEX_RULES.strip() in mesh.read_text()
    prompts.backend_rules(mesh, 'codex')
    assert mesh.read_text().count('Codex 的规则') == mesh.read_text().count('本任务的输入边界') == 1
    # a session started on Codex before the batch moved to Claude continues on Codex; its next new session is Claude
    old = dict(dir=attempt['dir'], agent=dict(tier='T1', thread='c1', model='gpt-6.1-sol', effort='max'))
    r.agent('masks', 'v1', old, 'T1', prompt, thread='c1', message='继续')
    assert (launched[-1][3] or agents.model('T1')) == dict(backend='codex', model='gpt-6.1-sol', effort='max')
    assert engine(tmp_path, {}).agent_model('mesh', 'agent', 'T2') is None              # nothing set: spec.TIERS
    assert r.agent_model('scene', 'audit', 'T3') == CLAUDE and r.agent_model('upstream_review', 'agent', 'T2') == CLAUDE
    with pytest.raises(ValueError):
        engine(tmp_path, dict(MIXED, stage_agents={'meshes': MIXED['stage_agents']['mesh']})).check_models()


def test_a_claude_session_resumes_after_an_interface_error_and_wakes_after_its_job(tmp_path, monkeypatch):
    from obj_retarget.video_task.contract import bound
    from obj_retarget.workflow.io import write
    logs = tmp_path / 'agent'
    logs.mkdir()
    for name in ('claude_resumed.jsonl', 'claude_usage_limit.jsonl'):
        shutil.copy(LOGS / name, logs / name)
    launched = []
    monkeypatch.setattr(agents, 'launch', lambda tier, folder, message, cwd, thread=None, **kw: launched.append(
        (thread, message, kw.get('config'))) or (dict(tier=tier, thread=thread, backend='claude', pid=GONE,
                                                      events=str(logs / 'claude_resumed.jsonl')), None))
    monkeypatch.setattr(agents, 'RETRY_MINUTES', (0, 0, 0))
    r = engine(tmp_path, MIXED)
    sid = '57ab8ef9-1580-47f6-94e6-2a5037d435a9'
    attempt = dict(dir=str(tmp_path), agent=dict(tier='TV', backend='claude', model='claude-opus-5-5', effort='max',
                                                 pid=GONE, events=str(logs / 'claude_usage_limit.jsonl'), thread=None,
                                                 prompt='prompt.md', rounds=0, failures=0))
    assert r.watch_agent('video', 'v1', {}, attempt, 'agent') is None and not launched     # waits first
    assert attempt['agent']['retry_at'] >= attempt['agent']['retry_after'] == 1794265200      # until the limit lifts
    attempt['agent']['retry_at'] = 0
    assert r.watch_agent('video', 'v1', {}, attempt, 'agent') is None
    assert launched[-1][0] == sid and '接口错误' in launched[-1][1] and launched[-1][2] == CLAUDE
    assert attempt['agent']['failures'] == 1
    # its turn ended waiting for a background job: woken in the same session once the job is done
    request = tmp_path / 'request.json'
    write(request, {})
    job = tmp_path / 'job'
    job.mkdir()
    write(job / 'command.json', dict(argv=['compute']))
    write(job / 'status.json', dict(state='done', exit_code=0, seconds=3))
    (job / 'log.txt').write_text('{"packet":"next-decision"}\n')
    write(tmp_path / 'await.json', dict(schema='video-compute-await/v1', session=str(tmp_path / 'session'),
                                        request=bound(request), jobs=[dict(path=str(job), command=bound(job / 'command.json'))]))
    attempt['agent'].update(prompt='prompt.md', rounds=0, failures=1)
    assert r.watch_agent('video', 'v1', {}, attempt, 'agent') is None
    assert launched[-1][0] == sid and 'next-decision' in launched[-1][1]               # the session it continued
    assert launched[-1][2] == CLAUDE and r.watch_agent('video', 'v1', {}, attempt, 'agent') == 'done'
    assert (logs / 'last_message.md').read_text().startswith('我上一轮')


def test_usage_tools_count_both_backends(tmp_path):
    from obj_retarget.pipeline.__main__ import usage
    session = tmp_path / 'session'
    session.mkdir()
    stream = tmp_path / 'events_1.jsonl'
    rows = [json.loads(l) for l in (LOGS / 'claude_resumed.jsonl').read_text().splitlines()]
    rows.insert(1, dict(type='assistant', session_id='s', timestamp='2026-11-09T10:00:00Z', message=dict(role='assistant', content=[
        dict(type='tool_use', id='u1', name='Bash', input=dict(command='ls /tmp')),
        dict(type='tool_use', id='u2', name='Read', input=dict(file_path='/tmp/board.png'))])))
    rows.insert(2, dict(type='user', session_id='s', timestamp='2026-11-09T10:00:02Z', message=dict(role='user', content=[
        dict(type='tool_result', tool_use_id='u1', is_error=False, content='a\nb')])))
    stream.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    value = analyze([stream, LOGS / 'codex_completed.jsonl'], session)
    claude = [c for c in value['command_records'] if c['item'] == 'u1'][0]
    assert claude['seconds'] == 2 and claude['status'] == 'completed' and claude['category'] == 'file_read'
    assert value['noncommand_tools'] == {'view_image': 1} and value['commands'] == 2 and not value['streams_without_usage']
    assert value['usage_by_backend']['claude']['cost_usd'] == pytest.approx(0.006935, abs=1e-6)
    assert value['usage_by_backend']['codex']['input'] == 6404453 and value['usage_by_backend']['codex']['cost_usd'] is None
    batch = tmp_path / 'batch'
    (batch / 'pipeline').mkdir(parents=True)
    (batch / 'batch.json').write_text(json.dumps(dict(videos={'v1': {}})))
    (batch / 'pipeline' / 'pipeline.json').write_text(json.dumps(dict(schema='pipeline/v1')))
    for stage, log, backend in (('object', 'claude_fresh.jsonl', 'claude'), ('mesh', 'codex_completed.jsonl', None)):
        folder = batch / 'pipeline' / 'stages' / stage / 'batch' / '1' / 'agent'
        folder.mkdir(parents=True)
        shutil.copy(LOGS / log, folder / 'events_1.jsonl')
        if backend:
            (folder / 'launch_1.json').write_text(json.dumps(dict(backend=backend)))
    spent = usage(batch)
    assert spent['stages']['object']['claude']['cost_usd'] == pytest.approx(0.102087, abs=1e-6)
    assert spent['stages']['mesh']['codex']['output'] == 25744 and spent['total']['codex']['cost_usd'] is None


def test_a_batch_switched_to_claude_goes_on_without_redoing_what_was_accepted(tmp_path, monkeypatch):
    """Stages accepted under Codex stay accepted; after pipeline.json changes and the loop starts again, the next model
    stage runs on Claude (pipeline.json is read when the loop starts)."""
    from obj_retarget.pipeline import accept
    from obj_retarget.pipeline.spec import Stage
    root = tmp_path / 'batch'
    (root / 'pipeline').mkdir(parents=True)
    (root / 'batch.json').write_text(json.dumps(dict(videos={'v1': {}})))
    (root / 'pipeline' / 'pipeline.json').write_text(json.dumps(dict(schema='pipeline/v1', tiers=TIERS)))
    stages = (Stage('count'), Stage('look', scope='video', needs=('count',), run='agent', tier='T1'),
              Stage('judge', needs=('look',), run='agent', tier='T2'))
    launched = []

    def launch(tier, folder, message, cwd, thread=None, **kw):
        config = kw.get('config') or agents.model(tier)
        launched.append((Path(folder).parts[-3], config['backend']))
        log = Path(folder) / 'agent' / 'events_1.jsonl'
        log.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(LOGS / ('claude_fresh.jsonl' if config['backend'] == 'claude' else 'codex_completed.jsonl'), log)
        return dict(tier=tier, pid=GONE, events=str(log), started=0, thread=thread, round=1, **config), None

    def compute(self, sid, item, attempt, step=None):
        Path(attempt['dir'], 'exit.json').write_text(json.dumps(dict(code=0)))
        attempt['compute'] = dict(pid=GONE)

    def render(run, stage, item, attempt):
        path = Path(attempt['dir']) / 'prompt.md'
        path.write_text('# 目标\n')
        return path

    monkeypatch.setattr(agents, 'launch', launch)
    monkeypatch.setattr(accept, 'problems', lambda run, stage, item, attempt: [])
    monkeypatch.setattr(Run, 'compute', compute)
    monkeypatch.setattr(Run, 'issue', lambda self, text: None)
    monkeypatch.setattr(prompts, 'render', render)
    first = Run(root, stages[:2])                                    # the loop that stopped after the Codex stages
    for _ in range(4):
        first.step()
    assert first.accepted('look') and launched == [('look', 'codex')]
    settings = json.loads((root / 'pipeline' / 'pipeline.json').read_text())
    settings['tiers'] = {t: CLAUDE for t in TIERS}
    (root / 'pipeline' / 'pipeline.json').write_text(json.dumps(settings))
    again = Run(root, stages)                                        # started again: reads the new pipeline.json
    again.check_models()
    for _ in range(3):
        again.step()
    assert launched == [('look', 'codex'), ('judge', 'claude')] and again.accepted('judge')
    judge = again.state['stages']['judge']['items']['batch']['attempts'][-1]
    assert judge['agent']['backend'] == 'claude' and judge['agent']['usage']['cost_usd'] > 0
    assert 'Claude Code 的规则' in (Path(judge['dir']) / 'prompt.md').read_text()


def test_agy_sticky_result_error_completes_when_final_step_is_done(tmp_path):
    """An agy stream whose conversation recovered from an earlier planner retry emits status=ERROR in its final result
    even when the turn ended cleanly on a DONE agent_response; genuine failures (last step not a DONE agent_response)
    still report failed."""
    recovered = tmp_path / 'events_1.jsonl'
    recovered.write_text('\n'.join(json.dumps(e) for e in (
        dict(event='init', conversation_id='conv-ok', init=dict(model='gemini-4-neon-high')),
        dict(event='step_update', step_update=dict(conversation_id='conv-ok', step_index=10, state='DONE', step_type='tool')),
        dict(event='step_update', step_update=dict(conversation_id='conv-ok', step_index=11, state='DONE',
                                                   step_type='agent_response', text_delta='已完成',
                                                   usage=dict(input_tokens=100, cache_read_tokens=50, cache_write_tokens=10))),
        dict(event='result', result=dict(conversation_id='conv-ok', status='ERROR', response='已完成',
                                         error='Malformed function call: Retries remaining: 3',
                                         usage=dict(input_tokens=100, cache_read_tokens=50, output_tokens=20, thinking_tokens=10))),
    )) + '\n')
    assert agents.outcome(recovered, 'agy') == ('conv-ok', 'completed', None)
    assert agents.context_tokens(recovered, 'agy') == 160
    run_ok = dict(backend='agy', pid=GONE, events=str(recovered))
    assert agents.poll(run_ok) == 'completed' and (tmp_path / 'last_message.md').read_text() == '已完成'

    genuine = tmp_path / 'events_2.jsonl'
    genuine.write_text('\n'.join(json.dumps(e) for e in (
        dict(event='init', conversation_id='conv-err'),
        dict(event='step_update', step_update=dict(conversation_id='conv-err', step_index=10, state='DONE', step_type='tool')),
        dict(event='step_update', step_update=dict(conversation_id='conv-err', step_index=11, state='ERROR', step_type='agent_response')),
        dict(event='result', result=dict(conversation_id='conv-err', status='ERROR', error='quota exhausted')),
    )) + '\n')
    assert agents.outcome(genuine, 'agy') == ('conv-err', 'failed', 'quota exhausted')
    run_err = dict(backend='agy', pid=GONE, events=str(genuine))
    assert agents.poll(run_err) == 'failed' and 'quota exhausted' in run_err['error']


def test_pipeline_init_prioritizes_codex_sol_max_for_post_processing(tmp_path):
    from obj_retarget.pipeline.__main__ import init
    from obj_retarget.pipeline.spec import AGY_VIDEO, CLAUDE_TIERS, CODEX_VIDEO
    for sub, kw, want_t2, want_tv in (
        ('default_hybrid', {}, 'agy', dict(CODEX_VIDEO)),
        ('pure_codex', dict(backend='codex'), 'codex', dict(CODEX_VIDEO)),
        ('video_agy', dict(backend='agy', video_backend='agy'), 'agy', dict(AGY_VIDEO)),
        ('video_claude', dict(backend='agy', video_backend='claude'), 'agy', dict(CLAUDE_TIERS['TV'])),
    ):
        root = tmp_path / sub
        root.mkdir()
        (root / 'batch.json').write_text(json.dumps(dict(videos={'v1': {}}, gpus=['0'])))
        init(root, **kw)
        cfg = json.loads((root / 'pipeline' / 'pipeline.json').read_text())
        assert cfg['tiers']['T2']['backend'] == want_t2
        assert cfg['tiers']['TV'] == want_tv
        assert cfg['context']['legs'] is True
        Run(root).check_models()
