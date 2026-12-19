import json

import pytest

from obj_retarget.batch.cost import analyze, classify, union_seconds


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_cost_counts_commands_once_handles_resume_and_missing_usage(tmp_path):
    session = tmp_path / 'session'; session.mkdir()
    request = session / 'work' / 'fit.json'; write(request, dict(op='humanfit', id='fit'))
    command = f'python -B -m obj_retarget.video_task run {session}/video_task {request}'
    paths = []
    for i in range(2):
        path = tmp_path / f'events_{i}.jsonl'; paths.append(path)
        events = [dict(type='item.started', item=dict(type='command_execution', id='item_0', command=command)),
                  dict(type='item.completed', item=dict(type='command_execution', id='item_0', command=command, exit_code=0))]
        if i == 1:
            events += [dict(type='turn.completed', usage=dict(input_tokens=100, cached_input_tokens=80, output_tokens=10))]
        path.write_text('\n'.join(json.dumps(e) for e in events) + '\n')
    for name, start, end in [('one', 10, 20), ('two', 15, 30)]:
        write(session / 'jobs' / name / 'status.json', dict(created=start - 2, started=start, ended=end, state='done'))
        write(session / 'jobs' / name / 'command.json', dict(argv=command.split()))
    result = analyze(paths, session)
    assert result['commands'] == 2 and result['usage']['input_tokens'] == 100
    assert result['stages']['humanfit']['job_wall_seconds'] == 20
    assert result['stages']['humanfit']['job_runtime_seconds'] == 25
    assert result['stages']['humanfit']['token_estimate_command_share']['input_tokens'] == 100
    assert result['wall']['queue_seconds_sum'] == 4
    assert analyze(paths[:1], session)['usage'] is None
    assert result['categories']['operation']['commands_with_timing'] == 0


def test_cost_classification_does_not_execute_or_read_external_requests(tmp_path):
    session = tmp_path / 'session'; session.mkdir()
    outside = tmp_path / 'request.json'; write(outside, dict(op='humanfit'))
    assert classify(f'cat {outside}', session)['requests'] == []
    assert classify('/v/job.sh wait fit --until-done', session)['category'] == 'wait_poll'
    c = classify("/bin/bash -lc \"python -B - <<'PY'\nimport cv2; cv2.imwrite('x', x)\nPY\"", session)
    assert c['category'] == 'temporary_python' and 'image_preparation' in c['tags']
    assert union_seconds([(1, 5), (2, 3), (4, 8), (10, 12)]) == 9


def test_wait_until_done_preserves_failure_and_default_timeout(monkeypatch, tmp_path):
    from obj_retarget.batch import jobs
    states = iter([dict(state='queued'), dict(state='running'), dict(state='failed', exit_code=7)])
    monkeypatch.setattr(jobs, 'status', lambda _: next(states))
    monkeypatch.setattr(jobs.time, 'sleep', lambda _: None)
    result = jobs.wait(tmp_path, timeout=None)
    assert result['state'] == 'failed' and result['exit_code'] == 7 and 'next' not in result
    monkeypatch.setattr(jobs, 'status', lambda _: dict(state='running'))
    assert jobs.wait(tmp_path, timeout=0)['state'] == 'running'
    with pytest.raises(ValueError):
        jobs.wait(tmp_path, timeout=-1)


def test_cost_cli_writes_json_without_batch_config(tmp_path):
    from obj_retarget.batch.__main__ import main
    session = tmp_path / 'session'; session.mkdir()
    events = tmp_path / 'events.jsonl'; events.write_text('{broken\n')
    output = tmp_path / 'result.json'
    main(['cost', '--events', str(events), '--session', str(session), '--output', str(output)])
    assert json.loads(output.read_text())['warnings']


def test_multiple_turns_in_one_stream_have_independent_item_ids(tmp_path):
    events = tmp_path / 'events.jsonl'
    turn = [dict(type='turn.started'), dict(type='item.completed', item=dict(id='item_0',
            type='command_execution', command='cat /tmp/x')), dict(type='turn.completed', usage=dict(input_tokens=12))]
    events.write_text('\n'.join(json.dumps(e) for e in turn + turn))
    result = analyze([events], tmp_path)
    assert result['commands'] == 2 and result['usage']['input_tokens'] == 24


def test_next_humanfit_runs_exposes_existing_review_paths(tmp_path):
    from obj_retarget.video_task.session import humanfit_runs
    op = tmp_path / 'operations' / 'humanfit_v001'
    write(op / 'request.json', dict(id='humanfit_v001', op='humanfit'))
    write(op / 'run' / 'summary.json', dict(audit=dict(status='findings', findings=['pulled:1-5']), boards=['board.jpg']))
    write(op / 'run' / 'audit.json', {})
    rows = humanfit_runs(tmp_path)
    assert rows[0]['boards'] == dict(count=1, folders=['.'], listed_in=str(op / 'run' / 'summary.json') + ': boards')
    assert rows[0]['review_paths'] == {name: str(op / 'run' / name) for name in ('summary.json', 'audit.json')}
