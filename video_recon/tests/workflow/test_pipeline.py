"""The staged pipeline: decision records, stage tables, model task logs, the orchestrator's state machine (with
fake models), the metric estimate and the whole-video sheet."""
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from obj_retarget.pipeline import accept, agents, orchestrator, prompts
from obj_retarget.pipeline.compute import sheet
from obj_retarget.pipeline.decisions import load, missing, problems
from obj_retarget.pipeline.spec import Point, Stage, descendants, table
from obj_retarget.shared_object_scale.metric import metric


def record(tmp_path, **extra):
    image = tmp_path / 'board.jpg'
    cv2.imwrite(str(image), np.zeros((4, 4, 3), np.uint8))
    return dict(dict(schema='decision/v1', id='scene.batch.views.1', stage='scene', scope='batch', point='views',
                     question='哪些视频当参考和训练？', kind='choose', policy='agent', reason='背景最完整',
                     candidates=[dict(id='a'), dict(id='b')], choice='a', viewed=[dict(path=str(image))]), **extra)


def test_decision_records_need_their_fields_and_viewed_images(tmp_path):
    assert problems(record(tmp_path)) == []
    assert any('choice names candidates' in p for p in problems(record(tmp_path, choice='c')))
    assert any('missing reason' in p for p in problems(record(tmp_path, reason='')))
    assert problems(record(tmp_path, policy='rule', reason='', viewed=[])) == []  # a rule needs no eyes
    gone = record(tmp_path, viewed=[dict(path=str(tmp_path / 'never.jpg'))])
    assert any('viewed image missing' in p for p in problems(gone))
    folder = tmp_path / 'decisions'; folder.mkdir()
    (folder / 'views.json').write_text(json.dumps(record(tmp_path)))
    (folder / 'camera.json').write_text(json.dumps([dict(record(tmp_path), id=f'c{v}', point='camera', scope=v) for v in 'xy']))
    records, found = load(folder)
    assert found == [] and len(records) == 3 and all(r['viewed'][0]['sha256'] for r in records)
    points = (Point('views', 'choose'), Point('camera', 'choose', per_video=True), Point('scene', 'approve'))
    assert missing(records, points, ['x', 'y', 'z']) == ['no camera decision for z', 'no approve decision for scene']


def test_stage_tables_are_ordered_and_reopen_only_earlier_stages():
    table()  # the main preparation
    with pytest.raises(ValueError):
        table((Stage('a'), Stage('b', needs=('c',))))
    with pytest.raises(ValueError):
        table((Stage('a', run='agent'),))  # an agent stage names its tier
    stages = (Stage('a'), Stage('b', needs=('a',)), Stage('c'), Stage('d', needs=('b', 'c')))
    assert descendants('b', stages) == ['b', 'd'] and descendants('c', stages) == ['c', 'd']


def events(path, *rows):
    Path(path).write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    return str(path)


def test_model_task_outcome_from_its_event_log(tmp_path):
    done = events(tmp_path / 'a.jsonl', dict(type='thread.started', thread_id='t1'), dict(type='turn.completed'))
    assert agents.outcome(done) == ('t1', 'completed', None)
    busy = events(tmp_path / 'b.jsonl', dict(type='thread.started', thread_id='t2'),
                  dict(type='error', message='Selected model is at capacity'), dict(type='turn.failed', error=dict(message='at capacity')))
    run = dict(pid=2 ** 22 + 12345, events=busy)  # no such process: it has ended
    assert agents.poll(run) == 'failed' and run['thread'] == 't2' and 'capacity' in run['error']
    assert agents.command('T1', '/repo', '/x/last.md', 'go', 't9')[-3:] == ['resume', 't9', 'go']
    over = agents.command('T2', '/repo', '/x/last.md', 'go', tiers={'T2': {'model': 'm-x', 'effort': 'max'}})
    assert over[over.index('-m') + 1] == 'm-x' and 'model_reasoning_effort=max' in over
    assert agents.model('T3', {'T2': {'model': 'm-x'}}) == agents.TIERS['T3']


@pytest.fixture
def batch(tmp_path, monkeypatch):
    """A batch of two videos and a three-stage task: a computation, a per-video model stage, an audited batch model
    stage that may reopen the per-video one. Models and computations are fakes driven by `script`."""
    root = tmp_path / 'batch'
    (root / 'pipeline').mkdir(parents=True)
    (root / 'batch.json').write_text(json.dumps(dict(videos={'v1': {}, 'v2': {}}, gpus=['0'])))
    (root / 'pipeline' / 'pipeline.json').write_text(json.dumps(dict(schema='pipeline/v1')))
    stages = (Stage('count', 'count'), Stage('look', 'look', scope='video', needs=('count',), run='agent', tier='T1',
                                             points=(Point('seen', 'approve'),)),
              Stage('judge', 'judge', needs=('look',), run='agent', tier='T2', audit=True, points=(Point('call', 'choose'),),
                    may_reopen=('look',)))
    script = dict(missing={}, fail_once=set(), audit=['accept'], reopen=False, launched=[], applied=[], apply_codes=[],
                  redo=[], new=lambda: orchestrator.Run(root, stages))

    def launch(tier, folder, message, cwd, thread=None, **kw):
        folder = Path(folder)
        stage_dir = folder.parent if folder.name == 'audit' else folder
        sid, item = stage_dir.parts[-3], stage_dir.parts[-2]
        key = 'audit' if folder.name == 'audit' else f'{sid}/{item}'
        script['launched'].append((key, thread is not None))
        log = folder / 'agent' / f'events_{len(script["launched"])}.jsonl'
        log.parent.mkdir(parents=True, exist_ok=True)
        if key in script['fail_once'] and not thread:
            script['fail_once'].discard(key)
            events(log, dict(type='thread.started', thread_id='t-' + key), dict(type='turn.failed', error=dict(message='at capacity')))
        else:
            events(log, dict(type='thread.started', thread_id='t-' + key), dict(type='turn.completed'))
            if key == 'audit':
                (folder / 'decisions' / 'audit.json').write_text(json.dumps(dict(
                    schema='decision/v1', id=f'audit{len(script["launched"])}', stage=sid, scope='batch', point='audit',
                    question='能交付吗？', kind='approve', policy='agent', reason='见检查', checks=dict(ok=True),
                    verdict=script['audit'].pop(0), viewed=[dict(path=str(log))])))
            elif sid == 'look':
                (folder / 'outputs.json').write_text(json.dumps(dict(answer=item)))
            elif sid == 'judge' and script['reopen']:
                script['reopen'] = False
                (folder / 'decisions' / 'reopen.json').write_text(json.dumps(dict(
                    schema='decision/v1', id='reopen1', stage='judge', scope='batch', point='call', question='?',
                    kind='reopen', policy='agent', reason='v1 看错了', why='v1 看错了', target=dict(stage='look', scope='v1'),
                    viewed=[dict(path=str(log))])))
        return dict(tier=tier, pid=2 ** 22 + 1, events=str(log), started=0, thread=thread, round=1), None

    def check(run, stage, item, attempt):
        left = script['missing'].get(f'{stage.id}/{item}', 0)
        script['missing'][f'{stage.id}/{item}'] = max(left - 1, 0)
        return ['还缺一条'] * bool(left)

    def compute(self, sid, item, attempt, step=None):
        code = 0
        if step:  # the apply step after every video: what each video's own task answered
            script['applied'].append([self.outputs(sid, v).get('answer') for v in self.videos()])
            code = script['apply_codes'].pop(0) if script['apply_codes'] else 0
            if code == 0:
                Path(attempt['dir'], 'outputs.json').write_text(json.dumps(dict(redo=script['redo'].pop(0) if script['redo'] else [])))
        Path(attempt['dir'], 'exit.json').write_text(json.dumps(dict(code=code)))
        attempt['compute'] = dict(pid=2 ** 22 + 2)

    monkeypatch.setattr(agents, 'launch', launch)
    monkeypatch.setattr(agents, 'RETRY_MINUTES', (0, 0, 0))
    monkeypatch.setattr(accept, 'problems', check)
    monkeypatch.setattr(orchestrator.Run, 'compute', compute)
    monkeypatch.setattr(orchestrator.Run, 'issue', lambda self, text: None)
    monkeypatch.setattr(prompts, 'render', lambda run, stage, item, attempt: Path(attempt['dir']) / 'prompt.md')
    def render_audit(run, stage, item, attempt):
        (Path(attempt['dir']) / 'audit' / 'decisions').mkdir(parents=True, exist_ok=True)
        return Path(attempt['dir']) / 'audit' / 'prompt.md'
    monkeypatch.setattr(prompts, 'render_audit', render_audit)

    def run():
        r = orchestrator.Run(root, stages)
        for _ in range(40):
            r.step()
            finished, failed = r.done()
            if finished:
                return r, failed
        raise AssertionError('did not finish')
    return run, script


def test_the_loop_runs_checks_audits_and_resumes(batch):
    run, script = batch
    script['missing'] = {'look/v2': 1}         # v2's first turn leaves something out: it is told and continues
    script['fail_once'] = {'judge/batch'}       # the interface fails once: the same task is resumed
    script['audit'] = ['reject', 'accept']      # the auditor sends T2 back once
    r, failed = run()
    assert failed == [], (r.state['warnings'], r.state['stages']['judge'])
    assert all(r.accepted(s) for s in r.order)
    launched = script['launched']
    assert ('look/v2', True) in launched and launched.count(('judge/batch', True)) == 2  # resumed: once after the failure, once after the audit
    assert [k for k, _ in launched].count('audit') == 2


def test_a_reopen_sends_the_earlier_stage_and_what_follows_back(batch):
    run, script = batch
    script['reopen'] = True
    script['audit'] = ['accept', 'accept']
    r, failed = run()
    assert failed == [] and [Path(x).name for x in r.state['stages']['look']['reopened']] == ['reopen.json']
    assert len(r.state['stages']['look']['items']['v1']['attempts']) == 2
    assert len(r.state['stages']['judge']['items']['batch']['attempts']) == 2


def test_an_item_that_cannot_pass_sends_back_the_stage_it_names_instead_of_failing(batch, monkeypatch):
    run, script = batch
    script['reopen'] = True                       # judge finds look wrong and says so
    script['audit'] = ['reject', 'reject', 'accept']
    r, failed = run()
    assert failed == [] and all(r.accepted(s) for s in r.order), r.state['warnings']
    assert [(s['source'], s['target'], s['scope']) for s in r.state['send_backs']] == [('judge', 'look', 'v1')]
    assert any('sent look back' in w for w in r.state['warnings'])
    assert len(r.state['stages']['look']['items']['v1']['attempts']) == 2
    assert len(r.state['stages']['judge']['items']['batch']['attempts']) == 2


def test_the_same_reopen_asked_again_and_again_stops_and_retry_forgets_it(batch, monkeypatch):
    run, script = batch
    script['audit'] = ['accept'] * 9
    real = orchestrator.Run.accept
    def keep_reopening(self, sid, item, record, attempt):   # judge sends look back with the same request every time,
        if sid == 'judge':                                  # as a review that two redos did not answer would
            script['reopen'] = True
        return real(self, sid, item, record, attempt)
    script['reopen'] = True
    monkeypatch.setattr(orchestrator.Run, 'accept', keep_reopening)
    r, failed = run()
    assert failed == ['judge/batch'] and len(r.state['send_backs']) == 2    # the third time is no progress
    assert any('without progress' in w and 'two redos' in w for w in r.state['warnings'])
    assert len(r.state['stages']['judge']['items']['batch']['attempts']) == 3
    looked = r.state['stages']['look']['items']
    assert len(looked['v1']['attempts']) == 3 and len(looked['v2']['attempts']) == 1    # only the video it named
    script['reopen'] = False
    monkeypatch.setattr(orchestrator.Run, 'accept', real)  # the fix
    assert r.retry() == ['judge/batch (sent an earlier stage back)']
    r, failed = run()
    assert failed == [] and all(r.accepted(s) for s in r.order)


def test_a_send_back_counts_against_the_inputs_it_was_judged_on(tmp_path):
    """Redoing an earlier stage gives the later ones new inputs: their past send-backs stop counting, the redone
    stage's own do not (a review that sent the asset back twice on one mesh may ask again once the mesh is redone)."""
    root = tmp_path / 'b'
    (root / 'pipeline').mkdir(parents=True)
    (root / 'batch.json').write_text(json.dumps(dict(videos={'v1': {}}, gpus=['0'])))
    (root / 'pipeline' / 'pipeline.json').write_text(json.dumps(dict(schema='pipeline/v1')))
    stages = (Stage('mesh', 'mesh'), Stage('asset', 'asset', needs=('mesh',)), Stage('seeds', 'seeds', needs=('asset',)),
              Stage('review', 'review', needs=('seeds',), run='agent', tier='T2', points=(Point('call', 'choose'),),
                    may_reopen=('mesh', 'asset')))
    r = orchestrator.Run(root, stages)
    for sid in r.order:
        r.state['stages'][sid] = dict(items={'batch': dict(status='accepted', attempts=[])})
    sent = lambda target: dict(source='review', item='batch', target=target, scope='batch', request='r', base='b')
    r.state['send_backs'] = [sent('asset'), sent('asset'), sent('mesh')]
    r.reopen('asset', 'asset again')                    # same inputs: what was asked of it stays
    assert [s['target'] for s in r.state['send_backs']] == ['asset', 'asset', 'mesh']
    r.reopen('mesh', 'a new mesh')                      # the asset is redone on a new mesh: what was asked of it is forgotten
    assert [s['target'] for s in r.state['send_backs']] == ['mesh']
    assert all(r.state['stages'][s]['items']['batch']['status'] == 'pending' for s in r.order)


def test_a_stopped_run_with_a_reopen_continues_from_the_stage_it_names(batch, monkeypatch):
    run, script = batch
    monkeypatch.setattr(orchestrator, 'MAX_REOPENS', 0)
    script['reopen'] = True
    script['audit'] = ['reject', 'reject', 'accept']
    r, failed = run()
    assert failed == ['judge/batch']               # no send-back left: it fails
    monkeypatch.setattr(orchestrator, 'MAX_REOPENS', 2)
    assert r.retry() == ['judge/batch (sent an earlier stage back)']
    assert r.state['stages']['look']['items']['v1']['status'] == 'pending'
    r, failed = run()
    looked = r.state['stages']['look']['items']
    assert failed == [] and len(looked['v1']['attempts']) == 2 and len(looked['v2']['attempts']) == 1


def test_a_task_that_keeps_missing_things_fails_and_stops_the_run(batch):
    run, script = batch
    script['missing'] = {'look/v1': 9}
    r, failed = run()
    assert failed == ['look/v1'] and not r.accepted('judge') and any('rounds' in w for w in r.state['warnings'])


def test_an_apply_step_reads_each_video_and_a_stopped_run_continues(batch, monkeypatch):
    run, script = batch
    monkeypatch.setattr(accept, 'APPLY', dict(look='look_apply'))
    script.update(apply_codes=[1], redo=[['v2']])  # the first apply crashes; after the fix it sends v2 back once
    r, failed = run()
    assert failed == ['look/apply'] and not r.accepted('judge')
    assert r.retry() == ['look/apply']
    r, failed = run()
    assert failed == [] and all(r.accepted(s) for s in r.order)
    assert script['applied'] == [['v1', 'v2']] * 3
    assert len(r.state['stages']['look']['items']['v2']['attempts']) == 2
    assert r.outputs('look') == dict(redo=[]) and r.outputs('look', 'v1') == dict(answer='v1')


def test_recheck_sends_what_no_longer_passes_back_to_its_session(batch):
    run, script = batch
    script['audit'] = ['accept', 'accept']
    r, failed = run()
    assert failed == []
    script['missing'] = {'look/v1': 2}  # the stage's check changed: v1's answer lacks something now
    assert r.retry(['look']) == ['look/v1'] and r.state['stages']['judge']['items']['batch']['status'] == 'pending'
    r, failed = run()
    assert failed == [] and script['launched'].count(('look/v1', True)) == 1  # told what is missing, in its session
    assert len(r.state['stages']['look']['items']['v1']['attempts']) == 1
    assert len(r.state['stages']['judge']['items']['batch']['attempts']) == 2


def test_budget_counts_waves_and_is_flagged_once(batch, monkeypatch):
    run, script = batch
    monkeypatch.setitem(orchestrator.CONCURRENCY, 'T1', 1)
    r = script['new']()
    assert r.budget('look') == 120 and r.budget('judge') == 60  # two videos one at a time; a batch stage as set
    while not r.accepted('count'):
        r.step()
    script['missing'] = {'look/v1': 9, 'look/v2': 9}
    r.entry('look')['started'] = time.time() - 3 * 3600
    for _ in range(4):
        r.step()
    assert [w for w in r.state['warnings'] if 'budget' in w] == ['look: over its 120-minute budget']


def test_reanchor_answers_are_checked_by_the_tool_that_runs_them(tmp_path):
    video = tmp_path / 'v.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
    for _ in range(10):
        writer.write(np.full((48, 64, 3), 120, np.uint8))
    writer.release()
    run = SimpleNamespace(batch=dict(videos=dict(v=dict(video=str(video)))))
    good = dict(frame=3, box=[1, 1, 30, 40], notes='箱子立在门边')
    assert accept.anchor_problems(run, 'v', [good]) == []
    found = accept.anchor_problems(run, 'v', [dict(good, notes=''), dict(good, box=[1, 1, 80, 40])])
    assert len(found) == 2 and found[1].startswith('anchors[1]') and '64x48' in found[0]
    assert accept.anchor_problems(run, 'v', None)


def test_mask_registry_is_the_latest_apply_that_finished(tmp_path):
    first, second = tmp_path / '1', tmp_path / '2'
    first.mkdir(), second.mkdir()
    (first / 'outputs.json').write_text(json.dumps(dict(paths='first')))
    run = SimpleNamespace(state=dict(stages=dict(masks=dict(apply=dict(attempts=[dict(dir=str(first)), dict(dir=str(second))])))),
                          outputs=lambda sid: dict(paths='perception'))
    assert accept.current_paths(run) == 'first'
    run.state['stages']['masks'].pop('apply')
    assert accept.current_paths(run) == 'perception'


def test_scene_is_accepted_on_what_the_workflow_takes(tmp_path):
    cameras = tmp_path / 'cameras.npz'
    np.savez(cameras, K=np.eye(3)[None])
    registrations = {}
    for v, extra in (('a', dict(cameras=str(cameras))), ('b', {})):
        registrations[v] = str(tmp_path / f'{v}.json')
        Path(registrations[v]).write_text(json.dumps(dict(status='accepted', **extra)))
    for name in ('manifest', 'scene'):
        (tmp_path / f'{name}.json').write_text('{}')
    (tmp_path / 'definition.json').write_text(json.dumps(dict(scene=str(tmp_path / 'scene.json'), registrations=registrations)))
    out = {k: str(tmp_path / f'{k}.json') for k in ('definition', 'manifest', 'scene')}
    found = accept.scene(SimpleNamespace(videos=lambda: ['a', 'b', 'c']), 'batch', out, [dict(point='scene', verdict='accept')])
    assert found == ['b: 配准文件缺相机（cameras）', 'c: 交付（definition 的 registrations）里没有已接受的配准文件']


def test_metric_from_the_person_and_from_a_measured_length(tmp_path):
    shared = dict(schema='shared-object-scale/v1', shared_scale=.2, dimensions_shared_xyz=[.1, .05, .4],
                  videos=[dict(video='a', source_to_shared_scale=1.), dict(video='b', source_to_shared_scale=2.)])
    (tmp_path / 'shared.json').write_text(json.dumps(shared))
    for v, gs in (('a', .5), ('b', .26)):
        folder = tmp_path / 'wf' / 'episodes' / v / 'preparation' / 'human' / 'v0001'; folder.mkdir(parents=True)
        np.savez(folder / 'human_motion.npz', global_scale=gs, human_valid=np.ones(5, bool))
    out = json.loads(Path(metric(tmp_path / 'shared.json', tmp_path / 'm', tmp_path / 'wf')['metric']).read_text())
    assert out['estimate']['source'] == 'person' and [r['shared_per_metre'] for r in out['per_video']] == [.5, .52]
    assert out['estimate']['dimensions_m'][2] == pytest.approx(.4 / .51, abs=1e-3)
    (tmp_path / 'len.json').write_text(json.dumps(dict(lengths=[dict(object_points=[[0, 0, -1], [0, 0, 1]], length_m=.8)])))
    out = json.loads(Path(metric(tmp_path / 'shared.json', tmp_path / 'n', tmp_path / 'wf', tmp_path / 'len.json')['metric']).read_text())
    assert out['estimate']['source'] == 'measured' and out['estimate']['shared_per_metre'] == pytest.approx(.5)
    assert out['estimate']['person_over_measured'] == pytest.approx(1.02)


def test_sheet_counts_frames_and_marks_black_ones(tmp_path):
    video = tmp_path / 'v.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
    for i in range(30):
        writer.write(np.full((48, 64, 3), 0 if i >= 27 else 120, np.uint8))
    writer.release()
    probe = sheet(video, tmp_path / 'sheet.jpg', panels=8)
    assert probe['frames'] == 30 and probe['black'] == [27, 28, 29] and probe['sheet_frames'][-1] == 29
    assert Path(probe['sheet']).is_file() and probe['step'] == 4 and probe['size'] == [64, 48]


def test_a_stage_sent_back_is_told_which_decisions_sent_it(tmp_path):
    decision = tmp_path / 'reopen_asset_0001.json'
    decision.write_text('{}')
    run = SimpleNamespace(state=dict(stages=dict(asset=dict(reopened=[str(decision), 'recheck scene']))))
    text = prompts.sent_back(run, SimpleNamespace(id='asset'))
    assert str(decision) in text and 'recheck scene' not in text
    assert prompts.sent_back(run, SimpleNamespace(id='scale')) == ''


def test_a_video_stage_can_run_on_a_few_videos_with_the_batch_prompt_and_checks_the_delivery(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from obj_retarget.pipeline import accept, prompts
    from obj_retarget.pipeline.orchestrator import Run
    from obj_retarget.pipeline.spec import MAIN_PREP, table
    stages = table(MAIN_PREP)
    run = Run.__new__(Run)
    run.stages, run.settings = stages, dict(items=dict(video=['b']))
    run.batch = dict(videos=dict(a={}, b={}, c={}))
    assert run.items('video') == ['b'] and run.items('timeline') == ['a', 'b', 'c'] and run.items('scene') == ['batch']
    run.settings = dict(items=dict(video=['z']))
    with pytest.raises(ValueError, match='not in the batch'):
        run.items('video')
    root = tmp_path / 'batch'
    (root / 'prompts').mkdir(parents=True)
    (root / 'prompts' / 'b.md').write_text('# video b prompt\n')
    attempt = tmp_path / 'attempt'
    attempt.mkdir()
    path = prompts.render(SimpleNamespace(root=root), stages['video'], 'b', dict(dir=str(attempt)))
    text = path.read_text()
    assert text.startswith('# video b prompt') and str(attempt / 'outputs.json') in text
    delivery = tmp_path / 'delivery.json'
    delivery.write_text(json.dumps(dict(status='in_progress')))
    report = tmp_path / 'report.md'
    report.write_text('done')
    out = dict(delivery=str(delivery), report=str(report))
    assert any('finalize' in p for p in accept.video(None, 'b', out, []))
    delivery.write_text(json.dumps(dict(status='completed_self_reviewed')))
    assert accept.video(None, 'b', out, []) == []


def test_a_mesh_given_at_init_skips_its_generation_and_the_asset_step_takes_it(tmp_path, monkeypatch):
    """The mesh stage (P6.5) runs a model task only for a new object: with init's mesh it is accepted at once with
    that mesh, no model launched, and the asset step reads it from there or from a generated one."""
    import trimesh
    from obj_retarget.pipeline.spec import MAIN_PREP, table
    root = tmp_path / 'batch'
    (root / 'pipeline').mkdir(parents=True)
    (root / 'batch.json').write_text(json.dumps(dict(videos={'v1': {}}, gpus=['0'])))
    obj = tmp_path / 'box.obj'
    trimesh.creation.box().subdivide().subdivide().subdivide().export(obj)
    (root / 'pipeline' / 'pipeline.json').write_text(json.dumps(dict(schema='pipeline/v1', mesh=str(obj))))
    stages = table(MAIN_PREP)
    assert stages['mesh'].needs == ('observations',) and stages['asset'].needs == ('mesh',)
    launched = []
    monkeypatch.setattr(agents, 'launch', lambda *a, **k: launched.append(a) or (dict(pid=1, events='', started=0), None))
    r = orchestrator.Run(root)
    r.start('mesh', 'batch')
    assert launched == [] and r.accepted('mesh') and r.outputs('mesh')['mesh'] == str(obj)
    assert accept.CHECKS['mesh'](r, 'batch', r.outputs('mesh'), []) == []
    assert accept.CHECKS['mesh'](r, 'batch', dict(mesh=str(tmp_path / 'missing.obj')), [])
    dense = tmp_path / 'dense.obj'
    trimesh.creation.icosphere(subdivisions=7).export(dense)                          # 327k faces: not simplified
    assert any('prepare_mesh_lod' in x for x in accept.CHECKS['mesh'](r, 'batch', dict(mesh=str(dense)), []))


def test_the_asset_reads_the_observations_p6_recorded(tmp_path):
    """P7 fits on the observations the workflow recorded for P6 (MoGe depth, under moge/), not a fixed version path."""
    from obj_retarget.pipeline.compute import observations_of
    ep = tmp_path / 'workflow' / 'episodes' / 'v1'
    result = ep / 'preparation' / 'observations' / 'v0001' / 'result.json'; result.parent.mkdir(parents=True)
    result.write_text(json.dumps(dict(path=str(result.parent / 'moge' / 'observations.npz'))))
    (ep / 'state.json').write_text(json.dumps(dict(stages=dict(observations=dict(status='complete', result=str(result))))))
    assert observations_of(tmp_path / 'workflow', 'v1') == str(result.parent / 'moge' / 'observations.npz')


def test_the_asset_rests_include_a_touched_object_standing_on_a_surface(tmp_path):
    """A clip that starts with the hands already on a resting box: those frames are its only rest, which fixes the
    size; a touched object counts as resting only where the timeline has it on a surface, never held up."""
    from obj_retarget.asset_fit.survey import SETTINGS, static_sets
    import numpy as np
    n = 30
    masks = np.zeros((n, 40, 60), np.uint8); masks[:, 10:30, 10:40] = 1                 # the object never moves
    rows = [dict(index=i, frame=i, area=600, border=False, usable=False, person_px=12, sharpness=10. + i,
                 angle_deg=0., elongation=1.5) for i in range(n)]                       # a hand next to it throughout
    assert static_sets(rows, masks, 'v1', SETTINGS) == []                              # untouched rests only: none
    sets = static_sets(rows, masks, 'v1', SETTINGS, supported=[[0, 11]])                # on the floor, touched
    assert len(sets) == 1 and sets[0]['run'] == [0, 11] and sets[0]['touched'] and sets[0]['kind'] == 'static'
    assert static_sets(rows, masks, 'v1', SETTINGS, supported=[[0, 3]]) == []          # too short to be a rest


def test_supported_frames_are_the_timelines_rest_and_contact_segments(tmp_path):
    from types import SimpleNamespace
    from obj_retarget.pipeline.compute import supported_frames
    attempt = tmp_path / 'timeline' / 'v1' / '1'; (attempt / 'decisions').mkdir(parents=True)
    (attempt / 'decisions' / 'timeline.json').write_text(json.dumps(dict(
        schema='decision/v1', id='t1', stage='timeline', scope='v1', point='timeline', kind='describe', policy='agent',
        content=dict(segments=[dict(frames=[0, 11], object='contact'), dict(frames=[12, 80], object='held'),
                               dict(frames=[81, 99], object='rest')]))))
    run = SimpleNamespace(state=dict(stages=dict(timeline=dict(items=dict(v1=dict(attempts=[dict(dir=str(attempt))]))))))
    assert supported_frames(run, 'v1') == [[0, 11], [81, 99]]


def test_a_reopen_of_the_asset_may_carry_opening_edits_that_exist(tmp_path):
    request = tmp_path / 'opening.json'
    request.write_text(json.dumps(dict(schema='asset-opening-request/v1', name='hole')))
    reopen = record(tmp_path, id='seeds.batch.reopen', stage='seeds_review', point='seeds', kind='reopen', choice=None,
                    candidates=None, target=dict(stage='asset', scope='batch'), why='the source shows a hand hole')
    assert problems(dict(reopen, edits=[dict(kind='opening', request=str(request))])) == []
    assert any('request missing' in p for p in problems(dict(reopen, edits=[dict(kind='opening', request=str(tmp_path / 'no.json'))])))
    assert any('unknown edit kind' in p for p in problems(dict(reopen, edits=[dict(kind='stretch', request=str(request))])))
    assert any('only go with a reopen of the asset' in p
               for p in problems(dict(reopen, target=dict(stage='scene', scope='batch'), edits=[dict(kind='opening', request=str(request))])))
    request.write_text(json.dumps(dict(schema='something-else')))
    assert any('not an asset-opening-request' in p for p in problems(dict(reopen, edits=[dict(kind='opening', request=str(request))])))


def test_the_asset_sent_back_with_edits_applies_them_to_the_asset_it_had(tmp_path, monkeypatch):
    """P7 reopened by a seeds review with an opening request: no new calibration, the previous attempt's asset gets the
    opening (accepted by that review), then the shared-size export and audit run on the result."""
    from obj_retarget.pipeline import compute
    base_attempt, folder = tmp_path / 'asset' / '1', tmp_path / 'asset' / '2'
    base_attempt.mkdir(parents=True), folder.mkdir(parents=True)
    (base_attempt / 'outputs.json').write_text(json.dumps(dict(asset=str(tmp_path / 'asset_v001'), boards=['decisions.jpg'],
                                                               calibration='cal.json', acceptance='acc.json')))
    request = tmp_path / 'opening.json'
    request.write_text(json.dumps(dict(schema='asset-opening-request/v1', name='hole')))
    decision = tmp_path / 'reopen.json'
    decision.write_text(json.dumps([dict(kind='reopen', target=dict(stage='asset', scope='batch'), why='hand hole',
                                         edits=[dict(kind='opening', request=str(request))])]))
    state = dict(stages=dict(asset=dict(reopened=[str(decision)], items=dict(batch=dict(attempts=[
        dict(n=1, dir=str(base_attempt)), dict(n=2, dir=str(folder))])))))
    run = SimpleNamespace(state=state, outputs=lambda sid: dict(scene=str(tmp_path / 'scene.json')))
    calls = []

    def fake_tool(*args, timeout=None):
        calls.append([str(a) for a in args[1:]])
        if args[1] == 'opening':
            out = Path(args[4])
            (out / 'opening' / 'hole').mkdir(parents=True)
            (out / 'opening' / 'hole' / 'record.json').write_text('{}')
            return dict(asset=str(out), record=str(out / 'opening' / 'hole' / 'record.json'), board=str(out / 'board.jpg'))
        return dict(shared_scale='shared.json') if args[1] == 'export-scale' else dict(audit='audit.json')

    monkeypatch.setattr(compute, 'tool', fake_tool)
    compute.asset(run, 'batch', folder)
    assert [c[0] for c in calls] == ['opening', 'export-scale', 'audit']
    assert calls[0][1:3] == [str(tmp_path / 'asset_v001'), str(request)]       # on the asset it had, not a new fit
    out = json.loads((folder / 'outputs.json').read_text())
    assert out['asset'] == str(folder / 'asset_edit_01') and calls[1][1] == out['asset']
    assert out['boards'] == ['decisions.jpg', str(folder / 'asset_edit_01' / 'board.jpg')] and out['edits'][0]['kind'] == 'opening'
    authorization = json.loads((folder / 'asset_edit_01' / 'opening' / 'hole' / 'authorization.json').read_text())
    assert authorization['requested_by'] == str(decision) and authorization['visual_review'] is None
    assert not (folder / 'asset_edit_01' / 'opening' / 'hole' / 'review.json').exists()   # nobody has seen the board yet
    # a plain reopen computes the asset again; edits with no asset before them cannot be applied
    decision.write_text(json.dumps([dict(kind='reopen', target=dict(stage='asset', scope='batch'), why='shape')]))
    assert compute.asset_edits(run) == ([], None)
    decision.write_text(json.dumps([dict(kind='reopen', target=dict(stage='asset', scope='batch'), why='hole',
                                         edits=[dict(kind='opening', request=str(request))])]))
    state['stages']['asset']['items']['batch']['attempts'] = [dict(n=1, dir=str(folder))]
    with pytest.raises(RuntimeError, match='no earlier attempt'):
        compute.asset(run, 'batch', folder)


def test_accepting_seeds_after_an_opening_needs_its_board_opened(tmp_path):
    """The next seeds review accepts the asset only after it opened every new opening's board (named in viewed)."""
    board = tmp_path / 'opening_board.jpg'
    cv2.imwrite(str(board), np.zeros((4, 4, 3), np.uint8))
    run = SimpleNamespace(outputs=lambda sid: dict(edits=[dict(kind='opening', board=str(board))]))
    approve = record(tmp_path, id='seeds.batch.1', stage='seeds_review', point='seeds', kind='approve', checks=dict(ok=True),
                     verdict='accept', candidates=None, choice=None)
    assert accept.seeds_review(run, 'batch', {}, [approve])                        # the board was not among the viewed
    seen = dict(approve, viewed=approve['viewed'] + [dict(path=str(board))])
    assert accept.seeds_review(run, 'batch', {}, [seen]) == []
    no_edits = SimpleNamespace(outputs=lambda sid: {})
    assert accept.seeds_review(no_edits, 'batch', {}, [approve]) == []
    # the board only in another record of the review does not count: the accepting decision must have viewed it
    described = record(tmp_path, id='seeds.batch.2', stage='seeds_review', point='seeds', kind='describe', content={},
                       candidates=None, choice=None, viewed=[dict(path=str(board))])
    assert accept.seeds_review(run, 'batch', {}, [approve, described])
    # a reopen of the asset with what to do defers the review; a reopen the stage may not send (another stage) does not
    opening = tmp_path / 'another.json'
    opening.write_text(json.dumps(dict(schema='asset-opening-request/v1', name='another')))
    reopen = record(tmp_path, id='seeds.batch.3', stage='seeds_review', point='seeds', kind='reopen', candidates=None,
                    choice=None, target=dict(stage='asset', scope='batch'), why='another opening',
                    edits=[dict(kind='opening', request=str(opening))])
    assert accept.seeds_review(run, 'batch', {}, [reopen]) == []
    assert accept.seeds_review(run, 'batch', {}, [dict(reopen, target=dict(stage='video', scope='batch'))])


def test_openings_of_earlier_rounds_stay_on_the_list_to_review(tmp_path, monkeypatch):
    """A second reopen with edits carries the first round's openings in the asset's edits, so the final review must
    have seen both boards, not only the newest."""
    from obj_retarget.pipeline import compute
    first, folder = tmp_path / 'asset' / '2', tmp_path / 'asset' / '3'
    first.mkdir(parents=True), folder.mkdir(parents=True)
    (first / 'outputs.json').write_text(json.dumps(dict(asset=str(tmp_path / 'with_a'), boards=['a.jpg'],
                                                        edits=[dict(kind='opening', board='a.jpg')])))
    request = tmp_path / 'b.json'
    request.write_text(json.dumps(dict(schema='asset-opening-request/v1', name='b')))
    decision = tmp_path / 'reopen.json'
    decision.write_text(json.dumps([dict(kind='reopen', target=dict(stage='asset', scope='batch'), why='b',
                                         edits=[dict(kind='opening', request=str(request))])]))
    state = dict(stages=dict(asset=dict(reopened=[str(decision)], items=dict(batch=dict(attempts=[
        dict(n=2, dir=str(first)), dict(n=3, dir=str(folder))])))))
    run = SimpleNamespace(state=state, outputs=lambda sid: dict(scene='scene.json'))

    def fake_tool(*args, timeout=None):
        if args[1] == 'opening':
            out = Path(args[4]); (out / 'opening' / 'b').mkdir(parents=True)
            (out / 'opening' / 'b' / 'record.json').write_text('{}')
            return dict(asset=str(out), record=str(out / 'opening' / 'b' / 'record.json'), board='b.jpg')
        return dict(shared_scale='s.json') if args[1] == 'export-scale' else dict(audit='a.json')

    monkeypatch.setattr(compute, 'tool', fake_tool)
    compute.asset(run, 'batch', folder)
    out = json.loads((folder / 'outputs.json').read_text())
    assert [e['board'] for e in out['edits']] == ['a.jpg', 'b.jpg']


def test_the_asset_stage_passes_an_uncorrected_asset_for_the_seeds_review_to_see(tmp_path):
    """P7 publishes "accept" and "uncorrected" (the generated proportions, the size fitted): both pass the stage, the
    seeds review sees which; a refused correction does not."""
    asset = tmp_path / 'asset_v001'; (asset / 'object').mkdir(parents=True)
    (asset / 'object' / 'asset.json').write_text(json.dumps(dict(shared_scale=True)))
    scale = tmp_path / 'shared_scale.json'; scale.write_text(json.dumps(dict(status='automatic_checks')))
    audit = tmp_path / 'audit.json'; audit.write_text('{}')
    out = dict(asset=str(asset), audit=str(audit), shared_scale=str(scale), acceptance=str(tmp_path / 'acceptance.json'))
    for decision, passes in (('accept', True), ('uncorrected', True), ('reject', False), ('unverified', False)):
        (tmp_path / 'acceptance.json').write_text(json.dumps(dict(decision=decision, refused=['why'])))
        assert (accept.asset(None, 'batch', out, []) == []) == passes, decision


def test_a_reopen_of_the_asset_says_what_to_do_differently(tmp_path):
    """P7 is a computation: a seeds review's reopen carries openings or one part plan (with its why and, if justified,
    a pose gate); a plain reopen is refused at the review, and a plan reaches asset_fit correct."""
    from obj_retarget.pipeline import compute
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps(dict(schema='asset-fit-plan/v1', axis=2, parts=[])))
    opening = tmp_path / 'opening.json'
    opening.write_text(json.dumps(dict(schema='asset-opening-request/v1', name='hole')))
    reopen = record(tmp_path, id='seeds.batch.reopen', stage='seeds_review', point='seeds', kind='reopen', choice=None,
                    candidates=None, target=dict(stage='asset', scope='batch'), why='the base is too big for the head')
    good = dict(kind='plan', plan=str(plan), settings=dict(max_contour_px=6), why='pole and head fit, the base overhangs')
    assert problems(dict(reopen, edits=[good])) == []
    assert any('goes alone' in p for p in problems(dict(reopen, edits=[good, dict(kind='opening', request=str(opening))])))
    assert any('says why' in p for p in problems(dict(reopen, edits=[dict(good, why='')])))
    assert any('may set only' in p for p in problems(dict(reopen, edits=[dict(good, settings=dict(rests=1))])))
    run = SimpleNamespace(outputs=lambda sid: {})
    assert accept.seeds_review(run, 'batch', {}, [reopen])                          # sent back as it was: refused
    assert accept.seeds_review(run, 'batch', {}, [dict(reopen, edits=[good])]) == []
    args = compute.correct_args(SimpleNamespace(settings={}), good)
    assert args[:2] == ['--plan', str(plan)] and json.loads(args[3]) == dict(max_contour_px=6)
    assert compute.correct_args(SimpleNamespace(settings={}), None) == []


def test_the_orchestrator_sends_a_computation_back_only_with_edits_and_once_per_attempt(tmp_path):
    """send_back and retry go through reopen_requests: a reopen of the asset (a computation) without edits is not
    carried out even when the review's rounds run out, and two reopen records of one attempt count once."""
    from obj_retarget.pipeline.spec import MAIN_PREP, table
    attempt = tmp_path / 'attempt'; (attempt / 'decisions').mkdir(parents=True)
    me = SimpleNamespace(stages=table(MAIN_PREP))
    plan = tmp_path / 'plan.json'; plan.write_text(json.dumps(dict(schema='asset-fit-plan/v1', parts=[])))
    plain = record(tmp_path, id='seeds.batch.r', stage='seeds_review', point='seeds', kind='reopen', candidates=None,
                   choice=None, target=dict(stage='asset', scope='batch'), why='the base looks too big')
    (attempt / 'decisions' / 'a.json').write_text(json.dumps(plain))
    assert orchestrator.Run.reopen_requests(me, 'seeds_review', dict(dir=str(attempt))) == []
    edits = dict(plain, edits=[dict(kind='plan', plan=str(plan), why='the base overhangs')])
    (attempt / 'decisions' / 'b.json').write_text(json.dumps(edits))
    (attempt / 'decisions' / 'c.json').write_text(json.dumps(edits))
    found = orchestrator.Run.reopen_requests(me, 'seeds_review', dict(dir=str(attempt)))
    assert found == [('asset', str(attempt / 'decisions' / 'b.json'))]
    # a record that is not a valid decision (its fields, its plan file) is never carried out, not even by a stage failing
    for name, bad in (('d', {k: v for k, v in edits.items() if k != 'schema'}),
                      ('e', dict(edits, edits=[dict(kind='plan', plan='/no/plan.json', why='x')]))):
        for f in (attempt / 'decisions').glob('*.json'):
            f.unlink()
        (attempt / 'decisions' / f'{name}.json').write_text(json.dumps(bad))
        assert orchestrator.Run.reopen_requests(me, 'seeds_review', dict(dir=str(attempt))) == []
    reopen = record(tmp_path, id='seeds.batch.r', stage='seeds_review', point='seeds', kind='reopen', candidates=None,
                    choice=None, target=dict(stage='asset', scope='batch'), why='x', edits=edits['edits'])
    assert accept.seeds_review(SimpleNamespace(outputs=lambda s: {}), 'batch', {}, [reopen, dict(reopen, id='seeds.batch.r2')])
    for gate in (float('nan'), -1, 'six', True):
        bad = dict(reopen, edits=[dict(kind='plan', plan=str(plan), why='x', settings=dict(max_contour_px=gate))])
        assert any('positive number' in p for p in problems(bad)), gate


def test_the_loop_goes_on_in_the_checkout_the_batch_is_pointed_at(batch, tmp_path, monkeypatch):
    """batch.json's code pointed at another snapshot while the loop runs: the loop runs on from it in the same process
    (an exec with that checkout on PYTHONPATH, its own dropped); a missing or the same checkout changes nothing."""
    root = tmp_path / 'batch'
    _, script = batch
    r = script['new']()
    data = json.loads((root / 'batch.json').read_text())
    assert r.moved() is None                                    # no code recorded
    for path in (tmp_path / 'nowhere', orchestrator.REPO):
        (root / 'batch.json').write_text(json.dumps(dict(data, code=dict(path=str(path)))))
        assert r.moved() is None
    other = tmp_path / 'snapshot'; (other / 'obj_retarget' / 'pipeline').mkdir(parents=True)
    (root / 'batch.json').write_text(json.dumps(dict(data, code=dict(path=str(other)))))
    assert r.moved() == str(other.resolve())
    seen = {}

    def execve(exe, argv, env):
        seen.update(argv=argv, env=env)
        raise SystemExit
    monkeypatch.setattr(orchestrator.os, 'execve', execve)
    monkeypatch.setattr(orchestrator.sys, 'argv', ['/old/checkout/obj_retarget/pipeline/__main__.py', 'run', str(root)])
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join([str(orchestrator.REPO), '/extra']))
    with pytest.raises(SystemExit):
        r.follow(r.moved())
    assert seen['argv'][1:] == ['-B', '-m', 'obj_retarget.pipeline', 'run', str(root)]
    assert seen['env']['PYTHONPATH'].split(os.pathsep) == [str(other.resolve()), '/extra']
    assert (root / 'pipeline' / 'state.json').is_file()        # saved before the exec


def test_single_video_reopen_preserves_prior_apply_attempts(batch, tmp_path):
    """Reopening one video of a per-video stage with an apply step keeps prior apply attempts
    so current_paths() stays anchored to the registry that untouched videos were approved against."""
    _, script = batch
    r = script['new']()
    apply_dir = tmp_path / 'apply_prev'
    apply_dir.mkdir()
    prev_paths = str(apply_dir / 'paths.json')
    (apply_dir / 'outputs.json').write_text(json.dumps(dict(paths=prev_paths, redo=[])))
    r.state['stages']['look'] = dict(
        items=dict(v1=dict(status='accepted', attempts=[]), v2=dict(status='accepted', attempts=[])),
        apply=dict(status='accepted', attempts=[dict(n=1, dir=str(apply_dir))], answers=dict(v1='old')),
    )
    r.state['stages']['judge'] = dict(items=dict(batch=dict(status='accepted', attempts=[])))
    r.reopen('look', 'fix v1', scope='v1')
    look = r.state['stages']['look']
    assert look['items']['v1']['status'] == 'pending'
    assert look['items']['v2']['status'] == 'accepted'
    assert look['apply']['status'] == 'pending'
    assert len(look['apply']['attempts']) == 1
    assert look['apply']['attempts'][0]['dir'] == str(apply_dir)
    assert 'answers' not in look['apply']
    assert r.state['stages']['judge']['items']['batch']['status'] == 'pending'
