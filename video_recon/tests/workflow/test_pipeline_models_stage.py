"""The models that do not read the object's name run beside the timeline, not after the object is named."""
import json
from pathlib import Path
from types import SimpleNamespace

from obj_retarget.pipeline import accept, compute, orchestrator, prompts, agents
from obj_retarget.pipeline.spec import MAIN_PREP, Point, Stage, table


def test_the_prompt_free_models_need_only_the_videos_and_perception_waits_for_them():
    stages = table(MAIN_PREP)
    assert stages['models'].needs == ('intake',) and stages['models'].run == 'compute'
    assert set(stages['perception'].needs) == {'object', 'models'}
    order = [s.id for s in MAIN_PREP]
    assert order.index('intake') < order.index('models') < order.index('timeline')
    assert 'models' in compute.STEPS and 'models' in accept.CHECKS


def test_the_models_request_names_no_prompt_and_asks_what_perception_asks(tmp_path, monkeypatch):
    asked = []

    def tool(module, command, request, out):
        asked.append((module, command, json.loads(Path(request).read_text())))
        return dict(paths=str(tmp_path / 'paths.json'))
    monkeypatch.setattr(compute, 'tool', tool)
    monkeypatch.setattr(compute, '_check_runtime_readable', lambda run, names, timeout_s=3.0: str(tmp_path / 'runtime.json'))
    run = SimpleNamespace(settings=dict(fixed=['human3r', 'sam3']), batch=dict(gpus=['0', '1'], videos=dict(a=dict(video='/a.mp4'), b=dict(video='/b.mp4'))),
                          videos=lambda: ['a', 'b'], outputs=lambda sid: dict(object_prompt='a box'))
    compute.models(run, 'batch', tmp_path)
    compute.perception(run, 'batch', tmp_path)
    early, late = asked[0][2], asked[1][2]
    assert early['models'] == ['human3r', 'da3', 'moge3'] and early['fixed'] == ['human3r']
    assert all('moving_object_prompt' not in v for v in early['videos']) and [v['id'] for v in early['videos']] == ['a', 'b']
    assert set(early['models']) < set(late['models']) and late['videos'][0]['moving_object_prompt'] == 'a box'
    # the same settings for the shared models: the cache keys perception computes are the ones the early stage filled
    assert {k: early.get(k) for k in ('moge3', 'runtime')} == {k: late.get(k) for k in ('moge3', 'runtime')}
    assert early['gpu'] == late['gpu']
    assert json.loads((tmp_path / 'outputs.json').read_text())['paths'] == str(tmp_path / 'paths.json')


def test_the_models_start_while_the_timeline_is_judged(tmp_path, monkeypatch):
    root = tmp_path / 'batch'
    (root / 'pipeline').mkdir(parents=True)
    (root / 'batch.json').write_text(json.dumps(dict(videos={'v1': {}}, gpus=['0'])))
    (root / 'pipeline' / 'pipeline.json').write_text(json.dumps(dict(schema='pipeline/v1')))
    stages = (Stage('intake', 'i'), Stage('models', 'm', needs=('intake',)),
              Stage('timeline', 't', scope='video', needs=('intake',), run='agent', tier='T1', points=(Point('timeline', 'describe'),)),
              Stage('perception', 'p', needs=('timeline', 'models')))
    started, finish = [], set()

    def start_compute(self, sid, item, attempt, step=None):
        started.append(sid)
        attempt['compute'] = dict(pid=2 ** 22 + 2)
        if sid in finish or sid == 'intake':
            Path(attempt['dir'], 'exit.json').write_text(json.dumps(dict(code=0)))
    monkeypatch.setattr(orchestrator.Run, 'compute', start_compute)
    monkeypatch.setattr(orchestrator.Run, 'issue', lambda self, text: None)
    monkeypatch.setattr(orchestrator.Run, 'finished_compute',
                        lambda self, sid, item, attempt, step='compute': 0 if (Path(attempt['dir']) / 'exit.json').is_file() else None)
    monkeypatch.setattr(accept, 'problems', lambda run, stage, item, attempt: [])
    monkeypatch.setattr(prompts, 'render', lambda run, stage, item, attempt: Path(attempt['dir']) / 'prompt.md')
    monkeypatch.setattr(prompts, 'backend_rules', lambda prompt, backend: None)
    launched = []
    monkeypatch.setattr(agents, 'launch', lambda tier, folder, message, cwd, thread=None, **kw: (
        launched.append(folder) or dict(tier=tier, pid=2 ** 22 + 1, events=str(Path(folder) / 'none.jsonl'), started=0, thread=thread, round=1), None))
    monkeypatch.setattr(agents, 'poll', lambda task, proc=None: 'running')
    run = orchestrator.Run(root, stages)
    for _ in range(4):
        run.step()
    status = {sid: next(iter(e['items'].values()))['status'] for sid, e in run.state['stages'].items()}
    assert started == ['intake', 'models'] and len(launched) == 1          # the models compute while the timeline's model works
    assert status == dict(intake='accepted', models='running', timeline='running')     # perception: not entered yet
