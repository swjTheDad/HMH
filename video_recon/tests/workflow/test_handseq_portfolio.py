"""Whole interaction plans, semantic vetoes and solve budgets."""
from types import SimpleNamespace

import numpy as np
import pytest

from obj_retarget.humanfit.handseq import plans, portfolio, run
from obj_retarget.workflow.io import read, write


def line(side='left', span=(2, 8), region='F1', **fields):
    return dict(dict(hand=side, span=list(span), motion='hold', contact=f'palm @ {region}'), **fields)


def candidate(name, left=(), right=None, span=(2, 8)):
    hands = {s: list(rows) for s, rows in (('left', left), ('right', right)) if rows is not None}
    return dict(id=name, span=list(span), hands=hands,
                evidence=dict(source_frames=[4], observed='forearm', inferred='palm placement', unknown='fingers'))


def test_coupled_patch_compiles_and_keeps_neighboring_frames():
    value = dict(lines=[line('left', (0, 10), alternatives=['right edge']), line('right')],
                 candidates=[candidate('paired', [line(span=(3, 7), region='F2|F3', motion='surface')], [])])
    base, trial = plans.expand(value, 12)
    assert base['lines'][0]['alternatives'] == ['right edge']
    assert trial['changed_hands'] == ['left', 'right']
    assert [l['span'] for l in plans.by_hand(trial['lines'], 'left')] == [[0, 1], [2, 2], [3, 7], [8, 8], [9, 10]]
    assert [l['motion'] for l in plans.by_hand(trial['lines'], 'right')] == ['free']
    assert plans.describe(trial)['region_unions'] == ['F2|F3']
    from obj_retarget.contact_audit.native import plan_claims
    assert all(not c['contact'] for c in plan_claims(trial['lines'], 12) if c['side'] == 'right')


def test_candidate_requires_real_in_span_changes():
    value = dict(lines=[line()], candidates=[candidate('just_words', [line(why='another note')])])
    _, trial = plans.expand(value, 12)
    assert trial['changed_hands'] == []
    value['candidates'][0]['hands']['left'][0]['span'] = [1, 8]
    with pytest.raises(ValueError, match='inside the candidate interval'):
        plans.expand(value, 12)


@pytest.fixture
def solver(tmp_path, monkeypatch):
    """Exercise portfolio control with deterministic native receipts."""
    from obj_retarget.humanfit import keys
    paths = {k: str(tmp_path / k) for k in ('body_only', 'object')}
    for path in paths.values():
        write(path, dict(synthetic=True))
    write(tmp_path / 'keys.json', dict(sources=paths))
    bench = SimpleNamespace(K=np.zeros((12, 3, 3)), poses=np.tile(np.eye(4), (12, 1, 1)), s=1., fps=30.,
                            sources=paths)
    monkeypatch.setattr(keys, 'open_bench', lambda *a: (dict(sources=paths), bench))
    monkeypatch.setattr(portfolio, 'comparison_boards', lambda *a: [])
    calls, cached = [], {}

    def execute(folder, file, out, **options):
        calls.append(file.parent.name)
        reports = {}
        out.mkdir()
        for row in read(file):
            s = row['hand']
            key = (s, row['contact'])
            reused = cached.get(key)
            if s in options['reuse_only']:
                assert reused, 'a completed hand must be reused within the budget'
            cached[key] = file.parent.name
            track = out / f'{s}.npz'
            np.savez(track, frame_ids=np.arange(12), position=np.zeros((12, 3)))
            failed = not row['contact'].endswith('F2')
            write(track.with_suffix('.json'), dict(side=s))
            reports[s] = dict(track=str(track), seconds=0. if reused else 1., reused_from=reused,
                              feasible=dict(assessment=dict(verdict='fail' if failed else 'pass', frames=list(range(12)),
                                                            failed_frames=[4] if failed else [])))
        return reports

    monkeypatch.setattr(run, 'solve', execute)
    monkeypatch.setattr(portfolio.hooks, 'before_solve', lambda *a, **k: dict(status='not_assessed', findings=[]))
    return calls, tmp_path


def test_group_cannot_be_manufactured_from_individual_successes(tmp_path, solver):
    calls, bench = solver
    value = dict(lines=[line(), line('right')],
                 candidates=[candidate('left_only', [line(region='F2')]),
                             candidate('right_only', None, [line('right', region='F2')]),
                             candidate('paired', [line(region='F2')], [line('right', region='F2')])])
    result = portfolio.solve(bench, value, tmp_path / 'short', max_candidates=2)
    assert result['hand_tracks'] is None and result['status'] == 'no_feasible_plan_within_budget'
    assert result['plans'][-1]['status'] == 'budget_skipped'
    assert calls == ['baseline', 'left_only', 'right_only']
    assert read(result['candidate_comparison'])['hand_solves'] == 4
    result = portfolio.solve(bench, value, tmp_path / 'long', max_candidates=3)
    assert result['selected'] == 'paired' and result['hand_tracks'].endswith('/paired/track')
    r = read(result['candidate_comparison'])
    assert r['plans'][-1]['adopted'] and all(r['plans'][-1]['hands'][s]['reused_from'] for s in ('left', 'right'))


def test_visible_source_conflict_vetoes_a_plan_before_refinement(tmp_path, solver, monkeypatch):
    calls, bench = solver
    def source(bench, lines, out, **kwargs):
        bad = any(l.get('facing') == 'palm' for l in read(lines))
        return dict(status='contradictions' if bad else 'no_measured_contradiction',
                    findings=[{'field':'facing'}] if bad else [])

    monkeypatch.setattr(portfolio.hooks, 'before_solve', source)
    value = dict(lines=[line(region='F2', facing='palm')],
                 candidates=[candidate('back', [line(region='F2', facing='back')])])
    result = portfolio.solve(bench, value, tmp_path / 'out')
    assert calls == ['back'] and result['selected'] == 'back'
    assert result['plans'][0]['status'] == 'source_conflict'
    assert read(result['candidate_comparison'])['source_discrimination'] == 'source_contradictions'
    value['candidates'][0]['hands']['left'][0]['contact'] = 'palm @ F3'
    result = portfolio.solve(bench, value, tmp_path / 'failed')
    receipt = read(result['candidate_comparison'])
    assert result['selected'] is None
    assert receipt['source_discrimination'] == 'source_contradictions'
    assert receipt['plans'][1]['geometry_status'] == 'refinement_failed'
