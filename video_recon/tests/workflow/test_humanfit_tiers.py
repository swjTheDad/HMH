import os
"""The strict hand check answers in three tiers, a finished hand is never solved again behind the agent's back, held
frames nobody declared are reported, and stretches that ask the same question are one finding."""
import copy
import json

import numpy as np
import pytest

from obj_retarget.humanfit.hand_feasibility import assess, regrade, tiers
from test_hand_acceptance import accepted
from test_handtrack import toy_body, toy_clip, track


def test_a_hidden_frame_is_neither_a_failure_nor_a_reason_to_doubt_the_rest():
    m, kw = accepted()
    kw['image']['observed'] = [True, False, True]                 # the hand hidden on one frame
    r = assess(m, **kw)
    assert r['verdict'] == 'pass' and r['solved']
    assert r['coverage']['image'] == pytest.approx(2 / 3, abs=1e-3) and r['coverage']['geometry'] == 1.
    assert r['coverage']['all'] == pytest.approx(2 / 3, abs=1e-3) and r['unknown_frames'] == [1]
    # nothing measured for a whole check: nothing can be said, which is not a pass
    r = assess(m, wrist=kw['wrist'], path=kw['path'])
    assert r['verdict'] == 'insufficient' and not r['solved'] and r['unmeasured'] == ['image']
    # one failing frame fails it, however much else is hidden
    m['gap_mm'][2] = 9.
    r = assess(m, **kw)
    assert r['verdict'] == 'fail' and r['failed_frames'] == [2]
    # invalid frames are outside the hand's state: they do not lower the coverage
    m, kw = accepted()
    m['valid'][0] = False
    r = assess(m, **kw)
    assert r['verdict'] == 'pass' and r['valid_frames'] == 2 and r['coverage']['image'] == 1.


def test_an_arm_seen_without_a_hand_reading_does_not_leave_the_frame_unknown():
    m, kw = accepted()
    value = np.array([[2., 3., np.nan], [2., 3., 1.], [2., np.nan, np.nan]])     # elbow px, wrist px, hand (a key's frame)
    kw['image'] = dict(value=value, limit=np.array([[12., 12., 3.]]), observed=np.isfinite(value), parts=['elbow', 'wrist', 'hand'])
    r = assess(m, **kw)
    assert r['verdict'] == 'pass' and r['checks']['image']['status'] == ['pass'] * 3
    assert r['checks']['image']['coverage_parts'] == dict(elbow=1., wrist=pytest.approx(.667, abs=1e-3), hand=pytest.approx(.333, abs=1e-3))
    value[0, 0] = 40.                                             # a seen part off the image still fails its frame
    r = assess(m, **kw)
    assert r['verdict'] == 'fail' and r['failed_frames'] == [0]


def test_a_saved_assessment_is_graded_again():
    m, kw = accepted()
    kw['image']['observed'] = [True, False, True]
    old = json.loads(json.dumps(assess(m, **kw)))
    old.update(verdict='unknown', solved=False)                   # as written before the tiers
    for key in ('coverage', 'unmeasured', 'valid_frames'):
        old.pop(key)
    graded = regrade(old)
    assert graded['verdict'] == 'pass' and graded['coverage']['image'] == pytest.approx(2 / 3, abs=1e-3)
    assert tiers(dict(a=dict(status=['pass', 'unknown']), b=dict(status=['unknown', 'unknown'])))['verdict'] == 'insufficient'


def judged_track(verdict, failed=(), n=7):
    """A finished hand sequence as handseq writes it: its verdict, and its solver's assessment."""
    tr = track(n, solved=verdict == 'pass')
    status = ['fail' if f in failed else 'pass' for f in range(n)]
    conflicts = [dict(frame=f, check='gap_mm', status='fail', value=8., threshold=4.,
                      contact=dict(id='c', part='pinky.pad.2', region='F1')) for f in failed]
    tr.meta.update(verdict=verdict, coverage=dict(all=1.), solver=dict(name='handseq', record=dict(feasible=dict(assessment=dict(
        verdict=verdict, failed_frames=list(failed), frames=list(range(n)), status=status, unmeasured=[],
        checks=dict(geometry=dict(status=status, failed_frames=list(failed), conflicts=conflicts)))))))
    tr.validate()
    return tr


@pytest.mark.parametrize('verdict,failed,action', [('pass', (), 'final'), ('insufficient', (), 'kept_unverified'),
                                                   ('fail', (2, 3, 4), 'kept_failed')])
def test_a_judged_hand_is_followed_as_written_whatever_its_verdict(verdict, failed, action):
    from obj_retarget.humanfit.handtrack import disposition
    from obj_retarget.humanfit.handtrack_audit import findings
    from obj_retarget.humanfit.pipeline import schedule
    tr = judged_track(verdict, failed)
    tr.arrays['rows'][:] = .2
    assert disposition(tr.meta)[0] == action

    def forbidden(*args):
        raise AssertionError('a finished hand must not be solved again')
    c = toy_clip(7)
    fingers, targets = schedule(c, toy_body(), [], [], .3, forbidden, [tr])
    assert np.allclose(fingers['right'], .2) and targets['right']['coverage'].all()
    assert targets['right']['solved'].all() == (verdict == 'pass')
    found = {f['check']: f for f in findings(c, targets)}
    if verdict == 'fail':
        f = found['track_failed']
        assert f['tier'] == 'contact' and f['intervals'] == [[2, 4]] and f['frames'] == 3
        assert 'pinky.pad.2@F1 3 frames' in f['route'] and 'humanfit_repair' in f['route'] and 'did not solve it again' in f['route']
    elif verdict == 'insufficient':
        assert found['track_unverified']['tier'] == 'evidence'
    else:
        assert 'track_failed' not in found and 'track_unverified' not in found


def test_an_initial_guess_still_runs_track():
    from obj_retarget.humanfit.handtrack import disposition
    from obj_retarget.humanfit.pipeline import schedule
    tr = track(solved=False)                                      # nothing judged it
    assert disposition(tr.meta) == ('refine', None)
    seen = []

    def refine(side, frames, grips, rows, position, rotation, phase):
        seen.append(frames.tolist())
        return rows, position, rotation
    schedule(toy_clip(7), toy_body(), [], [], .3, refine, [tr])
    assert seen == [list(range(7))]
    with pytest.raises(ValueError, match='verdict'):
        bad = track(); bad.meta['verdict'] = 'fail'; bad.validate()   # solved: true with a failing verdict


def test_held_frames_no_track_covers_are_reported():
    from obj_retarget.humanfit.handtrack_audit import findings
    from obj_retarget.humanfit.pipeline import schedule
    tr = judged_track('pass')
    tr.arrays['valid'][5:] = False                                # the sequence ends two held frames early
    c = toy_clip(7)
    _, targets = schedule(c, toy_body(), [], [], .3, None, [tr])
    assert targets['right']['holding'].all() and not targets['right']['weight'][5:].any()
    found = {(f['check'], f['side']): f for f in findings(c, targets)}
    assert found[('hold_undeclared', 'right')]['intervals'] == [[5, 6]] and found[('hold_undeclared', 'right')]['tier'] == 'contact'
    assert found[('hold_undeclared', 'left')]['intervals'] == [[0, 6]]     # the other hand holds and has no line at all
    assert 'add a line' in found[('hold_undeclared', 'right')]['route']


def test_stretches_that_ask_the_same_question_are_one_finding():
    from obj_retarget.humanfit.audit import expand, merge, summary
    make = lambda check, side, a, b, worst, tier, **extra: dict(dict(id=f'{check}:{side}:{a}-{b}', check=check, side=side, interval=[a, b],
                                                                      worst=worst, tier=tier, route=f'look at the {side} {check}'), **extra)
    found = [make('pulled_joint', 'left', 10, 14, 9., 'evidence', joint='elbow', peak_frame=12),
             make('pulled_joint', 'left', 40, 49, 21., 'evidence', joint='wrist', peak_frame=44, route='free there'),
             make('pulled_joint', 'right', 12, 15, 8., 'evidence', joint='wrist', peak_frame=13),
             make('held_depth', 'left', 20, 30, 18., 'depth'), make('held_depth', 'left', 60, 75, -25., 'depth'),
             make('finger_crossing', 'left', 20, 21, 1., 'contact'), make('finger_crossing', 'left', 50, 51, 1., 'contact'),
             make('hand_penetration', 'left', 5, 7, 7., 'soft'), make('hand_penetration', 'left', 9, 11, 14., 'contact')]
    merged = merge(found)
    by = {f['id']: f for f in merged}
    assert len(merged) == 7                                       # contact findings stay one per stretch, and a soft one apart
    pulled = by['pulled_joint:left:10-49x2']
    assert pulled['interval'] == [10, 49] and pulled['intervals'] == [[10, 14], [40, 49]] and pulled['frames'] == 15
    assert pulled['worst'] == 21. and pulled['joint'] == 'wrist' and pulled['route'] == 'free there'
    assert [p['id'] for p in pulled['parts']] == ['pulled_joint:left:10-14', 'pulled_joint:left:40-49']
    assert pulled['parts'][0]['route'] == 'look at the left pulled_joint' and 'route' not in pulled['parts'][1]
    assert by['held_depth:left:20-75x2']['worst'] == -25.
    strip = lambda f: {k: v for k, v in f.items() if k not in ('board', 'board_frames')}
    key = lambda f: f['id']
    assert sorted(map(strip, expand(merged)), key=key) == sorted(map(strip, found), key=key)      # nothing is lost
    assert sorted(merge(merged), key=key) == sorted(merged, key=key)                              # and merging again changes nothing
    result = summary(dict(frames=np.arange(80)), found)
    assert [f['tier'] for f in result['findings']] == ['contact'] * 3 + ['soft'] + ['evidence'] * 2 + ['depth']


def test_a_seated_person_is_held_up_by_the_seat_too():
    """Hips and knees at right angles, feet on the floor: the centre of mass lies well behind the feet. With the pelvis
    marked as resting (the semantics' body_support) it is over what holds the body up, in the audit and in the fit."""
    from pathlib import Path
    from types import SimpleNamespace
    import torch
    from obj_retarget.humanfit.balance import SOLE, measure, supports
    from obj_retarget.humanfit.body import Body
    model = Path(os.environ.get('HMH_SMPLX_MODEL', str(Path(os.environ.get('HMH_DATA_ROOT', 'data')) / 'models/smplx/SMPLX_MALE.pkl')))
    if not model.is_file():
        pytest.skip('SMPL-X model not installed')
    n = 3
    rotvec = np.zeros((n, 53, 3))
    rotvec[:, [1, 2], 0] = -np.pi / 2                             # thighs forward
    rotvec[:, [4, 5], 0] = np.pi / 2                              # shanks down
    c = SimpleNamespace(smplx_model=str(model), gender='male', n=n, betas=np.zeros(10), expression=np.zeros((n, 10)), scale=1.,
                        rotvec=rotvec)
    body = Body(c, 'cpu')
    with torch.no_grad():
        _, j = body(torch.eye(3).expand(n, 3, 3), body.tensor(rotvec), torch.zeros(n, 3), torch.arange(n))
    j = j.numpy().astype(float)
    floor_point = np.tile([0., j[0, list(SOLE), 1].min(), 0.], (n, 1))      # SMPL-X: y up; the floor under the soles
    normal = np.tile([0., 1., 0.], (n, 1))
    alone, feet = measure(j, floor_point, normal, 1.)
    assert alone.min() > 12. and (feet >= 1).all()                # centimetres behind the feet: a balance finding
    c.body_support = dict(pelvis=np.array(['fixed', 'fixed', 'free'], dtype=object))
    seated, held = measure(j, floor_point, normal, 1., resting=supports(c))
    assert seated[:2].max() < 1. and seated[2] == pytest.approx(alone[2]) and (held - feet).tolist() == [1, 1, 0]
    assert supports(SimpleNamespace(n=n))[1].shape == (n, 0)      # no annotation: the feet alone, as before


def test_body_support_is_read_in_its_form_and_never_guessed():
    from obj_retarget.humanfit.clip import resting_parts
    parts, how = resting_parts(dict(pelvis=[dict(start=2, end=4, state='fixed', surface='seat')], left_knee=[dict(start=0, end=1, state='free')]), 6)
    assert parts['pelvis'].tolist() == ['free', 'free', 'fixed', 'fixed', 'fixed', 'free'] and 'pelvis on 3 frames' in how
    parts, how = resting_parts(dict(intervals=[dict(start=0, end=5, state='seated', support='a seat')]), 6)
    assert (parts['pelvis'] == 'fixed').all() and how.startswith('read')
    for record in (dict(state='standing', notes='both feet'), dict(surface='floor', parts=['feet']), 'feet only', dict(pelvis='yes')):
        parts, how = resting_parts(record, 6)
        assert parts == {} and how.startswith('not understood')
    assert resting_parts({}, 6) == ({}, 'none') and resting_parts(None, 6) == ({}, 'none')
