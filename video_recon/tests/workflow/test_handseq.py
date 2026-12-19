"""The sequence hands' pieces that need no clip: the line grammar, which reading is of which hand, the structured
timeline's flags, the options a video run sets and the command line."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from obj_retarget.humanfit.handseq import checks as C
from obj_retarget.humanfit.handseq import scene as SC
from obj_retarget.humanfit.handseq import spec as SP


def test_line_compiles_contacts_opposition_and_modes():
    line = dict(span=[10, 40], hand='left', contact='palm <-> fingers.pad @ F2; thumb.pad.2 @ F2', motion='hold', facing='back')
    seg = SP.compile_line(line)
    parts = [c['part'] for c in seg['contacts']]
    assert parts == ['palm', 'index.pad.1-2', 'middle.pad.1-2', 'ring.pad.1-2', 'pinky.pad.1-2', 'thumb.pad.2']
    assert {c['region'] for c in seg['contacts']} == {'F2'}
    assert seg['still'] and all(c['mode'] == 'surface' for c in seg['contacts'])     # hold: on the surface, kept still
    assert seg['oppose'] == [['palm', f'{d}.pad.1-2'] for d in SP.FINGERS]
    assert seg['facing'] == 'back' and seg['span'] == [10, 40]
    push = SP.compile_line(dict(span=[0, 5], hand='right', contact='index/middle.back.0-2 @ *', motion='attach'))
    assert [c['part'] for c in push['contacts']] == ['index.back.0-2', 'middle.back.0-2'] and push['oppose'] == []
    assert push['contacts'][0]['mode'] == 'attach' and not push['still']
    assert 'no opposition' in SP.describe(push)


def test_opposed_patches_can_name_separate_surfaces():
    line = dict(span=[3, 8], hand='left', motion='hold',
                contact='thumb.pad.2 @ F1 & B2 <-> index.pad.2:strip @ F2; palm @ B1')
    compiled = SP.compile_line(line)
    assert compiled['oppose'] == [['thumb.pad.2', 'index.pad.2']]
    assert [(c['part'], c['region'], c.get('spread')) for c in compiled['contacts']] == [
        ('thumb.pad.2', 'F1 & B2', None), ('index.pad.2', 'F2', 'strip'), ('palm', 'B1', None)]
    assert 'thumb.pad.2 on F1 & B2' in SP.describe(compiled)


@pytest.mark.parametrize('contact', ['palm F2', 'wrist @ F2', 'toe.pad @ F2', 'palm <-> thumb.pad <-> index.pad @ F2',
                                     'palm @ F2; palm @ F1 <-> thumb.pad @ F2', 'palm @ <-> thumb.pad @ F2'])
def test_line_rejects_what_it_cannot_mean(contact):
    with pytest.raises(ValueError):
        SP.compile_line(dict(span=[0, 1], hand='left', contact=contact))


def reading(frame, deg, axis='z', size=60.):
    kp = np.zeros((21, 2)) + [100. + frame, 100.]
    kp[1:] += np.random.default_rng(frame).normal(0, size / 3, (20, 2))
    return dict(frame=frame, kp=kp, size=size, turn=Rotation.from_euler(axis, deg, degrees=True))


def test_identity_chains_by_continuity_and_marks_the_odd_reading():
    bench = SimpleNamespace(arm_joints=None)
    own = [reading(f, 2. * f) for f in range(12)]
    own[6] = reading(6, 120.)                                   # a reading turned far off its neighbours: not this hand
    SC.identity(bench, own, [], 'left')
    assert own[6]['why'] == 'unlinked'
    assert all(r['why'] is None for k, r in enumerate(own) if k != 6)


def test_identity_restarts_the_chain_when_the_hand_really_turns():
    bench = SimpleNamespace(arm_joints=None)
    own = [reading(f, 0.) for f in range(10)] + [reading(f, 90.) for f in range(10, 20)]   # a regrip: a new, steady turn
    SC.identity(bench, own, [], 'right')
    assert sum(r['why'] == 'unlinked' for r in own) < 10
    assert all(r['why'] is None for r in own[:10])


def signal(n=60, a=0):
    f = np.arange(a, a + n)
    return dict(frames=f, readings=np.ones(n, int), weak=np.zeros(n, bool), visible=np.full(n, .8), behind=np.zeros(n),
                apart=np.zeros(n), obj_mm=np.full(n, 10.), slide_mm=np.full(n, 1.), gap_mm=np.full(n, 2.),
                palm=np.zeros((n, 32, 3), np.float32), side=np.full(n, 5.), side_scale=1.)


def test_timeline_flags_hidden_unread_and_resting_object():
    sig = signal()
    sig['visible'][20:40] = 0.                                  # hidden 20 frames
    sig['readings'][45:58] = 0                                  # in view, nothing read
    sig['obj_mm'][:18] = 0.                                     # the object rests before f18 and after f40
    sig['obj_mm'][41:] = 0.
    line = dict(span=[0, 59], hand='left', contact='palm @ F1', why='carried with both hands', confidence=.7)
    seg = C.segment(sig, line)
    what = {x['what']: x for x in seg['flags']}
    assert what['hidden_long']['frames'] == [20, 39] and seg['hidden'][0]['from_before'] == 19 and seg['hidden'][0]['from_after'] == 40
    assert what['shown_but_unread']['frames'] == [45, 57]
    assert what['early_start']['who'] == 'agent' and what['late_end']['frames'] == [40, 59]
    assert 'side_weak' not in what and seg['side']['side'] == 'front'
    assert seg['agent'] == dict(why='carried with both hands', confidence=.7)
    assert not any(x['confirmed'] for x in seg['flags'])


def test_timeline_marks_confirmed_flags_and_asks_the_solver_about_its_own():
    sig = signal()
    sig['side'][:] = 0.                                         # front/behind undecided
    sig['slide_mm'][:] = 6.                                     # the hand jitters on the object
    n = len(sig['frames'])                                      # and, by the audit's ruler, floats off it, sinks in,
    sig.update(contact_gap=np.full(n, 20.), skin_mm=np.zeros(n), flesh_mm=np.full(n, np.nan), crossing=np.zeros(n))
    sig['skin_mm'][10:14] = 12.; sig['flesh_mm'][30:33] = 8.; sig['crossing'][40:42] = 1.   # swallows it, goes through
    seg = C.segment(sig, dict(span=[5, 50], hand='right', contact='palm @ *', motion='hold', confirmed=['side_weak']))
    what = {x['what']: x for x in seg['flags']}
    assert what['side_weak']['confirmed'] and what['side_weak']['who'] == 'agent'
    assert what['jitter_on_object']['who'] == 'solver' and what['off_surface']['who'] == 'solver'
    assert what['skin_in_object']['frames'] == [10, 13] and what['object_in_flesh']['frames'] == [30, 32]
    assert what['finger_through']['frames'] == [40, 41] and all(what[k]['who'] == 'solver' for k in ('skin_in_object', 'object_in_flesh'))
    assert not what['jitter_on_object']['confirmed'] and seg['audit']['skin_mm'] == 12.
    faced = C.segment(sig, dict(span=[5, 50], hand='right', contact='palm @ *', facing='palm'))
    assert 'side_weak' not in {x['what'] for x in faced['flags']}  # the agent said which side the camera sees
    assert 'jitter_on_object' not in {x['what'] for x in faced['flags']}   # a surface line may slide on the object


def test_one_start_asks_nothing_about_the_side():
    sig = signal()
    del sig['side'], sig['side_scale']                          # the solver had one start: front and behind coincide
    seg = C.segment(sig, dict(span=[5, 50], hand='left', contact='palm @ F1'))
    assert seg['side']['side'] == 'one' and 'side_weak' not in {x['what'] for x in seg['flags']}


def test_patch_cover_and_hold_drift():
    assert C.covers('index.pad.1-2', 'index.pad.2') and C.covers('palm', 'palm') and C.covers('thumb.pad.2', 'thumb.pad.2')
    assert not C.covers('index.pad.1-2', 'index.pad.0') and not C.covers('index.pad.1-2', 'middle.pad.1')
    sig = signal()
    n = len(sig['frames'])
    sig['centres'] = np.zeros((n, 16, 3), np.float32); sig['scale'] = np.float32(1.)
    line = dict(span=[0, 59], hand='left', contact='index.pad.2 @ F1', motion='hold')
    i = C.S.PATCHES.index('index.pad.2')
    sig['centres'][:, i, 0] = np.linspace(0, .06, n)            # creeps 6 cm along the object over the hold
    assert 'drift_on_object' in {x['what'] for x in C.segment(sig, line)['flags']}
    assert 'drift_on_object' not in {x['what'] for x in C.segment(sig, dict(line, motion='surface'))['flags']}
    sig['centres'][:, i, 0] = 0.
    assert 'drift_on_object' not in {x['what'] for x in C.segment(sig, line)['flags']}


def test_a_hold_off_its_readings_asks_the_agent():
    sig = signal()
    sig['image'] = np.full(len(sig['frames']), .1); sig['image'][30:42] = .8      # kept on the object, off the image
    line = dict(span=[0, 59], hand='right', contact='palm @ F1', motion='hold')
    flag = [x for x in C.segment(sig, line)['flags'] if x['what'] == 'hold_off_image']
    assert flag and flag[0]['who'] == 'agent' and flag[0]['frames'] == [30, 41]
    assert not [x for x in C.segment(sig, dict(line, motion='surface'))['flags'] if x['what'] == 'hold_off_image']


def test_the_forearm_runs_from_the_shoulder_to_the_solved_wrist():
    import torch
    from obj_retarget.humanfit.handseq.solver import arm_from
    T = torch.tensor
    arm = dict(shoulder=T([[0., 0., 0.]] * 2), elbow=T([[.1, .3, 0.]] * 2), upper=.3, lower=.25)
    wrist = T([[.4, 0., 0.], [.9, 0., 0.]])                       # within reach, and beyond it
    elbow, fore = arm_from(arm, wrist)
    assert abs(float(elbow[0].norm()) - .3) < 1e-5 and abs(float((wrist[0] - elbow[0]).norm()) - .25) < 1e-5
    assert float(elbow[0, 1]) > 0                                 # swung to the body's elbow side
    assert torch.allclose(fore[0], torch.nn.functional.normalize(wrist[0] - elbow[0], dim=0))
    assert torch.allclose(fore[1], T([1., 0., 0.]), atol=1e-3)    # beyond reach: a straight arm toward the wrist


def test_a_hand_beyond_the_arms_reach_asks_the_agent():
    sig = signal()
    sig['beyond_cm'] = np.full(len(sig['frames']), -8.); sig['beyond_cm'][10:20] = 12.
    seg = C.segment(sig, dict(span=[0, 59], hand='left', contact='palm @ F1', motion='surface'))
    flag = [x for x in seg['flags'] if x['what'] == 'out_of_reach']
    assert flag and flag[0]['who'] == 'agent' and flag[0]['frames'] == [10, 19] and seg['beyond_reach_cm_max'] == 12.


def test_side_vote_saturates_wild_frames():
    sig = signal(40)
    sig['side'][:] = -1.                                        # every frame mildly behind
    sig['side'][0] = 1e6                                        # one wild frame for front
    vote = C.side_vote(sig, np.arange(40))
    assert vote['side'] == 'behind'


def test_video_options_are_solver_options():
    from obj_retarget.humanfit.handseq import run, solver
    assert set(run.VIDEO) <= set(solver.O)


def test_command_line_needs_its_arguments():
    from obj_retarget.humanfit.handseq.__main__ import main
    with pytest.raises(SystemExit):
        main(['solve', 'BENCH', 'LINES'])
    with pytest.raises(SystemExit):
        main(['bench', 'BENCH'])
    with pytest.raises(SystemExit):
        main(['review', 'BENCH', 'OUT', '--hand', 'left'])


def test_a_union_region_is_solved_per_alternative_with_one_choice_through_every_line():
    from obj_retarget.humanfit.handseq.run import alternatives, branch_segments
    assert alternatives('F2&B3-B6,F4&B3-B6') == ['F2&B3-B6', 'F4&B3-B6'] and alternatives('F1/F4&B7') == ['F1/F4&B7']
    segs = [dict(span=[0, 9], contacts=[dict(part='palm', region='F2&B3-B6,F4&B3-B6'), dict(part='index.pad.2', region='F2&B3-B7,F4&B3-B7')]),
            dict(span=[10, 19], contacts=[dict(part='palm', region='F2&B3-B6,F4&B3-B6')]),
            dict(span=[20, 29], contacts=[dict(part='thumb.pad.2', region='F1')])]
    out = branch_segments(segs)
    assert [label for label, _ in out][0] == 'as written' and len(out) == 3
    for (label, branch), face in zip(out[1:], ('F2', 'F4')):
        regions = [c['region'] for seg in branch for c in seg['contacts']]
        assert all(r.startswith(face) for r in regions[:3]) and regions[3] == 'F1', (label, regions)
    assert branch_segments([segs[2]]) == [('as written', [segs[2]])]


def test_the_solve_record_turns_into_the_agents_flags():
    from obj_retarget.humanfit.handseq.checks import record_flags
    frames = np.arange(40, 80)
    record = dict(forearm=dict(conflict_frames=list(range(50, 58)) + [70]),
                  contacts_off={'palm@F4&B3-B6#1': dict(frames=20, active=30, median_mm=9.4, arm_refused=40),
                                'index.pad.2@F4#1': dict(frames=3, active=30, median_mm=3.5, arm_refused=0),
                                'palm@F2#0': dict(frames=5, active=5, median_mm=6., arm_refused=2)},
                  branches=[dict(branch='as written', feasible=dict(verdict='fail', failing=30, frames=40)),
                            dict(branch='F4&B3-B6', feasible=dict(verdict='fail', failing=20, frames=40), forearm=dict(conflict=4))],
                  branch='F4&B3-B6')
    line = dict(span=[45, 75], contact='palm @ F2&B3-B6,F4&B3-B6; fingers.pad @ F2,F4', motion='hold')
    flags = {x['what']: x for x in record_flags(record, line, 1, frames)}
    assert flags['forearm_conflict']['frames'] == [50, 57]                     # the run of 8, not the lone frame 70
    assert 'palm@F4&B3-B6 9.4 mm' in flags['contact_refused']['ask'] and 'index.pad.2' not in flags['contact_refused']['ask']
    assert 'solved on F4&B3-B6' in flags['no_feasible_branch']['ask']
    parts_only = dict(span=[45, 75], contact='fingers.pad, thumb.pad @ F2&B8-B10', motion='hold')
    assert 'no_feasible_branch' not in {x['what'] for x in record_flags(record, parts_only, 1, frames)}
