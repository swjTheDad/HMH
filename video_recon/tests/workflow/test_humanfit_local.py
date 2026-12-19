"""Local repair of a humanfit run (humanfit/local.py): edits, free frames, bridging over time, the comparison."""
import numpy as np
import pytest
from types import SimpleNamespace

from scipy.spatial.transform import Rotation

from obj_retarget.humanfit import local


def edit(**extra):
    return dict(dict(frames=[3, 6], move=['right_arm'], why='the free wrist sits off the source keypoint', free_hand='right'), **extra)


def test_edits_are_checked_before_anything_runs():
    assert local.validate([edit()], 10)[0]['ignore'] == []
    for bad, match in ((dict(frames=[6, 3]), 'frames'), (dict(frames=[3, 10]), 'frames'), (dict(move=['tail']), 'move'),
                       (dict(why=' '), 'why'), (dict(free_hand='middle'), 'free_hand'), (dict(move=['left_arm']), 'needs right_arm'),
                       (dict(ignore=['elbow']), 'ignore'), (dict(follow='image'), 'follow'), (dict(colour='red'), 'unknown')):
        with pytest.raises(ValueError, match=match):
            local.validate([edit(**bad)], 10)
    with pytest.raises(ValueError, match='say what changes'):          # the same fit again changes nothing
        local.validate([dict(frames=[1, 2], move=['spine'], why='x')], 10)
    with pytest.raises(ValueError, match='non-empty'):
        local.validate([], 10)
    assert local.validate([dict(frames=[1, 2], move=['left_leg'], why='x', ignore=['left_knee'], bridge=True)], 10)[0]['bridge']


def test_a_free_hand_is_only_released_where_the_semantics_and_its_track_say_it_is_free():
    from types import SimpleNamespace
    clip = SimpleNamespace(n=8, valid=np.ones(8, bool), hands=dict(right=np.array(['hold'] * 3 + ['release'] + ['free'] * 4, dtype=object)))
    active = np.zeros((8, 2), bool); active[5, 1] = True                # its track still touches at frame 5
    targets = dict(right=dict(contact_active=active))
    free = local.free_frames(clip, targets, 'right', np.arange(2, 8))
    assert free.tolist() == [False, False, True, False, True, True]
    clip.valid[6] = False
    assert local.free_frames(clip, targets, 'right', [6, 7]).tolist() == [False, True]


def test_a_hand_keeps_its_target_unless_an_edit_releases_it_where_it_is_free():
    from types import SimpleNamespace
    n = 8
    clip = SimpleNamespace(n=n, valid=np.ones(n, bool), hands=dict(left=np.array(['hold'] * 5 + ['free'] * 3, dtype=object),
                                                                   right=np.array(['free'] * n, dtype=object)))
    targets = dict(left=dict(weight=np.r_[[1.] * 5, [.3, .2, .1]], contact_active=np.zeros((n, 0), bool)),
                   right=dict(weight=np.zeros(n), contact_active=np.zeros((n, 0), bool)))
    held = local.held_frames(clip, targets, [dict(frames=[3, 6], free_hand='left')])
    assert held['left'].tolist() == [True] * 5 + [False, False, True] and not held['right'].any()
    assert local.held_frames(clip, targets, [])['left'].tolist() == [True] * n


def test_bridging_carries_a_joint_across_the_window_from_its_two_ends():
    n = 10
    rotvec = np.zeros((n, 53, 3))
    rotvec[:, 19] = Rotation.from_rotvec(np.stack([np.linspace(0, .9, n), np.zeros(n), np.zeros(n)], 1)).as_rotvec()
    rotvec[4:7, 19] = [[2., 1., 0.]] * 3                                  # a wrong detection pulled the elbow away
    valid = np.ones(n, bool)
    out = local.bridged(rotvec, [19], 4, 6, valid)
    np.testing.assert_allclose(out[4:7, 19, 0], np.linspace(0, .9, n)[4:7], atol=1e-9)
    np.testing.assert_allclose(out[:, 18], rotvec[:, 18]) and np.testing.assert_allclose(out[:4], rotvec[:4])
    valid[7] = False                                                     # the next seen frame is 8
    out = local.bridged(rotvec, [19], 4, 6, valid)
    np.testing.assert_allclose(out[6, 19, 0], .3 + (.8 - .3) * 3 / 5, atol=1e-9)
    end = local.bridged(rotvec, [19], 7, 9, np.ones(n, bool))            # at the clip's end: the last frame before it
    np.testing.assert_allclose(end[7:, 19], np.repeat(rotvec[6:7, 19], 3, 0))


def test_the_comparison_names_findings_gone_kept_and_new_and_contact_that_got_worse():
    before = [dict(id='pulled_joint:right:109-113', check='pulled_joint', side='right', interval=[109, 113], worst=16.4),
              dict(id='keypoints:100-120', check='keypoints', side=None, interval=[100, 120], worst=9.),
              dict(id='stay:right:10-20', check='stay', side='right', interval=[10, 20], worst=12.)]
    after = [dict(id='keypoints:101-119', check='keypoints', side=None, interval=[101, 119], worst=8.),
             dict(id='hand_penetration:right:110-111', check='hand_penetration', side='right', interval=[110, 111], worst=6., tier='contact'),
             dict(id='stay:right:10-20', check='stay', side='right', interval=[10, 20], worst=12.)]
    found = local.compare_findings(before, after, 108, 115)
    assert [f['id'] for f in found['gone']] == ['pulled_joint:right:109-113']
    assert [f['id'] for f in found['kept']] == ['keypoints:100-120'] and found['kept'][0]['now'][0]['id'] == 'keypoints:101-119'
    assert [f['id'] for f in found['new']] == ['hand_penetration:right:110-111']        # the window only: stay is elsewhere
    n = 120
    rows_before = dict(right_tips=np.full(n, 3.), right_penetration_mm=np.zeros(n), left_grip_cm=np.full(n, np.nan))
    rows_after = dict(right_tips=np.full(n, 3.), right_penetration_mm=np.zeros(n), left_grip_cm=np.full(n, np.nan))
    rows_after['right_penetration_mm'][110] = 4.
    contact, worse = local.compare_contact(rows_before, rows_after, 108, 115)
    assert worse == ['right_penetration_mm'] and contact['right_penetration_mm'] == dict(before=0., after=4., worse_frames=[110])
    assert 'left_grip_cm' not in contact                                 # nothing measured there
    rows_after['right_penetration_mm'][110] = .5; rows_after['right_tips'][111] = 2.
    assert local.compare_contact(rows_before, rows_after, 108, 115)[1] == ['right_tips']   # a fingertip lost
    # frame by frame: a frame 2 -> 9 mm is worse though the window's deepest frame stays 12 mm before and after
    rows_before['right_penetration_mm'][[109, 112]] = [12., 2.]; rows_after['right_penetration_mm'][[109, 112]] = [12., 9.]
    rows_after['right_tips'][111] = 3.
    contact, worse = local.compare_contact(rows_before, rows_after, 108, 115)
    assert worse == ['right_penetration_mm'] and contact['right_penetration_mm']['worse_frames'] == [112]
    # the track's patch rows count too: an attach 4 -> 9 mm
    rows_before['right_track_attach_mm'] = np.full(n, 4.); rows_after['right_track_attach_mm'] = np.full(n, 4.)
    rows_after['right_track_attach_mm'][113] = 9.
    assert 'right_track_attach_mm' in local.compare_contact(rows_before, rows_after, 108, 115)[1]
    # a kept finding that got heavier is named
    heavier = local.compare_findings([dict(id='track_attach:right:110-114', check='track_attach', side='right', interval=[110, 114],
                                          worst=4., tier='contact')],
                                     [dict(id='track_attach:right:110-114', check='track_attach', side='right', interval=[110, 114],
                                           worst=9., tier='contact')], 108, 115)
    assert heavier['kept'][0].get('heavier') and heavier['kept'][0]['now'][0]['peak'] == 112


def test_the_verdict_puts_contact_first_and_reports_each_dimension():
    row = lambda before, after: dict(before=before, after=after)
    parts = dict(right_arm=dict(per_keypoint=dict(right_shoulder=row(6., 6.2), right_elbow=row(4., 2.2), right_wrist=row(17., 2.))))
    clean = dict(gone=[dict(id='pulled_joint:right:109-113', tier='evidence')], kept=[], new=[])
    assert local.verdict(parts, clean, []) == ('improved', dict(image=dict(better=['right_elbow', 'right_wrist']),
                                                                other=dict(better=['pulled_joint:right:109-113'])))
    assert local.verdict(parts, clean, ['right_tips']) == ('regressed', dict(contact=dict(worse=['right_tips']), image=dict(
        better=['right_elbow', 'right_wrist']), other=dict(better=['pulled_joint:right:109-113'])))    # contact first
    assert local.verdict(parts, dict(clean, new=[dict(id='contact:right:110-111', tier='contact')]), [])[0] == 'regressed'
    assert local.verdict(parts, dict(clean, new=[dict(id='pulled:110-111', tier='evidence')]), [])[0] == 'improved'
    jump = local.verdict(parts, dict(clean, new=[dict(id='jump:110-111', tier='body')]), [])
    assert jump[0] == 'mixed' and jump[1]['body'] == dict(worse=['jump:110-111'])               # better image, a jump: both shown
    heavy = dict(clean, kept=[dict(id='hand_penetration:right:110-111', tier='contact', heavier=True, now=[])])
    assert local.verdict(parts, heavy, [])[0] == 'regressed'
    # a collision from two stretches to three lighter frames, the other gone, a new hip flag: avoidance better, image worse
    traded = dict(gone=[dict(id='object:175-177', tier='body')], new=[dict(id='limb_off:left:leg:158-161', tier='body')],
                  kept=[dict(id='object:160-169', tier='body', worst=2.32, now=[dict(id='object:166-168', worst=1.57)])])
    word, dims = local.verdict({}, traded, [])
    assert word == 'mixed' and dims == dict(body=dict(worse=['limb_off:left:leg:158-161'], better=['object:160-169', 'object:175-177']))
    image = dict(right_arm=dict(per_keypoint=dict(right_elbow=row(2., 5.), right_wrist=row(12., 2.))))
    assert local.verdict(image, dict(gone=[], kept=[], new=[]), []) == ('mixed', dict(image=dict(worse=['right_elbow'], better=['right_wrist'])))
    off = dict(left_leg=dict(per_keypoint=dict(left_knee=row(3., 9.))))
    assert local.verdict(off, dict(gone=[], kept=[], new=[]), [])[0] == 'regressed'
    same = dict(right_arm=dict(per_keypoint=dict(right_wrist=row(3., 2.6))))
    assert local.verdict(same, dict(gone=[], kept=[], new=[]), []) == ('unchanged', {})


def test_the_comparison_does_not_score_readings_the_object_hides_or_the_edit_ignores(monkeypatch):
    from obj_retarget.humanfit import audit
    from obj_retarget.humanfit.keypoints import COCO
    n = 6
    clip = SimpleNamespace(keypoints=np.zeros((n, 17, 2)), keypoint_scores=np.ones((n, 17)))
    hide = np.zeros((n, 17), bool); hide[0, COCO.index('left_knee')] = True
    monkeypatch.setattr(audit, 'hidden', lambda c: hide)
    skip = local.unmeasured(clip, dict(frames=[2, 4], ignore=['left_ankle']))
    assert skip[0, COCO.index('left_knee')] and skip[2:5, COCO.index('left_ankle')].all() and not skip[1, COCO.index('left_ankle')]
    monkeypatch.setattr(audit, 'keypoints_uv', lambda c, J: np.full((n, 17, 2), 3.))
    e = local.errors(clip, None, ['left_knee', 'left_ankle'], .3, skip)
    assert np.isnan(e[0, 0]) and np.isnan(e[3, 1]) and np.isfinite(e[1]).all()


def test_keypoint_stats_give_each_keypoint_its_own_median():
    n = 6
    before = np.tile([[6., 17.]], (n, 1)); after = np.tile([[6.2, 2.]], (n, 1)); alone = np.tile([[3., 1.]], (n, 1))
    after[2, 1] = np.nan
    stats = local.keypoint_stats(before, after, alone, ['right_shoulder', 'right_wrist'], 1, 4)
    assert stats['right_wrist'] == dict(before=17., before_max=17., after=2., after_max=2., alone=1.)
    assert stats['right_shoulder']['after'] == 6.2 and local.keypoint_stats(before, after, None, ['a', 'b'], 0, 1)['a'].get('alone') is None


def test_window_stats_take_each_frames_worst_keypoint():
    values = np.full((10, 3), np.nan)
    values[3] = [1., 5., np.nan]; values[4] = [2., 9., 1.]; values[5] = [np.nan] * 3
    s = local.window_stats(values, 3, 6)
    assert s == dict(median_px=7., max_px=9., peak_frame=4)
    assert local.window_stats(values, 6, 9) is None
