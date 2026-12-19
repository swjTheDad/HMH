"""One acceptance contract preserves contact modes and exposes missing evidence."""
import copy

import numpy as np
import pytest
import trimesh

from obj_retarget.humanfit.hand_feasibility import assess, body_image_evidence, regressions, require_declarations
from obj_retarget.humanfit.hand_path import bone_path
from obj_retarget.humanfit.objects import Geometry


def accepted():
    m = dict(frames=np.arange(3), valid=np.ones(3, bool),
             contacts=[dict(id='touch', part='palm', region='B1-B10', mode='surface')],
             active=np.ones((3, 1), bool), gap_mm=np.ones((3, 1)), attach_mm=np.full((3, 1), np.nan),
             oppose=np.full((3, 1), np.nan), contact_point=np.zeros((3, 1, 3)), contact_target=np.zeros((3, 1, 3)),
             skin_mm=np.zeros(3), skin_part=np.full(3, 'palm'), skin_vertex=np.zeros(3, int), skin_point=np.zeros((3, 3)),
             flesh_mm=np.zeros(3), flesh_applicable=np.ones(3, bool), flesh_point=np.zeros((3, 3)),
             crossing=np.zeros(3), crossing_digits=np.zeros((3, 5), bool), crossing_points=np.zeros((3, 5, 3)),
             wrist_mm=np.full(3, np.nan), wrist_applicable=np.zeros(3, bool))
    path = dict(status=np.full(3, 'pass'), failures=[], unresolved=[], gaps=[], interpolation='linear_joint_object')
    return m, dict(wrist=dict(value=np.zeros(3), limit=15.), image=dict(value=np.ones(3), limit=3.), path=path)


def test_single_failure_is_not_smoothed_or_marked_solved():
    m, kw = accepted()
    m['gap_mm'][1] = 9.
    r = assess(m, **kw)
    assert r['verdict'] == 'fail' and not r['solved']
    assert r['failed_frames'] == [1]
    assert r['checks']['geometry']['conflicts'][0]['contact']['id'] == 'touch'


def test_missing_or_occluded_image_abstains_and_reappearance_is_measured():
    m, kw = accepted()
    kw['image']['observed'] = [True, False, True]
    r = assess(m, **kw)
    # a hidden frame abstains: it is in the coverage, and neither a failure nor a reason to doubt the frames that show
    assert r['verdict'] == 'pass' and r['unknown_frames'] == [1] and r['coverage']['image'] == pytest.approx(.667, abs=1e-3)
    assert not r['failed_frames']
    assert r['checks']['image']['status'] == ['pass', 'unknown', 'pass']
    assert assess(m, wrist=kw['wrist'], path=kw['path'])['verdict'] == 'insufficient'      # no image evidence at all


def test_each_frame_can_supply_its_own_image_tolerance():
    m, kw = accepted()
    kw['image']['limit'] = [2., 3., 4.]
    kw['image']['value'] = [1., 3.5, 2.]
    result = assess(m, **kw)
    assert result['checks']['image']['failed_frames'] == [1]
    assert result['checks']['image']['limit'] == [[2.], [3.], [4.]]


def test_final_body_cannot_hide_bad_or_unobserved_fingers_behind_good_arm_pixels():
    m, kw = accepted()
    rows = dict(right_elbow_px=np.ones(3), right_wrist_px=np.ones(3),
                right_key_error=np.array([1., 4., np.nan]))
    kw['image'] = body_image_evidence(rows, 'right')
    result = assess(m, **kw)
    # a bad finger reading fails its frame whatever the arm; a frame without one passes on the arm it shows, and the
    # coverage says the fingers themselves were read on two frames of three
    assert result['checks']['image']['status'] == ['pass', 'fail', 'pass']
    assert result['checks']['image']['parts'] == ['elbow', 'wrist', 'hand']
    assert result['checks']['image']['coverage_parts']['hand'] == pytest.approx(.667, abs=1e-3)
    assert result['verdict'] == 'fail' and result['failed_frames'] == [1]


def test_missing_declaration_is_unknown_per_frame_without_hiding_known_failure():
    m, kw = accepted()
    m['skin_mm'][2] = 20.
    result = require_declarations(assess(m, **kw), [False, True, True])
    assert result['status'] == ['pass', 'unknown', 'fail']
    assert result['unknown_frames'] == [1] and result['failed_frames'] == [2]
    assert result['checks']['declaration']['status'] == ['pass', 'unknown', 'unknown']
    assert not result['solved']


@pytest.mark.parametrize('parts', ['index.pad.2', 'palm', 'index.pad.0-2'])
def test_press_support_and_hook_do_not_acquire_opposition(parts):
    m, kw = accepted()
    m['contacts'][0]['part'] = parts
    r = assess(m, **kw)
    assert r['solved'] and r['checks']['opposition']['failed_frames'] == []


def test_two_hands_on_the_same_region_are_independent():
    m, kw = accepted()
    assert assess(copy.deepcopy(m), **kw)['solved']
    assert assess(copy.deepcopy(m), **kw)['solved']


def test_regrip_does_not_extend_inactive_contacts():
    m, kw = accepted()
    m['active'][1] = False
    m['gap_mm'][1] = 100.
    assert assess(m, **kw)['solved']


def test_only_declared_opposition_is_required():
    m, kw = accepted()
    m['contacts'][0] = dict(id='pair', relation='oppose', a='a', b='b')
    m['oppose'][:] = 1.
    assert assess(m, **kw)['checks']['opposition']['failed_frames'] == [0, 1, 2]


def test_same_face_opposition_uses_energy_tolerance_not_normal_margin():
    import torch
    from obj_retarget.humanfit.handtrack import oppose_energy
    m, kw = accepted()
    a, b = torch.tensor([[0., 0., 0.]]), torch.tensor([[.01, 0., 0.]])
    normal = torch.tensor([[0., 1., 0.]])
    energy = float(oppose_energy(a, b, normal, normal))
    assert 1e-4 < energy < .3
    m['contacts'][0] = dict(id='pair', relation='oppose', a='a', b='b')
    m['oppose'][:] = energy
    result = assess(m, **kw)
    assert result['checks']['opposition']['limit'] == 1e-4
    assert result['checks']['opposition']['failed_frames'] == [0, 1, 2]
    assert not result['solved']


def test_wrist_violation_and_verified_fallback_are_explicit():
    m, kw = accepted()
    good = assess(m, **kw)
    kw['wrist']['value'][1] = 18.
    r = assess(m, fallback=good, **kw)
    assert not r['solved'] and r['failed_frames'] == [1]
    assert r['fallback'] == 'use_verified_smplx'
    assert regressions(good, r)[0]['check'] == 'wrist'


def test_shared_load_check_cannot_be_replaced_by_small_contact_gaps():
    m, kw = accepted()
    r = assess(m, support=dict(value=[1., np.nan, 0.], limit=.2, applicable=[True, True, False]), **kw)
    assert r['checks']['support']['status'] == ['fail', 'unknown', 'pass']
    assert not r['solved'] and r['failed_frames'] == [0] and r['unknown_frames'] == [1]
    assert any(x['check'] == 'support' for x in r['suggestions'])


def test_off_midpoint_thin_obstacle_is_found_between_clear_frames():
    mesh = trimesh.creation.box(extents=[.004, .1, .1])
    mesh.apply_translation([.017, 0, 0])
    j = np.zeros((2, 21, 3))
    j[0, :, 0], j[1, :, 0] = -.05, .05
    r = bone_path(j, Geometry(mesh.vertices, mesh.faces), 1.)
    assert r['status'].tolist() == ['fail', 'fail']
    assert all(x['frames'] == [0, 1] for x in r['failures'])
    assert any(0 < x['time_fraction'] < 1 for x in r['failures'])


def test_clear_motion_is_certified_without_moving_it_and_sparse_time_abstains():
    mesh = trimesh.creation.box(extents=[.04, .1, .1])
    j = np.zeros((2, 21, 3)); j[:, :, 1] = .2
    j[0, :, 0], j[1, :, 0] = -.05, .05
    original = j.copy()
    r = bone_path(j, Geometry(mesh.vertices, mesh.faces), .7)
    assert r['certified'] and not r['failures']
    np.testing.assert_array_equal(original, j)
    r = bone_path(j, Geometry(mesh.vertices, mesh.faces), .7, frame_ids=[0, 2])
    assert not r['certified'] and r['status'].tolist() == ['unknown', 'unknown']


def test_budget_exhaustion_is_not_clearance():
    mesh = trimesh.creation.box(extents=[.004, .1, .1])
    mesh.apply_translation([.017, 0, 0])
    j = np.zeros((2, 21, 3)); j[0, :, 0], j[1, :, 0] = -.05, .05
    r = bone_path(j, Geometry(mesh.vertices, mesh.faces), 1., max_depth=0)
    assert not r['certified'] and r['unresolved']


def test_open_hole_remains_passable_and_scene_scale_does_not_change_decision():
    mesh = trimesh.creation.annulus(r_min=.025, r_max=.045, height=.1)
    j = np.zeros((2, 21, 3))
    j[:, :, 0] = np.linspace(-.005, .005, 21)
    j[0, :, 2], j[1, :, 2] = -.09, .09
    for scale in (.4, 1.7):
        result = bone_path(j * scale, Geometry(mesh.vertices * scale, mesh.faces), scale)
        assert result['certified'] and not result['failures']


def test_native_seed_is_explicitly_unsolved_and_checks_provenance(tmp_path):
    import json
    from obj_retarget.humanfit.handseq.run import load_start
    path = tmp_path / 'seed.npz'
    ids = np.array([2, 3])
    np.savez(path, frame_ids=ids, rows=np.zeros((2, 15, 3)), position=np.zeros((2, 3)),
             rotation=np.repeat(np.eye(3)[None], 2, axis=0))
    meta = dict(schema='handseq-seed/v1', solved=False, usable_initial=True,
                side='right', object_motion='/some/object.npz', scale_s=.8)
    path.with_suffix('.json').write_text(json.dumps(meta))
    result = load_start(path, [1, 2, 3], side='right', object_motion='/some/object.npz', scale_s=.8)
    assert result['rows'].shape == (3, 15, 3)
    with pytest.raises(ValueError, match='other hand'):
        load_start(path, ids, side='left')
    with pytest.raises(ValueError, match='trajectory'):
        load_start(path, ids, object_motion='/another/object.npz')
    with pytest.raises(ValueError, match='scale'):
        load_start(path, ids, scale_s=1.)
    meta['usable_initial'] = False
    path.with_suffix('.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='diagnostic'):
        load_start(path, ids)


@pytest.mark.parametrize('route', ['key', 'hold'])
def test_body_restores_named_region_context_before_converting_a_reviewed_hand(monkeypatch, tmp_path, route):
    import json
    from types import SimpleNamespace
    from obj_retarget.humanfit import grasp, hands, handtrack, touchup
    from obj_retarget.humanfit.body import ELBOWS, WRISTS

    region = object()
    state = dict(edits=[dict(op='relate', parts=dict(palm='B1-B10'))])

    class Hand:
        def __init__(self, *args):
            self.f32 = np.asarray
            self.named = ['palm']

        def restore(self, value):
            self.edits = value['edits']
            return self

        def past_range(self):
            return []

        def fix(self, *args):
            return self

        def to_grip(self):
            assert self.regions is region
            return 'converted'

    monkeypatch.setattr(touchup, 'KeyHand', Hand)
    monkeypatch.setattr(touchup, 'seen_hand', lambda *args: np.ones((2, 2), bool))
    monkeypatch.setattr(hands, 'tolerance_px', lambda key: 1.)
    monkeypatch.setattr(handtrack, 'regions_for', lambda clip, scale: region)
    clip = SimpleNamespace(object_pose=np.eye(4)[None], K=np.eye(3)[None], people=np.ones((1, 2, 2)),
                           to_object=lambda frame, value: value)
    joints = np.zeros((1, 55, 3))
    joints[0, WRISTS['right'], 0] = 1.
    joints[0, ELBOWS['right'], 0] = 0.
    key = dict(name='reviewed', frame=0, keypoints=np.zeros((21, 2)))
    folder = tmp_path / key['name']; folder.mkdir()
    (folder / 'state.json').write_text(json.dumps(state))
    grip = SimpleNamespace(clip=clip, geo=object(), hand=object(), s=1., device='cpu', side='right',
                           start_joints=joints, keys=[key], key_tol=[1.], hand_mask=lambda k: np.ones((2, 2), bool),
                           o=dict(visible={}, touchup={}, key_hands=str(tmp_path)),
                           held=lambda hand, *args, **kwargs: hand)
    if route == 'key':
        hand, source = grasp.Grip.key_hand(grip, 0)
        assert source == 'agent'
        assert hand.to_grip() == 'converted'
    else:
        hand = grasp.Grip.from_hold(grip, (key, state, 'agent'))
    assert hand.regions is region
    np.testing.assert_array_equal(hand.forearm, [1., 0., 0.])
