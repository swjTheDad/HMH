"""Temporal evidence for uncertain arms, independent of side, camera motion and body scale."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from obj_retarget.humanfit import audit, limb_drift
from obj_retarget.humanfit.keypoints import COCO, SMPLX_OF_COCO


def example(side='left', reverse=False):
    n = 16
    joints = np.zeros((n, 60, 3)); joints[..., 2] = 4
    for s, sign in (('left', -1), ('right', 1)):
        for joint, p in (('shoulder', [.25 * sign, 1, 4]), ('elbow', [.35 * sign, .5, 4]),
                         ('wrist', [.35 * sign, 0, 4]), ('hip', [.18 * sign, 0, 4]),
                         ('knee', [.18 * sign, -.5, 4]), ('ankle', [.18 * sign, -1, 4])):
            joints[:, SMPLX_OF_COCO[COCO.index(s + '_' + joint)]] = p
    wrist = COCO.index(side + '_wrist')
    joints[5:, SMPLX_OF_COCO[wrist], 1] = 1
    scores = np.full((n, 17), .9); scores[5:, wrist] = .2
    if reverse:
        joints, scores = joints[::-1].copy(), scores[::-1].copy()
    clip = SimpleNamespace(n=n, K=np.tile([[100, 0, 100], [0, 100, 100], [0, 0, 1]], (n, 1, 1)),
                           keypoint_scores=scores, valid=np.ones(n, bool), size=(200, 200),
                           people=np.ones((n, 200, 200), bool),
                           hands={s:np.full(n, 'free', dtype=object) for s in ('left', 'right')})
    clip.keypoints = audit.keypoints_uv(clip, joints)
    return clip, joints, np.zeros((n, 17), bool)


def check(clip, joints, hide, targets=None):
    rows = audit.joint_errors(clip, joints, hide=hide)
    rows.update(limb_drift.measure(clip, joints, targets or {}, hide, np.full(clip.n, 8.)))
    return rows, limb_drift.findings(rows, clip.valid)


@pytest.mark.parametrize('side', ['left', 'right'])
@pytest.mark.parametrize('reverse', [False, True])
def test_weak_arm_drift_uses_clear_evidence_from_either_temporal_direction(side, reverse):
    clip, joints, hide = example(side, reverse)
    rows, found = check(clip, joints, hide)
    assert len(found) == 1 and found[0]['side'] == side and found[0]['joint'] == 'wrist'
    assert found[0]['interval'] == ([0, 10] if reverse else [5, 15])
    assert found[0]['anchor_frames'] == ([11] if reverse else [4])
    assert found[0]['worst'] > .9 and 'humanfit_local' in found[0]['route'] and '"bridge": true' in found[0]['route']
    # The detector and body-only could agree with this wrong pose: no body-only subtraction is needed.
    clip.keypoint_scores[:] = .2
    assert check(clip, joints, hide)[1] == []  # without a clear anchor the check abstains


def test_global_rotation_translation_and_scale_do_not_create_drift():
    clip, joints, hide = example()
    _, expected = check(clip, joints, hide)
    rotations = Rotation.from_euler('y', np.linspace(-25, 25, clip.n), degrees=True).as_matrix()
    moved = (np.einsum('nij,nkj->nki', rotations, joints) + np.linspace(0, .3, clip.n)[:, None, None]) * 3
    clip.keypoints = audit.keypoints_uv(clip, moved)
    _, found = check(clip, moved, hide)
    assert found[0]['interval'] == expected[0]['interval'] and found[0]['worst'] == expected[0]['worst']
    # A stable arm carried by the whole torso is quiet even with very large global motion.
    joints[5:] = joints[4]
    moved = np.einsum('nij,nkj->nki', rotations, joints)
    clip.keypoints = audit.keypoints_uv(clip, moved)
    assert check(clip, moved, hide)[1] == []


@pytest.mark.parametrize('state', ['hold', 'touch', 'contact', 'slide'])
def test_contact_declarations_keep_supported_arm_motion_outside_this_check(state):
    clip, joints, hide = example()
    clip.hands['left'][:] = state
    assert check(clip, joints, hide)[1] == []


@pytest.mark.parametrize('target', [dict(weight=np.ones(16)),  # legacy schedule
    dict(weight=np.ones(16), holding=np.ones(16, bool)),
    dict(weight=np.ones(16), holding=np.zeros(16, bool), contact_active=np.ones((16, 1), bool))])
def test_active_schedule_contacts_are_also_respected(target):
    clip, joints, hide = example()
    assert check(clip, joints, hide, dict(left=target))[1] == []


def test_invalid_or_contact_boundaries_and_short_fluctuations_do_not_borrow_anchors():
    clip, joints, hide = example()
    clip.valid[4] = False
    assert check(clip, joints, hide)[1] == []
    clip.valid[:] = True; clip.hands['left'][4] = 'hold'
    assert check(clip, joints, hide)[1] == []
    clip.hands['left'][:] = 'free'
    clip.keypoint_scores[7:, COCO.index('left_wrist')] = .4
    assert check(clip, joints, hide)[1] == []


def test_hidden_confident_guesses_are_not_anchors_and_seen_end_pose_is_allowed():
    clip, joints, hide = example()
    wrist = COCO.index('left_wrist')
    clip.keypoint_scores[:, wrist] = .9; hide[5:, wrist] = True
    found = check(clip, joints, hide)[1]
    assert len(found) == 1 and '"ignore": ["left_wrist"]' in found[0]['route']  # hidden points may be scored confidently
    hide[-3:, wrist] = False  # the later image supports the new pose
    assert check(clip, joints, hide)[1] == []
    hide[:] = True
    assert check(clip, joints, hide)[1] == []


def test_bad_or_out_of_image_anchor_fit_cannot_certify_an_unseen_pose():
    clip, joints, hide = example()
    clip.keypoints[:5, COCO.index('left_wrist'), 0] += 20
    assert check(clip, joints, hide)[1] == []
    clip.keypoints[:5, COCO.index('left_wrist'), 0] = -1
    assert check(clip, joints, hide)[1] == []


def test_drift_board_preserves_raw_source_side_view_and_clear_anchor(tmp_path):
    from obj_retarget.humanfit.boards import finding_boards
    clip, joints, hide = example()
    rows, found = check(clip, joints, hide)
    np.savez(tmp_path / 'rows.npz', **rows)
    folder = tmp_path / 'boards'; folder.mkdir()
    panel = np.zeros((300, 300, 3), np.uint8)
    raw, sides = [], []
    def source(f, **kw):
        if kw.get('alpha') == 0: raw.append(f)
        return panel
    def side(f):
        sides.append(f); return panel
    scene = SimpleNamespace(clip=clip, source=source, side=side)
    paths = finding_boards(scene, found, folder)
    assert len(paths) == 1 and {4, 5, 15} <= set(found[0]['board_frames'])
    assert raw == sides == found[0]['board_frames']
