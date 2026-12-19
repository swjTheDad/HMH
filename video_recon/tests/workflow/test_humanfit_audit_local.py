"""Local regressions that clip medians, sparse anchors and fixed-fps checks used to miss."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from obj_retarget.humanfit.audit import angular_steps, finger_limits, joint_errors, quality_findings, source_seconds


def test_one_source_finger_can_disagree_while_the_whole_hand_median_is_zero():
    from obj_retarget.humanfit.audit import source_digit_errors, source_hand_pixels
    n = 5
    xy = np.column_stack([np.arange(21) + 10., np.full(21, 12.)])
    clip = SimpleNamespace(valid=np.ones(n, bool), K=np.tile(np.eye(3), (n,1,1)),
                           keypoints=np.zeros((n,17,2)), keypoint_scores=np.zeros((n,17)),
                           people=np.ones((n,40,50), bool), object_mask=np.zeros((n,40,50), bool))
    clip.keypoints[:,9], clip.keypoint_scores[:,9] = xy[0], .9
    seen = source_hand_pixels([dict(dense=True, side='left', frame=f, keypoints=xy) for f in range(n-1)], n)
    joints = np.tile(np.c_[xy, np.ones(21)], (n,1,1))
    joints[:,3:5,1] += 12.                                 # only thumb tip and its preceding joint
    clip.object_mask[1,12,14] = True                     # thumb tip under the object
    clip.keypoints[2,10], clip.keypoint_scores[2,10] = xy[0], .95   # ambiguous wrist identity
    joints[3,:,:2] += [2., 3.]                           # a shared translation is not a finger-shape error
    e = source_digit_errors(clip, 'left', joints, seen)
    assert np.median(np.linalg.norm(joints[0,:,:2] - xy, axis=1)) == 0.
    assert e[0,0] == e[3,0] == 6. and np.all(e[0,1:] == 0.)
    assert np.isnan(e[1,0]) and np.isnan(e[2]).all() and np.isnan(e[4]).all()


def test_visible_joint_can_be_pulled_while_body_median_is_good():
    from obj_retarget.humanfit.keypoints import COCO, SMPLX_OF_COCO
    n = 8
    clip = SimpleNamespace(n=n, K=np.tile(np.eye(3), (n, 1, 1)), keypoints=np.zeros((n, 17, 2)),
                           keypoint_scores=np.ones((n, 17)), people=np.ones((n, 200, 200), bool), size=(640, 360))
    alone = np.zeros((n, 144, 3)); alone[..., 2] = 1
    final = alone.copy(); index = COCO.index('left_wrist')
    final[:, SMPLX_OF_COCO[index], 0] = 30
    rows = joint_errors(clip, final, alone)
    assert np.allclose(rows['pulled_joint_threshold_px'], 8)  # four percent of the person
    found = quality_findings(rows, np.ones(n, bool))
    assert len(found) == 1 and found[0]['joint'] == 'wrist' and found[0]['worst'] == 30
    assert found[0]['measurement']['alone_px'] == 0
    # Low confidence interrupts the SAME joint's consecutive support; no gap joining.
    rows['left_wrist_score'][2::3] = .2
    assert quality_findings(rows, np.ones(n, bool)) == []
    rows['left_wrist_score'][:] = 1
    valid = np.ones(n, bool); valid[2::3] = False
    assert quality_findings(rows, valid) == []
    # The shoulder dragged too, over an overlapping stretch: one finding for the arm, naming both joints.
    rows['left_shoulder_pulled_px'] = np.r_[[0.] * 3, [12.] * 5]; rows['left_shoulder_score'] = np.ones(n)
    found = quality_findings(rows, np.ones(n, bool))
    assert len(found) == 1 and found[0]['joints'] == ['shoulder', 'wrist'] and found[0]['tier'] == 'evidence'
    # Double all image coordinates/masks: threshold and errors double together.
    clip.people = np.ones((n, 400, 400), bool); clip.size = (1280, 720)
    assert np.allclose(joint_errors(clip, final, alone)['pulled_joint_threshold_px'], 16)


def test_a_free_arm_pulled_off_the_image_is_routed_to_local_repair_and_a_pulled_leg_is_found():
    from obj_retarget.humanfit.keypoints import COCO, SMPLX_OF_COCO
    n = 8
    clip = SimpleNamespace(n=n, K=np.tile(np.eye(3), (n, 1, 1)), keypoints=np.zeros((n, 17, 2)),
                           keypoint_scores=np.ones((n, 17)), people=np.ones((n, 200, 200), bool), size=(640, 360))
    alone = np.zeros((n, 144, 3)); alone[..., 2] = 1
    final = alone.copy()
    final[:, SMPLX_OF_COCO[COCO.index('right_wrist')], 0] = 30
    rows = joint_errors(clip, final, alone)
    rows['right_free'] = np.ones(n); rows['right_target_weight'] = np.r_[[.3, .2, .1], [0.] * 5]
    found = quality_findings(rows, np.ones(n, bool))
    assert len(found) == 1 and found[0]['hand_free_frames'] == list(range(n)) and found[0]['target_weight_max'] == .3
    assert 'humanfit_local' in found[0]['route'] and '"free_hand": "right"' in found[0]['route'] and 'object is fixed' not in found[0]['route']
    rows['right_free'][:4] = 0                                     # it held for the first half: both routes
    route = quality_findings(rows, np.ones(n, bool))[0]['route']
    assert route.startswith('Frames [4, 5, 6, 7]') and 'humanfit_local' in route and 'object is fixed' in route
    assert '"frames": [4, 7]' in route                             # the repair names the free frames, not the hold
    rows['right_free'][:] = 0
    assert 'humanfit_local' not in quality_findings(rows, np.ones(n, bool))[0]['route']
    # a knee pulled off its keypoint where the person fitted alone has it: pulled_leg, a body finding
    final = alone.copy(); final[:, SMPLX_OF_COCO[COCO.index('left_knee')], 1] = 25
    rows = joint_errors(clip, final, alone)
    found = quality_findings(rows, np.ones(n, bool))
    assert [(f['check'], f['side'], f['joint'], f['tier']) for f in found] == [('pulled_leg', 'left', 'knee', 'body')]
    clip.legs_completed = np.ones(n, bool)                         # legs completed standing: their knees are guesses
    assert quality_findings(joint_errors(clip, final, alone), np.ones(n, bool)) == []


def test_a_keypoint_the_object_hides_is_a_guess_and_a_visible_limb_is_checked_against_the_image():
    from obj_retarget.humanfit.fit import hidden_keypoints
    from obj_retarget.humanfit.keypoints import COCO, SMPLX_OF_COCO
    n = 6
    people = np.zeros((n, 200, 200), bool); people[:, 20:180, 80:120] = True          # the person, a column
    box = np.zeros((n, 200, 200), bool); box[:, 120:180, 60:140] = True              # a box in front of the legs
    people &= ~box
    kp = np.zeros((n, 17, 2)); kp[:, :, 0] = 100; kp[:, :, 1] = 60
    knee = COCO.index('left_knee'); kp[:, knee] = [100, 150]                          # on the box, no person round it
    wrist = COCO.index('right_wrist'); kp[:, wrist] = [119, 118]                     # a wrist at the box's edge, by the arm
    clip = SimpleNamespace(n=n, K=np.tile(np.eye(3), (n, 1, 1)), keypoints=kp, keypoint_scores=np.full((n, 17), .9),
                           people=people, object_mask=box, size=(640, 360))
    hide = hidden_keypoints(clip)
    assert hide[:, knee].all() and not hide[:, wrist].any() and hide.sum() == n
    # the audit: the hidden knee is not measured (no pulled, no limb finding); a visible ankle off the image is found
    # though the person alone is off with it
    alone = np.zeros((n, 144, 3)); alone[..., 2] = 1
    alone[:, SMPLX_OF_COCO, :2] = kp
    final = alone.copy()
    final[:, SMPLX_OF_COCO[knee], 1] += 40                                             # far off the guessed knee
    ankle = COCO.index('left_ankle'); kp[:, ankle] = [100, 100]
    final[:, SMPLX_OF_COCO[ankle], 1] = 100 + 30; alone[:, SMPLX_OF_COCO[ankle], 1] = 100 + 30
    rows = joint_errors(clip, final, alone, hide)
    assert np.isnan(rows['left_knee_px']).all() and (rows['left_knee_hidden'] == 1).all()
    found = quality_findings(rows, np.ones(n, bool))
    assert [(f['check'], f['side'], f['joint'], f['tier']) for f in found] == [('limb_off', 'left', 'ankle', 'body')]
    assert 'humanfit_local' in found[0]['route']
    # the joint's usual offset over the clip's clear frames (the person alone) explains a definition gap; the trigger stays
    assert found[0]['clip_offset_px'] == 30. and 'through this clip' in found[0]['route']
    from obj_retarget.humanfit.audit import clip_offset
    few = dict(rows, left_ankle_score=np.r_[np.full(4, .9), np.full(n - 4, .1)])
    assert clip_offset(few, 'left', 'ankle') is None                                 # too few clear frames to say
    # an arm off the image while its hand holds: the grip stays, the trunk may follow; evidence, not body
    final = alone.copy(); final[:, SMPLX_OF_COCO[COCO.index('right_shoulder')], 1] += 30
    off = alone.copy(); off[:, SMPLX_OF_COCO[COCO.index('right_shoulder')], 1] += 30      # the person alone off with it
    rows = joint_errors(clip, final, off, hide)
    rows['right_free'] = np.zeros(n); rows['right_target_weight'] = np.ones(n)
    found = [f for f in quality_findings(rows, np.ones(n, bool)) if f['check'] == 'limb_off' and f['side'] == 'right']
    assert [(f['side'], f['joint'], f['tier']) for f in found] == [('right', 'shoulder', 'evidence')]
    assert '"spine"' in found[0]['route'] and 'grip stays' in found[0]['route']


def test_zero_tip_coverage_including_no_owner_is_not_silent():
    from obj_retarget.humanfit.anchors import rows as anchor_rows
    n = 4
    clip = SimpleNamespace(n=n, object_pose=np.tile(np.eye(4), (n, 1, 1)),
                           hands={s: np.array(['hold'] * n) for s in ('left', 'right')})
    held = {s: dict(grip=np.array([0, 0, -1, -1]), tips=np.zeros((n, 5, 3)), weights=np.zeros((n, 5)))
            for s in ('left', 'right')}
    targets = {s: dict(weight=np.ones(n), digits=np.full(n, 3)) for s in held}
    rows = anchor_rows(clip, dict(vertices_camera=np.zeros((n, 10475, 3))), held, targets, 1)
    rows['left_palm_surface_mm'] = np.full(n, 2.)
    rows['right_index2_surface_mm'] = np.full(n, 20.)
    found = quality_findings(rows, np.ones(n, bool))
    assert len(found) == 2 and all(f['check'] == 'tips_uncovered' for f in found)
    assert found[0]['contact_interpretation'] == 'region_contact_present'
    assert found[1]['contact_interpretation'] == 'no_region_contact'
    assert found[0]['region_contact_frames']['palm'] == n
    assert found[1]['frames_without_region_contact'] == n


def test_vfr_so3_speed_and_invalid_edges():
    times = np.array([0., 1 / 30, .1, .2])
    rotations = Rotation.from_euler('z', [0, 20, 40, 60], degrees=True).as_matrix()
    step, speed = angular_steps(rotations, times, np.ones(4, bool))
    assert np.isnan(speed[0])
    assert np.allclose(step[1:], 20) and np.allclose(speed[1:], [600, 300, 200])
    _, speed = angular_steps(rotations, times, [True, False, True, True])
    assert np.isnan(speed[:3]).all() and speed[3] == pytest.approx(200)
    # Rotvec wrapping at pi is a small SO(3) motion, not a 358-degree jump.
    wrapped = Rotation.from_euler('z', [179, -179], degrees=True).as_matrix()
    assert angular_steps(wrapped, [0, .1], [True, True])[1][1] == pytest.approx(20)


def test_source_pts_are_required_and_frame_ids_select_source_timeline(monkeypatch):
    from obj_retarget.video_task import delivery
    monkeypatch.setattr(delivery, 'timeline', lambda _: dict(pts=np.array([10, 11, 13, 16]), time_base=[1, 30]))
    clip = SimpleNamespace(n=2, video='source.mp4')
    assert np.allclose(source_seconds(clip, dict(frame_ids=[1, 3])), [11 / 30, 16 / 30])
    with pytest.raises(ValueError, match='increasing'):
        source_seconds(clip, dict(source_pts=[3, 3], source_time_base=[1, 30], fps=30))


def test_finger_axes_limits_and_conservative_thumb_single_frame():
    axes = np.tile(np.eye(3), (15, 1, 1))
    limits = np.tile(np.deg2rad([[-25, 95], [-22, 22], [-12, 12]]), (15, 1, 1))
    rv = np.zeros((4, 15, 3)); rv[2, 0, 2] = np.deg2rad(30); rv[2, 12, 2] = np.deg2rad(30)
    angles, excess = finger_limits(rv, axes, limits)
    assert excess[2, 0, 2] == pytest.approx(18)
    rows = dict(left_finger_components_deg=angles, left_finger_limit_deg=excess)
    found = quality_findings(rows, np.ones(4, bool))
    assert len(found) == 1 and found[0]['digit'] == 'index' and found[0]['axis'] == 'twist'
    assert found[0]['interval'] == [2, 2]  # every frame, even isolated, and thumb gets 20-degree slack


def test_speed_needs_consecutive_edges_of_same_joint_or_one_extreme():
    n = 7
    speed = np.zeros((n, 15)); speed[1, 0] = 700; speed[2, 1] = 700
    rows = dict(left_finger_speed_deg_s=speed, left_finger_step_deg=speed / 60,
                left_transition=np.ones(n, bool), source_seconds=np.arange(n) / 30)
    assert quality_findings(rows, np.ones(n, bool)) == []
    speed[2, 0] = 700
    found = quality_findings(rows, np.ones(n, bool))
    assert found[0]['interval'] == [0, 2] and found[0]['trigger'] == 'sustained'
    speed[:] = 0; speed[5, 4] = 1400; rows['left_finger_step_deg'] = speed / 30
    found = quality_findings(rows, np.ones(n, bool))
    assert found[0]['peak_edge'] == [4, 5] and found[0]['trigger'] == 'isolated_extreme'
    assert found[0]['digit'] == 'middle' and found[0]['joint'] == 2


def test_finding_board_includes_peak_edge_and_both_boundaries(tmp_path):
    from obj_retarget.humanfit.boards import finding_boards
    rows = dict(left_wrist_speed_deg_s=np.zeros(8), source_seconds=np.arange(8) / 30)
    np.savez(tmp_path / 'rows.npz', **rows)
    folder = tmp_path / 'boards'; folder.mkdir()
    panel = np.zeros((300, 300, 3), np.uint8)
    scene = SimpleNamespace(clip=SimpleNamespace(n=8), source=lambda f, **kw: panel,
                            side=lambda f: panel, hand_close=lambda f, side, **kw: (panel, panel))
    finding = dict(check='wrist_speed', side='left', interval=[1, 6], peak_frame=4, peak_edge=[3, 4],
                   id='wrist_speed:left:1-6', worst=1400, trigger='isolated_extreme', transition=True)
    paths = finding_boards(scene, [finding], folder)
    assert {1, 3, 4, 6} <= set(finding['board_frames']) and len(paths) == 1
    # Many local windows must not become one unreadably tall board, or lose their peak frames.
    more = [dict(finding, id=f'wrist_speed:left:{i}') for i in range(4)]
    paths = finding_boards(scene, more, folder)
    assert len(paths) == 4 and len({f['board'] for f in more}) == 4


def test_contact_caption_keeps_palm_and_all_phalanges_visible():
    import cv2
    from obj_retarget.humanfit.boards import caption_lines
    text = 'NO TIP ANCHORS; ' + ' '.join(f'{d}{j}=123.4' for d in ('thumb', 'index', 'middle', 'ring', 'pinky')
                                      for j in (1, 2, 3)) + ' palm=1.2'
    lines = caption_lines(text, 1488)
    assert len(lines) > 1 and ' '.join(lines) == text
    assert all(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)[0][0] <= 1488 for line in lines)
