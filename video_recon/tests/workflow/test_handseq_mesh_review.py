from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from obj_retarget.humanfit.body import DIGITS, TIPS
from obj_retarget.humanfit.hands import openpose_of_body
from obj_retarget.humanfit.handseq import mesh_review as review, portfolio


def record():
    K = np.diag([100., 100., 1.])
    image = dict(status=['pass', 'fail'], failed_frames=[1],
                 samples=[dict(frame=1, K=K.tolist(), source_px=np.zeros((21, 2)).tolist(), limit_px=3., median_px=5.)])
    checks = {k: dict(status=['pass', 'pass'], failed_frames=[]) for k in review.PHYSICAL}
    return dict(opposing_hold_frames=[0, 1], feasible=dict(assessment=dict(frames=[0, 1], checks=dict(checks, image=image))),
                forearm=dict(conflict_frames=[], samples=dict(frames=[0, 1], status=['compatible', 'compatible'],
                                                            source=dict(wrist_visible=[True, True]))))


def test_only_held_image_failure_with_matching_wrist_is_deferred():
    good = record()
    assert review.deferred(good) == [1]
    for key in review.PHYSICAL:
        bad = deepcopy(good)
        bad['feasible']['assessment']['checks'][key]['failed_frames'] = [1]
        assert not review.deferred(bad)
    good['forearm']['samples']['source']['wrist_visible'][1] = False
    assert not review.deferred(good)
    good['forearm']['samples']['source']['wrist_visible'][1] = True
    good['opposing_hold_frames'] = [0]
    assert not review.deferred(good)


def test_group_recommends_image_only_review_without_calling_it_feasible():
    pending = dict(verdict='fail', deferred_image_frames=[1])
    assert portfolio.status(dict(left=pending, right=dict(verdict='pass'))) == review.PENDING
    assert portfolio.status(dict(left=pending, right=dict(verdict='fail'))) == 'refinement_failed'
    assert portfolio.status(dict(left=dict(verdict='pass', forearm=dict(conflict_frames=[1])))) == 'refinement_failed'


def test_final_mesh_repeats_the_same_21_pixels_and_tolerance():
    row = record()['feasible']['assessment']['checks']['image']['samples'][0]
    clip = SimpleNamespace(n=2, valid=np.ones(2, bool), K=np.array([row['K']] * 2),
                           people=np.ones((2, 64, 64), bool), object_mask=np.zeros((2, 64, 64), bool))
    joints = np.tile([.04, 0., 1.], (2, 127, 1))
    skin = np.tile([.04, 0., 1.], (2, 10475, 1))
    motion = dict(joints_camera=joints, vertices_camera=skin)
    old = review.body_dense(clip, 'left', motion, row)
    assert old['status'] == 'conflict' and old['final_median_px'] == 4.
    assert old['track'] == row and len(old['supported_over_limit']) == 21
    joints[1, openpose_of_body('left')] = [0., 0., 1.]
    for i, digit in enumerate(DIGITS):
        skin[1, TIPS['left'][digit]] = [i * .01, 0., 1.]
    new = review.body_dense(clip, 'left', motion, row)
    assert new['status'] == 'pass' and new['final_projected_px'][4::4] == [[float(i), 0.] for i in range(5)]
    clip.K[1, 0, 0] *= 2
    assert review.body_dense(clip, 'left', motion, row)['status'] == 'unassessed'
