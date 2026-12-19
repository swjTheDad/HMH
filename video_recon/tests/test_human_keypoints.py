import numpy as np
import pytest

from obj_retarget.human_keypoints import COCO_BODY, SMPLX_BODY, factor, moved, project


def scene(n=12, oversize=1.15, seed=0):
    """A body whose joints are drawn `oversize` times bigger than the keypoints (an overlay too big)."""
    rng = np.random.default_rng(seed)
    K = np.tile(np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]]), (n, 1, 1))
    joints = np.zeros((n, 22, 3))
    base = rng.normal(0, .25, (22, 3))
    base[:, 2] *= .2
    keypoints, scores = np.zeros((n, 17, 2)), np.full((n, 17), .9)
    for i in range(n):
        centre = np.array([rng.uniform(-.3, .3), rng.uniform(-.2, .2), rng.uniform(2.5, 3.5)])
        joints[i] = centre + base
        p = project(joints[i][list(SMPLX_BODY)], K[i])
        c = p.mean(0)
        keypoints[i, list(COCO_BODY)] = c + (p - c) / oversize
    return joints, K, keypoints, scores


def test_factor_finds_the_oversize():
    joints, K, kp, sc = scene(oversize=1.15)
    a, record = factor(joints, K, kp, sc)
    assert a == pytest.approx(1.15, rel=.02)
    assert record['frames_used'] == len(joints)
    assert record['shape_residual_px_after'] < record['shape_residual_px_before']


def test_moved_body_matches_the_keypoints_and_keeps_its_place():
    joints, K, kp, sc = scene(oversize=1.2)
    a, _ = factor(joints, K, kp, sc)
    centres = joints.mean(1)
    J = moved(joints, centres, a)
    a2, _ = factor(J, K, kp, sc)
    assert a2 == pytest.approx(1., abs=.02)
    for i in range(len(J)):                                    # the centre still projects where it did
        assert np.allclose(project(J[i].mean(0), K[i]), project(centres[i], K[i]), atol=1e-6)


def test_too_few_confident_frames_gives_no_factor():
    joints, K, kp, sc = scene(n=12)
    sc[:, :] = .2
    a, record = factor(joints, K, kp, sc)
    assert a is None and 'only 0 frames' in record['reason']


def test_shapes_must_agree():
    joints, K, kp, sc = scene(n=4)
    with pytest.raises(ValueError):
        factor(joints, K[:3], kp, sc)
