import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from obj_retarget.workflow.object_continuity import regularize, angular_steps


def trajectory(n=40):
    p = np.repeat(np.eye(4)[None], n, axis=0)
    p[:, 0, 3] = np.arange(n)*.02
    p[:, :3, :3] = Rotation.from_euler('z', np.arange(n)*3, degrees=True).as_matrix()
    return p


def energy(p):
    return (np.mean(np.diff(p[:, :3, 3], n=2, axis=0)**2)
            + np.mean(np.diff(angular_steps(p), axis=0)**2))


def test_smooth_fast_motion_is_retained_including_pi_crossing():
    p = trajectory(75)
    q, _ = regularize(p, 30, 1)
    np.testing.assert_allclose(q, p, atol=1e-7)


def test_jitter_is_reduced_without_freezing_moving_object():
    p = trajectory(); clean = p.copy(); rng = np.random.default_rng(4)
    p[:, :3, 3] += rng.normal(0, .02, (len(p), 3))
    p[:, :3, :3] = Rotation.from_rotvec(rng.normal(0, .08, (len(p), 3))).as_matrix() @ p[:, :3, :3]
    q, _ = regularize(p, 30, 1)
    assert energy(q) < energy(p)*.1
    assert np.linalg.norm(q[-1, :3, 3]-q[0, :3, 3]) > .7
    assert np.mean((q[:, :3, 3]-clean[:, :3, 3])**2) < np.mean((p[:, :3, 3]-clean[:, :3, 3])**2)


def test_static_interval_exactly_fixed_and_start_transition_continuous():
    p = trajectory(); anchor = p[0].copy(); p[:15] = anchor
    p[15:, 0, 3] -= .3
    q, report = regularize(p, 30, 1, fixed=[dict(start=0, end=14, pose=anchor)])
    np.testing.assert_array_equal(q[:15], np.repeat(anchor[None], 15, axis=0))
    assert report['fixed_frames'] == 15
    assert energy(q) < energy(p)


def test_occluded_spike_can_have_zero_observation_weight():
    p = trajectory(); p[20, 2, 3] = 20
    w = np.ones(len(p)); w[20] = 0
    q, _ = regularize(p, 30, 1, weights=w)
    assert abs(q[20, 2, 3]) < 1e-4


def test_world_coordinate_and_scale_equivariance():
    p = trajectory(25); p[12, 2, 3] += .1
    q, _ = regularize(p, 30, 1)
    t = np.eye(4); t[:3, :3] = Rotation.from_euler('xyz', [.4, .8, -.3]).as_matrix(); t[:3, 3] = [2, 3, 4]
    transformed = t @ p; transformed[:, :3, 3] *= 100
    out, _ = regularize(transformed, 30, 100)
    out[:, :3, 3] /= 100
    np.testing.assert_allclose(out, t @ q, atol=1e-4)


def test_rejects_invalid_or_overlapping_static_ranges():
    p = trajectory()
    with pytest.raises(ValueError):
        regularize(p, 30, 1, fixed=[dict(start=0, end=10, pose=p[0]), dict(start=5, end=15, pose=p[0])])
    with pytest.raises(ValueError):
        regularize(p, 30, 1, weights=np.full(len(p), -1.))
