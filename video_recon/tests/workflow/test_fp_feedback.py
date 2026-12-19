import numpy as np
from scipy.spatial.transform import Rotation

from obj_retarget.workflow.fp_feedback import (
    Feedback, diverse_candidates, internal_pose, observation_quality,
)


def test_centered_pose_writeback_rotates_mesh_offset():
    source = np.eye(4)
    source[:3, :3] = Rotation.from_euler("xyz", [.2, -.5, 1.1]).as_matrix()
    source[:3, 3] = [.4, -.2, 1.3]
    centered = np.eye(4)
    centered[:3, 3] = [-.1, .08, -.3]
    internal = internal_pose(source, centered)
    np.testing.assert_allclose(internal @ centered, source, atol=1e-12)
    assert not np.allclose(internal[:3, 3], source[:3, 3] - centered[:3, 3])


def test_observation_confidence_independent_of_pose_and_guards_missing_mask():
    masks = np.ones((11, 10, 10), np.uint8)
    masks[5] = 0
    masks[6, :8] = 0
    obs = dict(masks=masks, depth=np.ones(masks.shape), reliable=np.ones(masks.shape, bool))
    confidence, area, support = observation_quality(obs)
    assert confidence[5] == 0 and area[5] == support[5] == 0
    assert confidence[6] < confidence[4]
    obs["poses_camera"] = np.full((11, 4, 4), np.nan)
    np.testing.assert_array_equal(observation_quality(obs)[0], confidence)


def test_occluded_pixels_do_not_force_shrinking_full_mesh():
    observed = np.zeros((1, 20, 20), np.uint8)
    observed[0, 5:15, 5:10] = 1
    people = np.zeros_like(observed)
    people[0, :, 10:] = 1
    full = np.zeros((20, 20), np.uint8)
    full[5:15, 5:15] = 1
    class Render:
        def render(self, pose, K):
            return full, np.ones_like(full, float), None
    obs = dict(masks=observed, people=people, depth=np.ones(observed.shape),
               reliable=np.ones(observed.shape, bool), K=np.eye(3)[None])
    row = Feedback(obs, Render(), 1.).evaluate(np.eye(4), 0)
    assert row["iou"] == 1.
    assert row["raw_iou"] == .5


def test_recovery_requires_persistent_observed_mismatch_and_cooldown():
    masks = np.ones((10, 6, 6), np.uint8)
    masks[3] = 0
    obs = dict(masks=masks, depth=np.ones(masks.shape))
    feedback = Feedback(obs, None, 1.)
    bad = dict(iou_after=.1)
    assert not feedback.needs_recovery(0, bad)
    assert not feedback.needs_recovery(1, bad)
    assert feedback.needs_recovery(2, bad)
    feedback.recovered()
    assert not feedback.needs_recovery(3, bad)
    for f in range(4, 10):
        assert not feedback.needs_recovery(f, bad)


def test_registration_candidates_keep_distinct_rotation_branches():
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    poses[:, :3, :3] = Rotation.from_euler("z", [0, 1, 90, 180], degrees=True).as_matrix()
    assert diverse_candidates(poses, [0., .01, .1, .2], 3, 1.) == [0, 2, 3]
