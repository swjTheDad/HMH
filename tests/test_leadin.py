"""Every branch of the lead-in rule."""

import numpy as np

from human2robot.leadin import LeadInConfig, LeadInSignals, earliest_start

T = 40


def resting(**changes) -> LeadInSignals:
    """A clip that stands still with the object on its support; ``changes`` override single signals."""
    signals = {
        "object_gap": np.zeros(T),
        "object_held": np.zeros(T, bool),
        "foot_gap": np.zeros((T, 2)),
        "torso_tilt": np.full(T, 0.05),
        "pelvis_roll": np.zeros(T),
        "speed": np.zeros(T),
        "balance_margin": np.full(T, 0.05),
    }
    signals.update(changes)
    return LeadInSignals(**signals)


def test_a_clip_at_rest_starts_at_its_first_frame():
    result = earliest_start(resting())
    assert result.start == 0 and not result.synthesise and result.admissible.all()


def test_resting_contact_within_the_tolerance_is_support():
    """An object reconstructed 1.1 mm inside the floor and soles 1.5 mm above it are resting on it."""
    result = earliest_start(resting(object_gap=np.full(T, -0.0011), foot_gap=np.full((T, 2), 0.0015)))
    assert result.start == 0
    floating = earliest_start(resting(object_gap=np.full(T, 0.005)))
    assert floating.synthesise and floating.blocked_by["object"].all()


def test_the_object_must_be_supported_or_held():
    gap = np.r_[np.full(12, 0.03), np.zeros(T - 12)]  # still being put down for the first 12 frames
    assert earliest_start(resting(object_gap=gap)).start == 12
    held = np.zeros(T, bool)
    held[:12] = True  # ... unless a hand verifiably holds it
    assert earliest_start(resting(object_gap=gap, object_held=held)).start == 0


def test_both_feet_must_stand():
    gap = np.zeros((T, 2))
    gap[:9, 1] = 0.04  # the right foot is still in the air
    result = earliest_start(resting(foot_gap=gap))
    assert result.start == 9 and result.blocked_by["feet"][:9].all() and not result.blocked_by["feet"][9:].any()


def test_the_pose_must_be_admissible():
    config = LeadInConfig()
    tilt = np.r_[np.full(5, config.max_torso_tilt_rad + 0.1), np.full(T - 5, 0.1)]
    roll = np.r_[np.full(8, config.max_pelvis_roll_rad + 0.05), np.zeros(T - 8)]
    speed = np.r_[np.full(11, 3 * config.max_speed_m_s), np.zeros(T - 11)]
    margin = np.r_[np.full(15, -0.02), np.full(T - 15, 0.04)]
    assert earliest_start(resting(torso_tilt=tilt)).start == 5
    assert earliest_start(resting(pelvis_roll=roll)).start == 8
    assert earliest_start(resting(speed=speed)).start == 11
    assert earliest_start(resting(balance_margin=margin)).start == 15
    assert earliest_start(resting(torso_tilt=tilt, pelvis_roll=roll, speed=speed, balance_margin=margin)).start == 15


def test_a_clip_without_an_admissible_frame_asks_for_a_synthesised_lead_in():
    result = earliest_start(resting(speed=np.full(T, 1.0)))
    assert result.start is None and result.synthesise and not result.admissible.any()
    assert result.blocked_by["speed"].all() and not result.blocked_by["feet"].any()


def test_gravity_can_disprove_near_contact_or_confirm_a_small_resting_gap():
    measured = np.zeros(T, dtype=bool)
    measured[3:] = True
    gap = np.r_[np.zeros(3), np.full(T-3, .004)]
    result = earliest_start(resting(object_gap=gap, gravity_supported=measured))
    assert result.start == 3 and result.blocked_by["object"][:3].all()
