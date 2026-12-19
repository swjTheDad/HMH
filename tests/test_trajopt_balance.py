"""The centre-of-mass planner keeps the zero-moment point supported and changes nothing it does not have to."""

import numpy as np
import pytest

from human2robot.trajopt import balance

FPS = 50.0
MARGIN = 0.02
FOOT = np.array([[0.10, 0.04], [0.10, -0.04], [-0.06, 0.04], [-0.06, -0.04]])  # sole corners around the ankle
LEFT, RIGHT = FOOT + [0.0, 0.10], FOOT + [0.0, -0.10]


def plan(com, corners):
    support = balance.Support.from_corners(corners)
    lever = balance.lever_arm(com, FPS)
    result = balance.plan(com[:, :2], lever, support, FPS, MARGIN, tolerance=0.002, follow=0.05, acceleration=0.5)
    assert result.zmp == pytest.approx(balance.zero_moment_point(result.path, lever))
    return result.path, support.margin(result.zmp)


def still(frames, xy, height=0.8):
    return np.c_[np.tile(xy, (frames, 1)), np.full(frames, height)]


def test_zero_moment_point_of_a_uniform_acceleration():
    t = np.arange(40) / FPS
    com = np.c_[0.5 * 1.2 * t**2, np.zeros(40), np.full(40, 0.8)]  # 1.2 m/s^2 forward at 0.8 m height
    zmp = balance.zero_moment_point(com[:, :2], balance.lever_arm(com, FPS))
    assert zmp[:, 0] - com[:, 0] == pytest.approx(-0.8 / balance.GRAVITY * 1.2, abs=1e-9)
    assert zmp[:, 1] == pytest.approx(0.0, abs=1e-12)


def test_a_balanced_motion_is_left_alone():
    com = still(60, [0.02, 0.0])
    path, margin = plan(com, [np.vstack([LEFT, RIGHT])] * 60)
    assert path == pytest.approx(com[:, :2], abs=1e-6) and margin.min() > MARGIN


def test_a_centre_of_mass_ahead_of_the_toes_is_brought_back_to_the_margin():
    com = still(120, [0.16, 0.0])  # 6 cm ahead of the toes, for good
    path, margin = plan(com, [np.vstack([LEFT, RIGHT])] * 120)
    assert margin[2:-2].min() > MARGIN - 0.004
    assert path[30:-30, 0] == pytest.approx(0.10 - MARGIN, abs=0.012)  # back to the margin, without a swing
    assert np.abs(path[:, 1]).max() < 1e-6


def test_a_step_is_prepared_before_the_foot_leaves():
    frames, lift, land = 150, 60, 90
    com = still(frames, [0.0, 0.0])  # the motion keeps the weight between the feet all the time
    corners = [RIGHT if lift <= t < land else np.vstack([LEFT, RIGHT]) for t in range(frames)]
    path, margin = plan(com, corners)
    assert margin[2:-2].min() > MARGIN - 0.004  # supported throughout, also on one foot
    assert path[lift, 1] < path[lift - 10, 1] < 1e-4  # on its way to the standing foot before the other lifts
    assert np.abs(path[[0, -1], 1]).max() < 0.02 and np.abs(path[:, 0]).max() < 0.02
    assert np.abs(path[:, 1]).max() < 0.11  # no further than the standing foot
    speed = np.linalg.norm(np.diff(path, axis=0), axis=1) * FPS
    assert speed.max() < 0.8  # a weight shift, not a jump


def test_a_foot_too_narrow_for_the_margin_puts_the_point_on_its_centre_line():
    narrow = np.array([[0.10, 0.015], [0.10, -0.015], [-0.06, 0.015], [-0.06, -0.015]])  # 3 cm wide
    com = still(100, [0.0, 0.012])
    path, margin = plan(com, [narrow] * 100)
    assert np.abs(path[25:-25, 1]).max() < 0.004 and margin[25:-25].min() > 0.011
