"""Regression tests for Joint V3 Stage A whole-body retargeting upgrades."""

from __future__ import annotations

import numpy as np

from human2robot.trajopt.config import Smoothness, TrajOptConfig
from human2robot.trajopt.terms import _heading


def test_heading_so2_antipodal_and_jacobian():
    """Signed SO(2) heading has exact Jacobian and does not vanish at 180 deg opposition."""
    rng = np.random.default_rng(42)
    yaws = np.array([0.0, 0.7, -1.2, np.pi, -0.5])
    angles = np.array([0.2, 0.7 + np.pi, -1.2 + 0.9, 0.0, -0.5 - 2.4])
    axis_xy = np.c_[np.cos(angles), np.sin(angles)]
    # Identity Jacobian wrt (ax, ay)
    jac_xy = np.zeros((len(yaws), 2, 2))
    jac_xy[:, 0, 0] = 1.0
    jac_xy[:, 1, 1] = 1.0

    res, jac = _heading(axis_xy, jac_xy, yaws)
    # Antipodal frames (indices 1 and 3) MUST have |res| ~= pi (not 0 like sin!) and non-zero gradient.
    assert abs(abs(res[1]) - np.pi) < 1e-6
    assert abs(abs(res[3]) - np.pi) < 1e-6
    assert np.linalg.norm(jac[1]) > 0.9
    assert np.linalg.norm(jac[3]) > 0.9

    # Finite-difference check on non-antipodal frames (indices 0, 2, 4).
    eps = 1e-6
    for idx in (0, 2, 4):
        for dim in range(2):
            a_p = axis_xy.copy()
            a_m = axis_xy.copy()
            a_p[idx, dim] += eps
            a_m[idx, dim] -= eps
            rp, _ = _heading(a_p, jac_xy, yaws)
            rm, _ = _heading(a_m, jac_xy, yaws)
            fd = (rp[idx] - rm[idx]) / (2 * eps)
            assert abs(fd - jac[idx, dim]) < 1e-5, f"idx={idx} dim={dim} fd={fd} analytic={jac[idx, dim]}"

    # Small-norm axis attenuation stays finite and bounded.
    tiny = rng.normal(scale=1e-4, size=(3, 2))
    r_tiny, j_tiny = _heading(tiny, np.zeros((3, 2, 2)), np.zeros(3))
    assert np.all(np.isfinite(r_tiny)) and np.all(np.isfinite(j_tiny))


def test_v3_config_defaults():
    cfg = TrajOptConfig()
    assert cfg.wrist_pos_free >= 0.03
    assert cfg.hip_yaw_comfort_rad < np.deg2rad(45.0)
    assert cfg.smoothness.arm_acc <= 180.0
    assert cfg.smoothness.terminal_vel_frames >= 3
    assert cfg.static_com_margin >= 0.010
    assert isinstance(cfg.smoothness, Smoothness)
