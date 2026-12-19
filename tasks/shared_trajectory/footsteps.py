"""Signed step width in each body's own horizontal hip frame."""

import numpy as np


def anchor_prior_sigma(sigma, frames):
    """An interval prior is an integral like the per-frame tracking objectives."""
    if frames <= 0:
        raise ValueError("Stance intervals must contain samples")
    return np.asarray(sigma) / np.sqrt(frames)


def wrap_angle(angle):
    """Principal SO(2) difference in [-pi, pi)."""
    return (np.asarray(angle, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


def anchor_error(prior, current):
    """Anchor residual (dx, dy, wrap(dyaw)) invariant to 2*pi unwrap sheets."""
    delta = np.asarray(prior, dtype=np.float64) - np.asarray(current, dtype=np.float64)
    delta[..., 2] = wrap_angle(delta[..., 2])
    return delta


def anchors_from_motion(opt, poses):
    """Initialize interval anchors from all observed poses, aligned to the prior's 2*pi sheet."""
    positions, rotations = opt.ankle_states(poses)
    anchors = opt.anchors.copy()
    for k, segment in enumerate(opt.gait.segments):
        first, last, side = segment["start"], segment["end"], segment["side"]
        anchors[k, :2] = np.median(positions[first:last, side, :2], axis=0)
        raw_yaw = float(
            np.median(
                np.unwrap(np.arctan2(rotations[first:last, side, 1, 0], rotations[first:last, side, 0, 0]))
            )
        )
        prior_yaw = float(opt.anchors_prior[k, 2])
        anchors[k, 2] = prior_yaw - float(wrap_angle(prior_yaw - raw_yaw))
    return anchors


def width_system(points, jacobian=None, *, reference_axis=None):
    """Left/right hips and ankles, in body or supplied source heading.

    Both frames are needed: body-only width can be satisfied by rotating the
    pelvis away from the human while keeping an invented crossing in place.
    """
    hip = points[0, :2] - points[1, :2] if reference_axis is None else np.asarray(reference_axis)
    span = np.linalg.norm(hip)
    if span < 1e-8:
        raise ValueError("Horizontal hip span is degenerate")
    axis = hip / span
    feet = points[2, :2] - points[3, :2]
    width = float(axis @ feet)
    if jacobian is None:
        return width
    axis_jacobian = (
        (np.eye(2) - np.outer(axis, axis)) @ (jacobian[0, :2] - jacobian[1, :2]) / span
        if reference_axis is None
        else np.zeros((2, jacobian.shape[-1]))
    )
    derivative = axis @ (jacobian[2, :2] - jacobian[3, :2]) + feet @ axis_jacobian
    return width, derivative


def width_bounds(normalized, sole_width, uncertainty):
    """Retain source crossing when present; disallow invented cross-steps.

    The lower bound is capped by the physical sole width so a wide human
    step does not become a compulsory wide robot step. The full source width
    remains a soft target. Both values depend on morphology and source data.
    """
    reference = np.array([width_system(frame[[8, 9, 12, 13]]) for frame in normalized])
    return reference, np.minimum(sole_width, reference) - uncertainty
