"""Source-only support inference; no task-specific step times or root offsets."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

from human2robot.retarget.omni.interaction import KEYPOINT_NAMES


def smooth(x, fps, seconds=0.25):
    n = min(len(x), max(3, round(fps * seconds)))
    n -= 1 - n % 2
    return savgol_filter(x, n, min(2, n - 1), axis=0) if n >= 3 else x.copy()


def intervals(mask):
    changes = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))


@dataclass
class GaitReference:
    contacts: np.ndarray
    confidence: np.ndarray
    segments: list
    segment_ids: np.ndarray
    positions: np.ndarray
    yaw: np.ndarray
    human: np.ndarray
    report: dict


def infer_contacts(human, fps):
    """Decode whole-clip support evidence with a minimum-duration state model.

    A low foot alone is insufficient. Planar speed remains in the evidence even
    when monocular motion is noisy. Short gaps are decided by sequence costs,
    never filled by forcing the lower foot to be a stationary support.
    """
    human = np.asarray(human, float)
    if human.ndim != 3 or human.shape[1:] != (16, 3) or len(human) < 3:
        raise ValueError("Gait inference requires at least three frames of the 16 named 3-D keypoints")
    if not np.isfinite(human).all() or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Gait input and positive frame rate must be finite")
    h = smooth(human, fps)
    feet = h[:, [KEYPOINT_NAMES.index(s + "_foot") for s in ("left", "right")]]
    ankle = h[:, [KEYPOINT_NAMES.index(s + "_ankle") for s in ("left", "right")]]
    velocity = np.gradient(feet, 1 / fps, axis=0)
    speed = np.linalg.norm(velocity[..., :2], axis=-1)
    leg = np.median(np.linalg.norm(ankle - h[:, None, 0], axis=-1))
    if leg <= 1e-6:
        raise ValueError("Degenerate source leg geometry")
    floor = np.percentile(feet[..., 2], 10)
    noise = np.clip(np.percentile(speed, 25), 0.04 * leg, 0.25 * leg)
    velocity_scale = max(2.5 * noise, 0.22 * leg)
    # A logistic likelihood avoids treating all near-ground motion as support.
    score = (speed / velocity_scale) ** 2
    score += 0.30 * (np.maximum(feet[..., 2] - floor, 0) / (0.09 * leg)) ** 2
    score += 0.15 * (velocity[..., 2] / (0.35 * leg)) ** 2
    logit = np.clip(2.2 - score, -15, 15)
    confidence = 1 / (1 + np.exp(-logit))
    mask = np.zeros_like(confidence, bool)
    dwell = max(2, round(0.12 * fps))
    # Joint support states prevent contradictory independent classifications.
    # Flight stays possible when both feet provide elevation evidence; the
    # grounded prior is a cost, not an instruction to pin the lower foot.
    modes = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], bool)
    states = len(modes) * dwell
    cost = np.full((len(h), states), np.inf)
    back = np.zeros((len(h), states), int)
    emission = np.stack(
        [-np.log(np.where(m, confidence, 1 - confidence) + 1e-12).sum(1) for m in modes], axis=1
    )
    elevated = np.maximum(feet[..., 2] - floor, 0).min(1) / (0.10 * leg)
    emission[:, 0] += 10.0 * np.clip(1 - elevated, 0, 1)
    for mode in range(4):
        cost[0, mode * dwell + dwell - 1] = emission[0, mode]
    for t in range(1, len(h)):
        for state in range(states):
            mode, age = divmod(state, dwell)
            if age == 0:
                options = [m * dwell + dwell - 1 for m in range(4) if m != mode]
            elif age == dwell - 1:
                options = [state - 1, state]
            else:
                options = [state - 1]
            prior = np.asarray(
                [cost[t - 1, k] + 2.0 * np.count_nonzero(modes[k // dwell] != modes[mode]) for k in options]
            )
            k = options[int(np.argmin(prior))]
            cost[t, state] = min(prior) + emission[t, mode]
            back[t, state] = k
    state = int(np.argmin(cost[-1]))
    for t in range(len(h) - 1, -1, -1):
        mask[t] = modes[state // dwell]
        state = back[t, state]
    return (
        mask,
        confidence,
        h,
        {
            "source_floor_z_m": float(floor),
            "planar_noise_m_s": float(noise),
            "velocity_scale_m_s": float(velocity_scale),
            "minimum_dwell_frames": dwell,
            "contact_frames": mask.sum(0).tolist(),
            "unsupported_frames": int((~mask.any(1)).sum()),
        },
    )


def build_reference(human, normalized, fps, initial_ankles):
    contacts, confidence, h, report = infer_contacts(human, fps)
    n = len(h)
    positions = np.zeros((n, 2, 3))
    yaw = np.zeros((n, 2))
    segment_ids = np.full((n, 2), -1, int)
    segments = []
    for side, label in enumerate(("left", "right")):
        foot, ankle = (KEYPOINT_NAMES.index(label + suffix) for suffix in ("_foot", "_ankle"))
        direction = h[:, foot] - h[:, ankle]
        yaw[:, side] = smooth(np.unwrap(np.arctan2(direction[:, 1], direction[:, 0])), fps)
        # Global source path is retained; only local limb proportions are mapped.
        positions[:, side] = smooth(normalized[:, ankle], fps)
        positions[:, side, :2] += np.median(initial_ankles[:, side, :2] - positions[:, side, :2], axis=0)
        for first, last in intervals(contacts[:, side]):
            identifier = len(segments)
            segment_ids[first:last, side] = identifier
            segments.append({"side": side, "start": int(first), "end": int(last)})
        # Lift is relative to neighboring observed support, so floor drift does
        # not become an artificial step. No positive lift is invented at rest.
        support_indices = np.flatnonzero(contacts[:, side])
        if len(support_indices):
            base = np.interp(np.arange(n), support_indices, h[support_indices, foot, 2])
        else:
            base = np.full(n, report["source_floor_z_m"])
        leg_scale = np.median(np.linalg.norm(normalized[:, ankle] - normalized[:, 0], axis=1)) / np.median(
            np.linalg.norm(h[:, ankle] - h[:, 0], axis=1)
        )
        lift = np.maximum(h[:, foot, 2] - base, 0) * leg_scale
        if len(support_indices):
            ankle_base = np.interp(np.arange(n), support_indices, h[support_indices, ankle, 2])
            lift = np.maximum(lift, np.maximum(h[:, ankle, 2] - ankle_base, 0) * leg_scale)
        robot_leg = np.median(np.linalg.norm(normalized[:, ankle] - normalized[:, 0], axis=1))
        for first, last in intervals(~contacts[:, side]):
            if first == 0 or last == n:
                continue  # No complete takeoff/landing interval to infer.
            travel = np.linalg.norm(positions[last, side, :2] - positions[first - 1, side, :2])
            clearance = min(0.06 * robot_leg, 0.20 * travel)
            phase = np.arange(1, last - first + 1) / (last - first + 1)
            lift[first:last] = np.maximum(lift[first:last], clearance * np.sin(np.pi * phase))
        positions[:, side, 2] = 0.035 + lift
        positions[contacts[:, side], side, 2] = 0.035
    report["segments"] = segments
    report["source_only_contact_inference"] = True
    report["contact_model"] = "planar/vertical velocity and height likelihood, minimum-duration HMM"
    return GaitReference(contacts, confidence, segments, segment_ids, positions, yaw, h, report)
