"""Reject unsupported flight labels when the observed feet remain near the floor."""

import numpy as np

from human2robot.retarget.gait.reference import intervals


def grounded_evidence(gait, fps):
    """Decode the same sequence likelihood with a required flight-height observation.

    Fast near-ground feet may be reconstruction slide; speed alone cannot prove
    flight. This does not independently pin the lower foot or alter source poses.
    Real elevated flight remains explicit and needs a different dynamics model.
    """
    feet = gait.human[:, [14, 15]]
    leg = np.median(np.linalg.norm(gait.human[:, [12, 13]] - gait.human[:, None, 0], axis=-1))
    clearance = np.min(feet[..., 2], axis=1) - gait.report["source_floor_z_m"]
    flight_observed = clearance > 0.02 * leg
    original = gait.contacts.copy()
    if not np.any(~original.any(1) & ~flight_observed):
        return gait
    modes = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], bool)
    confidence = gait.confidence
    emission = np.stack(
        [-np.log(np.where(m, confidence, 1 - confidence) + 1e-12).sum(1) for m in modes], axis=1
    )
    emission[:, 0] += 10 * np.clip(1 - np.maximum(clearance, 0) / (0.10 * leg), 0, 1)
    emission[~flight_observed, 0] = np.inf
    dwell = max(2, round(0.12 * fps))
    cost = np.full((len(feet), 4 * dwell), np.inf)
    back = np.zeros_like(cost, dtype=int)
    for mode in range(4):
        cost[0, mode * dwell + dwell - 1] = emission[0, mode]
    for t in range(1, len(feet)):
        for state in range(4 * dwell):
            mode, age = divmod(state, dwell)
            if age == 0:
                options = [m * dwell + dwell - 1 for m in range(4) if m != mode]
            elif age == dwell - 1:
                options = [state - 1, state]
            else:
                options = [state - 1]
            scores = [
                cost[t - 1, k] + 2 * np.count_nonzero(modes[k // dwell] != modes[mode]) for k in options
            ]
            k = options[int(np.argmin(scores))]
            cost[t, state], back[t, state] = min(scores) + emission[t, mode], k
    state = int(np.argmin(cost[-1]))
    for t in range(len(feet) - 1, -1, -1):
        gait.contacts[t] = modes[state // dwell]
        state = back[t, state]
    gait.segment_ids[:] = -1
    gait.segments = []
    for side in range(2):
        for start, end in intervals(gait.contacts[:, side]):
            gait.segment_ids[start:end, side] = len(gait.segments)
            gait.segments.append({"side": side, "start": int(start), "end": int(end)})
    gait.positions[..., 2][gait.contacts] = 0.035
    gait.report.update(
        segments=gait.segments,
        contact_frames=gait.contacts.sum(0).tolist(),
        unsupported_frames=int((~gait.contacts.any(1)).sum()),
        flight_height_leg_fraction=0.02,
        contact_frames_changed=int(np.count_nonzero(np.any(original != gait.contacts, axis=1))),
        contact_model="Original sequence likelihood and dwell, with observed height required for flight",
    )
    return gait
