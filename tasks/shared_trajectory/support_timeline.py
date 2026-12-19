"""Transport source-inferred support states without reclassifying interpolated observations."""

import numpy as np
from scipy.interpolate import interp1d

from human2robot.retarget.gait.reference import GaitReference, build_reference, intervals, smooth
from human2robot.retarget.omni.interaction import (
    HumanKeypointMap,
    estimate_morphology_scales,
    normalize_human_morphology,
)

from .contact_evidence import grounded_evidence


def resample_support(gait, source_fps, target_fps, count):
    old_times = np.arange(len(gait.contacts)) / source_fps
    times = np.arange(count) / target_fps
    if times[-1] > old_times[-1] + 1e-8:
        raise ValueError("Support evidence cannot be extrapolated")
    indices = np.clip(np.floor(times * source_fps + 1e-8).astype(int), 0, len(old_times) - 1)
    contacts = gait.contacts[indices]
    positions = interp1d(old_times, gait.positions, axis=0)(times)
    positions[..., 2][contacts] = 0.035
    segments, ids = [], np.full((count, 2), -1, int)
    for side in range(2):
        for first, last in intervals(contacts[:, side]):
            ids[first:last, side] = len(segments)
            segments.append({"side": side, "start": int(first), "end": int(last)})
    report = {
        **gait.report,
        "segments": segments,
        "contact_frames": contacts.sum(0).tolist(),
        "unsupported_frames": int((~contacts.any(1)).sum()),
        "support_evidence_fps": source_fps,
        "resampled_support_states": True,
        "support_resampling": "Zero-order hold of original inferred states; phase times retained",
    }
    return GaitReference(
        contacts,
        interp1d(old_times, gait.confidence, axis=0)(times),
        segments,
        ids,
        positions,
        interp1d(old_times, gait.yaw, axis=0)(times),
        interp1d(old_times, gait.human, axis=0)(times),
        report,
    )


def from_source_evidence(backend, target_fps, count):
    evidence = backend.source_support_evidence
    original = HumanKeypointMap().extract(evidence["human"])
    human = smooth(original, evidence["fps"])
    scales = estimate_morphology_scales(human, backend._robot_keypoints(backend.model.qpos0))
    normal = normalize_human_morphology(
        human, scales, human[:, 6], human[:, 7], align_to_wrist_midpoint=False
    )
    gait = grounded_evidence(
        build_reference(original, normal, evidence["fps"], normal[:, [12, 13]]), evidence["fps"]
    )
    return resample_support(gait, evidence["fps"], target_fps, count)
