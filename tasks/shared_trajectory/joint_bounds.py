"""Mechanical and configured anatomical joint bounds, independent of IK mode."""

import numpy as np


def arm_bounds(backend, joints):
    low, high = np.array([j.lower for j in joints]), np.array([j.upper for j in joints])
    if backend.config.enforce_arm_elbow_hyperextension_constraint:
        for k, joint in enumerate(joints):
            if "elbow" not in joint.name:
                continue
            neutral = backend.model.qpos0[joint.qpos_address]
            allowance = backend.config.arm_elbow_hyperextension_limit_rad
            if joint.upper - neutral >= neutral - joint.lower:
                low[k] = max(low[k], neutral - allowance)
            else:
                high[k] = min(high[k], neutral + allowance)
    return low, high
