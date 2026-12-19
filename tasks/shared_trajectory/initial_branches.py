"""Select coherent full-body IK basins before projecting mechanical velocity bounds."""

import mujoco
import numpy as np

from .robot_geometry import joint_speed_limit


def select_branches(opt, candidates, unary):
    n, branches, _ = candidates.shape
    limit = np.full(opt.d, opt.settings.joint_velocity_limit)
    limit[:3] = opt.settings.root_velocity_limit / np.sqrt(3)
    limit[3:6] = opt.settings.root_angular_velocity_limit / np.sqrt(3)
    for joint in opt.backend.joints:
        limit[opt.local[joint.dof_address]] = joint_speed_limit(
            opt.backend, joint.name, opt.settings.joint_velocity_limit
        )
    cost, back = unary.copy(), np.zeros((n, branches), int)
    before_excess = []
    for t in range(1, n):
        transition = np.zeros((branches, branches))
        for current in range(branches):
            for previous in range(branches):
                v = np.zeros(opt.model.nv)
                mujoco.mj_differentiatePos(
                    opt.model, v, 1 / opt.fps, candidates[t - 1, previous], candidates[t, current]
                )
                v = v[opt.backend.dofs]
                excess = np.maximum(abs(v) / limit - 1, 0)
                transition[current, previous] = opt.settings.velocity_weight**2 * (v @ v) + 1000.0 * (
                    excess @ excess
                )
                if current == previous == 0:
                    before_excess.append(float(excess.max()))
        choices = transition + cost[t - 1][None]
        back[t] = np.argmin(choices, axis=1)
        cost[t] += choices[np.arange(branches), back[t]]
    selected = np.zeros(n, int)
    selected[-1] = int(cost[-1].argmin())
    for t in range(n - 1, 0, -1):
        selected[t - 1] = back[t, selected[t]]
    excesses = []
    for t in range(1, n):
        v = np.zeros(opt.model.nv)
        mujoco.mj_differentiatePos(
            opt.model, v, 1 / opt.fps, candidates[t - 1, selected[t - 1]], candidates[t, selected[t]]
        )
        excesses.append(float(np.maximum(abs(v[opt.backend.dofs]) / limit - 1, 0).max()))
    return selected, {
        "candidate_count": branches,
        "non_source_seed_frames": int(np.count_nonzero(selected)),
        "maximum_relative_speed_excess_before": max(before_excess, default=0.0),
        "maximum_relative_speed_excess_after": max(excesses, default=0.0),
        "final_constraints_still_require_whole_clip_solve": True,
    }
