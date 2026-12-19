"""Residual rows of the whole-trajectory problem.

Each function adds one physical requirement to a ``BlockBandedSystem`` and returns its cost.
Two-sided requirements are plain least squares. One-sided requirements (limits, clearances, balance)
are squared hinges that are exactly zero while satisfied. All rows are dimensionless: error / sigma.

Priorities come from two properties, not from a hierarchy of solves. What must hold physically
(feet, joint limits, clearances) is quadratic with a small sigma. What may give way (hand targets,
balance) has a bounded pull: beyond a few sigmas its cost grows linearly, so it cannot buy a
violation of the first group however badly it is missed. Style (posture, smoothness) is quadratic
with a large sigma.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

from . import balance as balance_plan
from .banded import BlockBandedSystem
from .config import TrajOptConfig
from .robot import KEYPOINTS, LIMBS, Robot, Sweep, difference_jacobians, skew
from .schedule import intervals

SOFT_HINGE_WIDTH = 0.1  # rounding of a soft (large-sigma) hinge, as a fraction of its sigma


@dataclass
class Targets:
    """What the trajectory should achieve. Arrays are per frame unless noted."""

    fps: float
    qpos: np.ndarray  # (T, nq) scene trajectory: prescribed columns plus the initial body guess
    wrist_pos: np.ndarray  # (T, 2, 3)
    wrist_rot: np.ndarray  # (T, 2, 3, 3)
    hand_active: np.ndarray  # (T, 2) bool: the hand holds the object and its target is attainable
    hand_unreliable: np.ndarray  # (T, 2) bool: the hand solution jumps there and is not a usable target
    hand_source: np.ndarray  # (T, 2) frame whose grasp (hand on object, fingers) each frame uses
    stance: np.ndarray  # (T, 2) bool
    foot_pos: np.ndarray  # (T, 2, 3) reference foot-body positions
    foot_yaw: np.ndarray  # (T, 2)
    foot_clearance: np.ndarray  # (T, 2) minimum height of a swinging foot above its stance height
    pelvis_pos: np.ndarray  # (T, 3) reference of the pelvis keypoint
    pelvis_yaw: np.ndarray  # (T,)
    torso_yaw: np.ndarray  # (T,)
    limb_dir: np.ndarray  # (T, 8, 3) unit vectors in the order of ``robot.LIMBS``
    ankle_height: np.ndarray  # (2,) foot-body height when the sole is flat on the floor
    neutral: np.ndarray  # (n,) weak joint posture prior
    inferred_support_intervals: tuple = ()  # intervals on the original 50 Hz grid

    @property
    def frames(self) -> int:
        return len(self.qpos)


def contact_weight(active: np.ndarray, ramp_frames: float) -> np.ndarray:
    """1 on active frames, smoothly (C1) decaying to 0 over ``ramp_frames`` away from them."""
    active = np.asarray(active, dtype=bool)
    if not active.any():
        return np.zeros(len(active))
    u = np.clip(1.0 - distance_transform_edt(~active) / max(ramp_frames, 1e-9), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _local(system: BlockBandedSystem, frames: np.ndarray, jac: np.ndarray, res: np.ndarray) -> float:
    before = system.cost
    system.add(frames, [jac], res)
    return system.cost - before


def _softplus_rows(value: np.ndarray, sigma: float, width: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Residual and its slope for ``value >= 0``: a hinge ``-value / sigma`` rounded over ``width`` sigmas.

    Exactly zero far inside, so a satisfied requirement costs nothing and adds no rows. A width of
    zero is the plain hinge, zero everywhere the requirement holds.
    """
    if width <= 0.0:
        violated = value < 0.0
        return np.where(violated, -value / sigma, 0.0), np.where(violated, -1.0 / sigma, 0.0)
    u = -value / (sigma * width)
    near = u > -8.0
    safe = np.where(near, u, 0.0)
    residual = np.where(near, width * np.logaddexp(0.0, safe), 0.0)
    slope = np.where(near, -1.0 / (1.0 + np.exp(-safe)) / sigma, 0.0)
    return residual, slope


def _hinge(system, frames, value, jac, sigma, width: float = 1.0) -> float:
    """Rows ``value >= 0``: ``value`` is ``(n,)`` or ``(n, m)`` and ``jac`` ``(n, d)`` or ``(n, m, d)``.

    The penalty is essentially zero while the requirement holds with room to spare, a squared hinge
    once it is violated, and smooth in between so that a row does not switch on abruptly.
    """
    if value.ndim == 1:
        value, jac = value[:, None], jac[:, None, :]
    residual, slope = _softplus_rows(value, sigma, width)
    keep = np.any(residual > 0.0, axis=1)
    if not keep.any():
        return 0.0
    return _local(system, frames[keep], jac[keep] * slope[keep][:, :, None], residual[keep])


def _group_by_frame(frames: np.ndarray, value: np.ndarray, jac: np.ndarray):
    """Pad per-row arrays that are sorted by frame into ``(unique frames, (n, m), (n, m, d))``."""
    unique, start, count = np.unique(frames, return_index=True, return_counts=True)
    slot = np.arange(len(frames)) - np.repeat(start, count)
    group = np.repeat(np.arange(len(unique)), count)
    padded_value = np.full((len(unique), count.max()), np.inf)
    padded_jac = np.zeros((len(unique), count.max(), jac.shape[1]))
    padded_value[group, slot] = value
    padded_jac[group, slot] = jac
    return unique, padded_value, padded_jac


def _heading(axis_xy: np.ndarray, jac_xy: np.ndarray, yaw: np.ndarray):
    """Signed SO(2) horizontal heading error ``wrap(yaw - actual_yaw)`` and its exact Jacobian.

    Unlike ``sin(yaw - actual)``, this does not vanish at 180 deg opposition, eliminating
    antipodal equilibria that twist hip_yaw past 120 deg.
    """
    s, c = np.sin(yaw), np.cos(yaw)
    ax, ay = axis_xy[:, 0], axis_xy[:, 1]
    p = ax * s - ay * c
    q = ax * c + ay * s
    # Smoothly break exact antipodal degeneracy so gradient pulls back toward alignment.
    p_safe = np.where((q < 0.0) & (np.abs(p) < 1e-9), 1e-9, p)
    norm_sq = ax * ax + ay * ay
    norm = np.sqrt(np.maximum(norm_sq, 1e-12))
    # Attenuate gracefully if a pitched body axis becomes nearly vertical (poor horizontal observability).
    vis = np.clip(norm / 0.2, 0.0, 1.0)
    res = vis * np.arctan2(p_safe, q)
    safe_sq = np.maximum(norm_sq, 1e-8)
    jac = (vis / safe_sq)[:, None] * (ay[:, None] * jac_xy[:, 0] - ax[:, None] * jac_xy[:, 1])
    return res, jac


def wrists(robot: Robot, sw: Sweep, tg: Targets, cfg: TrajOptConfig, system: BlockBandedSystem) -> float:
    frames = np.arange(tg.frames)
    cost = 0.0
    for side in range(2):
        slot = robot.wrists[side]
        w = contact_weight(tg.hand_active[:, side], cfg.contact_ramp_s * tg.fps)
        free_bad = tg.hand_unreliable[:, side] & ~tg.hand_active[:, side]
        w[free_bad] = 0.0  # no ramp towards a bad target
        sigma_p = np.exp((1 - w) * np.log(cfg.wrist_pos_free) + w * np.log(cfg.wrist_pos_contact))
        sigma_r = np.exp((1 - w) * np.log(cfg.wrist_rot_free) + w * np.log(cfg.wrist_rot_contact))
        if cfg.wrist_unreliable_free_scale > 1.0 and np.any(free_bad):
            sigma_p[free_bad] *= cfg.wrist_unreliable_free_scale
            sigma_r[free_bad] *= cfg.wrist_unreliable_free_scale
        res = [(sw.pos[:, slot] - tg.wrist_pos[:, side]) / sigma_p[:, None]]
        jac = [sw.jacp[:, slot] / sigma_p[:, None, None]]
        relative = sw.rot[:, slot] @ tg.wrist_rot[:, side].transpose(0, 2, 1)
        error = Rotation.from_matrix(relative).as_rotvec()
        angle = np.linalg.norm(error, axis=1)
        coefficient = np.full_like(angle, 1.0 / 12.0)
        regular = angle > 1e-4
        half = 0.5 * angle[regular]
        coefficient[regular] = (1.0 - half / np.tan(half)) / angle[regular]**2
        cross = skew(error)
        log_jac = np.eye(3) - 0.5 * cross + coefficient[:, None, None] * (cross @ cross)
        res.append(error / sigma_r[:, None])
        jac.append((log_jac @ sw.jacr[:, slot]) / sigma_r[:, None, None])
        res, jac = np.concatenate(res, axis=1), np.concatenate(jac, axis=1)
        # Holding hands stay strictly quadratic so posture/hip-yaw regularizers never push a
        # grasp off the object; free hands keep bounded Huber pull against monocular outliers.
        norm = np.linalg.norm(res, axis=1)
        delta = np.where(
            tg.hand_active[:, side],
            np.maximum(norm, 1.0),
            np.maximum(cfg.wrist_pull * sigma_p, 3.0),
        )
        scale = np.sqrt(np.minimum(1.0, delta / np.maximum(norm, 1e-12)))
        robust = np.where(norm <= delta, 0.5 * norm**2, delta * (norm - 0.5 * delta)).sum()
        before = system.cost
        system.add(frames, [jac * scale[:, None, None]], res * scale[:, None])
        system.cost = before + float(robust)
        cost += float(robust)
    return cost


def feet(robot: Robot, sw: Sweep, tg: Targets, cfg: TrajOptConfig, system: BlockBandedSystem) -> dict[str, float]:
    costs = {"stance": 0.0, "slip": 0.0, "foothold": 0.0, "swing": 0.0, "floor": 0.0}
    for f in range(2):
        slot = robot.feet[f]
        stance = tg.stance[:, f]
        pos, jp = sw.pos[:, slot], sw.jacp[:, slot]
        up, jup = sw.rot[:, slot, :, 2], robot.axis_jacobian(sw, slot, 2)
        fwd, jfwd = sw.rot[:, slot, :, 0], robot.axis_jacobian(sw, slot, 0)
        yaw_res, yaw_jac = _heading(fwd[:, :2], jfwd[:, :2], tg.foot_yaw[:, f])

        on = np.flatnonzero(stance)
        if len(on):
            res = np.c_[(pos[on, 2] - tg.ankle_height[f]) / cfg.stance_height, up[on, :2] / cfg.stance_flat]
            jac = np.concatenate(
                [jp[on, 2:3] / cfg.stance_height, jup[on, :2] / cfg.stance_flat], axis=1
            )
            costs["stance"] += _local(system, on, jac, res)
            # Where a foot stands is one decision per stance, however long the stance lasts: its
            # rows are scaled so that a whole stance weighs as much as one row.
            share = np.zeros(tg.frames)
            for start, end in intervals(stance):
                share[start:end] = 1.0 / np.sqrt(end - start)
            share = share[on]
            res = np.c_[(pos[on, :2] - tg.foot_pos[on, f, :2]) / cfg.foothold_pos, yaw_res[on] / cfg.foothold_yaw]
            jac = np.concatenate([jp[on, :2] / cfg.foothold_pos, yaw_jac[on, None] / cfg.foothold_yaw], axis=1)
            costs["foothold"] += _local(system, on, jac * share[:, None, None], res * share[:, None])

        planted = contact_weight(stance, cfg.contact_ramp_s * tg.fps / 3.0)
        pair_weight = np.minimum(planted[:-1], planted[1:]) ** 2
        pair = np.flatnonzero(pair_weight > 0)
        if len(pair):
            res = np.c_[
                (pos[pair + 1, :2] - pos[pair, :2]) / cfg.stance_slip,
                (fwd[pair + 1, :2] - fwd[pair, :2]) / cfg.stance_yaw_slip,
            ]
            j0 = np.concatenate([-jp[pair, :2] / cfg.stance_slip, -jfwd[pair, :2] / cfg.stance_yaw_slip], axis=1)
            j1 = np.concatenate(
                [jp[pair + 1, :2] / cfg.stance_slip, jfwd[pair + 1, :2] / cfg.stance_yaw_slip], axis=1
            )
            before = system.cost
            share = pair_weight[pair]
            system.add(pair, [j0 * share[:, None, None], j1 * share[:, None, None]], res * share[:, None])
            costs["slip"] += system.cost - before

        off = np.flatnonzero(~stance)
        if len(off):
            res = np.c_[
                (pos[off, :2] - tg.foot_pos[off, f, :2]) / cfg.swing_pos_xy,
                (pos[off, 2] - tg.foot_pos[off, f, 2]) / cfg.swing_pos_z,
                up[off, :2] / cfg.swing_flat,
                yaw_res[off] / cfg.swing_yaw,
            ]
            jac = np.concatenate(
                [
                    jp[off, :2] / cfg.swing_pos_xy,
                    jp[off, 2:3] / cfg.swing_pos_z,
                    jup[off, :2] / cfg.swing_flat,
                    yaw_jac[off, None] / cfg.swing_yaw,
                ],
                axis=1,
            )
            costs["swing"] += _local(system, off, jac, res)
            # A swinging foot leaves the floor before it travels.
            costs["swing"] += _hinge(
                system, off, pos[off, 2] - tg.ankle_height[f] - tg.foot_clearance[off, f], jp[off, 2], cfg.swing_clearance
            )

        # No sole point of a swinging foot below the floor (a stance foot is already held on it).
        if len(off):
            points, radii = robot.spec.sole_points[f], robot.spec.sole_radii[f]
            low, jlow = robot.point(sw, np.full(len(points), slot), points)
            value = (low[off, :, 2] - radii[None, :]).reshape(-1)
            jac = jlow[off, :, 2].reshape(len(value), robot.dim)
            costs["floor"] += _hinge(system, np.repeat(off, len(points)), value, jac, cfg.floor)
    return costs


def posture(robot: Robot, sw: Sweep, tg: Targets, cfg: TrajOptConfig, system: BlockBandedSystem) -> dict[str, float]:
    frames = np.arange(tg.frames)
    costs = {}
    kp, jkp = robot.point(sw, robot.keypoint_slot, robot.keypoint_offset)

    # Pelvis: follow the human path, heading and height; resist lateral roll.
    p = KEYPOINTS.index("pelvis")
    pel = robot.pelvis
    fwd, jfwd = sw.rot[:, pel, :, 0], robot.axis_jacobian(sw, pel, 0)
    left_z, jleft = sw.rot[:, pel, 2, 1], robot.axis_jacobian(sw, pel, 1)[:, 2]
    head_res, head_jac = _heading(fwd[:, :2], jfwd[:, :2], tg.pelvis_yaw)
    # Height: rising above the human's pelvis is resisted, sinking below it (a squat) is almost free.
    height = kp[:, p, 2] - tg.pelvis_pos[:, 2]
    sigma_h = np.where(height > 0.0, cfg.pelvis_height, cfg.pelvis_height_below)
    res = np.c_[
        (kp[:, p, :2] - tg.pelvis_pos[:, :2]) / cfg.pelvis_xy,
        height / sigma_h,
        head_res / cfg.pelvis_heading,
        left_z / cfg.pelvis_roll,
    ]
    jac = np.concatenate(
        [
            jkp[:, p, :2] / cfg.pelvis_xy,
            jkp[:, p, 2:3] / sigma_h[:, None, None],
            head_jac[:, None] / cfg.pelvis_heading,
            jleft[:, None] / cfg.pelvis_roll,
        ],
        axis=1,
    )
    costs["pelvis"] = _local(system, frames, jac, res)

    # Torso: heading from the human, weakly upright, and a charge for tilting beyond the limit.
    tor = robot.torso
    fwd, jfwd = sw.rot[:, tor, :, 0], robot.axis_jacobian(sw, tor, 0)
    up, jup = sw.rot[:, tor, :, 2], robot.axis_jacobian(sw, tor, 2)
    head_res, head_jac = _heading(fwd[:, :2], jfwd[:, :2], tg.torso_yaw)
    res = np.c_[head_res / cfg.torso_heading, up[:, :2] / cfg.torso_upright]
    jac = np.concatenate([head_jac[:, None] / cfg.torso_heading, jup[:, :2] / cfg.torso_upright], axis=1)
    costs["torso"] = _local(system, frames, jac, res)
    costs["torso_tilt"] = _hinge(
        system, frames, up[:, 2] - np.cos(cfg.torso_tilt_limit), jup[:, 2], cfg.torso_tilt, width=SOFT_HINGE_WIDTH
    )

    # Limb directions of the morphology-normalised human.
    total = 0.0
    for k, (first, second) in enumerate(LIMBS):
        a, b = KEYPOINTS.index(first), KEYPOINTS.index(second)
        vector = kp[:, b] - kp[:, a]
        length = np.linalg.norm(vector, axis=1, keepdims=True)
        unit = vector / length
        sigma = cfg.limb_direction_leg if k < 4 else cfg.limb_direction_arm
        project = (np.eye(3)[None] - unit[:, :, None] * unit[:, None, :]) / length[:, :, None]
        jac = np.einsum("tij,tjd->tid", project, jkp[:, b] - jkp[:, a]) / sigma
        total += _local(system, frames, jac, (unit - tg.limb_dir[:, k]) / sigma)
    costs["limbs"] = total
    return costs


def joints(robot: Robot, sw: Sweep, tg: Targets, cfg: TrajOptConfig, system: BlockBandedSystem, qpos: np.ndarray):
    frames = np.arange(tg.frames)
    q = qpos[:, robot.qadr]
    n = len(robot.qadr)
    joint_names = robot.spec.joints
    sigma = np.full(n, cfg.joint_neutral)
    sigma[robot.columns["waist"] - 6] = cfg.waist_neutral
    hip_yaw_idx = np.array([i for i, name in enumerate(joint_names) if name.endswith("hip_yaw_joint")], dtype=int)
    if hip_yaw_idx.size and cfg.hip_yaw_neutral > 0.0:
        sigma[hip_yaw_idx] = cfg.hip_yaw_neutral
    eye = np.zeros((n, robot.dim))
    eye[np.arange(n), 6 + np.arange(n)] = 1.0
    costs = {"neutral": _local(system, frames, np.broadcast_to(eye / sigma[:, None], (tg.frames, n, robot.dim)),
                               (q - tg.neutral) / sigma)}  # fmt: skip

    # Bilateral hip-yaw comfort: resist anatomically extreme leg twists (e.g. > 35 deg) cleanly.
    hip_yaw_cost = 0.0
    if hip_yaw_idx.size and cfg.hip_yaw_comfort > 0.0:
        dq_hy = q[:, hip_yaw_idx] - tg.neutral[hip_yaw_idx]
        for value, direction in (
            (cfg.hip_yaw_comfort_rad - dq_hy, -1.0),
            (cfg.hip_yaw_comfort_rad + dq_hy, 1.0),
        ):
            residual, slope = _softplus_rows(value, cfg.hip_yaw_comfort, width=0.0)
            if np.any(residual > 0.0):
                coefficient = np.zeros((tg.frames, robot.dim))
                padded = np.zeros((tg.frames, robot.dim))
                coefficient[:, 6 + hip_yaw_idx] = direction * slope
                padded[:, 6 + hip_yaw_idx] = residual
                before = system.cost
                system.add_diagonal(frames, [coefficient], padded)
                hip_yaw_cost += system.cost - before
    costs["hip_yaw_comfort"] = hip_yaw_cost

    # Natural free-arm posture: when an arm is NOT holding the object, bias it gently toward
    # ``tg.neutral`` and prevent behind-the-back shoulder hyperextension.
    free_arm_cost = 0.0
    if cfg.free_arm_neutral > 0.0 or cfg.free_shoulder_back > 0.0:
        for h, side_name in enumerate(("left", "right")):
            arm_idx = np.array(
                [i for i, name in enumerate(joint_names) if name.startswith(f"{side_name}_") and name in robot.spec.arm_joints],
                dtype=int,
            )
            if not arm_idx.size:
                continue
            free_w = 1.0 - contact_weight(tg.hand_active[:, h], cfg.contact_ramp_s * tg.fps)
            if not np.any(free_w > 1e-3):
                continue
            if cfg.free_arm_neutral > 0.0:
                w_col = (free_w / cfg.free_arm_neutral)[:, None]
                coefficient = np.zeros((tg.frames, robot.dim))
                padded = np.zeros((tg.frames, robot.dim))
                coefficient[:, 6 + arm_idx] = w_col
                padded[:, 6 + arm_idx] = w_col * (q[:, arm_idx] - tg.neutral[arm_idx])
                before = system.cost
                system.add_diagonal(frames, [coefficient], padded)
                free_arm_cost += system.cost - before
            sp_name = f"{side_name}_shoulder_pitch_joint"
            if cfg.free_shoulder_back > 0.0 and sp_name in joint_names:
                sp_i = joint_names.index(sp_name)
                residual, slope = _softplus_rows(
                    cfg.free_shoulder_back_limit - q[:, sp_i], cfg.free_shoulder_back, width=0.0
                )
                residual *= free_w
                slope *= free_w
                if np.any(residual > 0.0):
                    coefficient = np.zeros((tg.frames, robot.dim))
                    padded = np.zeros((tg.frames, robot.dim))
                    coefficient[:, 6 + sp_i] = -slope
                    padded[:, 6 + sp_i] = residual
                    before = system.cost
                    system.add_diagonal(frames, [coefficient], padded)
                    free_arm_cost += system.cost - before
    costs["free_arm"] = free_arm_cost
    # Each limit row touches one coordinate, so the rows of a frame form a diagonal block.
    total = 0.0
    for value, direction in (
        (q - (robot.lower + cfg.joint_limit_margin), 1.0),
        ((robot.upper - cfg.joint_limit_margin) - q, -1.0),
    ):
        residual, slope = _softplus_rows(value, cfg.joint_limit)
        coefficient = np.zeros((tg.frames, robot.dim))
        padded = np.zeros((tg.frames, robot.dim))
        coefficient[:, 6:], padded[:, 6:] = direction * slope, residual
        before = system.cost
        system.add_diagonal(frames, [coefficient], padded)
        total += system.cost - before
    costs["joint_limit"] = total

    # Comfort: close to a limit a joint has no room left for what comes next, so the last stretch
    # is charged progressively and redundancy gets used before a limit is reached. The zone never
    # reaches the neutral posture (an arm at the side rests next to its shoulder limit by design).
    total = 0.0
    for room, value, direction in (
        (tg.neutral - robot.lower, q - robot.lower, 1.0),
        (robot.upper - tg.neutral, robot.upper - q, -1.0),
    ):
        zone = np.minimum(cfg.joint_comfort_zone, 0.8 * np.maximum(room, 0.0))
        residual, slope = _softplus_rows(value - zone, cfg.joint_comfort, width=0.0)
        coefficient = np.zeros((tg.frames, robot.dim))
        padded = np.zeros((tg.frames, robot.dim))
        coefficient[:, 6:], padded[:, 6:] = direction * slope, residual
        before = system.cost
        system.add_diagonal(frames, [coefficient], padded)
        total += system.cost - before
    costs["joint_comfort"] = total

    # Joint speed limits couple consecutive frames: one row per coordinate and frame step.
    speed = sw.velocity[:, 6:] * tg.fps
    residual, slope = _softplus_rows(cfg.joint_speed_fraction * robot.speed - np.abs(speed), cfg.joint_speed)
    costs["joint_speed"] = 0.0
    if np.any(residual > 0.0):
        steps = tg.frames - 1
        coefficient = np.zeros((steps, robot.dim))
        padded = np.zeros((steps, robot.dim))
        coefficient[:, 6:], padded[:, 6:] = slope * np.sign(speed) * tg.fps, residual
        before = system.cost
        system.add_diagonal(np.arange(steps), [coefficient, -coefficient], padded)
        costs["joint_speed"] = system.cost - before
    return costs


def smoothness(robot: Robot, sw: Sweep, tg: Targets, cfg: TrajOptConfig, system: BlockBandedSystem) -> dict[str, float]:
    s = cfg.smoothness
    acc, jerk = np.empty(robot.dim), np.empty(robot.dim)
    for name, a, j in (
        ("root_lin", s.root_lin_acc, s.root_lin_jerk),
        ("root_ang", s.root_ang_acc, s.root_ang_jerk),
        ("legs", s.leg_acc, s.leg_jerk),
        ("waist", s.waist_acc, s.waist_jerk),
        ("arms", s.arm_acc, s.arm_jerk),
    ):
        acc[robot.columns[name]], jerk[robot.columns[name]] = tg.fps**2 / a, tg.fps**3 / j
    v = sw.velocity
    steps = len(v)
    ang = robot.columns["root_ang"]
    plain = np.ones(robot.dim, dtype=bool)
    plain[ang] = False
    b, a = difference_jacobians(v)
    b, a = b[:, ang], a[:, ang]  # (T-1, 3, d): only the base rotation rows are not +-identity
    costs = {}
    for name, weight, stencil, order in (("acceleration", acc, (1.0, -2.0, 1.0), 2), ("jerk", jerk, (-1.0, 3.0, -3.0, 1.0), 3)):
        before = system.cost
        if steps >= order:
            n = steps - order + 1
            window = [v[k : k + n] for k in range(order)]
            res = (window[1] - window[0]) if order == 2 else (window[2] - 2.0 * window[1] + window[0])
            # Translation and joint coordinates: finite-difference stencil times the weight.
            w = np.where(plain, weight, 0.0)
            system.add_diagonal(np.arange(n), [np.broadcast_to(c * w, (n, robot.dim)) for c in stencil], res * w)
            # Base rotation: three rows per group with the first-order tangent Jacobians.
            if order == 2:
                jac = [-b[:n], b[1 : n + 1] - a[:n], a[1 : n + 1]]
            else:
                jac = [b[:n], a[:n] - 2.0 * b[1 : n + 1], b[2 : n + 2] - 2.0 * a[1 : n + 1], a[2 : n + 2]]
            wa = weight[ang]
            system.add(np.arange(n), [j * wa[None, :, None] for j in jac], res[:, ang] * wa)
        costs[name] = system.cost - before
    # Terminal velocity damping: drive unconstrained final velocity steps calmly toward rest.
    # If an active holding hand or target pelvis is still moving at clip end (e.g. walking carry
    # or mid-reach), only damp free arms and waist so we never fight the moving reference target.
    term_cost = 0.0
    k_term = min(int(s.terminal_vel_frames), steps)
    if k_term > 0 and s.terminal_vel_root > 0.0 and s.terminal_vel_joint > 0.0:
        w_vel = np.empty(robot.dim)
        w_vel[:6] = tg.fps / s.terminal_vel_root
        w_vel[6:] = tg.fps / s.terminal_vel_joint
        holding_moving = False
        active_end = np.zeros(2, dtype=bool)
        if tg.frames >= 2:
            pel_end_spd = float(np.linalg.norm(tg.pelvis_pos[-1] - tg.pelvis_pos[-2]) * tg.fps)
            if pel_end_spd > 0.08:
                holding_moving = True
            for side in range(2):
                if tg.hand_active[-1, side]:
                    active_end[side] = True
                    w_spd = float(np.linalg.norm(tg.wrist_pos[-1, side] - tg.wrist_pos[-2, side]) * tg.fps)
                    if w_spd > 0.02:
                        holding_moving = True
        if holding_moving:
            w_vel[:6] = 0.0
            w_vel[robot.columns["legs"]] = 0.0
            jnames = robot.spec.joints
            for side_idx, side_name in enumerate(("left", "right")):
                if active_end[side_idx]:
                    for i, jn in enumerate(jnames):
                        if jn.startswith(f"{side_name}_") and jn in robot.spec.arm_joints:
                            w_vel[6 + i] = 0.0
        idx = np.arange(steps - k_term, steps)
        ramp = np.linspace(0.35, 1.0, k_term)
        before = system.cost
        w_plain = np.where(plain, w_vel, 0.0)[None, :] * ramp[:, None]
        if np.any(w_plain > 0.0):
            system.add_diagonal(idx, [-w_plain, w_plain], v[idx] * w_plain)
        wa = w_vel[ang]
        if np.any(wa > 0.0):
            # difference_jacobians returns (b, a) = (d v[t] / d q[t], d v[t] / d q[t+1]) directly.
            w_ang = ramp[:, None, None] * wa[None, :, None]
            system.add(idx, [b[idx] * w_ang, a[idx] * w_ang], v[idx][:, ang] * (ramp[:, None] * wa[None, :]))
        term_cost = system.cost - before
    costs["terminal_vel"] = term_cost
    return costs


def balance(robot: Robot, sw: Sweep, tg: Targets, cfg: TrajOptConfig, system: BlockBandedSystem, lever) -> float:
    """Distance of the motion to a balanced one (see ``trajopt.balance``).

    The plan is made for the centre of mass and the footholds of this configuration; the rows are
    its three terms with the plan held fixed, which is the exact derivative of the distance: follow
    the planned path, follow its acceleration, and keep the support polygon around its zero-moment
    point (footholds are unknowns too). ``lever`` ``(T,)`` is the height and vertical-acceleration
    lever the plan uses; it is given, not differentiated.
    """
    frames = tg.frames
    soles = [
        robot.point(sw, np.full(len(points), robot.feet[f]), points) for f, points in enumerate(robot.spec.sole_points)
    ]
    corners, owners = [], []
    for t in range(frames):
        grounded = [f for f in range(2) if tg.stance[t, f]]
        corners.append(np.vstack([soles[f][0][t, :, :2] for f in grounded]) if grounded else None)
        owners.append([(f, n) for f in grounded for n in range(len(robot.spec.sole_points[f]))])
    support = balance_plan.Support.from_corners(corners)
    radius = float(np.mean([np.mean(r) for r in robot.spec.sole_radii]))  # the margin counts from the sole edge
    plan = balance_plan.plan(
        sw.com[:, :2], lever, support, tg.fps, cfg.zmp_margin - radius, cfg.zmp, cfg.com_follow, cfg.com_acceleration
    )
    weight = np.sqrt(cfg.balance_weight)
    before = system.cost
    jcom = sw.jcom[:, :2]
    offset = sw.com[:, :2] - plan.path
    # Rows only where the plan departs from the motion: a balanced stretch is at distance zero and
    # free to move, and rows there would only tell the solver otherwise.
    moved = np.linalg.norm(offset, axis=1) > 1e-9
    at = np.flatnonzero(moved)
    if len(at):
        system.add(at, [jcom[at] * (weight / cfg.com_follow)], offset[at] * (weight / cfg.com_follow))
    at = np.flatnonzero(moved[:-2] | moved[1:-1] | moved[2:]) if frames >= 3 else np.zeros(0, dtype=int)
    if len(at):
        smooth = weight * tg.fps**2 / cfg.com_acceleration
        bend = (offset[at + 2] - 2.0 * offset[at + 1] + offset[at]) * smooth
        system.add(at, [jcom[at] * smooth, jcom[at + 1] * (-2.0 * smooth), jcom[at + 2] * smooth], bend)
    # Support: each violated edge, at the foot of the perpendicular from the planned zero-moment
    # point, moves like the lever between the two sole points it connects.
    at, rows, values = [], [], []
    for t in np.flatnonzero(np.any(plan.residual > 0.0, axis=1)):
        points, owner = corners[t], owners[t]
        for e in np.flatnonzero(plan.residual[t] > 0.0):
            n = support.normal[t, e]
            a, b = support.ends[t, e]
            along = points[b] - points[a]
            share = float(along @ (plan.zmp[t] - points[a]) / (along @ along))
            (fa, ka), (fb, kb) = owner[a], owner[b]
            edge = (1.0 - share) * (n @ soles[fa][1][t, ka, :2]) + share * (n @ soles[fb][1][t, kb, :2])
            at.append(t)
            rows.append(plan.slope[t, e] * edge)
            values.append(plan.residual[t, e])
    if at:
        unique, value, jac = _group_by_frame(np.asarray(at), np.asarray(values), np.asarray(rows))
        value = np.where(np.isfinite(value), value, 0.0)
        system.add(unique, [jac * weight], value * weight)
    # Quasi-static CoM margin: when target horizontal speed is low (stand, squat dwell, settle),
    # keep the projection of CoM strictly inside the grounded support polygon by ``static_com_margin``.
    # Weight depends only on fixed ``tg.pelvis_pos`` speed so the Jacobian is 100% exact.
    if cfg.static_com_margin > 0.0 and cfg.static_com_sigma > 0.0 and cfg.static_speed_thresh > 0.0 and frames >= 2:
        com_xy = sw.com[:, :2]
        tgt_spd = np.linalg.norm(np.gradient(tg.pelvis_pos[:, :2], axis=0) * tg.fps, axis=1)
        static_w = np.clip((cfg.static_speed_thresh - tgt_spd) / (0.5 * cfg.static_speed_thresh), 0.0, 1.0)
        margin_eff = cfg.static_com_margin - radius
        s_at, s_val, s_jac = [], [], []
        for t in np.flatnonzero(static_w > 1e-3):
            points, owner = corners[t], owners[t]
            if points is None:
                continue
            wt = float(static_w[t])
            for e in np.flatnonzero(support.exists[t]):
                n = support.normal[t, e]
                inside = -(float(n @ com_xy[t]) + float(support.offset[t, e]) + margin_eff)
                res_e, slope_e = _softplus_rows(np.array([inside]), cfg.static_com_sigma, width=0.0)
                if res_e[0] <= 0.0:
                    continue
                a, b = support.ends[t, e]
                along = points[b] - points[a]
                denom = float(along @ along)
                share = float(np.clip(along @ (com_xy[t] - points[a]) / denom, 0.0, 1.0)) if denom > 1e-12 else 0.5
                (fa, ka), (fb, kb) = owner[a], owner[b]
                edge_jac = (1.0 - share) * (n @ soles[fa][1][t, ka, :2]) + share * (n @ soles[fb][1][t, kb, :2])
                s_at.append(t)
                s_val.append(float(res_e[0]) * wt)
                s_jac.append(float(slope_e[0]) * wt * (-n @ jcom[t] + edge_jac))
        if s_at:
            unique, value, jac = _group_by_frame(np.asarray(s_at), np.asarray(s_val), np.asarray(s_jac))
            value = np.where(np.isfinite(value), value, 0.0)
            system.add(unique, [jac], value)
    return system.cost - before


def collisions(sw: Sweep, cfg: TrajOptConfig, system: BlockBandedSystem) -> float:
    if len(sw.contact_frame) == 0:
        return 0.0
    frames, value, jac = _group_by_frame(sw.contact_frame, sw.contact_distance - sw.contact_margin, sw.contact_jac)
    return _hinge(system, frames, value, jac, cfg.collision)


def proximity(robot: Robot, tg: Targets, cfg: TrajOptConfig, system: BlockBandedSystem, qpos, anchor) -> float:
    """Stay close to ``anchor``: the tangent difference of every frame, scaled per coordinate."""
    sigma = np.full(robot.dim, cfg.proximity_ang)
    sigma[robot.columns["root_lin"]] = cfg.proximity_lin
    residual = robot.offset(anchor, qpos) / sigma
    before = system.cost
    system.add_diagonal(np.arange(tg.frames), [np.broadcast_to(1.0 / sigma, residual.shape)], residual)
    return system.cost - before


def _groups(robot, sw, tg, cfg, qpos, lever: np.ndarray | None, anchor: np.ndarray | None):
    """The term groups of the problem as ``(name, add)``; ``add(system)`` returns the costs it added.

    With an ``anchor`` trajectory the groups that express preference (posture, balance) are replaced
    by staying close to it: what must hold is then enforced with the least change to the anchor.
    Balance is part of the problem when its ``lever`` is given (see ``balance``).
    """
    yield "wrists", lambda system: {"wrists": wrists(robot, sw, tg, cfg, system)}
    yield "feet", lambda system: feet(robot, sw, tg, cfg, system)
    yield "joints", lambda system: joints(robot, sw, tg, cfg, system, qpos)
    yield "smoothness", lambda system: smoothness(robot, sw, tg, cfg, system)
    yield "collision", lambda system: {"collision": collisions(sw, cfg, system)}
    if anchor is not None:
        yield "proximity", lambda system: {"proximity": proximity(robot, tg, cfg, system, qpos, anchor)}
        return
    yield "posture", lambda system: posture(robot, sw, tg, cfg, system)
    if lever is not None:
        yield "balance", lambda system: {"balance": balance(robot, sw, tg, cfg, system, lever)}


def assemble(
    robot: Robot,
    sw: Sweep,
    tg: Targets,
    cfg: TrajOptConfig,
    qpos: np.ndarray,
    lever: np.ndarray | None = None,
    anchor: np.ndarray | None = None,
) -> tuple[BlockBandedSystem, dict[str, float]]:
    """Linearise every term at ``qpos`` (whose sweep is ``sw``)."""
    system = BlockBandedSystem(tg.frames, robot.dim, reach=3)
    costs: dict[str, float] = {}
    for _, add in _groups(robot, sw, tg, cfg, qpos, lever, anchor):
        costs.update(add(system))
    costs.setdefault("balance", 0.0)
    return system, costs


def assemble_by_group(
    robot: Robot,
    sw: Sweep,
    tg: Targets,
    cfg: TrajOptConfig,
    qpos: np.ndarray,
    lever: np.ndarray | None = None,
    anchor: np.ndarray | None = None,
) -> dict[str, BlockBandedSystem]:
    """One system per term group: the same rows as ``assemble``, kept apart for diagnostics and checks."""
    out = {}
    for name, add in _groups(robot, sw, tg, cfg, qpos, lever, anchor):
        out[name] = BlockBandedSystem(tg.frames, robot.dim, reach=3)
        add(out[name])
    return out
