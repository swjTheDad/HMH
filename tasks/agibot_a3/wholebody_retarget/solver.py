"""Grounded 35-DoF retargeting on SE(3), with bounded temporal projection at reference FPS."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import mujoco
import numpy as np
from scipy import sparse
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

from human2robot.retarget.omni.kinematics import support_halfspaces, support_polygon
from human2robot.scene.constraints import ScenePolicy, descendants

from ...shared_trajectory.collision import CollisionLinearizationError, ConvexScenePolicy
from ...shared_trajectory.optimizer import Settings
from ...shared_trajectory.qp import solve_qp
from .config import WholeBodyRetargetConfig
from .kinematics import (
    FREE_NQ,
    FREE_NV,
    QUAT,
    SIDES,
    XYZ,
    CollisionEvaluation,
    WholeBodySceneCollisionBarrier,
    _hand_layout,
    body_pose_and_palm_jacobians,
    build_wholebody_index_map,
    project_coupled_hand_trajectories,
)
from .types import WholeBodyIndexMap, WholeBodySolveResult

ANGULAR = slice(3, FREE_NV)
HINGES = slice(FREE_NV, None)
_FOOT_POLISH_M = 0.001
_COLLISION_POLISH_M = 0.0016


def _unit_quats(values: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm < 1e-12):
        raise ValueError("Expected finite, nonzero wxyz quaternions")
    return values / norm


def _saturate_disp(dp: np.ndarray, delta: float = 0.022) -> tuple[np.ndarray, np.ndarray]:
    """Smoothly cap tracking pull beyond `delta` m while staying >99.9% exact L2 inside 1–3 mm."""
    s = 1.0 + float(dp @ dp) / (delta * delta)
    phi = s ** (-0.25)
    jac = phi * (np.eye(3) - (0.5 / (delta * delta * s)) * np.outer(dp, dp))
    return phi * dp, jac


def _hinge_comfort_residual_and_jac(
    q_hinges: np.ndarray,
    c_lo: np.ndarray,
    c_hi: np.ndarray,
    c_width: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """C^1-smooth end-of-range comfort residual keeping joints inside RL's soft-limit margin when slack."""
    u_hi = q_hinges - c_hi
    u_lo = c_lo - q_hinges
    psi_hi = np.where(
        u_hi <= 0.0,
        0.0,
        np.where(u_hi < c_width, 0.5 * u_hi * u_hi / c_width, u_hi - 0.5 * c_width),
    )
    psi_lo = np.where(
        u_lo <= 0.0,
        0.0,
        np.where(u_lo < c_width, 0.5 * u_lo * u_lo / c_width, u_lo - 0.5 * c_width),
    )
    dpsi_hi = np.where(u_hi <= 0.0, 0.0, np.minimum(u_hi / c_width, 1.0))
    dpsi_lo = np.where(u_lo <= 0.0, 0.0, np.minimum(u_lo / c_width, 1.0))
    res = weights * (psi_hi - psi_lo)
    diag_jac = weights * (dpsi_hi + dpsi_lo)
    excess = float(np.max(np.maximum(np.maximum(u_hi, u_lo), 0.0))) if len(q_hinges) else 0.0
    return res, diag_jac, excess


def _difference(idx: WholeBodyIndexMap, current: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Position difference in the optimized tangent space, including body-local root rotation."""
    delta = np.empty(len(idx.opt_dofs))
    delta[XYZ] = target[XYZ] - current[XYZ]
    mujoco.mju_subQuat(delta[ANGULAR], target[QUAT], current[QUAT])
    delta[HINGES] = target[idx.hinge_qpos_adrs] - current[idx.hinge_qpos_adrs]
    return delta


def _move(idx: WholeBodyIndexMap, pose: np.ndarray, delta: np.ndarray) -> np.ndarray:
    moved = pose.copy()
    moved[XYZ] += delta[XYZ]
    mujoco.mju_quatIntegrate(moved[QUAT], delta[ANGULAR], 1.0)
    moved[idx.hinge_qpos_adrs] += delta[HINGES]
    return moved


@dataclass
class _Bounds:
    lower: np.ndarray
    upper: np.ndarray
    neighbors: tuple[np.ndarray, ...]
    angular_step: float

    @classmethod
    def for_frame(
        cls,
        prior: np.ndarray,
        neighbors: tuple[np.ndarray, ...],
        idx: WholeBodyIndexMap,
        fps: float,
        cfg: WholeBodyRetargetConfig,
    ) -> _Bounds:
        shift, lift = cfg.pelvis_max_xy_shift_m, cfg.pelvis_max_lift_above_prior_m
        lower = np.r_[prior[:2] - shift, -np.inf, np.full(3, -np.inf), idx.hinge_lower]
        upper = np.r_[prior[:2] + shift, prior[2] + lift, np.full(3, np.inf), idx.hinge_upper]
        # The shared gait contract bounds root linear and angular velocity norms.
        scale = cfg.velocity_limit_scale / fps
        linear_step = Settings.root_velocity_limit * scale / np.sqrt(3)
        for neighbor in neighbors:
            lower[XYZ] = np.maximum(lower[XYZ], neighbor[XYZ] - linear_step)
            upper[XYZ] = np.minimum(upper[XYZ], neighbor[XYZ] + linear_step)
            hinge = neighbor[idx.hinge_qpos_adrs]
            lower[HINGES] = np.maximum(lower[HINGES], hinge - idx.hinge_vmax * scale)
            upper[HINGES] = np.minimum(upper[HINGES], hinge + idx.hinge_vmax * scale)
        if np.any(lower > upper + 1e-12):
            raise ValueError("Empty intersection of gait, mechanical and neighboring velocity bounds")
        return cls(np.minimum(lower, upper), upper, neighbors, Settings.root_angular_velocity_limit * scale)

    def project(self, idx: WholeBodyIndexMap, pose: np.ndarray) -> None:
        pose[XYZ] = np.clip(pose[XYZ], self.lower[XYZ], self.upper[XYZ])
        adr = idx.hinge_qpos_adrs
        pose[adr] = np.clip(pose[adr], self.lower[HINGES], self.upper[HINGES])
        for neighbor in self.neighbors:
            delta = np.empty(3)
            mujoco.mju_subQuat(delta, pose[QUAT], neighbor[QUAT])
            length = np.linalg.norm(delta)
            if length > self.angular_step:
                pose[QUAT] = neighbor[QUAT]
                mujoco.mju_quatIntegrate(pose[QUAT], delta, self.angular_step / length)

    def angular_feasible(self, pose: np.ndarray) -> bool:
        # Geodesic distance of unit quaternions <= angular_step, independent of cover.
        threshold = np.cos(min(np.pi, self.angular_step) / 2) - 2e-15
        return all(abs(pose[QUAT] @ neighbor[QUAT]) >= threshold for neighbor in self.neighbors)


def _sole_contact_points_local(manifest: dict[str, Any], side: str) -> np.ndarray:
    """Return flat-sole contact perimeter points in local ankle coordinates."""
    foot_cfg = manifest["feet"][side]
    pts = np.asarray(foot_cfg["points"], dtype=np.float64)
    radii = np.asarray(foot_cfg["radii"], dtype=np.float64)
    flat_mask = pts[:, 2] <= float(np.min(pts[:, 2])) + 0.007
    if not np.any(flat_mask):
        return np.asarray(foot_cfg["support_points"], dtype=np.float64)
    expanded = []
    for p, r in zip(pts[flat_mask], radii[flat_mask], strict=True):
        for dx, dy in ((r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r)):
            expanded.append([p[0] + dx, p[1] + dy, p[2] - r])
    return np.asarray(expanded, dtype=np.float64)


def _project_point_to_shrunk_polygon(point_xy: np.ndarray, polygon: np.ndarray, margin_m: float) -> np.ndarray:
    """Euclidean projection of `point_xy` onto an inward-shrunk 2D convex support polygon."""
    pt = np.asarray(point_xy, dtype=np.float64)
    if margin_m < 0.0:
        return pt.copy()
    normals, starts = support_halfspaces(polygon)
    if normals.shape[0] < 3:
        return pt.copy()
    centroid = np.mean(polygon, axis=0)
    c_margins = np.sum(normals * (centroid - starts), axis=1)
    eff_margin = min(float(margin_m), max(0.0, float(np.min(c_margins)) - 0.005))
    rhs = np.sum(normals * starts, axis=1) + eff_margin
    if float(np.min(normals @ pt - rhs)) >= 0.0:
        return pt.copy()

    best_x = centroid.copy()
    best_d2 = float(np.sum((best_x - pt) ** 2))
    for i in range(len(normals)):
        cand = pt + (rhs[i] - float(normals[i] @ pt)) * normals[i]
        if float(np.min(normals @ cand - rhs)) >= -1e-9:
            d2 = float(np.sum((cand - pt) ** 2))
            if d2 < best_d2:
                best_d2, best_x = d2, cand
    for i in range(len(normals)):
        for j in range(i + 1, len(normals)):
            mat = np.vstack((normals[i], normals[j]))
            if abs(float(np.linalg.det(mat))) < 1e-9:
                continue
            cand = np.linalg.solve(mat, np.array([rhs[i], rhs[j]], dtype=np.float64))
            if float(np.min(normals @ cand - rhs)) >= -1e-9:
                d2 = float(np.sum((cand - pt) ** 2))
                if d2 < best_d2:
                    best_d2, best_x = d2, cand
    return best_x


@dataclass
class _Targets:
    pos: np.ndarray
    quat: np.ndarray
    palm: np.ndarray
    com: np.ndarray
    com_delta_norm: np.ndarray
    bodies: tuple[int, ...]
    offsets: tuple[np.ndarray, ...]

    @classmethod
    def from_inputs(
        cls,
        model: mujoco.MjModel,
        idx: WholeBodyIndexMap,
        prior: np.ndarray,
        hands: dict[str, Any],
        manifest: dict[str, Any],
        fps: float,
        cfg: WholeBodyRetargetConfig,
    ) -> _Targets:
        feet = tuple(idx.foot_body_ids[s] for s in SIDES)
        wrists = tuple(idx.wrist_body_ids[s] for s in SIDES)
        offsets = (np.array(cfg.palm_center_local_left), np.array(cfg.palm_center_local_right))
        sole_local = tuple(_sole_contact_points_local(manifest, s) for s in SIDES)
        bodies = feet + wrists
        count = len(prior)
        pos = np.empty((count, len(bodies), 3))
        quat = np.empty((count, len(bodies), 4))
        com_raw = np.empty((count, 2))
        palm = np.empty((count, len(wrists), 3))
        sole_xy: list[list[np.ndarray]] = []
        sole_z_min = np.empty((count, len(feet)))
        data = mujoco.MjData(model)
        for t, pose in enumerate(prior):
            data.qpos[:] = pose
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            pos[t, : len(feet)] = data.xpos[list(feet)]
            quat[t, : len(feet)] = data.xquat[list(feet)]
            com_raw[t] = data.subtree_com[idx.pelvis_body_id, :2]
            frame_soles: list[np.ndarray] = []
            for fi, bid in enumerate(feet):
                rot = data.xmat[bid].reshape(3, 3)
                pts_w = data.xpos[bid] + sole_local[fi] @ rot.T
                frame_soles.append(pts_w[:, :2].copy())
                sole_z_min[t, fi] = float(np.min(pts_w[:, 2]))
            sole_xy.append(frame_soles)

        dt = 1.0 / max(float(fps), 1e-6)
        if count > 1:
            foot_speed = np.linalg.norm(np.gradient(pos[:, : len(feet), :2], dt, axis=0), axis=-1)
            win = max(1, int(round(0.25 * float(fps))))
            foot_speed_win = maximum_filter1d(foot_speed, size=2 * win + 1, axis=0, mode="nearest")
        else:
            foot_speed_win = np.zeros((count, len(feet)))

        com = com_raw.copy()
        com_delta_norm = np.zeros(count, dtype=np.float64)
        for t in range(count):
            z_ground = float(np.min(sole_z_min[t]))
            primary = int(np.argmin(sole_z_min[t]))
            stance_center = np.mean(sole_xy[t][primary], axis=0)
            active_pts: list[np.ndarray] = []
            for fi in range(len(feet)):
                if sole_z_min[t, fi] <= z_ground + cfg.com_stance_height_tol_m:
                    active_pts.append(sole_xy[t][fi])
                else:
                    # Smoothly retain stride capture hull across dynamic swings while reducing to single foot on static lift:
                    span = max(float(cfg.com_swing_speed_span_mps), 1e-6)
                    w_swing = float(np.clip((foot_speed_win[t, fi] - cfg.com_swing_speed_lo_mps) / span, 0.0, 1.0))
                    if w_swing > 1e-4:
                        active_pts.append(stance_center + w_swing * (sole_xy[t][fi] - stance_center))
            poly = support_polygon(np.vstack(active_pts))
            projected = _project_point_to_shrunk_polygon(com_raw[t], poly, cfg.com_support_margin_m)
            delta = projected - com_raw[t]
            shift_norm = float(np.linalg.norm(delta))
            if shift_norm > 1e-9:
                com[t] = projected
                com_delta_norm[t] = shift_norm

        for i, side in enumerate(SIDES):
            wrist = np.asarray(hands[f"{side}_qpos"])
            col = len(feet) + i
            pos[:, col] = wrist[:, XYZ]
            quat[:, col] = _unit_quats(wrist[:, QUAT])
            palm[:, i] = pos[:, col] + Rotation.from_quat(quat[:, col], scalar_first=True).apply(offsets[i])
        return cls(pos, quat, palm, com, com_delta_norm, bodies, offsets)


@dataclass
class _Evaluation:
    residual: np.ndarray
    jacobian: np.ndarray
    foot_error: np.ndarray
    palm_error: np.ndarray
    wrist_rotation: np.ndarray
    com_error: float
    comfort_excess: float
    collision: CollisionEvaluation

    def needs_polish(self) -> bool:
        return (
            self.foot_error.max() > _FOOT_POLISH_M
            or max(self.collision.scene_violation, self.collision.self_penetration) > _COLLISION_POLISH_M
        )


class _FrameSolver:
    def __init__(
        self,
        model: mujoco.MjModel,
        idx: WholeBodyIndexMap,
        targets: _Targets,
        barrier: WholeBodySceneCollisionBarrier,
        cfg: WholeBodyRetargetConfig,
    ) -> None:
        self.model, self.idx, self.targets = model, idx, targets
        self.barrier, self.cfg = barrier, cfg
        n = len(idx.opt_dofs)
        weights = np.full(n, cfg.arm_prior_weight)
        weights[XYZ], weights[ANGULAR] = cfg.pelvis_pos_prior_weight, cfg.pelvis_rot_prior_weight
        weights[idx.leg_opt_cols] = cfg.leg_prior_weight
        waist = np.array([i for i, name in enumerate(idx.hinge_names) if name.startswith("waist_")], dtype=int)
        weights[FREE_NV + waist] = cfg.waist_prior_weight
        self.prior_weights = weights
        self.vel_weights = np.r_[
            np.full(FREE_NV, cfg.pelvis_vel_weight), np.full(n - FREE_NV, cfg.joint_vel_weight)
        ]
        raw_lo = idx.hinge_lower - cfg.joint_limit_margin_rad
        raw_hi = idx.hinge_upper + cfg.joint_limit_margin_rad
        self.hinge_mid = 0.5 * (raw_lo + raw_hi)
        self.hinge_half = np.maximum(0.5 * (raw_hi - raw_lo), 1e-6)
        self.comfort_lo = self.hinge_mid - cfg.joint_comfort_factor * self.hinge_half
        self.comfort_hi = self.hinge_mid + cfg.joint_comfort_factor * self.hinge_half
        self.comfort_width = np.maximum(cfg.joint_comfort_ramp_fraction * self.hinge_half, 1e-4)
        c_weights = np.full(len(idx.hinge_names), cfg.hinge_comfort_weight)
        c_weights[waist] = cfg.waist_comfort_weight
        self.comfort_weights = c_weights
        self.waist_cols = waist
        self.qp_buffer = np.empty((n, n + 7))
        self.qp_index = np.empty(n, dtype=np.int32)

    def evaluate(
        self,
        t: int,
        pose: np.ndarray,
        prior: np.ndarray,
        prev: np.ndarray | None,
        *,
        polish: bool = False,
        audit: bool = False,
    ) -> _Evaluation:
        idx, cfg, targets = self.idx, self.cfg, self.targets
        collision = self.barrier.evaluate(pose, t, audit=audit)
        data = self.barrier.data
        residual, jacobian = [], []
        foot_err, palm_err, wrist_rot = [], [], []
        # During feasibility restoration prioritize pinned feet and active clearances.
        if getattr(self, "_boost_collision", False):
            foot_scale, collision_scale, wrist_pos_scale, vel_scale = 4.0, 26.0, 0.72, 0.65
        elif polish:
            foot_scale, collision_scale, wrist_pos_scale, vel_scale = 4.0, 14.0, 1.0, 1.0
        else:
            foot_scale, collision_scale, wrist_pos_scale, vel_scale = 1.0, 1.0, 1.0, 1.0
        for i, body in enumerate(targets.bodies):
            wrist = i - len(SIDES)
            offset = targets.offsets[wrist] if wrist >= 0 else None
            pos, quat, jp, jr, palm, jp_palm = body_pose_and_palm_jacobians(self.model, data, body, offset)
            dp = pos - targets.pos[t, i]
            # Use a body-local log and its exact derivative w.r.t. a body-local angular increment.
            rot = np.empty(3)
            mujoco.mju_subQuat(rot, targets.quat[t, i], quat)
            dr = np.empty((3, 3))
            mujoco.mjd_subQuat(targets.quat[t, i], quat, None, dr)
            if wrist < 0:
                pos_weight, rot_weight = cfg.foot_pos_weight * foot_scale, cfg.foot_rot_weight * foot_scale
                foot_err.append(np.linalg.norm(dp))
                residual.extend((pos_weight * dp, rot_weight * rot))
                jacobian.extend(
                    (
                        pos_weight * jp[:, idx.opt_dofs],
                        rot_weight * dr @ data.xmat[body].reshape(3, 3).T @ jr[:, idx.opt_dofs],
                    )
                )
            else:
                pos_weight = cfg.wrist_pos_weight * wrist_pos_scale
                rot_weight = cfg.wrist_rot_weight
                palm_weight = cfg.palm_center_weight * wrist_pos_scale
                dp_palm = palm - targets.palm[t, wrist]
                palm_err.append(np.linalg.norm(dp_palm))
                wrist_rot.append(np.linalg.norm(rot))
                dp_palm_sat, j_palm_sat = _saturate_disp(dp_palm, delta=0.032)
                dp_wrist_sat, j_wrist_sat = _saturate_disp(dp, delta=0.036)
                residual.append(palm_weight * dp_palm_sat)
                jacobian.append(palm_weight * (j_palm_sat @ jp_palm[:, idx.opt_dofs]))
                residual.extend((pos_weight * dp_wrist_sat, rot_weight * rot))
                jacobian.extend(
                    (
                        pos_weight * (j_wrist_sat @ jp[:, idx.opt_dofs]),
                        rot_weight * dr @ data.xmat[body].reshape(3, 3).T @ jr[:, idx.opt_dofs],
                    )
                )
        jcom = np.empty((3, self.model.nv))
        mujoco.mj_jacSubtreeCom(self.model, data, jcom, idx.pelvis_body_id)
        dcom_xy = data.subtree_com[idx.pelvis_body_id, :2] - targets.com[t]
        com_err = float(np.linalg.norm(dcom_xy))
        residual.append(cfg.com_xy_weight * dcom_xy)
        jacobian.append(cfg.com_xy_weight * jcom[:2, idx.opt_dofs])
        prior_weights = self.prior_weights
        com_shift = float(targets.com_delta_norm[t])
        if com_shift > 0.0:
            prior_weights = prior_weights.copy()
            sigma = max(float(cfg.com_projection_leg_sigma_m), 1e-6)
            prior_weights[idx.leg_opt_cols] *= 1.0 / (1.0 + com_shift / sigma)
        for ref, weights in ((prior, prior_weights), (prev, self.vel_weights * vel_scale)):
            if ref is not None:
                delta = _difference(idx, ref, pose)
                j = np.diag(weights)
                droot = np.empty((3, 3))
                mujoco.mjd_subQuat(pose[QUAT], ref[QUAT], droot, None)
                j[ANGULAR, ANGULAR] = weights[ANGULAR, None] * droot
                residual.append(weights * delta)
                jacobian.append(j)
        comfort_excess = 0.0
        if np.any(self.comfort_weights > 0.0):
            r_comf, dj_comf, comfort_excess = _hinge_comfort_residual_and_jac(
                pose[idx.hinge_qpos_adrs],
                self.comfort_lo,
                self.comfort_hi,
                self.comfort_width,
                self.comfort_weights,
            )
            active_c = np.flatnonzero(dj_comf > 0.0)
            if len(active_c):
                j_comf = np.zeros((len(active_c), len(idx.opt_dofs)), dtype=np.float64)
                j_comf[np.arange(len(active_c)), FREE_NV + active_c] = dj_comf[active_c]
                residual.append(r_comf[active_c])
                jacobian.append(j_comf)
        weight = cfg.collision_weight * collision_scale
        residual.append(weight * collision.residual)
        jacobian.append(weight * collision.jacobian)
        return _Evaluation(
            np.concatenate(residual),
            np.vstack(jacobian),
            np.array(foot_err),
            np.array(palm_err),
            np.array(wrist_rot),
            com_err,
            comfort_excess,
            collision,
        )

    def _box_step(self, hess: np.ndarray, grad: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        # A joint between two speed-saturated neighbors can have exactly one feasible value.
        # Eliminate that coordinate; MuJoCo's box QP requires strictly ordered endpoints.
        free = hi - lo > 1e-12
        step = np.clip(np.zeros_like(grad), lo, hi)
        if not free.all():
            grad = grad[free] + hess[np.ix_(free, ~free)] @ step[~free]
            hess = hess[np.ix_(free, free)]
            lo, hi = lo[free], hi[free]
        n = len(grad)
        if n:
            solution = np.zeros(n)
            buffer = self.qp_buffer.ravel()[: n * (n + 7)].reshape(n, n + 7)
            rank = mujoco.mju_boxQP(solution, buffer, self.qp_index[:n], hess, grad, lo, hi)
            if rank < 0:
                # A projected diagonally scaled descent direction also admits an Armijo step.
                solution = np.clip(-grad / np.diag(hess), lo, hi)
            step[free] = solution
        return step

    def solve(
        self,
        t: int,
        pose: np.ndarray,
        prior: np.ndarray,
        prev: np.ndarray | None,
        bounds: _Bounds,
        iterations: int,
        *,
        polish: bool = False,
        initial: _Evaluation | None = None,
    ) -> np.ndarray:
        cfg, idx = self.cfg, self.idx
        ev = initial or self.evaluate(t, pose, prior, prev, polish=polish)
        for _ in range(iterations):
            r, j = ev.residual, ev.jacobian
            cost = 0.5 * (r @ r)
            grad, hess = j.T @ r, j.T @ j
            # Marquardt scaling gives translation and rotation comparable trust regions.
            hess.flat[:: len(grad) + 1] += cfg.lm_damping * np.maximum(np.diag(hess), 1.0)
            x = np.r_[pose[XYZ], np.zeros(3), pose[idx.hinge_qpos_adrs]]
            step = self._box_step(hess, grad, bounds.lower - x, bounds.upper - x)
            length = np.linalg.norm(step)
            if length < 2e-5:
                break
            alpha = min(1.0, cfg.max_step_norm / length)
            for _ in range(8):
                trial = _move(idx, pose, alpha * step)
                bounds.project(idx, trial)
                if bounds.angular_feasible(trial):
                    try:
                        candidate = self.evaluate(t, trial, prior, prev, polish=polish)
                    except CollisionLinearizationError:
                        alpha *= 0.5
                        continue
                    descent = grad @ _difference(idx, pose, trial)
                    new_cost = 0.5 * (candidate.residual @ candidate.residual)
                    if descent < 0 and new_cost <= cost + 1e-4 * descent:
                        break
                alpha *= 0.5
            else:
                break
            pose, ev = trial, candidate
            if polish:
                if not ev.needs_polish():
                    break
            elif (
                ev.foot_error.max() < 0.00035
                and ev.palm_error.max() < 0.0008
                and ev.wrist_rotation.max() < 0.005
                and (self.targets.com_delta_norm[t] == 0.0 or ev.com_error < 0.004)
                and ev.comfort_excess < 0.002
                and max(ev.collision.scene_violation, ev.collision.self_penetration) < _COLLISION_POLISH_M
            ):
                break
            if cost - new_cost < 1e-4 * max(cost, 1.0):
                break
        return pose


def _pentadiagonal_c2_filter(values: np.ndarray, lam_v: float, lam_a: float) -> np.ndarray:
    """Zero-phase O(T) C2 smoother solving `(I + lam_v D1^T D1 + lam_a D2^T D2) x = values`."""
    n = len(values)
    if n < 4 or (lam_v <= 0.0 and lam_a <= 0.0):
        return values.copy()
    d0 = np.ones(n, dtype=np.float64)
    d1 = np.zeros(n - 1, dtype=np.float64)
    d2 = np.zeros(n - 2, dtype=np.float64)
    if lam_v > 0.0:
        d0[:-1] += lam_v
        d0[1:] += lam_v
        d1 -= lam_v
    if lam_a > 0.0:
        d0[:-2] += lam_a
        d0[1:-1] += 4.0 * lam_a
        d0[2:] += lam_a
        d1[:-1] -= 2.0 * lam_a
        d1[1:] -= 2.0 * lam_a
        d2 += lam_a
    ab = np.zeros((5, n), dtype=np.float64)
    ab[0, 2:] = d2
    ab[1, 1:] = d1
    ab[2, :] = d0
    ab[3, :-1] = d1
    ab[4, :-2] = d2
    return solve_banded((2, 2), ab, values, overwrite_ab=True, overwrite_b=False)


def _smooth_finger_corridor_c2(
    u_ref: np.ndarray,
    env_lo: np.ndarray,
    env_hi: np.ndarray,
    u_step: np.ndarray,
    active_cols: list[int],
) -> np.ndarray:
    """Project finger trajectories into `[env_lo, env_hi]` & `|D1 u| <= u_step` with C2 minimum-acceleration bell curves."""
    n_frames = len(u_ref)
    u_out = u_ref.copy()
    if n_frames <= 2 or not active_cols:
        u_out[0] = np.clip(u_out[0], env_lo[0], env_hi[0])
        for t in range(1, n_frames):
            lo_t = np.maximum(env_lo[t], u_out[t - 1] - u_step)
            hi_t = np.minimum(env_hi[t], u_out[t - 1] + u_step)
            u_out[t] = np.clip(u_out[t], np.minimum(lo_t, hi_t), hi_t)
        return u_out

    d1 = sparse.diags([-1.0, 1.0], [0, 1], shape=(n_frames - 1, n_frames), format="csc")
    d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n_frames - 2, n_frames), format="csc")
    p_1d = sparse.eye(n_frames, format="csc") + 1.5 * (d1.T @ d1) + 18.0 * (d2.T @ d2)
    a_1d = sparse.vstack([sparse.eye(n_frames, format="csc"), d1], format="csc")

    m = len(active_cols)
    p_all = sparse.block_diag([p_1d] * m, format="csc")
    a_all = sparse.block_diag([a_1d] * m, format="csc")
    q_all = np.zeros(n_frames * m, dtype=np.float64)
    lo_blocks: list[np.ndarray] = []
    hi_blocks: list[np.ndarray] = []
    for col in active_cols:
        ref_c = u_ref[:, col]
        d_ref = np.diff(ref_c)
        mid_c = 0.5 * (env_lo[:, col] + env_hi[:, col])
        lo_c = np.minimum(env_lo[:, col], mid_c) - ref_c
        hi_c = np.maximum(env_hi[:, col], mid_c) - ref_c
        step_c = u_step[col] * (1.0 + 1e-6)
        lo_blocks.extend([lo_c, -step_c - d_ref])
        hi_blocks.extend([hi_c, step_c - d_ref])
    try:
        sol = solve_qp(p_all, q_all, a_all, np.concatenate(lo_blocks), np.concatenate(hi_blocks))
        deltas = sol.x.reshape(m, n_frames)
        for idx_c, col in enumerate(active_cols):
            u_out[:, col] = u_ref[:, col] + deltas[idx_c]
        return u_out
    except RuntimeError:
        u_out[0] = np.clip(u_out[0], env_lo[0], env_hi[0])
        for t in range(1, n_frames):
            lo_t = np.maximum(env_lo[t], u_out[t - 1] - u_step)
            hi_t = np.minimum(env_hi[t], u_out[t - 1] + u_step)
            u_out[t] = np.clip(u_out[t], np.minimum(lo_t, hi_t), hi_t)
        return u_out


def _smooth_corrections(
    poses: np.ndarray, prior: np.ndarray, idx: WholeBodyIndexMap, fps: float, cfg: WholeBodyRetargetConfig
) -> None:
    corrections = np.array([_difference(idx, ref, pose) for ref, pose in zip(prior, poses, strict=True)])
    if cfg.temporal_smooth_sigma > 0 and len(poses) > 2:
        corrections[1:-1] = gaussian_filter1d(corrections, cfg.temporal_smooth_sigma, axis=0, mode="nearest")[
            1:-1
        ]
    for t in range(len(poses)):
        pose = _move(idx, prior[t], corrections[t])
        neighbors = (poses[t - 1],) if t else ()
        _Bounds.for_frame(prior[t], neighbors, idx, fps, cfg).project(idx, pose)
        poses[t, :FREE_NQ] = pose[:FREE_NQ]
        poses[t, idx.hinge_qpos_adrs] = pose[idx.hinge_qpos_adrs]


def _polish_coupled_fingers_in_scene(
    model: mujoco.MjModel,
    poses: np.ndarray,
    idx: WholeBodyIndexMap,
    scene_policy_cfg: dict[str, Any],
    manifest: dict[str, Any],
    fps: float,
    cfg: WholeBodyRetargetConfig,
) -> None:
    """Minimally adjust 20 coupled active finger joints when attached wrists leave >1.5 mm residual contact."""
    n_frames = len(poses)
    u_cols: list[np.ndarray] = []
    q_adrs: list[np.ndarray] = []
    couplings: list[np.ndarray] = []
    offsets: list[np.ndarray] = []
    u_los: list[np.ndarray] = []
    u_his: list[np.ndarray] = []
    u_steps: list[np.ndarray] = []
    m_finger = np.zeros((model.nv, 20), dtype=np.float64)

    col_offset = 0
    for side in SIDES:
        hand = _hand_layout(side)
        adrs = idx.hand_qpos_adrs[side]
        dofs = np.array([model.joint("robot/" + n).dofadr[0] for n in hand.names], dtype=int)
        act_cols = idx.hand_active_cols[side]
        n_act = len(act_cols)
        c_mat = hand.coupling.copy()
        off = np.zeros(len(hand.names), dtype=np.float64)
        lo = np.full(n_act, -np.inf)
        hi = np.full(n_act, np.inf)
        sp = np.full(n_act, np.inf)
        for row, name in enumerate(hand.names):
            rule = manifest["mimic"].get(name, {})
            parent = rule.get("joint", name)
            col = hand.active.index(parent)
            ratio = float(rule.get("multiplier", 1.0))
            off[row] = float(rule.get("offset", 0.0))
            lim = manifest["joint_limits"][name]
            a = max(lim["lower"], hand.joint_range[row, 0]) + cfg.joint_limit_margin_rad
            b = min(lim["upper"], hand.joint_range[row, 1]) - cfg.joint_limit_margin_rad
            if rule:
                c_mat[row] = 0.0
                c_mat[row, col] = ratio
            x, y = sorted(((a - off[row]) / ratio, (b - off[row]) / ratio))
            lo[col], hi[col] = max(lo[col], x), min(hi[col], y)
            sp[col] = min(sp[col], lim["velocity"] / abs(ratio))
        lo, hi = np.nextafter(lo, np.inf), np.nextafter(hi, -np.inf)
        m_finger[dofs, col_offset : col_offset + n_act] = c_mat
        u_cols.append(adrs[act_cols])
        q_adrs.append(adrs)
        couplings.append(c_mat)
        offsets.append(off)
        u_los.append(lo)
        u_his.append(hi)
        u_steps.append(cfg.velocity_limit_scale * sp / fps)
        col_offset += n_act

    u_lo = np.concatenate(u_los)
    u_hi = np.concatenate(u_his)
    u_step = np.concatenate(u_steps)
    u_seq = np.hstack([poses[:, cols] for cols in u_cols]).copy()
    u_ref = u_seq.copy()

    # Build hand-pair-filtered ConvexScenePolicy so each evaluation takes <0.2 ms:
    original = ScenePolicy(scene_policy_cfg["task"], scene_policy_cfg["program"])
    original.model, original.data = model, mujoco.MjData(model)
    hand_bodies = set().union(*(descendants(model, b) for b in idx.wrist_body_ids.values()))
    is_hand_geom = np.isin(model.geom_bodyid, list(hand_bodies))
    is_robot_geom = np.array([(model.geom(g).name or "").startswith("robot/") for g in range(model.ngeom)])
    kept_pairs = [p for p in original.pairs if is_hand_geom[p[0]] or is_hand_geom[p[1]]]
    original.pairs = kept_pairs
    original.pair_array = np.array(kept_pairs, dtype=int).reshape(-1, 2)
    policy = ConvexScenePolicy(original)
    data = policy.data
    ja = np.empty((3, model.nv), dtype=np.float64)
    jb = np.empty((3, model.nv), dtype=np.float64)
    qp_buffer = np.empty((20, 27), dtype=np.float64)
    qp_index = np.empty(20, dtype=np.int32)

    def _write_u(pose: np.ndarray, u_vec: np.ndarray) -> None:
        pose[q_adrs[0]] = couplings[0] @ u_vec[:10] + offsets[0]
        pose[q_adrs[1]] = couplings[1] @ u_vec[10:] + offsets[1]

    def _eval_finger_pen(
        t: int, pose_base: np.ndarray, u_vec: np.ndarray, u_target: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        pose = pose_base.copy()
        _write_u(pose, u_vec)
        policy.set_state(pose, float(t))
        samples = policy.samples(detection=0.008)
        mujoco.mj_fwdPosition(model, data)

        pens: list[float] = []
        rows: list[np.ndarray] = []
        worst = 0.0
        target_tol = 0.0014
        for s in samples:
            a, b = s["a"], s["b"]
            worst = max(worst, float(s["violation"]))
            pen = float(s["margin"]) - target_tol - float(s["distance"])
            if pen <= 0.0:
                continue
            p_a, p_b = s["points"][:3], s["points"][3:]
            direction = p_a - p_b
            norm = float(np.linalg.norm(direction))
            if norm < 1e-10:
                direction = data.geom_xpos[a] - data.geom_xpos[b]
                norm = float(np.linalg.norm(direction))
                if norm < 1e-10:
                    continue
            elif s["distance"] < 0.0:
                direction = -direction
            normal = direction / norm
            mujoco.mj_jac(model, data, ja, None, p_a, int(model.geom_bodyid[a]))
            mujoco.mj_jac(model, data, jb, None, p_b, int(model.geom_bodyid[b]))
            row = (normal @ (jb - ja)) @ m_finger
            if np.any(np.abs(row) > 1e-10):
                pens.append(pen)
                rows.append(row)

        for ci in range(data.ncon):
            c = data.contact[ci]
            a, b = int(c.geom[0]), int(c.geom[1])
            if not (is_robot_geom[a] and is_robot_geom[b] and (is_hand_geom[a] or is_hand_geom[b])):
                continue
            worst = max(worst, -float(c.dist))
            pen = -target_tol - float(c.dist)
            if pen <= 0.0:
                continue
            mujoco.mj_jac(model, data, ja, None, c.pos, int(model.geom_bodyid[a]))
            mujoco.mj_jac(model, data, jb, None, c.pos, int(model.geom_bodyid[b]))
            row = (-np.asarray(c.frame[:3], dtype=np.float64) @ (jb - ja)) @ m_finger
            if np.any(np.abs(row) > 1e-10):
                pens.append(pen)
                rows.append(row)

        r_reg = (u_vec - u_target) / 0.22
        j_reg = np.eye(20) / 0.22
        if not pens:
            return r_reg, j_reg, worst
        r_col = np.asarray(pens, dtype=np.float64) / 0.0002
        j_col = np.vstack(rows) / 0.0002
        return np.r_[r_reg, r_col], np.vstack([j_reg, j_col]), worst

    def _run_finger_qp_from_seed(
        t: int,
        u_seed: np.ndarray,
        u_target: np.ndarray,
        lo_b: np.ndarray,
        hi_b: np.ndarray,
        max_iters: int,
    ) -> tuple[np.ndarray, float]:
        u = np.clip(u_seed, lo_b, hi_b)
        r, j, worst = _eval_finger_pen(t, poses[t], u, u_target)
        for _ in range(max_iters):
            cost = 0.5 * float(r @ r)
            grad = j.T @ r
            hess = j.T @ j
            hess.flat[::21] += 1e-2 * np.maximum(np.diag(hess), 1.0)
            d_lo, d_hi = lo_b - u, hi_b - u
            free = (d_hi - d_lo) > 1e-11
            if not np.any(free):
                break
            step = np.clip(np.zeros(20, dtype=np.float64), d_lo, d_hi)
            g_f = grad[free] + hess[np.ix_(free, ~free)] @ step[~free]
            h_f = hess[np.ix_(free, free)]
            nf = int(np.sum(free))
            sol_f = np.zeros(nf, dtype=np.float64)
            buf_f = qp_buffer.ravel()[: nf * (nf + 7)].reshape(nf, nf + 7)
            rank = mujoco.mju_boxQP(sol_f, buf_f, qp_index[:nf], h_f, g_f, d_lo[free], d_hi[free])
            if rank < 0:
                sol_f = np.clip(-g_f / np.diag(h_f), d_lo[free], d_hi[free])
            step[free] = sol_f
            step_norm = float(np.linalg.norm(step))
            if step_norm < 1e-6:
                break
            alpha = min(1.0, 0.75 / step_norm)
            accepted = False
            c_try = cost
            for _ in range(8):
                u_try = np.clip(u + alpha * step, lo_b, hi_b)
                descent = float(grad @ (u_try - u))
                if descent < 0.0:
                    r_try, j_try, w_try = _eval_finger_pen(t, poses[t], u_try, u_target)
                    c_try = 0.5 * float(r_try @ r_try)
                    if c_try <= cost + 1e-4 * descent:
                        u, r, j, worst = u_try, r_try, j_try, w_try
                        accepted = True
                        break
                alpha *= 0.5
            if not accepted:
                break
            if worst <= 0.00115 and (cost - c_try) < 1e-5 * max(cost, 1.0):
                break
        return u, worst

    def _solve_finger_qp(
        t: int,
        u_init: np.ndarray,
        u_target: np.ndarray,
        lo_b: np.ndarray,
        hi_b: np.ndarray,
        max_iters: int = 28,
        prefer_open: bool = False,
        active_side_mask: tuple[bool, bool] = (True, True),
    ) -> tuple[np.ndarray, float]:
        lo_eff, hi_eff = lo_b.copy(), hi_b.copy()
        for s_idx in (0, 1):
            if not active_side_mask[s_idx]:
                sl = slice(10 * s_idx, 10 * (s_idx + 1))
                lo_eff[sl] = hi_eff[sl] = np.clip(u_init[sl], lo_b[sl], hi_b[sl])

        # Open hand pose ONLY on the colliding hand(s); non-colliding hand stays at u_init:
        u_open_target = u_init.copy()
        u_zero_target = u_init.copy()
        for s_idx, side in enumerate(SIDES):
            if not active_side_mask[s_idx]:
                continue
            sl = slice(10 * s_idx, 10 * (s_idx + 1))
            u_open_target[sl] = 0.0
            u_zero_target[sl] = 0.0
            active_names = _hand_layout(side).active
            for j_idx, j_name in enumerate(active_names):
                if "thumb_abad" in j_name:
                    u_open_target[10 * s_idx + j_idx] = -0.80 if side == "right" else 0.80
        u_open = np.clip(u_open_target, lo_eff, hi_eff)
        u_zero = np.clip(u_zero_target, lo_eff, hi_eff)
        if prefer_open:
            seeds = [u_open + 0.20 * (u_init - u_open), u_zero, u_open + 0.50 * (u_init - u_open), u_init]
        else:
            seeds = [u_init, u_open + 0.55 * (u_init - u_open), u_open + 0.20 * (u_init - u_open), u_zero]
        best_u, best_w = _run_finger_qp_from_seed(t, seeds[0], u_target, lo_eff, hi_eff, max_iters)
        if best_w <= 0.00155 and not prefer_open:
            return best_u, best_w
        for seed in seeds[1:]:
            cand_u, cand_w = _run_finger_qp_from_seed(t, seed, u_target, lo_eff, hi_eff, max_iters)
            if (
                (cand_w <= 0.00155 and best_w > 0.00155)
                or (
                    cand_w <= 0.00155
                    and best_w <= 0.00155
                    and np.linalg.norm(cand_u - u_target) < np.linalg.norm(best_u - u_target)
                )
                or (best_w > 0.00155 and cand_w < best_w)
            ):
                best_u, best_w = cand_u, cand_w
        return best_u, best_w

    # Iteratively repair hand-related scene/self contacts per-hand inside the McShane-Whitney Lipschitz corridor:
    repaired_sides: dict[tuple[int, int], np.ndarray] = {}
    forced_open: set[tuple[int, int]] = set()
    u_checked = np.full_like(u_seq, np.nan)
    w_cached = np.zeros(n_frames, dtype=np.float64)
    for _round in range(9):
        new_bad: list[int] = []
        for t in range(n_frames):
            if not np.array_equal(u_seq[t], u_checked[t]):
                _, _, w_cached[t] = _eval_finger_pen(t, poses[t], u_seq[t], u_ref[t])
                u_checked[t] = u_seq[t]
            if w_cached[t] > 0.00155 and not (
                (t, 0) in repaired_sides and (t, 1) in repaired_sides
            ):
                new_bad.append(t)
        if not new_bad:
            break
        new_bad.sort(key=lambda idx_t: float(w_cached[idx_t]), reverse=True)

        for t in new_bad:
            _, j_probe, w_probe = _eval_finger_pen(t, poses[t], u_seq[t], u_ref[t])
            if w_probe <= 0.00155:
                continue
            j_col_part = j_probe[20:]
            side_mask = (
                bool(j_col_part.shape[0] and np.any(np.abs(j_col_part[:, :10]) > 1e-10)),
                bool(j_col_part.shape[0] and np.any(np.abs(j_col_part[:, 10:]) > 1e-10)),
            )
            if not any(side_mask):
                side_mask = (True, True)

            lo_b = u_lo.copy()
            hi_b = u_hi.copy()
            for (s_frame, s_side), u_side_pin in repaired_sides.items():
                if s_frame == t:
                    continue
                sl = slice(10 * s_side, 10 * (s_side + 1))
                span = abs(t - s_frame) * u_step[sl]
                lo_b[sl] = np.maximum(lo_b[sl], u_side_pin - span)
                hi_b[sl] = np.minimum(hi_b[sl], u_side_pin + span)
            lo_b = np.minimum(lo_b, hi_b)
            u_start = np.clip(u_seq[t], lo_b, hi_b)
            u_sol, w_sol = _solve_finger_qp(
                t, u_start, u_ref[t], lo_b, hi_b, max_iters=28, prefer_open=False, active_side_mask=side_mask
            )
            can_evict = any(side_mask[s_i] and (t, s_i) not in forced_open for s_i in (0, 1))
            if w_sol > 0.00155 and repaired_sides and can_evict:
                u_free, w_free = _solve_finger_qp(
                    t, u_ref[t], u_ref[t], u_lo, u_hi, max_iters=30, prefer_open=True, active_side_mask=side_mask
                )
                # Also check unperturbed u_ref[t] on this side in case neighbor pins alone caused the squeeze:
                u_ref_side = u_seq[t].copy()
                for s_i in (0, 1):
                    if side_mask[s_i]:
                        sl = slice(10 * s_i, 10 * (s_i + 1))
                        u_ref_side[sl] = np.clip(u_ref[t, sl], u_lo[sl], u_hi[sl])
                _, _, w_ref_side = _eval_finger_pen(t, poses[t], u_ref_side, u_ref[t])
                if w_ref_side < w_free:
                    u_free, w_free = u_ref_side, w_ref_side
                if w_free < w_sol - 1e-4:
                    u_sol, w_sol = u_free, w_free
                    for s_i in (0, 1):
                        if side_mask[s_i]:
                            forced_open.add((t, s_i))
                            sl = slice(10 * s_i, 10 * (s_i + 1))
                            repaired_sides = {
                                (sf, ss): up
                                for (sf, ss), up in repaired_sides.items()
                                if ss != s_i
                                or np.all(np.abs(u_sol[sl] - up) <= abs(t - sf) * u_step[sl] + 1e-12)
                            }
            for s_i in (0, 1):
                sl = slice(10 * s_i, 10 * (s_i + 1))
                if side_mask[s_i] or np.max(np.abs(u_sol[sl] - u_seq[t, sl])) > 1e-5:
                    repaired_sides[(t, s_i)] = u_sol[sl].copy()
            u_seq[t] = u_sol

        if n_frames > 1 and repaired_sides:
            env_lo = np.broadcast_to(u_lo, u_seq.shape).copy()
            env_hi = np.broadcast_to(u_hi, u_seq.shape).copy()
            for (s_frame, s_side), u_side_pin in repaired_sides.items():
                sl = slice(10 * s_side, 10 * (s_side + 1))
                env_lo[s_frame, sl] = u_side_pin
                env_hi[s_frame, sl] = u_side_pin
            for t in range(1, n_frames):
                env_hi[t] = np.minimum(env_hi[t], env_hi[t - 1] + u_step)
                env_lo[t] = np.maximum(env_lo[t], env_lo[t - 1] - u_step)
            for t in range(n_frames - 2, -1, -1):
                env_hi[t] = np.minimum(env_hi[t], env_hi[t + 1] + u_step)
                env_lo[t] = np.maximum(env_lo[t], env_lo[t + 1] - u_step)
            u_proj = u_ref.copy()
            u_proj[0] = np.clip(u_proj[0], env_lo[0], env_hi[0])
            for t in range(1, n_frames):
                lo_t = np.maximum(env_lo[t], u_proj[t - 1] - u_step)
                hi_t = np.minimum(env_hi[t], u_proj[t - 1] + u_step)
                u_proj[t] = np.clip(u_proj[t], np.minimum(lo_t, hi_t), hi_t)
            u_seq = np.clip(u_proj, u_lo, u_hi)

    if not repaired_sides:
        return

    # Whole-clip non-regression guard: verify repaired u_seq does not worsen peak hand penetration vs u_ref:
    worst_ref = max(float(_eval_finger_pen(t, poses[t], u_ref[t], u_ref[t])[2]) for t in range(n_frames))
    worst_lin = max(float(_eval_finger_pen(t, poses[t], u_seq[t], u_ref[t])[2]) for t in range(n_frames))
    if worst_lin > max(0.00165, worst_ref + 1e-5):
        return

    # Upgrade piecewise-linear corridor ramps to C2 minimum-acceleration curves, pinning any grazing frame:
    if n_frames > 2:
        u_linear = u_seq.copy()
        pins_c2 = dict(repaired_sides)
        touched_sides = sorted({s_side for (_, s_side) in pins_c2})
        active_cols = [10 * s_i + j for s_i in touched_sides for j in range(10)]
        for _c2_pass in range(2):
            env_lo = np.broadcast_to(u_lo, u_seq.shape).copy()
            env_hi = np.broadcast_to(u_hi, u_seq.shape).copy()
            for (s_frame, s_side), u_side_pin in pins_c2.items():
                sl = slice(10 * s_side, 10 * (s_side + 1))
                env_lo[s_frame, sl] = u_side_pin
                env_hi[s_frame, sl] = u_side_pin
            for t in range(1, n_frames):
                env_hi[t] = np.minimum(env_hi[t], env_hi[t - 1] + u_step)
                env_lo[t] = np.maximum(env_lo[t], env_lo[t - 1] - u_step)
            for t in range(n_frames - 2, -1, -1):
                env_hi[t] = np.minimum(env_hi[t], env_hi[t + 1] + u_step)
                env_lo[t] = np.maximum(env_lo[t], env_lo[t + 1] - u_step)
            u_cand = np.clip(_smooth_finger_corridor_c2(u_ref, env_lo, env_hi, u_step, active_cols), u_lo, u_hi)
            extra_pins = False
            for t in range(n_frames):
                if float(np.max(np.abs(u_cand[t] - u_linear[t]))) <= 1e-4:
                    continue
                _, _, w_c = _eval_finger_pen(t, poses[t], u_cand[t], u_ref[t])
                if w_c > 0.00155:
                    for s_i in touched_sides:
                        pins_c2[(t, s_i)] = u_linear[t, 10 * s_i : 10 * (s_i + 1)].copy()
                    extra_pins = True
            if not extra_pins:
                u_seq = u_cand
                break
        else:
            # Verify second pass; if any grazing violation remains, keep collision-free u_linear on that frame:
            ok_all = True
            for t in range(n_frames):
                if float(np.max(np.abs(u_cand[t] - u_linear[t]))) > 1e-4:
                    _, _, w_c = _eval_finger_pen(t, poses[t], u_cand[t], u_ref[t])
                    if w_c > 0.00155:
                        ok_all = False
                        break
            if ok_all:
                u_seq = u_cand

    for t in range(n_frames):
        _write_u(poses[t], u_seq[t])


def solve_wholebody_trajectory(
    model: mujoco.MjModel,
    q_gait_prior: np.ndarray,
    hands_npz: dict[str, Any],
    scene_policy_cfg: dict[str, Any],
    manifest: dict[str, Any],
    *,
    fps: float = 50.0,
    source_frame: np.ndarray | None = None,
    original_source_frame: np.ndarray | None = None,
    original_source_fps: float = 50.0,
    config: WholeBodyRetargetConfig = WholeBodyRetargetConfig(),
) -> WholeBodySolveResult:
    """Fit synchronized clean hands (world xyz/wxyz + physical fingers) to a grounded gait clip.

    The floating object follows its input pose exactly up to quaternion normalization.
    The pelvis uses the shared gait's linear/angular speed limits. All physical hinges use
    manifest speeds. The returned diagnostics measure the final, temporally projected poses.
    """
    start = perf_counter()
    idx = build_wholebody_index_map(model, manifest, config)
    prior = np.array(q_gait_prior, dtype=float, copy=True)
    if prior.ndim != 2 or prior.shape[1] != model.nq or not len(prior) or not np.isfinite(prior).all():
        raise ValueError("Expected finite q_gait_prior with shape (T, scene.nq)")
    if "fps" in hands_npz and not np.isclose(float(np.asarray(hands_npz["fps"]).item()), fps):
        raise ValueError("Hand and whole-body frame rates differ")
    count = len(prior)
    frames = np.arange(count, dtype=np.int64)
    source = np.array(hands_npz.get("frames", frames) if source_frame is None else source_frame, dtype=float)
    original = np.array(source if original_source_frame is None else original_source_frame, dtype=float)
    if any(
        a.shape != (count,) or not np.isfinite(a).all() or np.any(np.diff(a) <= 0) for a in (source, original)
    ):
        raise ValueError("Expected one increasing finite source frame for every gait frame")
    if not np.isfinite(original_source_fps) or original_source_fps <= 0:
        raise ValueError("Invalid original source frame rate")
    prior[:, QUAT] = _unit_quats(prior[:, QUAT])
    poses = prior.copy()
    poses[:, idx.neck_qpos_adrs] = 0.0
    obj = np.array(hands_npz["object_qpos"], dtype=float, copy=True)
    if obj.shape != (count, FREE_NQ) or not np.isfinite(obj).all():
        raise ValueError("Expected one finite object freejoint pose per gait frame")
    obj[:, QUAT] = _unit_quats(obj[:, QUAT])
    poses[:, idx.object_qpos_adr : idx.object_qpos_adr + FREE_NQ] = obj
    fingers = project_coupled_hand_trajectories(hands_npz, idx, manifest, fps, config)
    for side, values in fingers.items():
        if len(values) != count:
            raise ValueError(f"Expected one {side} hand pose per gait frame")
        poses[:, idx.hand_qpos_adrs[side]] = values

    targets = _Targets.from_inputs(model, idx, prior, hands_npz, manifest, fps, config)
    barrier = WholeBodySceneCollisionBarrier(model, idx, scene_policy_cfg, config)
    solver = _FrameSolver(model, idx, targets, barrier, config)
    for t in range(count):
        prev = poses[t - 1] if t else None
        bounds = _Bounds.for_frame(prior[t], (prev,) if t else (), idx, fps, config)
        pose = poses[t]
        if prev is not None:
            pose = _move(idx, pose, 0.85 * _difference(idx, prior[t - 1], prev))
        bounds.project(idx, pose)
        iters = config.max_gn_iters_frame if t else config.max_gn_iters_initial
        poses[t] = solver.solve(t, pose, prior[t], prev, bounds, iters)

    _smooth_corrections(poses, prior, idx, fps, config)
    foot, palm, rotation = (np.empty((count, len(SIDES))) for _ in range(3))
    scene, native = np.empty(count), np.empty(count)
    pending = list(range(count))
    remaining = config.polish_iters
    while pending:
        # Revisit unresolved frames from the other direction after their neighbors move.
        iters = min(4, remaining)
        unresolved = []
        for t in pending:
            prev = poses[t - 1] if t else None
            ev = solver.evaluate(t, poses[t], prior[t], prev, polish=True, audit=True)
            if iters and ev.needs_polish():
                neighbors = tuple(poses[j] for j in (t - 1, t + 1) if 0 <= j < count)
                bounds = _Bounds.for_frame(prior[t], neighbors, idx, fps, config)
                poses[t] = solver.solve(t, poses[t], prior[t], prev, bounds, iters, polish=True, initial=ev)
                ev = solver.evaluate(t, poses[t], prior[t], prev, polish=True, audit=True)
                if ev.needs_polish():
                    unresolved.append(t)
            foot[t], palm[t], rotation[t] = ev.foot_error, ev.palm_error, np.rad2deg(ev.wrist_rotation)
            scene[t], native[t] = ev.collision.scene_violation, ev.collision.self_penetration
        remaining -= iters
        pending = unresolved[::-1] if remaining > 0 else []

    _polish_coupled_fingers_in_scene(model, poses, idx, scene_policy_cfg, manifest, fps, config)
    hard_frames: list[int] = []
    for t in range(count):
        prev = poses[t - 1] if t else None
        ev = solver.evaluate(t, poses[t], prior[t], prev, polish=True, audit=True)
        foot[t], palm[t], rotation[t] = ev.foot_error, ev.palm_error, np.rad2deg(ev.wrist_rotation)
        scene[t], native[t] = ev.collision.scene_violation, ev.collision.self_penetration
        if max(scene[t], native[t]) > 0.00185:
            hard_frames.append(t)

    if hard_frames:
        # Fallback: boost collision weight without dropping wrist tracking stiffness on fast releases.
        poses_pre = poses.copy()
        foot_pre, palm_pre, rot_pre = foot.copy(), palm.copy(), rotation.copy()
        scene_pre, native_pre = scene.copy(), native.copy()
        worst_pre = max(float(scene_pre.max()), float(native_pre.max()))
        solver._boost_collision = True
        try:
            win = sorted({k for hf in hard_frames for k in range(max(0, hf - 6), min(count, hf + 7))})
            for sweep in range(8):
                for t in (win if sweep % 2 == 0 else win[::-1]):
                    prev = poses[t - 1] if t else None
                    ev = solver.evaluate(t, poses[t], prior[t], prev, polish=True, audit=True)
                    neighbors = tuple(poses[j] for j in (t - 1, t + 1) if 0 <= j < count)
                    bounds = _Bounds.for_frame(prior[t], neighbors, idx, fps, config)
                    poses[t] = solver.solve(t, poses[t], prior[t], prev, bounds, 4, polish=True, initial=ev)
        finally:
            solver._boost_collision = False
        _polish_coupled_fingers_in_scene(model, poses, idx, scene_policy_cfg, manifest, fps, config)
        for t in range(count):
            prev = poses[t - 1] if t else None
            ev = solver.evaluate(t, poses[t], prior[t], prev, polish=True, audit=True)
            foot[t], palm[t], rotation[t] = ev.foot_error, ev.palm_error, np.rad2deg(ev.wrist_rotation)
            scene[t], native[t] = ev.collision.scene_violation, ev.collision.self_penetration
        if max(float(scene.max()), float(native.max())) > worst_pre:
            poses[:] = poses_pre
            foot[:], palm[:], rotation[:] = foot_pre, palm_pre, rot_pre
            scene[:], native[:] = scene_pre, native_pre

        # Tier-2 safeguarded L-inf hard-frame escape if any frame still exceeds 1.90 mm:
        hard_frames_2 = [t for t in range(count) if max(scene[t], native[t]) > 0.00190]
        bounds_cfg = config
        if hard_frames_2:
            from dataclasses import replace as _dc_replace

            best_poses = poses.copy()
            best_worst = max(float(scene.max()), float(native.max()))
            cfg_esc = _dc_replace(
                config,
                collision_weight=config.collision_weight * 4.0,
                wrist_pos_weight=config.wrist_pos_weight * 0.05,
                palm_center_weight=config.palm_center_weight * 0.05,
                wrist_rot_weight=config.wrist_rot_weight * 0.05,
                pelvis_max_xy_shift_m=config.pelvis_max_xy_shift_m + 0.02,
                pelvis_max_lift_above_prior_m=config.pelvis_max_lift_above_prior_m + 0.02,
            )
            orig_b_eval = barrier.evaluate

            def _eval_b_hard(qpos_arg: np.ndarray, frame_arg: int, *, audit: bool = True) -> CollisionEvaluation:
                ev_b = orig_b_eval(qpos_arg, frame_arg, audit=audit)
                if len(ev_b.residual):
                    w_linf = np.where(
                        ev_b.residual > 0.0022, 8.0, np.where(ev_b.residual > 0.0018, 2.5, 0.5)
                    )
                    return CollisionEvaluation(
                        ev_b.residual * w_linf,
                        ev_b.jacobian * w_linf[:, None],
                        ev_b.scene_violation,
                        ev_b.self_penetration,
                    )
                return ev_b

            solver_esc = _FrameSolver(model, idx, targets, barrier, cfg_esc)
            solver_esc._boost_collision = True
            win2 = sorted({k for hf in hard_frames_2 for k in range(max(0, hf - 4), min(count, hf + 5))})
            cand_poses = poses.copy()
            try:
                barrier.evaluate = _eval_b_hard  # type: ignore[method-assign]
                for _outer in range(5):
                    for sweep in range(4):
                        for t in (win2 if sweep % 2 == 0 else win2[::-1]):
                            prev = cand_poses[t - 1] if t else None
                            ev = solver_esc.evaluate(t, cand_poses[t], cand_poses[t], prev, polish=True, audit=True)
                            neighbors = tuple(cand_poses[j] for j in (t - 1, t + 1) if 0 <= j < count)
                            bounds = _Bounds.for_frame(prior[t], neighbors, idx, fps, cfg_esc)
                            cand_poses[t] = solver_esc.solve(
                                t, cand_poses[t], cand_poses[t], prev, bounds, 6, polish=True, initial=ev
                            )
                    _polish_coupled_fingers_in_scene(
                        model, cand_poses, idx, scene_policy_cfg, manifest, fps, config
                    )
                    w_cand = max(
                        max(
                            orig_b_eval(cand_poses[t], t, audit=True).scene_violation,
                            orig_b_eval(cand_poses[t], t, audit=True).self_penetration,
                        )
                        for t in range(count)
                    )
                    if w_cand < best_worst:
                        best_worst = w_cand
                        best_poses = cand_poses.copy()
                    if best_worst <= 0.00180:
                        break
            finally:
                barrier.evaluate = orig_b_eval  # type: ignore[method-assign]
                solver_esc._boost_collision = False
            if best_worst < max(float(scene.max()), float(native.max())):
                poses[:] = best_poses
                bounds_cfg = cfg_esc
                for t in range(count):
                    prev = poses[t - 1] if t else None
                    ev = solver.evaluate(t, poses[t], prior[t], prev, polish=True, audit=True)
                    foot[t], palm[t], rotation[t] = ev.foot_error, ev.palm_error, np.rad2deg(ev.wrist_rotation)
                    scene[t], native[t] = ev.collision.scene_violation, ev.collision.self_penetration
    else:
        bounds_cfg = config

    # Safeguarded red-black geodesic Laplacian smoothing sweeps: strictly convexity-preserving inside
    # two-sided velocity & joint bounds, re-pinning stance feet and rejecting any collision regression:
    if count >= 5:
        kin_data = mujoco.MjData(model)
        leg_q_adrs = idx.hinge_qpos_adrs[idx.leg_opt_cols - FREE_NV]
        leg_dofs = idx.opt_dofs[idx.leg_opt_cols]
        eye_leg = 1e-4 * np.eye(len(leg_dofs), dtype=np.float64)
        jp_f = np.zeros((3, model.nv), dtype=np.float64)
        jr_f = np.zeros((3, model.nv), dtype=np.float64)
        feet_bids = targets.bodies[: len(SIDES)]
        wrists_bids = targets.bodies[len(SIDES) :]

        for _sweep in range(10):
            for parity in (1, 2):
                for t in range(parity, count - 1, 2):
                    bounds_2 = _Bounds.for_frame(prior[t], (poses[t - 1], poses[t + 1]), idx, fps, bounds_cfg)
                    d_lap = 0.5 * (
                        _difference(idx, poses[t], poses[t - 1]) + _difference(idx, poses[t], poses[t + 1])
                    )
                    if float(np.max(np.abs(d_lap))) < 1e-5:
                        continue
                    leg_lo = bounds_2.lower[idx.leg_opt_cols]
                    leg_hi = bounds_2.upper[idx.leg_opt_cols]
                    foot_cap = max(0.00042, float(foot[t].max()) + 3e-5)
                    palm_cap = max(0.0032, float(palm[t].max()) + 1.1e-3)
                    col_cap = max(0.00180, float(max(scene[t], native[t])) + 2e-5)

                    for tau in (0.45, 0.24, 0.10):
                        cand = _move(idx, poses[t], tau * d_lap)
                        bounds_2.project(idx, cand)
                        if not bounds_2.angular_feasible(cand):
                            continue
                        # Snap 12 leg hinges inside two-sided bounds so smoothed pelvis never drifts stance feet:
                        for _ in range(2):
                            kin_data.qpos[:] = cand
                            mujoco.mj_kinematics(model, kin_data)
                            f_errs = [
                                float(np.linalg.norm(kin_data.xpos[b] - targets.pos[t, fi]))
                                for fi, b in enumerate(feet_bids)
                            ]
                            if max(f_errs) <= 0.00025:
                                break
                            j_rows, e_rows = [], []
                            for fi, b in enumerate(feet_bids):
                                jp_f.fill(0.0)
                                jr_f.fill(0.0)
                                mujoco.mj_jacBody(model, kin_data, jp_f, jr_f, b)
                                ep = targets.pos[t, fi] - kin_data.xpos[b]
                                er = np.empty(3)
                                mujoco.mju_subQuat(er, targets.quat[t, fi], kin_data.xquat[b])
                                dr = np.empty((3, 3))
                                mujoco.mjd_subQuat(targets.quat[t, fi], kin_data.xquat[b], None, dr)
                                j_rows.extend(
                                    (
                                        jp_f[:, leg_dofs],
                                        0.4 * dr @ kin_data.xmat[b].reshape(3, 3).T @ jr_f[:, leg_dofs],
                                    )
                                )
                                e_rows.extend((ep, 0.4 * er))
                            j_mat = np.vstack(j_rows)
                            dq_leg = np.linalg.solve(j_mat.T @ j_mat + eye_leg, j_mat.T @ np.concatenate(e_rows))
                            cand[leg_q_adrs] = np.clip(cand[leg_q_adrs] + dq_leg, leg_lo, leg_hi)

                        kin_data.qpos[:] = cand
                        mujoco.mj_kinematics(model, kin_data)
                        f_max = max(
                            float(np.linalg.norm(kin_data.xpos[b] - targets.pos[t, fi]))
                            for fi, b in enumerate(feet_bids)
                        )
                        if f_max > foot_cap:
                            continue
                        p_max = max(
                            float(
                                np.linalg.norm(
                                    kin_data.xpos[b]
                                    + kin_data.xmat[b].reshape(3, 3) @ targets.offsets[wi]
                                    - targets.palm[t, wi]
                                )
                            )
                            for wi, b in enumerate(wrists_bids)
                        )
                        if p_max > palm_cap:
                            continue
                        col_c = solver.barrier.evaluate(cand, t, audit=False)
                        if max(col_c.scene_violation, col_c.self_penetration) <= col_cap:
                            poses[t, :FREE_NQ] = cand[:FREE_NQ]
                            poses[t, idx.hinge_qpos_adrs] = cand[idx.hinge_qpos_adrs]
                            break

        for t in range(count):
            prev = poses[t - 1] if t else None
            ev = solver.evaluate(t, poses[t], prior[t], prev, polish=True, audit=True)
            foot[t], palm[t], rotation[t] = ev.foot_error, ev.palm_error, np.rad2deg(ev.wrist_rotation)
            scene[t], native[t] = ev.collision.scene_violation, ev.collision.self_penetration

    hinge_frac = np.abs(poses[:, idx.hinge_qpos_adrs] - solver.hinge_mid) / solver.hinge_half
    diagnostics = {
        "max_foot_pos_err_m": float(np.max(foot)),
        "max_palm_pos_err_m": float(np.max(palm)),
        "median_palm_pos_err_m": float(np.median(palm)),
        "max_wrist_rot_err_deg": float(np.max(rotation)),
        "median_wrist_rot_err_deg": float(np.median(rotation)),
        "scene_violation_max_m": float(scene.max()),
        "self_penetration_max_m": float(native.max()),
        "max_com_projection_shift_m": float(np.max(targets.com_delta_norm)),
        "max_hinge_limit_fraction": float(np.max(hinge_frac)),
        "max_waist_limit_fraction": (
            float(np.max(hinge_frac[:, solver.waist_cols])) if len(solver.waist_cols) else 0.0
        ),
        "elapsed_sec": perf_counter() - start,
    }
    return WholeBodySolveResult(
        poses, float(fps), frames, source, original, float(original_source_fps), diagnostics
    )
