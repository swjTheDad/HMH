"""Simultaneous contact restoration on body joints and both native hand linkages.

The input trajectory supplies the preferred posture and the footholds. The
subproblem is feasibility in the tangent space, with a minimum smooth change
among equivalent steps. Only robot coordinates occur in its Jacobian.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

from human2robot.metrics.gates import StageAGates
from human2robot.scene.proximity import nearest_surface
from human2robot.trajopt.balance import Support
from human2robot.trajopt.clearance import apply_planes, clear_stances, swing_planes
from human2robot.trajopt.schedule import intervals
from tasks.shared_trajectory.qp import solve_qp

from .spec import SIDES
from .wholebody_retarget.kinematics import _hand_layout


@dataclass(frozen=True)
class ProjectionTolerances:
    """Typed physical margins aligned with StageAGates and ConvexScenePolicy."""

    # Trust metric on the change of COM acceleration in a linearized step (m per m/s^2).
    centroid_accel_s2: tuple[float, float] = (0.002, 0.00035)
    env_clearance_m: float = 0.0005
    lower_object_clearance_m: float = 0.0010
    self_clearance_m: float = -0.0009
    hand_object_clearance_m: float = -0.0022
    hand_contact_gap_m: float = 0.0005
    policy_slack_m: float = 0.0008
    near_buffer_m: float = 0.004
    wrist_pos_tol_m: float = 0.0088
    wrist_rot_tol_rad: float = 0.072
    hip_yaw_max_rad: float = 0.7854  # 45 deg soft guard during contact polishing

    def acceleration_penalty(self, second_difference):
        horizontal, vertical = self.centroid_accel_s2
        return sparse.kron(second_difference, sparse.diags([horizontal, horizontal, vertical]), format="csr")


@dataclass
class ProjectionResult:
    qpos: np.ndarray
    converged: bool
    history: list[dict]


class ContactProjection:
    def __init__(self, episode, initial, tolerances: ProjectionTolerances = ProjectionTolerances(), *, replan_m: float = 0.0):
        self.robot, self.targets = episode.robot, episode.targets
        self.tol = tolerances
        self.model = copy.copy(episode.model)
        self.model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        self.model.opt.ccd_tolerance = min(self.model.opt.ccd_tolerance, 1e-9)
        self.world = self.robot.collision
        # Ensure native CCD detects pairs within policy clearance (e.g. 5 mm lower-body-object)
        # plus the near-pair lookahead buffer without flooding mj_collision with distant walls.
        self.model.geom_margin[self.world.robot_geom] = np.maximum(
            self.model.geom_margin[self.world.robot_geom], 0.004
        )
        self.model.geom_margin[self.world.lower_geom] = np.maximum(
            self.model.geom_margin[self.world.lower_geom], 0.008
        )
        self.model.body_margin[:] = np.maximum(self.model.body_margin, 0.008)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.frames = len(initial)
        self.dim = self.robot.dim + sum(len(_hand_layout(s).active) for s in SIDES)
        self.mapping = np.zeros((m.nv, self.dim))
        self.mapping[self.robot.dofs, np.arange(self.robot.dim)] = 1
        self.qadr = list(self.robot.qadr)
        lower, upper, speed = list(self.robot.lower), list(self.robot.upper), list(self.robot.speed)
        offset = self.robot.dim
        self.hands = []
        for side in SIDES:
            hand = _hand_layout(side)
            ids = [m.joint("robot/" + n).id for n in hand.names]
            cols = [hand.names.index(n) for n in hand.active]
            active_ids = np.asarray(ids)[cols]
            self.qadr.extend(m.jnt_qposadr[active_ids])
            self.mapping[m.jnt_dofadr[ids], offset:offset + len(cols)] = hand.coupling
            self.hands.append((m.jnt_qposadr[ids], m.jnt_qposadr[active_ids], hand.coupling))
            for col in range(len(cols)):
                bounds, velocities = [], []
                for i in np.flatnonzero(hand.coupling[:, col]):
                    ratio = hand.coupling[i, col]
                    lim = episode.manifest["joint_limits"][hand.names[i]]
                    bounds.append(sorted(np.array([lim["lower"] + 2e-4, lim["upper"] - 2e-4]) / ratio))
                    velocities.append(lim["velocity"] / abs(ratio))
                lower.append(max(b[0] for b in bounds))
                upper.append(min(b[1] for b in bounds))
                speed.append(min(velocities))
            offset += len(cols)
        self.qadr = np.asarray(self.qadr)
        self.lower, self.upper = np.array(lower), np.array(upper)
        self.step = .99 * np.array(speed) / episode.fps
        self.target_fingers = episode.targets.qpos[:, self.qadr[self.robot.dim - 6 :]].copy()
        self.scale = np.r_[np.full(3, .012), np.full(self.robot.dim - 3, .06),
                           np.full(self.dim - self.robot.dim, .20)]
        self.jp, self.jr = (np.empty((3, m.nv)) for _ in range(2))
        self.bodies = self.robot.body_ids[list(self.robot.feet + self.robot.wrists)]
        sw = self.robot.sweep(initial, jacobians=False, contacts=False)
        self.foot_pos = sw.pos[:, list(self.robot.feet)].copy()
        self.foot_rot = sw.rot[:, list(self.robot.feet)].copy()
        for foot in range(2):
            for a, b in intervals(self.targets.stance[:, foot]):
                self.foot_pos[a:b, foot] = np.median(self.foot_pos[a:b, foot], axis=0)
                self.foot_pos[a:b, foot, 2] = self.targets.ankle_height[foot]
                r = self.foot_rot[a:b, foot]
                yaw = np.median(np.unwrap(np.arctan2(r[:, 1, 0], r[:, 0, 0])))
                self.foot_rot[a:b, foot] = Rotation.from_euler("z", yaw).as_matrix()
        self.soles = [np.flatnonzero((m.geom_bodyid == body) & (m.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE))
                      for body in self.bodies[:2]]
        self.replanned_stances = []
        if replan_m > 0.0:
            self.foot_pos, self.replanned_stances = clear_stances(
                m, self.world, initial, self.targets.stance, self.soles, self.foot_pos, self.foot_rot, replan_m
            )
        self.data.qpos[:] = initial[0]
        mujoco.mj_kinematics(m, self.data)
        self.swing = swing_planes(
            m, self.data, self.world, self.soles, self.foot_pos, self.foot_rot, self.targets.stance
        )
        self.support = Support.from_corners([
            np.concatenate([(self.robot.spec.sole_points[h] @ self.foot_rot[t, h].T
                             + self.foot_pos[t, h])[:, :2] for h in np.flatnonzero(self.targets.stance[t])])
            for t in range(self.frames)
        ])
        self.objects = np.flatnonzero(self.world.object_geom)
        self.hand_geoms = [np.flatnonzero(self.world.hand_of == h) for h in range(2)]
        self.bimanual = bool(np.any(self.targets.hand_active[:, 0] & self.targets.hand_active[:, 1]))
        self.contact_confident = np.stack([np.asarray(episode.hands.get(f"{s}_patch_weights",
            self.targets.hand_active[:, h, None])).max(axis=1) >= .5 for h, s in enumerate(SIDES)], axis=1)
        # Second differences of the change keep isolated contact corrections
        # from becoming joint-speed spikes in adjacent frames.
        eye = sparse.eye(self.frames, format="csc")
        d1 = eye[1:] - eye[:-1]
        d2 = d1[1:] - d1[:-1]
        d3 = d2[1:] - d2[:-1]
        legs = self.robot.columns["legs"]
        self.leg_qadr = self.robot.qadr[legs - 6]
        self.hip_yaw_cols = np.array(
            [6 + i for i, name in enumerate(self.robot.spec.joints) if name.endswith("hip_yaw_joint")],
            dtype=int,
        )
        self.hip_yaw_qadr = np.array(
            [self.robot.qadr[i] for i, name in enumerate(self.robot.spec.joints) if name.endswith("hip_yaw_joint")],
            dtype=int,
        )
        # Express third differences on a physical scale. A jerk of 100 rad/s³
        # contributes the same cost as a 1 mm endpoint error at this sample rate.
        self.jerk = d3 * (episode.fps**3 * 1e-5)
        self.jerk_matrix = sparse.kron(self.jerk, sparse.diags(self.scale).tocsr()[legs], format="csr")
        self.acceleration = sparse.vstack((d2[0], d2, d2[-1]), format="csr") * episode.fps**2
        self.accel_penalty = self.tol.acceleration_penalty(self.acceleration)
        self.hinge_step = sparse.kron(d1, sparse.diags(self.scale).tocsr()[6:], format="csc")
        self.constraints = sparse.vstack([sparse.eye(self.frames * self.dim), self.hinge_step], format="csc")
        reg_diag = np.r_[np.ones(self.robot.dim), np.full(self.dim - self.robot.dim, 0.25)]
        self.reg = sparse.kron(eye + 2 * d1.T @ d1 + 8 * d2.T @ d2, sparse.diags(reg_diag), format="csc")

    def _normal(self, g1, g2, pos, normal, dist):
        m, d = self.model, self.data
        half = normal * (0.5 * dist)
        mujoco.mj_jac(m, d, self.jp, None, pos + half, m.geom_bodyid[g2])
        row = normal @ self.jp
        mujoco.mj_jac(m, d, self.jp, None, pos - half, m.geom_bodyid[g1])
        return (row - normal @ self.jp) @ self.mapping

    def residuals(self, poses, jacobian):
        m, d, world = self.model, self.data, self.world
        values, frames, jac, worst = [], [], [], {}
        near_frames, near_jac, near_lb = [], [], []
        com = np.empty((self.frames, 3))
        jcom = np.empty((self.frames, 3, self.dim)) if jacobian else None
        sole_xy = [np.empty((self.frames, len(ids), 2)) for ids in self.soles]
        low = np.empty((self.frames, 2))
        sole_jac = [np.zeros((self.frames, len(ids), 2, self.dim)) for ids in self.soles] if jacobian else None

        def add(t, group, error, row=None, track_worst=True):
            values.append(error)
            if track_worst:
                worst[group] = max(abs(error), worst.get(group, 0.0))
            if jacobian:
                frames.append(t)
                jac.append(row * self.scale)

        def position(t, name, error, tol, axes, factor=1.0):
            # Keep curvature of satisfied stance coordinates so they cannot drift freely in the next QP.
            delta = error - np.clip(error, -tol, tol)
            for k in range(len(error)):
                add(t, name, delta[k] * factor, axes[k] * factor if jacobian else None)

        for t, pose in enumerate(poses):
            d.qpos[:] = pose
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            com[t] = d.subtree_com[self.robot.root_body]
            if jacobian:
                mujoco.mj_jacSubtreeCom(m, d, self.jp, self.robot.root_body)
                jcom[t] = (self.jp @ self.mapping) * self.scale
            for h, ids in enumerate(self.soles):
                sole_xy[h][t] = d.geom_xpos[ids, :2]
                low[t, h] = min(d.geom_xpos[ids, 2] - m.geom_size[ids, 0])
                if jacobian and low[t, h] <= .003:
                    for k, geom in enumerate(ids):
                        mujoco.mj_jac(m, d, self.jp, None, d.geom_xpos[geom], m.geom_bodyid[geom])
                        sole_jac[h][t, k] = (self.jp[:2] @ self.mapping) * self.scale
            for slot, body in enumerate(self.bodies):
                h = slot % 2
                foot = slot < 2
                if not (self.targets.stance[t, h] if foot else self.targets.hand_active[t, h]):
                    continue
                p = self.foot_pos[t, h] if foot else self.targets.wrist_pos[t, h]
                r = self.foot_rot[t, h] if foot else self.targets.wrist_rot[t, h]
                linear = d.xpos[body] - p
                angular = Rotation.from_matrix(d.xmat[body].reshape(3, 3) @ r.T).as_rotvec()
                jp = jr = None
                if jacobian:
                    mujoco.mj_jacBody(m, d, self.jp, self.jr, body)
                    jp, jr = self.jp @ self.mapping, self.jr @ self.mapping
                name = "stance" if foot else "wrist"
                if foot:
                    position(t, name, linear, .00025, jp)
                    position(t, name, angular, .0025, jr, .14)
                else:
                    for error, tol, axes, factor in (
                        (linear, self.tol.wrist_pos_tol_m, jp, 1.5),
                        (angular, self.tol.wrist_rot_tol_rad, jr, 0.20),
                    ):
                        norm = np.linalg.norm(error)
                        if norm > tol:
                            add(t, name, (norm - tol) * factor, (error / norm @ axes) * factor if jacobian else None)
                    # Gentle C^inf-bounded objective-only restoring pull inside the wrist deadzone so
                    # tight-clearance grasps (handles, poles) bias back toward the collision-free hand
                    # solution rather than drifting outward, without altering hard convergence gates.
                    n_held = max(1, int(self.targets.hand_active[t].sum()))
                    soft_scale = 0.05 / np.sqrt(float(n_held))
                    for error, factor, cap, axes in (
                        (linear, 1.5, 0.015, jp),
                        (angular, 0.20, 0.12, jr),
                    ):
                        w_soft = soft_scale * factor
                        n2 = float(error @ error)
                        c2 = cap * cap
                        inv = 1.0 / np.sqrt(1.0 + n2 / c2)
                        r_soft = (w_soft * inv) * error
                        j_soft = (
                            (w_soft * inv) * (axes - np.outer(error, error @ axes) / (c2 + n2))
                            if jacobian
                            else None
                        )
                        for k in range(3):
                            add(
                                t,
                                "wrist_soft",
                                float(r_soft[k]),
                                j_soft[k] if jacobian else None,
                                track_worst=False,
                            )
            # Swing soles must clear the floor as well as planted soles. Use the
            # actual lowest sphere and its lever arm, including foot tilt.
            for h, body in enumerate(self.bodies[:2]):
                if self.targets.stance[t, h]:
                    continue
                ids = self.soles[h]
                clearance = d.geom_xpos[ids, 2] - m.geom_size[ids, 0] - self.targets.foot_clearance[t, h]
                for idx in np.where(clearance < 0.)[0]:
                    row = None
                    if jacobian:
                        mujoco.mj_jac(m, d, self.jp, None, d.geom_xpos[ids[idx]], body)
                        row = self.jp[2] @ self.mapping
                    add(t, "floor", clearance[idx], row)
            # Always use MuJoCo native CCD (matching MuJoCo-Warp & exact metrics)
            # so libccd convex-hull EPA artifacts on thin handles cannot corrupt
            # contact normals; pushing exact penetration <= 2 mm keeps libccd clean too.
            m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
            mujoco.mj_collision(m, d)
            found = {}
            for con in d.contact:
                a, b = map(int, con.geom)
                if not (world.robot_geom[a] or world.robot_geom[b]):
                    continue
                if (a, b) not in found or con.dist < found[a, b].dist:
                    found[a, b] = con
            found = {
                pair: hit
                for pair, con in found.items()
                if (hit := world.witness(m, d, *pair, con)) is not None
            }
            apply_planes(found, self.swing[t], d)
            touch = [False, False]
            hand_pen_margin = self.tol.hand_object_clearance_m if self.bimanual else -0.0018
            for (a, b), (dist, pos, normal) in found.items():
                required = world.required_distance(a, b, world.phase[t])
                if required is not None and required >= 0:
                    required -= world.config.safety_m + self.tol.policy_slack_m
                if (world.lower_geom[a] and world.object_geom[b]) or (world.lower_geom[b] and world.object_geom[a]):
                    required = max(required or 0., self.tol.lower_object_clearance_m)
                if world.hand_of[a] >= 0 and world.hand_of[a] == world.hand_of[b]:
                    required = self.tol.self_clearance_m
                is_hand_obj = (world.hand_of[a] >= 0 and world.object_geom[b]) or (
                    world.hand_of[b] >= 0 and world.object_geom[a]
                )
                if is_hand_obj:
                    h = max(world.hand_of[a], world.hand_of[b])
                    touch[h] |= dist <= self.tol.hand_contact_gap_m
                    required = max(required if required is not None else -.001, hand_pen_margin)
                if required is not None:
                    if dist < required:
                        row = self._normal(a, b, pos, normal, dist) if jacobian else None
                        add(t, "clearance", dist - required, row)
                        if jacobian and not is_hand_obj:
                            # Hard linearized separation inequality for penetrating non-grasp pairs
                            # (robot self, floor, furniture) capped per step to preserve QP feasibility.
                            near_frames.append(t)
                            near_jac.append(row * self.scale)
                            near_lb.append(min(required - dist, 0.020))
                    elif jacobian and not is_hand_obj and dist < required + self.tol.near_buffer_m:
                        # Linearized non-penetration barrier for non-grasp near pairs (walls,
                        # lower-body-object, self) so steps cannot ping-pong clear pairs into
                        # penetration while leaving grasping fingers free to slide 1-2 mm on surface.
                        row = self._normal(a, b, pos, normal, dist) * self.scale
                        near_frames.append(t)
                        near_jac.append(row)
                        near_lb.append(required - dist)
            # Soft anatomical hip-yaw guard so polishing never twists hips past 45 deg.
            if self.hip_yaw_cols.size and self.tol.hip_yaw_max_rad > 0.0:
                hy_vals = pose[self.hip_yaw_qadr]
                for idx_h, (col_h, val_h) in enumerate(zip(self.hip_yaw_cols, hy_vals, strict=True)):
                    excess = abs(val_h) - self.tol.hip_yaw_max_rad
                    if excess > 0.0:
                        row = None
                        if jacobian:
                            row = np.zeros(self.dim)
                            row[col_h] = np.sign(val_h) * 0.02
                        add(t, "hip_yaw", excess * 0.02, row)
            for h in range(2):
                if not (self.contact_confident[t, h] and self.targets.hand_active[t, h]) or touch[h]:
                    continue
                best, pair, witness = nearest_surface(m, d, self.hand_geoms[h], self.objects)
                if pair is not None and best > .0005:
                    row = None
                    if jacobian:
                        normal = witness[3:] - witness[:3]
                        normal /= max(np.linalg.norm(normal), 1e-12)
                        row = self._normal(*pair, .5 * (witness[:3] + witness[3:]), normal, best)
                    add(t, "contact_gap", best - .0005, row)
        # Hinge velocity rows span consecutive frames, including coupled finger limits.
        q = poses[:, self.qadr]
        delta = np.diff(q, axis=0)
        ti, ji = np.where(np.abs(delta) > self.step)
        velocity = (delta[ti, ji] - np.sign(delta[ti, ji]) * self.step[ji]) * .12
        if velocity.size:
            worst["joint_step"] = float(np.abs(velocity).max())
        residual = np.r_[values, velocity]
        # For each support edge enforce a feasible pitch/roll moment of the
        # ground reaction. Multiplication by vertical force avoids dividing by
        # near-zero effective gravity at a transition. Its derivative couples
        # three consecutive centroid poses, including changes in vertical load.
        acceleration = self.acceleration @ com
        normal = self.support.normal
        distance = np.einsum("tei,ti->te", normal, com[:, :2]) + self.support.offset + .015
        horizontal = np.einsum("tei,ti->te", normal, acceleration[:, :2])
        gravity = 9.81 + acceleration[:, 2]
        moment = (distance * gravity[:, None] - com[:, 2:3] * horizontal) / 9.81
        ti_edge, edge = np.where(self.support.exists & (moment > 0))
        # Balance is evaluated on the same metric scale as the centimetre
        # travel of the pelvis needed to redistribute load across a foot.
        balance_scale = .10
        moment_error = moment[ti_edge, edge] * balance_scale
        unloaded = np.flatnonzero(gravity < 2.)
        load_error = (gravity[unloaded] - 2.) * (.01 / 9.81)
        residual = np.r_[residual, moment_error, load_error]
        if moment_error.size:
            worst["support_moment"] = float(moment_error.max())
        if load_error.size:
            worst["vertical_load"] = float(np.abs(load_error).max())
        slip_rows = []
        for h, xy in enumerate(sole_xy):
            delta = np.diff(xy, axis=0)
            motion = np.linalg.norm(delta, axis=-1)
            grounded = (low[1:, h] <= .003) & (low[:-1, h] <= .003)
            tol = .005 / self.targets.fps
            time, corner = np.nonzero(grounded[:, None] & (motion > tol))
            drift = motion[time, corner] - tol
            if drift.size:
                worst["grounded_slip"] = max(worst.get("grounded_slip", 0.), float(drift.max()))
                residual = np.r_[residual, drift]
                if jacobian:
                    direction = delta[time, corner] / motion[time, corner, None]
                    block = np.concatenate([np.einsum("ki,kid->kd", direction, -sole_jac[h][time, corner]),
                                            np.einsum("ki,kid->kd", direction, sole_jac[h][time+1, corner])], axis=1)
                    rr, cc = np.nonzero(block)
                    slip_rows.append(sparse.csr_matrix((block[rr, cc], (rr, time[rr]*self.dim + cc)),
                                     shape=(len(drift), self.frames*self.dim)))
        if not jacobian:
            return residual, worst, None, None
        n = self.frames * self.dim
        local = np.asarray(jac).reshape(-1, self.dim) if jac else np.zeros((0, self.dim))
        ri, ci = np.nonzero(local)
        rr = len(values) + np.arange(ti.size)
        jj = ji + 6
        matrix = sparse.coo_matrix((
            np.r_[local[ri, ci], -.12 * self.scale[jj], .12 * self.scale[jj]],
            (np.r_[ri, rr, rr], np.r_[np.asarray(frames, dtype=int)[ri] * self.dim + ci,
                                       ti * self.dim + jj, (ti + 1) * self.dim + jj])
        ), shape=(len(values) + len(velocity), n)).tocsr()
        cj = sparse.block_diag(jcom, format="csr")
        nt = len(ti_edge)
        ni = normal[ti_edge, edge]
        geom = np.c_[ni * gravity[ti_edge, None], -horizontal[ti_edge, edge]]
        inertial = np.c_[-ni * com[ti_edge, 2:3], distance[ti_edge, edge]]
        ri = np.repeat(np.arange(nt), 3)
        ci = (3 * ti_edge[:, None] + np.arange(3)).ravel()
        shape = nt, self.frames * 3
        core = sparse.csr_matrix((geom.ravel(), (ri, ci)), shape=shape)
        dynamic = sparse.csr_matrix((inertial.ravel(), (ri, ci)), shape=shape)
        dd = sparse.kron(self.acceleration, sparse.eye(3), format="csr")
        lhs = ((core + dynamic @ dd) @ cj) * (balance_scale / 9.81)
        load = dd[3 * unloaded + 2] @ cj * (.01 / 9.81)
        near_ineq = None
        if near_jac:
            nl = np.asarray(near_jac).reshape(-1, self.dim)
            nri, nci = np.nonzero(nl)
            nf = np.asarray(near_frames, dtype=int)
            near_mat = sparse.coo_matrix(
                (nl[nri, nci], (nri, nf[nri] * self.dim + nci)),
                shape=(len(near_lb), n),
            ).tocsc()
            near_ineq = (near_mat, np.asarray(near_lb, dtype=float))
        # Dampen COM acceleration changes per linearized step without adding cost to the actual motion.
        return (
            np.r_[residual, np.zeros(3 * self.frames)],
            worst,
            sparse.vstack([matrix, lhs, load, *slip_rows, self.accel_penalty @ cj], format="csr"),
            near_ineq,
        )

    def update(self, poses, step):
        out = poses.copy()
        vel = (step * self.scale) @ self.mapping.T
        for q, v in zip(out, vel, strict=True):
            mujoco.mj_integratePos(self.model, q, v, 1.0)
        out[:, self.qadr] = np.clip(out[:, self.qadr], self.lower, self.upper)
        for all_adr, active_adr, coupling in self.hands:
            out[:, all_adr] = out[:, active_adr] @ coupling.T
        return out

    def _hand_object_violation(self, poses: np.ndarray, hand: int | None = None) -> float:
        """Exact maximum hand-object clearance violation (m) across the trajectory."""
        m, d, world = self.model, self.data, self.world
        hand_pen_margin = self.tol.hand_object_clearance_m if self.bimanual else -0.0018
        worst_v = 0.0
        for t, pose in enumerate(poses):
            d.qpos[:] = pose
            mujoco.mj_kinematics(m, d)
            mujoco.mj_collision(m, d)
            phase = world.phase[t]
            for con in d.contact:
                a, b = int(con.geom[0]), int(con.geom[1])
                if not ((world.hand_of[a] >= 0 and world.object_geom[b]) or (world.hand_of[b] >= 0 and world.object_geom[a])):
                    continue
                h = max(int(world.hand_of[a]), int(world.hand_of[b]))
                if hand is not None and h != hand:
                    continue
                req = world.required_distance(a, b, phase)
                if req is not None and req >= 0:
                    req -= world.config.safety_m + self.tol.policy_slack_m
                req = max(req if req is not None else -0.001, hand_pen_margin)
                if con.dist < req:
                    worst_v = max(worst_v, float(req - con.dist))
        return worst_v

    @staticmethod
    def _clamp_trajectory_speed(
        arr: np.ndarray, step_lim: np.ndarray, lo: np.ndarray, hi: np.ndarray, passes: int = 8
    ) -> np.ndarray:
        """Bidirectional projection enforcing |arr[t+1] - arr[t]| <= step_lim while staying in [lo, hi]."""
        out = np.clip(arr.copy(), lo, hi)
        T = len(out)
        if T <= 1:
            return out
        for _ in range(passes):
            changed = False
            for t in range(1, T):
                diff = out[t] - out[t - 1]
                over = np.abs(diff) - step_lim
                if np.any(over > 1e-9):
                    out[t] = np.clip(out[t - 1] + np.clip(diff, -step_lim, step_lim), lo, hi)
                    changed = True
            for t in range(T - 2, -1, -1):
                diff = out[t] - out[t + 1]
                over = np.abs(diff) - step_lim
                if np.any(over > 1e-9):
                    out[t] = np.clip(out[t + 1] + np.clip(diff, -step_lim, step_lim), lo, hi)
                    changed = True
            if not changed:
                break
        return out

    def _prealign_holding_arms(self, poses: np.ndarray) -> np.ndarray:
        """Velocity-feasible arm-only pre-alignment for holding intervals that enter deeply offset & penetrating.

        Keeps pelvis, legs, and waist fixed (zero impact on stance/balance) and aligns only the
        holding arm's 7 joints to the collision-free hand-solver wrist pose + conditioned fingers.
        Accepted strictly if hand-object/wrist violations improve with zero regression on other gates.
        """
        out = poses.copy()
        m, d, world = self.model, self.data, self.world
        hand_pen_margin = self.tol.hand_object_clearance_m if self.bimanual else -0.0018
        T = self.frames
        f_base = self.robot.dim - 6
        hand_offsets = []
        off = 0
        for side in SIDES:
            n_act = len(_hand_layout(side).active)
            hand_offsets.append((off, off + n_act))
            off += n_act

        _, w_base, _, _ = self.residuals(out, False)
        for h in range(2):
            runs = intervals(self.targets.hand_active[:, h])
            if not runs:
                continue
            wbid = int(self.bodies[2 + h])
            arm_cols = self.robot.limb[self.robot.wrists[h]]
            arm_qadr = self.qadr[arm_cols - 6]
            arm_dofs = self.robot.dofs[arm_cols]
            arm_lo = self.lower[arm_cols - 6]
            arm_hi = self.upper[arm_cols - 6]
            arm_step = 0.96 * self.step[arm_cols - 6]
            f_s, f_e = hand_offsets[h]
            f_qadr = self.qadr[f_base + f_s : f_base + f_e]
            f_lo = self.lower[f_base + f_s : f_base + f_e]
            f_hi = self.upper[f_base + f_s : f_base + f_e]
            f_step = 0.96 * self.step[f_base + f_s : f_base + f_e]
            all_adr, active_adr, coupling = self.hands[h]

            # Trigger only when at least one holding frame has both > 5 mm wrist offset & hand-object pen.
            needs_align = False
            for a, b in runs:
                for t in range(a, b):
                    d.qpos[:] = out[t]
                    mujoco.mj_kinematics(m, d)
                    if float(np.linalg.norm(d.xpos[wbid] - self.targets.wrist_pos[t, h])) <= 0.005:
                        continue
                    mujoco.mj_collision(m, d)
                    for con in d.contact:
                        ca, cb = int(con.geom[0]), int(con.geom[1])
                        if ((world.hand_of[ca] == h and world.object_geom[cb]) or (world.hand_of[cb] == h and world.object_geom[ca])) and con.dist < hand_pen_margin:
                            needs_align = True
                            break
                    if needs_align:
                        break
                if needs_align:
                    break
            if not needs_align:
                continue

            cur_hv = self._hand_object_violation(out, h)
            cand = out.copy()
            pad = 14
            for a, b in runs:
                # 1. Solve smooth arm-only IK across holding interval [a, b)
                arm_sol = cand[a:b, arm_qadr].copy()
                for idx_t, t in enumerate(range(a, b)):
                    q_work = cand[t].copy()
                    if idx_t > 0:
                        # Blend sequential continuity with incoming posture seed
                        q_work[arm_qadr] = 0.5 * arm_sol[idx_t - 1] + 0.5 * out[t, arm_qadr]
                    tp = self.targets.wrist_pos[t, h]
                    tr = self.targets.wrist_rot[t, h]
                    q_ref_arm = out[t, arm_qadr]
                    for _ in range(18):
                        d.qpos[:] = q_work
                        mujoco.mj_kinematics(m, d)
                        mujoco.mj_comPos(m, d)
                        ep = tp - d.xpos[wbid]
                        er = Rotation.from_matrix(tr @ d.xmat[wbid].reshape(3, 3).T).as_rotvec()
                        if float(np.linalg.norm(ep)) < 3e-4 and float(np.linalg.norm(er)) < 3e-3:
                            break
                        mujoco.mj_jacBody(m, d, self.jp, self.jr, wbid)
                        J = np.vstack([self.jp[:, arm_dofs], self.jr[:, arm_dofs]])
                        e = np.r_[ep, er]
                        # Nullspace-regularized damped least squares keeping elbow close to Stage 1
                        A = J.T @ J + 5e-4 * np.eye(len(arm_dofs))
                        rhs = J.T @ e + 2e-4 * (q_ref_arm - q_work[arm_qadr])
                        dq_arm = np.clip(np.linalg.solve(A, rhs), -0.15, 0.15)
                        q_work[arm_qadr] = np.clip(q_work[arm_qadr] + dq_arm, arm_lo, arm_hi)
                    arm_sol[idx_t] = q_work[arm_qadr]

                # 2. Apply arm deltas across [a, b) with quintic ramps across pad boundary frames
                delta_a = arm_sol[0] - out[a, arm_qadr]
                delta_b = arm_sol[-1] - out[b - 1, arm_qadr]
                cand[a:b, arm_qadr] = arm_sol
                lo_pad = max(0, a - pad)
                if lo_pad < a:
                    s = np.arange(1, a - lo_pad + 1, dtype=float) / float(a - lo_pad + 1)
                    blend = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
                    cand[lo_pad:a, arm_qadr] = np.clip(out[lo_pad:a, arm_qadr] + blend[:, None] * delta_a[None, :], arm_lo, arm_hi)
                hi_pad = min(T, b + pad)
                if b < hi_pad:
                    s = np.arange(1, hi_pad - b + 1, dtype=float) / float(hi_pad - b + 1)
                    blend = 1.0 - (10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5)
                    cand[b:hi_pad, arm_qadr] = np.clip(out[b:hi_pad, arm_qadr] + blend[:, None] * delta_b[None, :], arm_lo, arm_hi)

                # 3. Restore conditioned hands_50hz fingers on [a, b) with smooth boundary ramps
                cand[a:b, f_qadr] = self.target_fingers[a:b, f_s:f_e]
                df_a = cand[a, f_qadr] - out[a, f_qadr]
                df_b = cand[b - 1, f_qadr] - out[b - 1, f_qadr]
                if lo_pad < a:
                    s = np.arange(1, a - lo_pad + 1, dtype=float) / float(a - lo_pad + 1)
                    blend = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
                    cand[lo_pad:a, f_qadr] = np.clip(out[lo_pad:a, f_qadr] + blend[:, None] * df_a[None, :], f_lo, f_hi)
                if b < hi_pad:
                    s = np.arange(1, hi_pad - b + 1, dtype=float) / float(hi_pad - b + 1)
                    blend = 1.0 - (10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5)
                    cand[b:hi_pad, f_qadr] = np.clip(out[b:hi_pad, f_qadr] + blend[:, None] * df_b[None, :], f_lo, f_hi)

            # Enforce strict velocity feasibility on modified arm & finger trajectories
            cand[:, arm_qadr] = self._clamp_trajectory_speed(cand[:, arm_qadr], arm_step, arm_lo, arm_hi)
            cand[:, f_qadr] = self._clamp_trajectory_speed(cand[:, f_qadr], f_step, f_lo, f_hi)
            cand[:, all_adr] = cand[:, active_adr] @ coupling.T

            # Strict full-body acceptance check
            _, w_cand, _, _ = self.residuals(cand, False)
            cand_hv = self._hand_object_violation(cand, h)
            jstep_ok = w_cand.get("joint_step", 0.0) <= w_base.get("joint_step", 0.0) + 1e-6
            other_ok = all(
                w_cand.get(k, 0.0) <= max(w_base.get(k, 0.0) + 0.001, 0.002)
                for k in ("stance", "floor", "support_moment", "vertical_load", "grounded_slip")
            )
            clear_ok = w_cand.get("clearance", 0.0) <= w_base.get("clearance", 0.0) + 0.001
            improved = (cand_hv < cur_hv - 0.001) or (
                cand_hv <= cur_hv + 0.0005 and w_cand.get("wrist", 0.0) < w_base.get("wrist", 0.0) - 0.002
            )
            if jstep_ok and other_ok and clear_ok and improved:
                out = cand
                w_base = w_cand
        return out

    def _relax_penetrating_fingers(self, poses: np.ndarray, passes: int = 8) -> np.ndarray:
        """Velocity-safe finger relaxation + 1D Viterbi DP temporal saddle escape.

        1. Runs damped Gauss-Newton finger relaxation clamped strictly to neighboring-frame speed
           bounds so no artificial joint_step violation is ever introduced on any active finger DOF.
        2. For any finger still trapped across a non-convex thin handle/pole saddle (> 0.5 mm past
           margin), solves a velocity-feasible 1D Viterbi DP over the local temporal window with
           native per-pair/per-phase clearances and exact incoming + reference off-grid states.
        """
        out = poses.copy()
        m, d, world = self.model, self.data, self.world
        hand_pen_margin = self.tol.hand_object_clearance_m if self.bimanual else -0.0018
        finger_slice = slice(self.robot.dim, self.dim)
        f_base = self.robot.dim - 6
        f_qadr = self.qadr[f_base:]
        f_lo = self.lower[f_base:]
        f_hi = self.upper[f_base:]
        f_step = self.step[f_base:]
        T = self.frames

        # 1. Velocity-clamped Gauss-Newton pass (protects all finger DOFs including thumb roll/abad)
        for t in range(T):
            q = out[t].copy()
            # Keep every GN edit strictly within neighboring speed bounds (never worsen incoming excess)
            nb_lo = f_lo.copy()
            nb_hi = f_hi.copy()
            if t > 0:
                prev_q = out[t - 1, f_qadr]
                inc_prev = np.maximum(f_step, np.abs(q[f_qadr] - prev_q))
                nb_lo = np.maximum(nb_lo, prev_q - inc_prev)
                nb_hi = np.minimum(nb_hi, prev_q + inc_prev)
            if t + 1 < T:
                next_q = out[t + 1, f_qadr]
                inc_next = np.maximum(f_step, np.abs(q[f_qadr] - next_q))
                nb_lo = np.maximum(nb_lo, next_q - inc_next)
                nb_hi = np.minimum(nb_hi, next_q + inc_next)
            nb_lo = np.minimum(nb_lo, q[f_qadr])
            nb_hi = np.maximum(nb_hi, q[f_qadr])

            changed = False
            for _ in range(passes):
                d.qpos[:] = q
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                mujoco.mj_collision(m, d)
                rows, errs = [], []
                phase = world.phase[t]
                for con in d.contact:
                    a, b = map(int, con.geom)
                    if not ((world.hand_of[a] >= 0 and world.object_geom[b]) or (world.hand_of[b] >= 0 and world.object_geom[a])):
                        continue
                    req = world.required_distance(a, b, phase)
                    if req is not None and req >= 0:
                        req -= world.config.safety_m + self.tol.policy_slack_m
                    req = max(req if req is not None else -0.001, hand_pen_margin)
                    if con.dist < req:
                        nvec = self._normal(a, b, con.pos, con.frame[:3], con.dist)[finger_slice]
                        if np.linalg.norm(nvec) > 1e-6:
                            rows.append(nvec)
                            errs.append(req - float(con.dist))
                if not rows:
                    break
                J = np.asarray(rows)
                e = np.asarray(errs)
                dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(len(e)), e)
                dq = np.clip(dq, -0.08, 0.08)
                q_next = np.clip(q[f_qadr] + dq, nb_lo, nb_hi)
                if float(np.max(np.abs(q_next - q[f_qadr]))) < 1e-6:
                    break
                q[f_qadr] = q_next
                for all_adr, active_adr, coupling in self.hands:
                    q[all_adr] = q[active_adr] @ coupling.T
                changed = True
            if changed:
                out[t] = q

        # 2. Temporal velocity-feasible 1D Viterbi DP for any finger trapped in a non-convex saddle
        trapped_frames_by_pref: dict[str, list[int]] = {}
        all_prefs = (
            "L_thumb", "L_index", "L_middle", "L_ring", "L_pinky",
            "R_thumb", "R_index", "R_middle", "R_ring", "R_pinky",
        )
        for t in range(T):
            d.qpos[:] = out[t]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_collision(m, d)
            phase = world.phase[t]
            for con in d.contact:
                a, b = int(con.geom[0]), int(con.geom[1])
                hg = a if (world.hand_of[a] >= 0 and world.object_geom[b]) else (b if (world.hand_of[b] >= 0 and world.object_geom[a]) else -1)
                if hg < 0:
                    continue
                req = world.required_distance(a, b, phase)
                if req is not None and req >= 0:
                    req -= world.config.safety_m + self.tol.policy_slack_m
                req = max(req if req is not None else -0.001, hand_pen_margin)
                if float(con.dist) >= req - 0.0005:
                    continue
                gname = m.geom(hg).name or ""
                for pref in all_prefs:
                    if f"robot/{pref}_" in gname:
                        trapped_frames_by_pref.setdefault(pref, []).append(t)

        for pref, t_list in sorted(trapped_frames_by_pref.items()):
            flex_jname = f"robot/{pref}_{'mcp' if pref.endswith('thumb') else 'pip'}_joint"
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, flex_jname)
            if jid < 0:
                continue
            q_idx = int(m.jnt_qposadr[jid])
            pos_in_f = np.flatnonzero(f_qadr == q_idx)
            if not len(pos_in_f):
                continue
            fi = int(pos_in_f[0])
            hand_idx = 0 if pref.startswith("L_") else 1
            all_adr, active_adr, coupling = self.hands[hand_idx]
            lo_v, hi_v, step_v = float(f_lo[fi]), float(f_hi[fi]), float(f_step[fi])
            pad_w = max(24, int(np.ceil((hi_v - lo_v) / max(0.85 * step_v, 1e-4))) + 2)
            t_lo = max(0, min(t_list) - pad_w)
            t_hi = min(T - 1, max(t_list) + pad_w)
            W = t_hi - t_lo + 1
            n_grid = max(21, int(np.ceil((hi_v - lo_v) / max(0.82 * step_v, 1e-4))) + 1)
            base_grid = np.linspace(lo_v, hi_v, n_grid)
            pref_tag = f"robot/{pref}_"

            def _finger_violation(t_frame: int, q_vec: np.ndarray) -> float:
                d.qpos[:] = q_vec
                mujoco.mj_kinematics(m, d)
                mujoco.mj_collision(m, d)
                phase = world.phase[t_frame]
                viol = 0.0
                for con in d.contact:
                    ga, gb = int(con.geom[0]), int(con.geom[1])
                    na, nb = m.geom(ga).name or "", m.geom(gb).name or ""
                    a_is = pref_tag in na
                    b_is = pref_tag in nb
                    if not (a_is ^ b_is):
                        continue
                    dist = float(con.dist)
                    if (world.hand_of[ga] >= 0 and world.object_geom[gb]) or (world.hand_of[gb] >= 0 and world.object_geom[ga]):
                        req = world.required_distance(ga, gb, phase)
                        if req is not None and req >= 0:
                            req -= world.config.safety_m + self.tol.policy_slack_m
                        req = max(req if req is not None else -0.001, hand_pen_margin)
                        if dist < req:
                            viol = max(viol, req - dist)
                    elif world.hand_of[ga] >= 0 and world.hand_of[ga] == world.hand_of[gb]:
                        if dist < self.tol.self_clearance_m:
                            viol = max(viol, self.tol.self_clearance_m - dist)
                    else:
                        req = world.required_distance(ga, gb, phase)
                        if req is not None:
                            if req >= 0:
                                req -= world.config.safety_m + self.tol.policy_slack_m
                            if dist < req:
                                viol = max(viol, req - dist)
                return viol

            # Build per-frame state sets including exact incoming & reference angles (guarantees feasibility)
            state_grids: list[np.ndarray] = []
            unary_costs: list[np.ndarray] = []
            state_viols: list[np.ndarray] = []
            inc_viols = np.zeros(W, dtype=float)
            for i, t in enumerate(range(t_lo, t_hi + 1)):
                q_cur = float(out[t, q_idx])
                q_ref = float(np.clip(self.target_fingers[t, fi], lo_v, hi_v))
                s_arr = np.concatenate([base_grid, [q_cur, q_ref]])
                state_grids.append(s_arr)
                viols_t = np.zeros(len(s_arr), dtype=float)
                costs_t = np.zeros(len(s_arr), dtype=float)
                q_try = out[t].copy()
                for k, val in enumerate(s_arr):
                    q_try[q_idx] = float(val)
                    q_try[all_adr] = q_try[active_adr] @ coupling.T
                    v_k = _finger_violation(t, q_try)
                    viols_t[k] = v_k
                    # Quartic + quadratic peak dominance so DP never sacrifices one frame to save others
                    costs_t[k] = (
                        1e9 * (v_k**4)
                        + 1e6 * (v_k**2)
                        + 2e3 * v_k
                        + 0.04 * (float(val) - q_ref) ** 2
                        + 0.01 * (float(val) - q_cur) ** 2
                    )
                inc_viols[i] = viols_t[-2]
                state_viols.append(viols_t)
                unary_costs.append(costs_t)

            orig_peak = float(inc_viols.max())
            if orig_peak <= 0.0005:
                continue

            # Try strict 0.98 * step_v first, falling back to exact step_v if incoming sits on limit
            best_path: list[float] | None = None
            best_peak = orig_peak
            for cap in (0.98 * step_v, step_v):
                dp = [np.full(len(state_grids[i]), np.inf) for i in range(W)]
                par = [np.zeros(len(state_grids[i]), dtype=int) for i in range(W)]
                if t_lo > 0:
                    left_anchor = float(out[t_lo - 1, q_idx])
                    left_cap = max(cap, abs(float(out[t_lo, q_idx]) - left_anchor) + 1e-9)
                    ok0 = np.abs(state_grids[0] - left_anchor) <= left_cap
                    dp[0] = np.where(ok0, unary_costs[0], np.inf)
                else:
                    dp[0] = unary_costs[0].copy()
                for i in range(1, W):
                    prev_s = state_grids[i - 1]
                    cur_s = state_grids[i]
                    inc_edge = abs(float(out[t_lo + i, q_idx]) - float(out[t_lo + i - 1, q_idx]))
                    edge_cap = max(cap, inc_edge + 1e-9)
                    diff = cur_s[None, :] - prev_s[:, None]
                    trans = np.where(np.abs(diff) <= edge_cap, 0.15 * (diff**2), np.inf)
                    scores = dp[i - 1][:, None] + trans
                    p_idx = np.argmin(scores, axis=0)
                    par[i] = p_idx
                    dp[i] = unary_costs[i] + scores[p_idx, np.arange(len(cur_s))]
                if t_hi < T - 1:
                    right_anchor = float(out[t_hi + 1, q_idx])
                    right_cap = max(cap, abs(float(out[t_hi, q_idx]) - right_anchor) + 1e-9)
                    end_scores = np.where(np.abs(state_grids[-1] - right_anchor) <= right_cap, dp[-1], np.inf)
                else:
                    end_scores = dp[-1]
                k_end = int(np.argmin(end_scores))
                if not np.isfinite(end_scores[k_end]):
                    continue
                idx_path = [0] * W
                k_cur = k_end
                for i in range(W - 1, -1, -1):
                    idx_path[i] = k_cur
                    k_cur = int(par[i][k_cur])
                cand_peak = max(float(state_viols[i][idx_path[i]]) for i in range(W))
                if cand_peak < best_peak - 0.0003:
                    best_peak = cand_peak
                    best_path = [float(state_grids[i][idx_path[i]]) for i in range(W)]
                    break
            if best_path is not None:
                for i, t in enumerate(range(t_lo, t_hi + 1)):
                    out[t, q_idx] = best_path[i]
                    out[t, all_adr] = out[t, active_adr] @ coupling.T
        return out

    def solve(self, initial, iterations=90, tolerance=.0015):
        poses = initial.copy() if self.replanned_stances else self._relax_penetrating_fingers(
            self._prealign_holding_arms(initial)
        )
        history = []
        qp_tol = dict(tol_gap_abs=1e-4, tol_gap_rel=1e-4, tol_feas=1e-5)
        relaxed_milestones: set[int] = set()
        stall_escape_used = False

        def _try_finger_escape(cur_poses, cur_error, cur_worst):
            cur_hv = self._hand_object_violation(cur_poses)
            if cur_hv <= 0.0012:
                return None
            cand_rel = self._relax_penetrating_fingers(cur_poses, passes=4)
            _, w_rel, _, _ = self.residuals(cand_rel, False)
            cand_hv = self._hand_object_violation(cand_rel)
            if (
                cand_hv < cur_hv - 0.0004
                and w_rel.get("joint_step", 0.0) <= cur_worst.get("joint_step", 0.0) + 1e-6
                and max(w_rel.values(), default=0.0) <= max(cur_error + 0.0002, tolerance)
            ):
                return cand_rel
            return None

        for iteration in range(iterations + 1):
            residual, worst, j, near_ineq = self.residuals(poses, True)
            error = max(worst.values(), default=0.)
            if iteration in (20, 45) and iteration not in relaxed_milestones and worst.get("clearance", 0.0) > 0.0015:
                relaxed_milestones.add(iteration)
                escaped = _try_finger_escape(poses, error, worst)
                if escaped is not None:
                    poses = escaped
                    residual, worst, j, near_ineq = self.residuals(poses, True)
                    error = max(worst.values(), default=0.)
            history.append({"iteration": iteration, "max_violation_m_equivalent": error, "by_group": worst})
            if error <= tolerance:
                return ProjectionResult(poses, True, history)
            if iteration == iterations:
                break
            # Smoothness is a convex RMS budget on the actual hinge angles.
            # Inside that budget all remaining freedom is used for contact
            # feasibility. Third differences are exact for native hinges.
            native_jerk = (self.jerk @ poses[:, self.leg_qadr]).ravel() * 1000.
            radius = StageAGates().mean_leg_jerk_rms_max * .01 * np.sqrt(native_jerk.size)
            smooth = self.jerk_matrix * 1000.
            current = residual @ residual + (max(0., np.linalg.norm(native_jerk) - radius) * .001)**2
            j = j * 1000.
            lhs = j.T @ j + self.reg
            gradient = j.T @ (residual * 1000.)
            # Joint ranges, velocity limits, and near-pair non-penetration barriers remain hard
            # throughout the subproblem, preventing oscillation across adjacent contact pairs.
            q = poses[:, self.qadr]
            root_lo = np.full((self.frames, 6), -np.inf)
            lo = np.c_[root_lo, self.lower - q] / self.scale
            hi = np.c_[-root_lo, self.upper - q] / self.scale
            dq = np.diff(q, axis=0)
            lower = np.r_[lo.ravel(), (-self.step - dq).ravel()]
            upper = np.r_[hi.ravel(), (self.step - dq).ravel()]
            constraints = self.constraints
            if near_ineq is not None:
                near_mat, near_lb = near_ineq
                constraints = sparse.vstack([self.constraints, near_mat], format="csc")
                # Small 0.3 mm slack keeps QP strictly feasible when multiple near pairs meet at a corner.
                lower = np.r_[lower, near_lb - 0.0003]
                upper = np.r_[upper, np.full(len(near_lb), np.inf)]
            smooth_t_smooth = None

            def _run_step(use_near: bool, reg_scale: float = 1.0):
                c_mat = constraints if use_near else self.constraints
                c_lo = lower if use_near else lower[: self.constraints.shape[0]]
                c_hi = upper if use_near else upper[: self.constraints.shape[0]]
                h_base = lhs if reg_scale == 1.0 else (j.T @ j + reg_scale * self.reg)

                def _solve_one(h_mat, g_vec):
                    sol = None
                    try:
                        sol = solve_qp(h_mat, g_vec, c_mat, c_lo, c_hi, **qp_tol)
                    except RuntimeError:
                        if not use_near:
                            raise
                    if (sol is None or sol.x is None or not np.all(np.isfinite(sol.x))) and use_near:
                        sol = solve_qp(
                            h_mat, g_vec, self.constraints,
                            lower[: self.constraints.shape[0]], upper[: self.constraints.shape[0]], **qp_tol
                        )
                    return sol.x

                nonlocal smooth_t_smooth

                def _tangent(penalty):
                    nonlocal smooth_t_smooth
                    if smooth_t_smooth is None:
                        smooth_t_smooth = smooth.T @ smooth
                    return _solve_one(h_base + penalty * smooth_t_smooth, gradient + penalty * (smooth.T @ native_jerk))

                prev_pen = getattr(self, "_jerk_multiplier", 0.0)
                if prev_pen > 1e-6 and np.linalg.norm(native_jerk) > 0.96 * radius:
                    s_vec = _tangent(prev_pen)
                else:
                    s_vec = _solve_one(h_base, gradient)
                if np.linalg.norm(native_jerk + smooth @ s_vec) > radius:
                    penalty = max(prev_pen, .001)
                    for _ in range(15):
                        s_vec = _tangent(penalty)
                        ratio = np.linalg.norm(native_jerk + smooth @ s_vec) / radius
                        if ratio <= 1.:
                            break
                        penalty *= max(2., ratio**2)
                    else:
                        raise RuntimeError("No hinge-speed-feasible step satisfies the leg jerk budget")
                    self._jerk_multiplier = max(1e-8, penalty * ratio**2)
                s_mat = s_vec.reshape(self.frames, self.dim)
                s_mat /= max(1.0, np.abs(s_mat).max() / 3.0)
                for alpha in (1., .5, .25, .125, .0625, .03125, .015625):
                    cand = self.update(poses, alpha * s_mat)
                    trial, trial_worst, _, _ = self.residuals(cand, False)
                    updated = np.linalg.norm(self.jerk @ cand[:, self.leg_qadr]) * 1000.
                    trial_max = max(trial_worst.values(), default=0.)
                    if (trial @ trial + (max(0., updated - radius) * .001)**2 < current
                            and trial_max <= max(1.5 * error, 0.015)):
                        return cand
                return None

            accepted = _run_step(use_near=(near_ineq is not None), reg_scale=1.0)
            if accepted is None and near_ineq is not None:
                # Corner barrier blocked descent on this iteration: fall back to unconstrained step.
                accepted = _run_step(use_near=False, reg_scale=1.0)
            if accepted is None:
                # Standard LM trust-region damping step if curvature rejected the undamped Gauss-Newton step.
                accepted = _run_step(use_near=False, reg_scale=12.0)
            if accepted is None:
                if not stall_escape_used:
                    stall_escape_used = True
                    escaped = _try_finger_escape(poses, error, worst)
                    if escaped is not None:
                        poses = escaped
                        continue
                break
            poses = accepted
        return ProjectionResult(poses, False, history)
