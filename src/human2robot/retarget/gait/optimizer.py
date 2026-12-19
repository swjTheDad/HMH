"""Sparse, whole-clip SQP with shared stance anchors and frozen object/fingers.

Elastic constraints make infeasibility explicit. Their residuals are audited;
an approximate solution is never labelled a successful hard-constraint solve.
"""

import time

import mujoco
import numpy as np
import osqp
from scipy import sparse
from scipy.spatial.transform import Rotation

from human2robot.retarget.omni.interaction import KEYPOINT_NAMES, build_interaction_frame, ground_anchor_grid
from human2robot.retarget.omni.kinematics import (
    G1_SOLE_LOCAL_POINTS,
    G1_SOLE_RADIUS_M,
    linearize_collisions,
    point_cloud_and_jacobian,
    point_jacobian,
    point_position,
    point_rotation,
    sole_points_and_jacobians,
)

from .reference import intervals


class Rows:
    def __init__(self, n):
        self.n = n
        self.count = 0
        self.row, self.col, self.val = [], [], []
        self.lower, self.upper = [], []

    def add(self, blocks, lower, upper=None):
        lower = np.atleast_1d(lower).astype(float)
        upper = lower if upper is None else np.broadcast_to(upper, lower.shape)
        for offset, block in blocks:
            block = np.atleast_2d(block)
            assert block.shape[0] == len(lower)
            r, c = np.nonzero(block)
            self.row.extend((r + self.count).tolist())
            self.col.extend((c + offset).tolist())
            self.val.extend(block[r, c].tolist())
        self.lower.extend(lower)
        self.upper.extend(upper)
        self.count += len(lower)

    def matrix(self):
        return sparse.coo_matrix((self.val, (self.row, self.col)), shape=(self.count, self.n)).tocsc()


class TemporalGaitOptimizer:
    def __init__(self, backend, provider, human, normalized, targets, seed, gait, fps):
        self.backend, self.provider = backend, provider
        self.model, self.data = backend.model, backend.data
        self.human, self.normalized, self.targets = human, normalized, targets
        self.seed, self.gait, self.fps = seed.copy(), gait, fps
        self.n, self.d = len(seed), len(backend.dofs)
        self.anchor_start = self.n * self.d
        self.nvar = self.anchor_start + 3 * len(gait.segments)
        self.foot_ids = [self.model.body(s + "_ankle_roll_link").id for s in ("left", "right")]
        self.anchors = np.zeros((len(gait.segments), 3))
        self.anchors_prior = np.zeros_like(self.anchors)
        self.interactions, self.grounds = [], []
        for t in range(self.n):
            source_ground_z = np.mean(normalized[t, [14, 15], 2])
            sg = ground_anchor_grid(normalized[t, 0, :2], z=source_ground_z, radius=0.65, size=3)
            tg = sg.copy()
            tg[:, 2] = 0
            self.interactions.append(
                build_interaction_frame(np.vstack([normalized[t], sg]), body_vertex_count=16)
            )
            self.grounds.append(tg)
        for k, seg in enumerate(gait.segments):
            a, b, s = seg["start"], seg["end"], seg["side"]
            self.anchors[k, :2] = np.median(gait.positions[a:b, s, :2], axis=0)
            self.anchors[k, 2] = np.median(gait.yaw[a:b, s])
        self.anchors_prior[:] = self.anchors
        self.swing_links = {}
        for side in range(2):
            for start, end in intervals(~gait.contacts[:, side]):
                if start == 0 or end == self.n:
                    continue
                first, last = gait.segment_ids[start - 1, side], gait.segment_ids[end, side]
                for t in range(start, end):
                    u = (t - start + 1) / (end - start + 1)
                    self.swing_links[t, side] = (first, last, u, start - 1, end)
        self.local = {int(d): i for i, d in enumerate(backend.dofs)}
        self.temporal_columns = np.array(
            [i for i, d in enumerate(backend.dofs) if int(d) not in backend._arm_dofs]
        )

    def ankle_states(self, trajectory):
        pos, rot = [], []
        for q in trajectory:
            self.backend._forward(q)
            pos.append(self.data.xpos[self.foot_ids].copy())
            rot.append(self.data.xmat[self.foot_ids].reshape(2, 3, 3).copy())
        return np.asarray(pos), np.asarray(rot)

    def scene_rows(self, q):
        try:
            return self.provider.linearize(q, self.backend.dofs)
        except RuntimeError as exc:
            if "Degenerate penetration normal" not in str(exc):
                raise
        # Convex mesh distance queries can return coincident witnesses at zero
        # distance. Differentiate that same distance numerically instead of
        # inventing a normal or dropping the collision constraint.
        self.provider._update(q)
        samples = self.provider.policy.samples()
        m, d = self.provider.policy.model, self.provider.policy.data
        rows, lower = [], []
        columns = [self.provider.dof_map[int(k)] for k in self.backend.dofs]
        for item in samples:
            if (item["a"], item["b"]) in self.provider.invariant_pairs:
                continue
            p1, p2 = item["points"][:3], item["points"][3:]
            direction = p1 - p2
            norm = np.linalg.norm(direction)
            if norm < 1e-10:
                if item["violation"] <= 1e-6:
                    continue
                derivative = np.zeros(self.d)
                for k, dof in enumerate(self.backend.dofs):
                    distances = []
                    for sign in (-1, 1):
                        test = q.copy()
                        delta = np.zeros(self.model.nv)
                        delta[dof] = sign * 1e-4
                        mujoco.mj_integratePos(self.model, test, delta, 1)
                        self.provider._update(test)
                        distances.append(mujoco.mj_geomDistance(m, d, item["a"], item["b"], 0.08, None))
                    derivative[k] = (distances[1] - distances[0]) / 2e-4
                self.provider._update(q)
                if np.linalg.norm(derivative) < 1e-10:
                    raise RuntimeError("Unresolved zero-gradient convex collision")
            else:
                normal = np.sign(item["distance"] or 1) * direction / norm
                ja = np.zeros((3, m.nv))
                jb = np.zeros_like(ja)
                mujoco.mj_jac(m, d, ja, None, p1, int(m.geom_bodyid[item["a"]]))
                mujoco.mj_jac(m, d, jb, None, p2, int(m.geom_bodyid[item["b"]]))
                derivative = normal @ (ja[:, columns] - jb[:, columns])
            rows.append(derivative)
            lower.append(item["margin"] - item["distance"])
        return np.asarray(rows).reshape(-1, self.d), np.asarray(lower)

    def linearize(self, q, anchors, collisions=True):
        objective, constraints = Rows(self.nvar), Rows(self.nvar)
        lower = np.full(self.nvar, -getattr(self, "trust_region", 0.12))
        upper = -lower
        for t in range(self.n):
            offset = t * self.d
            self.backend._forward(q[t])
            self.provider.set_frame(t)
            ir, ie, _, _ = self.backend._interaction_system(self.interactions[t], self.grounds[t])
            objective.add([(offset, ir)], ie)
            points, jac = point_cloud_and_jacobian(
                self.model, self.data, self.backend.robot_points, KEYPOINT_NAMES, self.backend.dofs
            )
            jac = jac.reshape(16, 3, self.d)
            for s, label in enumerate(("left", "right")):
                # Installed X-Hand targets stay in world coordinates.
                wp = self.backend.robot_points[label + "_wrist"]
                jp, jr = point_jacobian(self.model, self.data, wp, self.backend.dofs)
                target = getattr(self.targets, label)[t]
                ep = target[:3, 3] - point_position(self.data, wp)
                er = Rotation.from_matrix(target[:3, :3] @ point_rotation(self.data, wp).T).as_rotvec()
                constraints.add([(offset, np.vstack([jp, 0.25 * jr]))], np.r_[ep, 0.25 * er])
                bid = self.foot_ids[s]
                jp = np.zeros((3, self.model.nv))
                jr = np.zeros_like(jp)
                mujoco.mj_jacBody(self.model, self.data, jp, jr, bid)
                jp, jr = jp[:, self.backend.dofs], jr[:, self.backend.dofs]
                pos = self.data.xpos[bid].copy()
                rotation = self.data.xmat[bid].reshape(3, 3)
                segment = self.gait.segment_ids[t, s]
                if segment >= 0:
                    target_pos = np.r_[anchors[segment, :2], G1_SOLE_RADIUS_M - G1_SOLE_LOCAL_POINTS[0, 2]]
                    target_rot = Rotation.from_euler("z", anchors[segment, 2]).as_matrix()
                    target_jac = np.zeros((6, 3))
                    target_jac[0, 0] = target_jac[1, 1] = -1
                    target_jac[5, 2] = -0.15
                    er = Rotation.from_matrix(target_rot @ rotation.T).as_rotvec()
                    constraints.add(
                        [(offset, np.vstack([jp, 0.15 * jr])), (self.anchor_start + 3 * segment, target_jac)],
                        np.r_[target_pos - pos, 0.15 * er],
                    )
                else:
                    # Explicit 3-D swing path and heading; independent of wrist
                    # midpoint translation of the morphology reference.
                    target_pos = self.gait.positions[t, s].copy()
                    blocks = [(offset, jp / 0.025)]
                    if (t, s) in self.swing_links:
                        first, last, u, a, b = self.swing_links[t, s]
                        for k, weight, source_frame in ((first, 1 - u, a), (last, u, b)):
                            target_pos[:2] += weight * (
                                anchors[k, :2] - self.gait.positions[source_frame, s, :2]
                            )
                            aj = np.zeros((3, 3))
                            aj[0, 0] = aj[1, 1] = -weight / 0.025
                            blocks.append((self.anchor_start + 3 * k, aj))
                    objective.add(blocks, (target_pos - pos) / 0.025)
                    target_rot = Rotation.from_euler("z", self.gait.yaw[t, s]).as_matrix()
                    er = Rotation.from_matrix(target_rot @ rotation.T).as_rotvec()
                    objective.add([(offset, jr / 0.30)], er / 0.30)
                soles, js = sole_points_and_jacobians(self.model, self.data, bid, self.backend.dofs)
                clearance = 0.0 if segment >= 0 else 0.8 * max(0.0, self.gait.positions[t, s, 2] - 0.035)
                constraints.add([(offset, js[:, 2])], G1_SOLE_RADIUS_M + clearance - soles[:, 2], np.inf)
                for first, last in ((label + "_hip", label + "_knee"), (label + "_knee", label + "_ankle")):
                    a, b = KEYPOINT_NAMES.index(first), KEYPOINT_NAMES.index(last)
                    vec = points[b] - points[a]
                    length = np.linalg.norm(vec)
                    direction = vec / length
                    target = self.human[t, b] - self.human[t, a]
                    target /= np.linalg.norm(target)
                    derivative = (np.eye(3) - np.outer(direction, direction)) / length @ (jac[b] - jac[a])
                    objective.add([(offset, derivative / 0.12)], (target - direction) / 0.12)
            # Torso inclination and pelvis height preserve the accepted Omni
            # solution while root XY/yaw remain optimization variables.
            delta = np.zeros(self.model.nv)
            mujoco.mj_differentiatePos(self.model, delta, 1, q[t], self.seed[t])
            weights = np.full(self.d, 0.35)
            weights[:3] = [0.2, 0.2, 2.0]
            objective.add([(offset, np.diag(weights))], weights * delta[self.backend.dofs])
            torso_target = self.human[t, 1] - self.human[t, 0]
            torso_target /= np.linalg.norm(torso_target)
            vec = points[1] - points[0]
            length = np.linalg.norm(vec)
            direction = vec / length
            derivative = (np.eye(3) - np.outer(direction, direction)) / length @ (jac[1] - jac[0])
            objective.add([(offset, derivative / 0.12)], (torso_target - direction) / 0.12)
            for j in self.backend.joints:
                k = self.local[j.dof_address]
                lower[offset + k] = max(lower[offset + k], j.lower - q[t, j.qpos_address])
                upper[offset + k] = min(upper[offset + k], j.upper - q[t, j.qpos_address])
            contacts = {label: bool(self.gait.contacts[t, s]) for s, label in enumerate(("left", "right"))}
            _, _, _, _, distances, derivatives, _ = self.backend._balance_state(
                contacts, foot_contact_mode="full"
            )
            if len(distances):
                constraints.add(
                    [(offset, derivatives)],
                    self.backend.config.minimum_com_support_margin_m - distances,
                    np.inf,
                )
            if collisions:
                rows, lo = self.scene_rows(q[t])
                if len(lo):
                    constraints.add([(offset, rows)], lo, np.inf)
                # Existing robot self-collision pairs remain part of the solve.
                for item in linearize_collisions(
                    self.model,
                    self.data,
                    self.backend.collision_pairs,
                    self.backend.dofs,
                    detection_distance=self.backend.config.collision_detection_distance_m,
                ):
                    constraints.add(
                        [(offset, item.jacobian[None])],
                        [self.backend.config.collision_margin_m - item.distance],
                        np.inf,
                    )
        # Per-contact anchors may move once for the whole interval, never per
        # frame. Their priors express source footholds, not a fixed root offset.
        for k in range(len(anchors)):
            objective.add(
                [(self.anchor_start + 3 * k, np.diag([12.0, 12.0, 3.0]))],
                np.array([12.0, 12.0, 3.0]) * (self.anchors_prior[k] - anchors[k]),
            )
        # Symmetric temporal objective; future frames influence each stance.
        differences = []
        for t in range(1, self.n):
            d = np.zeros(self.model.nv)
            mujoco.mj_differentiatePos(self.model, d, 1, q[t - 1], q[t])
            differences.append(d[self.backend.dofs])
            # Root motion is lightly regularized; legs retain source rhythm.
            w = np.full(self.d, 1.5)
            w[:6] = 2.0
            objective.add(
                [((t - 1) * self.d, -np.diag(w)), (t * self.d, np.diag(w))], -w * d[self.backend.dofs]
            )
        for t in range(1, self.n - 1):
            w = np.full(self.d, 6.0)
            w[:3] = 14.0
            objective.add(
                [
                    ((t - 1) * self.d, np.diag(w)),
                    (t * self.d, -2 * np.diag(w)),
                    ((t + 1) * self.d, np.diag(w)),
                ],
                -w * (differences[t] - differences[t - 1]),
            )
        return objective, constraints, lower, upper

    def solve(self, iterations=35, callback=None):
        q = getattr(self, "initial", self.seed).copy()
        anchors = self.anchors.copy()
        history = []
        started = time.monotonic()
        for iteration in range(iterations):
            stage = iteration + (20 if hasattr(self, "initial") else 0)
            self.trust_region = 0.12 if stage < 6 else 0.06 if stage < 15 else 0.025
            obj, con, lo, hi = self.linearize(q, anchors)
            J, C = obj.matrix(), con.matrix()
            r = np.array(obj.lower)
            cl, cu = np.array(con.lower), np.array(con.upper)
            # Elastic SQP exposes infeasibility instead of silently releasing a
            # foot. The final audit evaluates actual nonlinear residuals.
            penalty = 1e5 if stage < 6 else 1e6 if stage < 15 else 1e7
            P = sparse.block_diag(
                [J.T @ J + sparse.eye(self.nvar) * 0.05, sparse.eye(con.count) * penalty], format="csc"
            )
            g = np.r_[-J.T @ r, np.zeros(con.count)]
            A = sparse.vstack(
                [
                    sparse.hstack([C, sparse.eye(con.count)]),
                    sparse.hstack([sparse.eye(self.nvar), sparse.csc_matrix((self.nvar, con.count))]),
                ],
                format="csc",
            )
            qp = osqp.OSQP()
            qp.setup(
                P=sparse.triu(P, format="csc"),
                q=g,
                A=A,
                l=np.r_[cl, lo],
                u=np.r_[cu, hi],
                verbose=False,
                eps_abs=2e-5,
                eps_rel=2e-5,
                max_iter=15000,
                polishing=True,
            )
            solution = qp.solve(raise_error=False)
            if solution.x is None or solution.info.status_val not in (1, 2, 7):
                raise RuntimeError("Temporal SQP: " + solution.info.status)
            step = solution.x[: self.nvar]
            assert np.isfinite(step).all()
            for t in range(self.n):
                delta = np.zeros(self.model.nv)
                delta[self.backend.dofs] = step[t * self.d : (t + 1) * self.d]
                mujoco.mj_integratePos(self.model, q[t], delta, 1)
            anchors += step[self.anchor_start :].reshape(-1, 3)
            error = np.maximum(np.maximum(cl, 0), np.maximum(-cu, 0))
            row = {
                "iteration": iteration,
                "elapsed_s": time.monotonic() - started,
                "qp_status": solution.info.status,
                "qp_iterations": solution.info.iter,
                "prestep_constraint_max": float(error.max()),
                "max_step": float(abs(step).max()),
                "elastic_slack_max": float(abs(solution.x[self.nvar :]).max()),
                "penalty": penalty,
            }
            history.append(row)
            print(row, flush=True)
            if callback:
                callback(q, anchors, history)
            if iteration > 18 and abs(step).max() < 2e-5:
                break
        return q, anchors, history
