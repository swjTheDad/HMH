"""One source-driven sparse SQP for all tasks, with nonlinear step acceptance.

No task names, frame-specific corrections, old body trajectories, or visual
judgments enter this module. Model geometry and canonical trajectories do.
"""

import time
from dataclasses import asdict, dataclass

import mujoco
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

from human2robot.retarget.gait.optimizer import Rows, TemporalGaitOptimizer
from human2robot.retarget.omni.interaction import KEYPOINT_NAMES, HumanKeypointMap
from human2robot.retarget.omni.kinematics import (
    build_collision_pairs,
    point_cloud_and_jacobian,
    point_jacobian,
    point_position,
    point_rotation,
)

from .balance import add_support_constraints, support_violations_only
from .collision import CollisionLinearizationError, ConvexOracle, ConvexScenePolicy
from .evaluation import combine, combine_forward, executor
from .footsteps import anchor_error, anchor_prior_sigma, width_bounds, width_system
from .geometry import (
    difference_system,
    integrate,
    orientation_system,
    project_initial_joint_velocity,
    source_reference,
    world_difference_system,
)
from .joint_bounds import arm_bounds
from .qp import constraint_correction, elastic_problem, solve_qp
from .robot_geometry import joint_speed_limit, sole, sole_points_and_jacobians


@dataclass(frozen=True)
class Settings:
    balance_model: str = "variable_height_zmp"
    collision_backend: str = "fcl_convex_signed"
    qp_solver: str = "clarabel"
    second_order_corrections: int = 2
    evaluation_workers: int = 8
    iterations: int = 65
    exact_restoration_start: int = 35
    trust_initial: float = 0.10
    trust_minimum: float = 0.00001
    trust_maximum: float = 0.15
    reach_ratio: float = 0.95
    joint_velocity_limit: float = 25.0
    root_velocity_limit: float = 8.0
    root_angular_velocity_limit: float = 15.0
    root_angular_acceleration_limit: float = 20.0
    root_linear_acceleration_limit: float = 8.0
    leg_acceleration_limit: float = 60.0
    waist_acceleration_limit: float = 60.0
    wrist_position_tolerance: float = 0.0005
    wrist_axis_tolerance: float = 0.001
    stance_position_tolerance: float = 0.0002
    stance_axis_tolerance: float = 0.002
    collision_tolerance: float = 0.0001
    source_direction_sigma: float = 0.12
    body_heading_sigma: float = 0.25
    arm_direction_sigma: float = 0.40
    source_path_leg_fraction: float = 0.06
    source_height_leg_fraction: float = 0.15
    stance_path_leg_fraction: float = 0.08
    velocity_weight: float = 0.06
    acceleration_weight: float = 0.012
    restoration_penalty: float = 100.0
    refinement_penalty: float = 10000.0
    init_iterations: int = 12
    max_consecutive_rejects: int = 3
    min_step_stop: float = 1e-4
    rel_merit_stop: float = 1e-4


class ConstrainedTrajectory(TemporalGaitOptimizer):
    def __init__(self, backend, provider, raw, targets, settings=None):
        self.settings = settings or Settings()
        if hasattr(backend, "sole_geometry") and self.settings.balance_model == "static_com":
            raise ValueError("Morphology adapters require the shared dynamic support model")
        base_provider = getattr(provider, "base", provider)
        base_provider.policy = ConvexScenePolicy(base_provider.policy)
        h, normal, gait, pelvis, torso, initial, root = source_reference(backend, raw, targets)
        if np.any(~gait.contacts.any(1)):
            raise ValueError(
                "Observed unsupported flight needs a flight/contact-force model; "
                "this flat-ground support optimizer must not silently omit dynamics constraints"
            )
        initial = project_initial_joint_velocity(
            backend,
            initial,
            targets.fps,
            self.settings.joint_velocity_limit,
            root_linear_limit=self.settings.root_velocity_limit,
            root_angular_limit=self.settings.root_angular_velocity_limit,
        )
        super().__init__(backend, provider, h, normal, targets, initial, gait, targets.fps)
        self.com_start = self.nvar
        if self.settings.balance_model != "static_com":
            self.nvar += 3 * self.n
        self.initial = initial
        self.source_human = HumanKeypointMap().extract(raw)
        self.pelvis_targets, self.torso_targets, self.root_prior = pelvis, torso, root
        neutral = backend._robot_keypoints(backend.model.qpos0)
        leg_length = np.mean(
            [
                np.linalg.norm(neutral[10 + side] - neutral[8 + side])
                + np.linalg.norm(neutral[12 + side] - neutral[10 + side])
                for side in (0, 1)
            ]
        )
        self.path_sigma = leg_length * np.array(
            [
                self.settings.source_path_leg_fraction,
                self.settings.source_path_leg_fraction,
                self.settings.source_height_leg_fraction,
            ]
        )
        self.anchor_sigma = np.array(
            [
                leg_length * self.settings.stance_path_leg_fraction,
                leg_length * self.settings.stance_path_leg_fraction,
                0.35,
            ]
        )
        self.trust_region = self.settings.trust_initial
        # Include opposite lower-leg and foot geometry, rather than assuming
        # knee-to-knee distance alone prevents a crossed/shin-colliding stance.
        pairs = list(backend.config.self_collision_body_pairs)
        for left in ("hip_yaw_link", "knee_link", "ankle_roll_link"):
            for right in ("hip_yaw_link", "knee_link", "ankle_roll_link"):
                pairs.append(("left_" + left, "right_" + right))
        self.self_pairs, self.collision_warnings = build_collision_pairs(self.model, tuple(pairs))
        self.self_oracle = ConvexOracle(self.model, [(p.geom_a, p.geom_b) for p in self.self_pairs])
        self.last_constraints = {}
        self.pool = None
        low, high = arm_bounds(backend, backend.joints)
        self.natural_limits = {j.name: (lo, hi) for j, lo, hi in zip(backend.joints, low, high)}
        soles = [sole(backend, side) for side in ("left", "right")]
        sole_width = max(s.width for s in soles)
        self.width_targets, self.width_minimum = width_bounds(
            normal, sole_width, max(s.radii.max() for s in soles)
        )
        self.width_axes = normal[:, 8, :2] - normal[:, 9, :2]
        self.leg_columns = [
            self.local[j.dof_address]
            for j in backend.joints
            if any(part in j.name for part in ("hip_", "knee_", "ankle_"))
        ]
        self.waist_columns = [self.local[j.dof_address] for j in backend.joints if "waist_" in j.name]
        bounded = set(range(6)) | set(self.leg_columns) | set(self.waist_columns)
        body = {self.local[d] for d in backend.dofs if int(d) not in backend._arm_dofs}
        if bounded != body:
            raise ValueError(f"Incomplete body acceleration coverage: missing={body - bounded}")
        self._robot_masses = np.asarray(self.model.body_mass[self.backend.robot_bodies], dtype=np.float64)
        self._robot_total_mass = float(np.sum(self._robot_masses))
        if self._robot_total_mass <= 0.0:
            raise ValueError("Robot subtree has zero total mass")

    def settings_dict(self):
        return asdict(self.settings)

    def step_bounds(self, q):
        """Refresh only trust/joint bounds when reusing an identical linearization."""
        lower = np.full(self.nvar, -self.trust_region)
        upper = -lower
        lower[self.com_start :], upper[self.com_start :] = -np.inf, np.inf
        for joint in self.backend.joints:
            indices = np.arange(self.n) * self.d + self.local[joint.dof_address]
            low, high = self.natural_limits[joint.name]
            lower[indices] = np.maximum(lower[indices], low - q[:, joint.qpos_address])
            upper[indices] = np.minimum(upper[indices], high - q[:, joint.qpos_address])
        return lower, upper

    def distance_derivative(self, q, a, b, distance, witness, *, scene):
        """Witness derivative, with same-oracle differences at exact contact."""
        oracle = self.provider.policy.oracle if scene else self.self_oracle
        model = self.provider.policy.model if scene else self.model
        data = self.provider.policy.data if scene else self.data
        columns = [self.provider.dof_map[int(k)] for k in self.backend.dofs] if scene else self.backend.dofs
        direction = witness[:3] - witness[3:]
        norm = np.linalg.norm(direction)
        plane = next((g for g in (a, b) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE), None)
        if norm >= 1e-10 or plane is not None:
            normal = (
                data.geom_xmat[plane].reshape(3, 3)[:, 2] * (-1 if plane == a else 1)
                if plane is not None
                else np.sign(distance or 1) * direction / norm
            )
            ja, jb = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            mujoco.mj_jac(model, data, ja, None, witness[:3], int(model.geom_bodyid[a]))
            mujoco.mj_jac(model, data, jb, None, witness[3:], int(model.geom_bodyid[b]))
            return normal @ (ja[:, columns] - jb[:, columns])

        def update(test):
            if scene:
                data.qpos[:] = self.provider.compose(test)
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                oracle.update(data, (a, b))
            else:
                self.backend._forward(test)
                oracle.update(self.data, (a, b))

        derivative = np.zeros(self.d)
        for k, dof in enumerate(self.backend.dofs):
            distances = []
            for sign in (-1, 1):
                delta = np.zeros(self.model.nv)
                delta[dof] = sign * 1e-5
                test = q.copy()
                mujoco.mj_integratePos(self.model, test, delta, 1)
                update(test)
                distances.append(oracle.distance(a, b)[0])
            derivative[k] = (distances[1] - distances[0]) / 2e-5
        update(q)
        if np.linalg.norm(derivative) < 1e-10:
            ca, cb = data.geom_xpos[a].copy(), data.geom_xpos[b].copy()
            diff = ca - cb
            norm_c = float(np.linalg.norm(diff))
            if norm_c > 1e-9:
                normal = diff / norm_c
                ja, jb = np.zeros((3, model.nv)), np.zeros((3, model.nv))
                mujoco.mj_jac(model, data, ja, None, ca, int(model.geom_bodyid[a]))
                mujoco.mj_jac(model, data, jb, None, cb, int(model.geom_bodyid[b]))
                fallback = normal @ (ja[:, columns] - jb[:, columns])
                if np.linalg.norm(fallback) >= 1e-10:
                    return fallback
            raise CollisionLinearizationError(
                f"Unresolved collision derivative: frame={self.provider.frame}, "
                f"scene={scene}, geoms={a},{b}, distance={distance}, "
                f"bodies={model.body(int(model.geom_bodyid[a])).name},"
                f"{model.body(int(model.geom_bodyid[b])).name}"
            )
        return derivative

    def scene_rows(self, q):
        self.provider._update(q)
        rows, lower = [], []
        # Fixed-target pairs remain in the independent audit; they cannot be
        # changed by this solve and need not be queried for each SQP step.
        for item in self.provider.policy.samples(excluded_pairs=self.provider.invariant_pairs):
            rows.append(
                self.distance_derivative(
                    q, item["a"], item["b"], item["distance"], item["points"], scene=True
                )
            )
            lower.append(item["margin"] - item["distance"])
        model, data = self.provider.policy.model, self.provider.policy.data
        columns = [self.provider.dof_map[int(k)] for k in self.backend.dofs]
        for extension in getattr(self.provider, "extensions", []):
            extra_rows, extra_lower = extension.linearize(model, data, columns)
            rows.extend(extra_rows)
            lower.extend(extra_lower)
        return np.asarray(rows).reshape(-1, self.d), np.asarray(lower)

    def linearize(self, q, anchors, collisions=True, frame_indices=None):
        cfg = self.settings
        objective, constraints, hard = Rows(self.nvar), Rows(self.nvar), Rows(self.nvar)
        groups = {}

        def constraint(label, blocks, low, high=None, scale=1.0):
            low = np.atleast_1d(low).astype(float)
            high = low if high is None else np.broadcast_to(high, low.shape)
            start = constraints.count
            constraints.add(
                [(offset, np.asarray(block) / scale) for offset, block in blocks], low / scale, high / scale
            )
            groups.setdefault(label, []).extend(range(start, constraints.count))

        lower = np.full(self.nvar, -self.trust_region)
        upper = -lower
        lower[self.com_start :] = -np.inf
        upper[self.com_start :] = np.inf
        if frame_indices is None and self.pool is not None:
            combine(self, q, anchors, collisions, objective, constraints, hard, lower, upper, groups)
            frames = []
        else:
            frames = range(self.n) if frame_indices is None else frame_indices
        for t in frames:
            offset = t * self.d
            self.backend._forward(q[t])
            self.provider.set_frame(t)
            points, jac = point_cloud_and_jacobian(
                self.model, self.data, self.backend.robot_points, KEYPOINT_NAMES, self.backend.dofs
            )
            jac = jac.reshape(16, 3, self.d)
            for label, axis in (("body_step_width", None), ("source_step_width", self.width_axes[t])):
                width, derivative = width_system(
                    points[[8, 9, 12, 13]], jac[[8, 9, 12, 13]], reference_axis=axis
                )
                constraint(label, [(offset, derivative[None])], self.width_minimum[t] - width, np.inf, 0.02)
                objective.add([(offset, derivative[None] / 0.025)], [(self.width_targets[t] - width) / 0.025])
            for s, label in enumerate(("left", "right")):
                wrist = self.backend.robot_points[label + "_wrist"]
                jp, jr = point_jacobian(self.model, self.data, wrist, self.backend.dofs)
                target = getattr(self.targets, label)[t]
                ep = target[:3, 3] - point_position(self.data, wrist)
                ar, er = orientation_system(point_rotation(self.data, wrist), target[:3, :3], jr)
                constraint(
                    "wrist_position",
                    [(offset, jp)],
                    ep - cfg.wrist_position_tolerance,
                    ep + cfg.wrist_position_tolerance,
                    0.01,
                )
                constraint(
                    "wrist_rotation",
                    [(offset, ar)],
                    er - cfg.wrist_axis_tolerance,
                    er + cfg.wrist_axis_tolerance,
                    0.05,
                )
                reach, _, derivative = self.backend._arm_reach_state(label)
                constraint("reach", [(offset, derivative[None])], -np.inf, cfg.reach_ratio - reach, 0.02)
                bid = self.foot_ids[s]
                jp = np.zeros((3, self.model.nv))
                jr = np.zeros_like(jp)
                mujoco.mj_jacBody(self.model, self.data, jp, jr, bid)
                jp, jr = jp[:, self.backend.dofs], jr[:, self.backend.dofs]
                pos = self.data.xpos[bid].copy()
                rot = self.data.xmat[bid].reshape(3, 3)
                segment = self.gait.segment_ids[t, s]
                if segment >= 0:
                    target_pos = np.r_[anchors[segment, :2], sole(self.backend, label).ankle_height]
                    target_rot = Rotation.from_euler("z", anchors[segment, 2]).as_matrix()
                    aj = np.zeros((3, 3))
                    aj[0, 0] = aj[1, 1] = -1
                    blocks = [(offset, jp), (self.anchor_start + 3 * segment, aj)]
                    ep = target_pos - pos
                    constraint(
                        "stance_position",
                        blocks,
                        ep - cfg.stance_position_tolerance,
                        ep + cfg.stance_position_tolerance,
                        0.01,
                    )
                    ar, er = orientation_system(rot, target_rot, jr)
                    aj = np.zeros((6, 3))
                    aj[:3, 2] = -np.cross([0, 0, 1], target_rot[:, 0])
                    aj[3:, 2] = -np.cross([0, 0, 1], target_rot[:, 2])
                    constraint(
                        "stance_rotation",
                        [(offset, ar), (self.anchor_start + 3 * segment, aj)],
                        er - cfg.stance_axis_tolerance,
                        er + cfg.stance_axis_tolerance,
                        0.05,
                    )
                else:
                    target_pos = self.gait.positions[t, s].copy()
                    blocks = [(offset, jp / 0.025)]
                    if (t, s) in self.swing_links:
                        first, last, u, a, b = self.swing_links[t, s]
                        for k, weight, frame in ((first, 1 - u, a), (last, u, b)):
                            target_pos[:2] += weight * (anchors[k, :2] - self.gait.positions[frame, s, :2])
                            aj = np.zeros((3, 3))
                            aj[0, 0] = aj[1, 1] = -weight / 0.025
                            blocks.append((self.anchor_start + 3 * k, aj))
                    objective.add(blocks, (target_pos - pos) / 0.025)
                    target_rot = Rotation.from_euler("z", self.gait.yaw[t, s]).as_matrix()
                    ar, er = orientation_system(rot, target_rot, jr)
                    objective.add([(offset, ar / 0.25)], er / 0.25)
                soles, js = sole_points_and_jacobians(self.backend, label)
                constraint(
                    "floor", [(offset, js[:, 2])], sole(self.backend, label).radii - soles[:, 2], np.inf, 0.01
                )
                for first, last, sigma in (
                    (label + "_hip", label + "_knee", cfg.source_direction_sigma),
                    (label + "_knee", label + "_ankle", cfg.source_direction_sigma),
                    (label + "_shoulder", label + "_elbow", cfg.arm_direction_sigma),
                    (label + "_elbow", label + "_wrist", cfg.arm_direction_sigma),
                ):
                    a, b = KEYPOINT_NAMES.index(first), KEYPOINT_NAMES.index(last)
                    vec = points[b] - points[a]
                    length = np.linalg.norm(vec)
                    direction = vec / length
                    target_dir = self.human[t, b] - self.human[t, a]
                    target_dir /= np.linalg.norm(target_dir)
                    derivative = (np.eye(3) - np.outer(direction, direction)) @ (jac[b] - jac[a]) / length
                    objective.add([(offset, derivative / sigma)], (target_dir - direction) / sigma)
            for point, target in (
                (self.backend._pelvis_point, self.pelvis_targets[t]),
                (self.backend._chest_point, self.torso_targets[t]),
            ):
                _, jr = point_jacobian(self.model, self.data, point, self.backend.dofs)
                ar, er = orientation_system(point_rotation(self.data, point), target, jr)
                objective.add([(offset, ar / cfg.body_heading_sigma)], er / cfg.body_heading_sigma)
            # The pelvis follows the source path softly. Morphology and scene
            # constraints may shift it; no task-specific root offset is used.
            objective.add(
                [(offset, jac[0] / self.path_sigma[:, None])],
                (self.root_prior[t] - points[0]) / self.path_sigma,
            )
            # A weak robot-neutral regularizer prevents gratuitous arm branch changes.
            for joint in self.backend.joints:
                k = self.local[joint.dof_address]
                adr = joint.qpos_address
                lo, hi = self.natural_limits[joint.name]
                lower[offset + k] = max(lower[offset + k], lo - q[t, adr])
                upper[offset + k] = min(upper[offset + k], hi - q[t, adr])
                row = np.zeros((1, self.d))
                row[0, k] = 0.15
                objective.add([(offset, row)], [0.15 * (self.model.qpos0[adr] - q[t, adr])])
            if cfg.balance_model == "static_com":
                contacts = {s: bool(self.gait.contacts[t, i]) for i, s in enumerate(("left", "right"))}
                _, _, _, _, distances, derivatives, _ = self.backend._balance_state(
                    contacts, foot_contact_mode="full"
                )
                if len(distances):
                    constraint(
                        "balance",
                        [(offset, derivatives)],
                        self.backend.config.minimum_com_support_margin_m - distances,
                        np.inf,
                        0.02,
                    )
            if collisions:
                rows, lo = self.scene_rows(q[t])
                if len(lo):
                    constraint("scene", [(offset, rows)], lo - cfg.collision_tolerance, np.inf, 0.01)
                self.backend._forward(q[t])
                self.self_oracle.update(self.data)
                for pair in self.self_pairs:
                    distance, witness = self.self_oracle.distance(pair.geom_a, pair.geom_b)
                    if distance > 0.04:
                        continue
                    derivative = self.distance_derivative(
                        q[t], pair.geom_a, pair.geom_b, distance, witness, scene=False
                    )
                    constraint(
                        "self_collision",
                        [(offset, derivative[None])],
                        [self.backend.config.collision_margin_m - distance - cfg.collision_tolerance],
                        np.inf,
                        0.01,
                    )
        if frame_indices is not None:
            self.last_constraints = groups
            return objective, constraints, hard, lower, upper
        if cfg.balance_model in ("lip_zmp", "variable_height_zmp"):
            add_support_constraints(self, q, anchors, constraint, hard)
        elif cfg.balance_model != "static_com":
            raise ValueError("Unknown support model: " + cfg.balance_model)
        for k in range(len(anchors)):
            segment = self.gait.segments[k]
            sigma = anchor_prior_sigma(self.anchor_sigma, segment["end"] - segment["start"])
            objective.add(
                [(self.anchor_start + 3 * k, np.diag(1 / sigma))],
                anchor_error(self.anchors_prior[k], anchors[k]) / sigma,
            )
        differences = []
        difference_jacobians = []
        for t in range(1, self.n):
            delta, first, second = difference_system(self.model, self.backend.dofs, q[t - 1], q[t])
            world_delta, world_first, world_second = world_difference_system(
                self.model, self.backend.dofs, q[t - 1], q[t]
            )
            differences.append(world_delta)
            difference_jacobians.append((world_first, world_second))
            blocks = [((t - 1) * self.d, first), (t * self.d, second)]
            limits = np.full(self.d, cfg.joint_velocity_limit / self.fps)
            for joint in self.backend.joints:
                limits[self.local[joint.dof_address]] = (
                    joint_speed_limit(self.backend, joint.name, cfg.joint_velocity_limit) / self.fps
                )
            limits[:3] = cfg.root_velocity_limit / self.fps / np.sqrt(3)
            limits[3:6] = cfg.root_angular_velocity_limit / self.fps / np.sqrt(3)
            hard.add(blocks, -limits - delta, limits - delta)
            weight = cfg.velocity_weight * self.fps
            objective.add([(i, weight * a) for i, a in blocks], -weight * delta)
        for t in range(1, self.n - 1):
            weight = np.full(self.d, cfg.acceleration_weight * self.fps**2)
            weight[:3] *= 3
            # Arms follow high-frequency measured end-effector motion; the
            # lower body need not absorb that measurement noise.
            for k, dof in enumerate(self.backend.dofs):
                if int(dof) in self.backend._arm_dofs:
                    weight[k] *= 0.3
            diagonal = np.diag(weight)
            a, b = difference_jacobians[t - 1]
            c, d = difference_jacobians[t]
            acceleration_blocks = [
                ((t - 1) * self.d, -(self.fps**2) * a),
                (t * self.d, self.fps**2 * (c - b)),
                ((t + 1) * self.d, self.fps**2 * d),
            ]
            acceleration = self.fps**2 * (differences[t] - differences[t - 1])
            for label, columns, bound, scale in (
                (
                    "root_linear_acceleration",
                    [0, 1, 2],
                    cfg.root_linear_acceleration_limit / np.sqrt(3),
                    cfg.root_linear_acceleration_limit,
                ),
                (
                    "root_angular_acceleration",
                    [3, 4, 5],
                    cfg.root_angular_acceleration_limit / np.sqrt(3),
                    cfg.root_angular_acceleration_limit,
                ),
                (
                    "leg_acceleration",
                    self.leg_columns,
                    cfg.leg_acceleration_limit,
                    cfg.leg_acceleration_limit,
                ),
                (
                    "waist_acceleration",
                    self.waist_columns,
                    cfg.waist_acceleration_limit,
                    cfg.waist_acceleration_limit,
                ),
            ):
                if not columns:
                    continue
                constraint(
                    label,
                    [(offset, block[columns]) for offset, block in acceleration_blocks],
                    -bound - acceleration[columns],
                    bound - acceleration[columns],
                    scale,
                )
            objective.add(
                [
                    ((t - 1) * self.d, -diagonal @ a),
                    (t * self.d, diagonal @ (c - b)),
                    ((t + 1) * self.d, diagonal @ d),
                ],
                -weight * (differences[t] - differences[t - 1]),
            )
        self.last_constraints = groups
        return objective, constraints, hard, lower, upper

    def _evaluate_frames_forward(self, q, anchors, collisions, frames):
        """Lightweight forward-only residual & violation evaluation (zero mj_jac / zero Rows IPC)."""
        cfg = self.settings
        obj_sq = 0.0
        con_chunks = []
        centers = np.empty((len(frames), 3), dtype=np.float64)

        def add_con(low, high=None, scale=1.0):
            low_s = np.atleast_1d(low).astype(np.float64) / scale
            high_s = low_s if high is None else np.broadcast_to(high, low_s.shape).astype(np.float64) / scale
            con_chunks.append(np.maximum(np.maximum(low_s, 0.0), np.maximum(-high_s, 0.0)))

        for idx_f, t in enumerate(frames):
            self.backend._forward(q[t])
            self.provider.set_frame(t)
            centers[idx_f] = (
                np.sum(self._robot_masses[:, None] * np.asarray(self.data.xipos[self.backend.robot_bodies]), axis=0)
                / self._robot_total_mass
            )
            points = np.array(
                [point_position(self.data, self.backend.robot_points[name]) for name in KEYPOINT_NAMES],
                dtype=np.float64,
            )
            for axis in (None, self.width_axes[t]):
                width = width_system(points[[8, 9, 12, 13]], reference_axis=axis)
                add_con(self.width_minimum[t] - width, np.inf, 0.02)
                r_w = (self.width_targets[t] - width) / 0.025
                obj_sq += float(r_w * r_w)

            for s, label in enumerate(("left", "right")):
                wrist = self.backend.robot_points[label + "_wrist"]
                target = getattr(self.targets, label)[t]
                w_pos = point_position(self.data, wrist)
                w_rot = point_rotation(self.data, wrist)
                ep = target[:3, 3] - w_pos
                er = np.concatenate([target[:3, k] - w_rot[:, k] for k in (0, 2)])
                add_con(ep - cfg.wrist_position_tolerance, ep + cfg.wrist_position_tolerance, 0.01)
                add_con(er - cfg.wrist_axis_tolerance, er + cfg.wrist_axis_tolerance, 0.05)

                shoulder = self.backend.robot_points[label + "_shoulder"]
                w_reach_pt = getattr(self.backend, label + "_wrist")
                reach = (
                    float(np.linalg.norm(point_position(self.data, w_reach_pt) - point_position(self.data, shoulder)))
                    / self.backend._arm_path_lengths_m[label]
                )
                add_con(-np.inf, cfg.reach_ratio - reach, 0.02)

                bid = self.foot_ids[s]
                pos = self.data.xpos[bid].copy()
                rot = self.data.xmat[bid].reshape(3, 3)
                segment = self.gait.segment_ids[t, s]
                if segment >= 0:
                    target_pos = np.r_[anchors[segment, :2], sole(self.backend, label).ankle_height]
                    target_rot = Rotation.from_euler("z", anchors[segment, 2]).as_matrix()
                    ep_f = target_pos - pos
                    add_con(ep_f - cfg.stance_position_tolerance, ep_f + cfg.stance_position_tolerance, 0.01)
                    er_f = np.concatenate([target_rot[:, k] - rot[:, k] for k in (0, 2)])
                    add_con(er_f - cfg.stance_axis_tolerance, er_f + cfg.stance_axis_tolerance, 0.05)
                else:
                    target_pos = self.gait.positions[t, s].copy()
                    if (t, s) in self.swing_links:
                        first, last, u, a, b = self.swing_links[t, s]
                        for k, weight, frame in ((first, 1 - u, a), (last, u, b)):
                            target_pos[:2] += weight * (anchors[k, :2] - self.gait.positions[frame, s, :2])
                    r_fp = (target_pos - pos) / 0.025
                    obj_sq += float(r_fp @ r_fp)
                    target_rot = Rotation.from_euler("z", self.gait.yaw[t, s]).as_matrix()
                    er_f = np.concatenate([target_rot[:, k] - rot[:, k] for k in (0, 2)]) / 0.25
                    obj_sq += float(er_f @ er_f)

                soles_pts = pos + sole(self.backend, label).points @ rot.T
                add_con(sole(self.backend, label).radii - soles_pts[:, 2], np.inf, 0.01)

                for first, last, sigma in (
                    (label + "_hip", label + "_knee", cfg.source_direction_sigma),
                    (label + "_knee", label + "_ankle", cfg.source_direction_sigma),
                    (label + "_shoulder", label + "_elbow", cfg.arm_direction_sigma),
                    (label + "_elbow", label + "_wrist", cfg.arm_direction_sigma),
                ):
                    ia, ib = KEYPOINT_NAMES.index(first), KEYPOINT_NAMES.index(last)
                    vec = points[ib] - points[ia]
                    direction = vec / np.linalg.norm(vec)
                    target_dir = self.human[t, ib] - self.human[t, ia]
                    target_dir = target_dir / np.linalg.norm(target_dir)
                    r_dir = (target_dir - direction) / sigma
                    obj_sq += float(r_dir @ r_dir)

            for point, target in (
                (self.backend._pelvis_point, self.pelvis_targets[t]),
                (self.backend._chest_point, self.torso_targets[t]),
            ):
                p_rot = point_rotation(self.data, point)
                er_b = np.concatenate([target[:, k] - p_rot[:, k] for k in (0, 2)]) / cfg.body_heading_sigma
                obj_sq += float(er_b @ er_b)

            r_root = (self.root_prior[t] - points[0]) / self.path_sigma
            obj_sq += float(r_root @ r_root)

            for joint in self.backend.joints:
                adr = joint.qpos_address
                r_j = 0.15 * (self.model.qpos0[adr] - q[t, adr])
                obj_sq += float(r_j * r_j)

            if cfg.balance_model == "static_com":
                contacts = {s: bool(self.gait.contacts[t, i]) for i, s in enumerate(("left", "right"))}
                _, _, _, _, distances, _, _ = self.backend._balance_state(contacts, foot_contact_mode="full")
                if len(distances):
                    add_con(self.backend.config.minimum_com_support_margin_m - distances, np.inf, 0.02)

            if collisions:
                self.provider._update(q[t])
                lo_scene = [
                    item["margin"] - item["distance"]
                    for item in self.provider.policy.samples(excluded_pairs=self.provider.invariant_pairs)
                ]
                model_s, data_s = self.provider.policy.model, self.provider.policy.data
                columns_s = [self.provider.dof_map[int(k)] for k in self.backend.dofs]
                for extension in getattr(self.provider, "extensions", []):
                    _, extra_lower = extension.linearize(model_s, data_s, columns_s)
                    lo_scene.extend(extra_lower)
                if lo_scene:
                    add_con(np.asarray(lo_scene, dtype=np.float64) - cfg.collision_tolerance, np.inf, 0.01)

                self.self_oracle.update(self.data)
                for pair in self.self_pairs:
                    distance, _ = self.self_oracle.distance(pair.geom_a, pair.geom_b)
                    if distance <= 0.04:
                        add_con(
                            [self.backend.config.collision_margin_m - distance - cfg.collision_tolerance],
                            np.inf,
                            0.01,
                        )

        con_arr = np.concatenate(con_chunks) if con_chunks else np.empty(0, dtype=np.float64)
        return obj_sq, con_arr, centers

    def evaluate_forward(self, q, anchors, collisions=True):
        """Evaluate whole-clip (obj_sq, con_violations, hard_vel_max) with zero Jacobian work."""
        cfg = self.settings
        if self.pool is not None:
            obj_sq, con_frames, centers = combine_forward(self, q, anchors, collisions)
        else:
            obj_sq, con_frames, centers = self._evaluate_frames_forward(q, anchors, collisions, range(self.n))

        con_parts = [con_frames] if len(con_frames) else []
        if cfg.balance_model in ("lip_zmp", "variable_height_zmp"):
            con_sup = support_violations_only(self, centers, anchors)
            if len(con_sup):
                con_parts.append(con_sup)
        elif cfg.balance_model != "static_com":
            raise ValueError("Unknown support model: " + cfg.balance_model)

        for k in range(len(anchors)):
            segment = self.gait.segments[k]
            sigma = anchor_prior_sigma(self.anchor_sigma, segment["end"] - segment["start"])
            r_anc = anchor_error(self.anchors_prior[k], anchors[k]) / sigma
            obj_sq += float(r_anc @ r_anc)

        base_limits = np.full(self.d, cfg.joint_velocity_limit / self.fps, dtype=np.float64)
        for joint in self.backend.joints:
            base_limits[self.local[joint.dof_address]] = (
                joint_speed_limit(self.backend, joint.name, cfg.joint_velocity_limit) / self.fps
            )
        base_limits[:3] = cfg.root_velocity_limit / self.fps / np.sqrt(3)
        base_limits[3:6] = cfg.root_angular_velocity_limit / self.fps / np.sqrt(3)
        vel_weight = cfg.velocity_weight * self.fps

        differences = []
        hard_vel_max = 0.0
        delta_buf = np.zeros(self.model.nv, dtype=np.float64)
        for t in range(1, self.n):
            delta_buf.fill(0.0)
            mujoco.mj_differentiatePos(self.model, delta_buf, 1, q[t - 1], q[t])
            delta = delta_buf[self.backend.dofs].copy()
            v_hard = float(np.maximum(np.abs(delta) - base_limits, 0.0).max())
            if v_hard > hard_vel_max:
                hard_vel_max = v_hard
            r_vel = -vel_weight * delta
            obj_sq += float(r_vel @ r_vel)

            world_delta = delta.copy()
            rot_prev = Rotation.from_quat(q[t - 1, 3:7], scalar_first=True).as_matrix()
            world_delta[3:6] = rot_prev @ delta[3:6]
            differences.append(world_delta)

        acc_weight = np.full(self.d, cfg.acceleration_weight * self.fps**2, dtype=np.float64)
        acc_weight[:3] *= 3
        for k, dof in enumerate(self.backend.dofs):
            if int(dof) in self.backend._arm_dofs:
                acc_weight[k] *= 0.3

        acc_chunks = []
        for t in range(1, self.n - 1):
            diff_acc = differences[t] - differences[t - 1]
            acceleration = self.fps**2 * diff_acc
            for columns, bound, scale in (
                ([0, 1, 2], cfg.root_linear_acceleration_limit / np.sqrt(3), cfg.root_linear_acceleration_limit),
                ([3, 4, 5], cfg.root_angular_acceleration_limit / np.sqrt(3), cfg.root_angular_acceleration_limit),
                (self.leg_columns, cfg.leg_acceleration_limit, cfg.leg_acceleration_limit),
                (self.waist_columns, cfg.waist_acceleration_limit, cfg.waist_acceleration_limit),
            ):
                if not columns:
                    continue
                low_s = (-bound - acceleration[columns]) / scale
                high_s = (bound - acceleration[columns]) / scale
                acc_chunks.append(np.maximum(np.maximum(low_s, 0.0), np.maximum(-high_s, 0.0)))
            r_acc = -acc_weight * diff_acc
            obj_sq += float(r_acc @ r_acc)

        if acc_chunks:
            con_parts.append(np.concatenate(acc_chunks))
        all_con = np.concatenate(con_parts) if con_parts else np.empty(0, dtype=np.float64)
        return float(obj_sq), all_con, float(hard_vel_max)

    @staticmethod
    def residuals(rows):
        low, high = np.asarray(rows.lower), np.asarray(rows.upper)
        return np.maximum(np.maximum(low, 0), np.maximum(-high, 0))

    def solve(self, iterations=None, callback=None, state=None):
        if self.settings.evaluation_workers > 1:
            with executor(self, self.settings.evaluation_workers) as pool:
                self.pool = pool
                try:
                    return self._solve(iterations, callback, state)
                finally:
                    self.pool = None
        return self._solve(iterations, callback, state)

    def _solve(self, iterations=None, callback=None, state=None):
        cfg = self.settings
        total_iters = iterations or cfg.iterations
        milestones = (
            (14, 29, 44)
            if total_iters >= 45
            else (
                max(4, total_iters // 4),
                max(8, total_iters // 2),
                max(12, (3 * total_iters) // 4),
            )
        )
        if state is None:
            q, anchors, history = self.initial.copy(), self.anchors.copy(), []
        else:
            q, anchors, previous = state
            q, anchors, history = q.copy(), anchors.copy(), list(previous)
            np.testing.assert_equal(q.shape, self.initial.shape)
            np.testing.assert_equal(anchors.shape, self.anchors.shape)
        start = time.monotonic()
        penalty = cfg.restoration_penalty
        exact = cfg.exact_restoration_start == 0
        for milestone in milestones:
            if len(history) > milestone:
                penalty = min(cfg.refinement_penalty, penalty * 5)
        cached = None
        consecutive_rejects = 0
        for iteration in range(len(history), total_iters):
            reused = cached is not None
            if cached is None:
                obj, con, hard, lo, hi = self.linearize(q, anchors)
            else:
                obj, con, hard, self.last_constraints = cached
                lo, hi = self.step_bounds(q)
            cached = obj, con, hard, self.last_constraints
            J, C, H = obj.matrix(), con.matrix(), hard.matrix()
            rhs = np.asarray(obj.lower)
            cl, cu = np.asarray(con.lower), np.asarray(con.upper)
            error = self.residuals(con)
            group_errors = {key: float(error[ids].max()) for key, ids in self.last_constraints.items()}
            exact = (
                exact
                or iteration >= cfg.exact_restoration_start
                or (iteration >= 5 and max(group_errors.values(), default=0) < 0.05)
            )
            damping = sparse.diags(np.r_[np.full(self.com_start, 0.1), np.zeros(self.nvar - self.com_start)])
            problem = elastic_problem(
                J,
                rhs,
                C,
                cl,
                cu,
                H,
                hard.lower,
                hard.upper,
                lo,
                hi,
                damping,
                penalty,
                exact=exact,
            )
            solution = solve_qp(*problem)
            if solution.x is None or solution.info.status_val not in (1, 2, 7):
                raise RuntimeError("Trajectory QP: " + solution.info.status)
            step = solution.x[: self.nvar]
            assert np.isfinite(step).all()
            planned_max_step = float(abs(step[: self.com_start]).max())

            def merit_from_sq(obj_sq_val, violations):
                restoration = violations.sum() if exact else 0.5 * float(violations @ violations)
                return 0.5 * obj_sq_val + penalty * restoration

            before = merit_from_sq(float(rhs @ rhs), error)
            accepted = False
            trial_failures = []
            after = before
            used_corrections = 0
            actual_step_size = 0.0
            hard_vel_before = float(self.residuals(hard).max(initial=0))
            velocity_violation = hard_vel_before
            alpha = 0.0

            if planned_max_step >= cfg.min_step_stop or not (exact or iteration >= 5):
                for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
                    candidate = integrate(
                        self.model,
                        self.backend.dofs,
                        q,
                        alpha * step[: self.anchor_start].reshape(self.n, self.d),
                    )
                    next_anchors = anchors + alpha * step[self.anchor_start : self.com_start].reshape(-1, 3)
                    actual_step_size = float(alpha * planned_max_step)
                    corrections = cfg.second_order_corrections if exact and alpha == 1 else 0
                    for correction_index in range(corrections + 1):
                        joint_violation = max(
                            max(
                                0,
                                joint.lower - candidate[:, joint.qpos_address].min(),
                                candidate[:, joint.qpos_address].max() - joint.upper,
                            )
                            for joint in self.backend.joints
                        )
                        trial_obj_sq, trial_error, trial_vel_viol = self.evaluate_forward(
                            candidate, next_anchors
                        )
                        after = merit_from_sq(trial_obj_sq, trial_error)
                        velocity_violation = trial_vel_viol
                        nonlinear_allowance = max(1e-5, hard_vel_before) + 0.1 * actual_step_size**2
                        if (
                            after < before
                            and velocity_violation <= nonlinear_allowance
                            and joint_violation < 1e-4
                        ):
                            accepted = True
                            used_corrections = correction_index
                            q, anchors = candidate, next_anchors
                            cached = None
                            break
                        if correction_index == corrections:
                            break
                        try:
                            _, trial_con, trial_hard, trial_lo, trial_hi = self.linearize(
                                candidate, next_anchors
                            )
                        except CollisionLinearizationError as exc:
                            trial_failures.append({"alpha": alpha, "reason": str(exc)})
                            break
                        try:
                            correction = constraint_correction(
                                trial_con,
                                trial_hard,
                                trial_lo,
                                trial_hi,
                                self.com_start,
                                penalty,
                                max(1e-6, 0.5 * planned_max_step),
                            )
                        except RuntimeError as exc:
                            trial_failures.append(
                                {"alpha": alpha, "correction": correction_index, "reason": str(exc)}
                            )
                            break
                        candidate = integrate(
                            self.model,
                            self.backend.dofs,
                            candidate,
                            correction[: self.anchor_start].reshape(self.n, self.d),
                        )
                        next_anchors += correction[self.anchor_start : self.com_start].reshape(-1, 3)
                        actual_step_size += float(abs(correction[: self.com_start]).max())
                    if accepted:
                        break
            else:
                accepted = True
                actual_step_size = 0.0

            if accepted:
                consecutive_rejects = 0
                if actual_step_size > 0.0:
                    self.trust_region = min(
                        cfg.trust_maximum, self.trust_region * (1.15 if alpha == 1 else 0.8)
                    )
            else:
                consecutive_rejects += 1
                self.trust_region = max(cfg.trust_minimum, self.trust_region * 0.5)
            row = {
                "iteration": iteration,
                "elapsed_s": time.monotonic() - start,
                "qp_status": solution.info.status,
                "qp_iterations": solution.info.iter,
                "reused_linearization": reused,
                "accepted": accepted,
                "alpha": alpha if accepted else 0,
                "merit_before": float(before),
                "merit_after": float(after),
                "constraint_max": float(error.max(initial=0)),
                "groups": group_errors,
                "max_step": actual_step_size if accepted else 0.0,
                "second_order_corrections": used_corrections,
                "trust_region": self.trust_region,
                "penalty": penalty,
                "restoration": "exact_l1" if exact else "quadratic",
                "velocity_nonlinear_residual": float(velocity_violation),
                "rejected_geometry_trials": trial_failures,
            }
            history.append(row)
            print(row, flush=True)
            if callback:
                callback(q, anchors, history)
            if iteration in milestones:
                penalty = min(cfg.refinement_penalty, penalty * 5)
            max_grp = max(group_errors.values(), default=0.0)
            if accepted and row["max_step"] < cfg.min_step_stop and (exact or iteration >= 5):
                break
            if (
                exact
                and accepted
                and max_grp < 0.0015
                and (
                    row["max_step"] < 3e-4
                    or (before - after) <= cfg.rel_merit_stop * max(1.0, abs(before))
                )
            ):
                break
            if not accepted and (
                self.trust_region <= cfg.trust_minimum * 1.05
                or consecutive_rejects >= cfg.max_consecutive_rejects
            ):
                break
        return q, anchors, history
