"""Smooth orientation residuals and morphology-derived source references."""

import mujoco
import numpy as np
from scipy import sparse
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from human2robot.retarget.gait.reference import build_reference, smooth
from human2robot.retarget.omni._common import _pelvis_frame, _torso_frame
from human2robot.retarget.omni.interaction import (
    KEYPOINT_NAMES,
    HumanKeypointMap,
    estimate_morphology_scales,
    normalize_human_morphology,
)
from human2robot.retarget.omni.kinematics import (
    point_cloud_and_jacobian,
    point_jacobian,
    point_position,
    point_rotation,
)

from .contact_evidence import grounded_evidence
from .qp import solve_qp
from .robot_geometry import joint_speed_limit, sole, sole_points_and_jacobians
from .support_timeline import from_source_evidence


def skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def orientation_system(current, target, angular_jacobian):
    """Two orthonormal axes determine SO(3), without a principal-log branch cut."""
    jac = np.vstack([-skew(current[:, k]) @ angular_jacobian for k in (0, 2)])
    error = np.concatenate([target[:, k] - current[:, k] for k in (0, 2)])
    return jac, error


def source_reference(backend, raw, targets):
    human = HumanKeypointMap().extract(raw)
    h = smooth(human, targets.fps)
    scales = estimate_morphology_scales(h, backend._robot_keypoints(backend.model.qpos0))
    normal = normalize_human_morphology(
        h, scales, targets.left[:, :3, 3], targets.right[:, :3, 3], align_to_wrist_midpoint=False
    )
    gait = (
        from_source_evidence(backend, targets.fps, len(human))
        if hasattr(backend, "source_support_evidence")
        else grounded_evidence(build_reference(human, normal, targets.fps, normal[:, [12, 13]]), targets.fps)
    )
    for s, side in enumerate(("left", "right")):
        gait.positions[:, s, 2] += sole(backend, side).ankle_height - 0.035
    pelvis_frames = np.stack([_pelvis_frame(frame) for frame in h])
    # Hip locations identify yaw, but not pelvis pitch. Chest inclination is
    # a torso observation and must not rotate the entire leg chain at startup.
    yaw = np.unwrap(np.arctan2(pelvis_frames[:, 1, 0], pelvis_frames[:, 0, 0]))
    pelvis = Rotation.from_euler("z", yaw[:, None]).as_matrix()
    torso = np.stack([_torso_frame(frame) for frame in h])
    q = np.tile(backend.model.qpos0, (len(h), 1))
    # Human pelvis heading, never a hand-line-derived heading. The robot's
    # static kinematics determine the floor-relative initial root height.
    q[:, 3:7] = Rotation.from_matrix(pelvis).as_quat(scalar_first=True)
    q[:, :2] = h[:, 0, :2]
    ankle_height = max(sole(backend, side).ankle_height for side in ("left", "right"))
    root_height = normal[:, 0, 2] - normal[:, [12, 13], 2].min(axis=1) + ankle_height
    root_height -= backend._pelvis_point.local_position[2]
    q[:, 2] = root_height
    # Straight default knees are singular. A common morphology prior starts
    # them at the source flexion, without taking any old robot trajectory.
    for s, label in enumerate(("left", "right")):
        thigh = h[:, 10 + s] - h[:, 8 + s]
        shin = h[:, 12 + s] - h[:, 10 + s]
        cosine = np.sum(thigh * shin, axis=1) / np.linalg.norm(thigh, axis=1) / np.linalg.norm(shin, axis=1)
        bend = np.arccos(np.clip(cosine, -1, 1))
        joint = backend.model.joint(label + "_knee_joint")
        q[:, joint.qposadr[0]] = np.clip(bend, *backend.model.jnt_range[joint.id])
    for joint in backend.joints:
        q[:, joint.qpos_address] = np.clip(q[:, joint.qpos_address], joint.lower, joint.upper)
    q = fit_source_limbs(backend, h, targets, gait, q)
    root_prior = q[:, :3] + np.einsum(
        "tij,j->ti",
        Rotation.from_quat(q[:, 3:7], scalar_first=True).as_matrix(),
        np.asarray(backend._pelvis_point.local_position),
    )
    return h, normal, gait, pelvis, torso, q, root_prior


def fit_source_limbs(backend, human, targets, gait, trajectory):
    """Canonical human-direction leg IK, then arm IK, before coupled SQP.

    These are numerical initializers with robot joint limits. Whole-sequence
    constraints and the independent audit decide the final result.
    """
    model = backend.model
    arm_candidates = {side: [] for side in ("left", "right")}
    arm_costs = {side: [] for side in arm_candidates}
    for frame, q in enumerate(trajectory):
        for side_index, side in enumerate(("left", "right")):
            joints = [
                j
                for j in backend.joints
                if j.name.startswith(side + "_") and any(k in j.name for k in ("hip_", "knee_", "ankle_"))
            ]
            addresses = [j.qpos_address for j in joints]
            columns = [backend._dof_to_local[j.dof_address] for j in joints]
            low = np.array([max(j.lower, 0) if "knee" in j.name else j.lower for j in joints])
            high = np.array([j.upper for j in joints])
            nominal = trajectory[frame - 1, addresses] if frame else q[addresses]
            cache = {}

            def leg_system(x):
                if "x" in cache and np.array_equal(cache["x"], x):
                    return cache["r"], cache["j"]
                q[addresses] = x
                backend._forward(q)
                points, jac = point_cloud_and_jacobian(
                    model, backend.data, backend.robot_points, KEYPOINT_NAMES, backend.dofs
                )
                jac = jac.reshape(16, 3, len(backend.dofs))[:, :, columns]
                residuals, rows = [], []
                for a, b in ((8 + side_index, 10 + side_index), (10 + side_index, 12 + side_index)):
                    v = points[b] - points[a]
                    length = np.linalg.norm(v)
                    direction = v / length
                    target = human[frame, b] - human[frame, a]
                    target /= np.linalg.norm(target)
                    residuals.append((direction - target) / 0.12)
                    rows.append(
                        (np.eye(3) - np.outer(direction, direction)) @ (jac[b] - jac[a]) / length / 0.12
                    )
                bid = backend.foot_body_ids[side]
                jr = np.zeros((3, model.nv))
                mujoco.mj_jacBody(model, backend.data, None, jr, bid)
                rotation = backend.data.xmat[bid].reshape(3, 3)
                target = Rotation.from_euler("z", gait.yaw[frame, side_index]).as_matrix()
                j, e = orientation_system(rotation, target, jr[:, [p.dof_address for p in joints]])
                residuals.extend([-e / 0.15, 0.1 * (x - nominal)])
                rows.extend([j / 0.15, np.eye(len(x)) * 0.1])
                cache.update(x=x.copy(), r=np.concatenate(residuals), j=np.vstack(rows))
                return cache["r"], cache["j"]

            result = least_squares(
                lambda x: leg_system(x)[0],
                np.clip(nominal, low + 1e-7, high - 1e-7),
                jac=lambda x: leg_system(x)[1],
                bounds=(low, high),
                max_nfev=35,
                ftol=1e-6,
                gtol=1e-6,
                xtol=1e-6,
            )
            q[addresses] = result.x
        backend._forward(q)
        clearances = []
        for side in ("left", "right"):
            points, _ = sole_points_and_jacobians(backend, side)
            clearances.extend(points[:, 2] - sole(backend, side).radii)
        q[2] -= min(clearances)
        for side_index, side in enumerate(("left", "right")):
            joints = list(backend._arm_joints_by_side[side])
            addresses = [j.qpos_address for j in joints]
            columns = [backend._dof_to_local[j.dof_address] for j in joints]
            low, high = np.array([j.lower for j in joints]), np.array([j.upper for j in joints])
            nominal = trajectory[frame - 1, addresses].copy() if frame else q[addresses].copy()
            target = getattr(targets, side)[frame]
            point = getattr(backend, side + "_wrist")
            cache = {}

            def arm_system(x):
                if "x" in cache and np.array_equal(cache["x"], x):
                    return cache["r"], cache["j"]
                q[addresses] = x
                backend._forward(q)
                jp, jr = point_jacobian(model, backend.data, point, backend.dofs)
                ar, er = orientation_system(
                    point_rotation(backend.data, point), target[:3, :3], jr[:, columns]
                )
                points, jac = point_cloud_and_jacobian(
                    model, backend.data, backend.robot_points, KEYPOINT_NAMES, backend.dofs
                )
                jac = jac.reshape(16, 3, len(backend.dofs))[:, :, columns]
                residuals = [(point_position(backend.data, point) - target[:3, 3]) / 0.02, -er / 0.1]
                rows = [jp[:, columns] / 0.02, ar / 0.1]
                for a, b in ((2 + side_index, 4 + side_index), (4 + side_index, 6 + side_index)):
                    v = points[b] - points[a]
                    length = np.linalg.norm(v)
                    direction = v / length
                    human_direction = human[frame, b] - human[frame, a]
                    human_direction /= np.linalg.norm(human_direction)
                    residuals.append((direction - human_direction) / 0.4)
                    rows.append(
                        (np.eye(3) - np.outer(direction, direction)) @ (jac[b] - jac[a]) / length / 0.4
                    )
                residuals.append(0.15 * (x - model.qpos0[addresses]))
                rows.append(np.eye(len(x)) * 0.15)
                cache.update(
                    x=x.copy(),
                    r=np.concatenate(residuals),
                    j=np.vstack(rows),
                )
                return cache["r"], cache["j"]

            candidates, costs = [], []
            for seed in (nominal, model.qpos0[addresses]):
                result = least_squares(
                    lambda x: arm_system(x)[0],
                    np.clip(seed, low + 1e-7, high - 1e-7),
                    jac=lambda x: arm_system(x)[1],
                    bounds=(low, high),
                    max_nfev=45,
                    ftol=1e-6,
                    gtol=1e-6,
                    xtol=1e-6,
                )
                candidates.append(result.x)
                costs.append(2 * result.cost)
            arm_candidates[side].append(candidates)
            arm_costs[side].append(costs)
            q[addresses] = candidates[int(np.argmin(costs))]
        if frame % 48 == 0:
            print("Source limb initialization", frame + 1, "/", len(trajectory), flush=True)
    for side in arm_candidates:
        values = np.asarray(arm_candidates[side])
        selected = select_continuous_branches(values, np.asarray(arm_costs[side]), 0.06 * targets.fps)
        addresses = [j.qpos_address for j in backend._arm_joints_by_side[side]]
        trajectory[:, addresses] = selected
    return trajectory


def select_continuous_branches(candidates, unary, velocity_weight):
    """Whole-sequence discrete branch selection before continuous optimization."""
    costs = unary.copy()
    back = np.zeros(costs.shape, int)
    for t in range(1, len(costs)):
        delta = candidates[t, :, None] - candidates[t - 1, None, :]
        transitions = velocity_weight**2 * np.sum(delta**2, axis=-1) + costs[t - 1][None, :]
        back[t] = np.argmin(transitions, axis=1)
        costs[t] += transitions[np.arange(len(costs[t])), back[t]]
    selected = np.zeros(len(costs), int)
    selected[-1] = np.argmin(costs[-1])
    for t in range(len(costs) - 1, 0, -1):
        selected[t - 1] = back[t, selected[t]]
    return candidates[np.arange(len(costs)), selected]


def integrate(model, dofs, q, step):
    result = q.copy()
    for t in range(len(q)):
        delta = np.zeros(model.nv)
        delta[dofs] = step[t]
        mujoco.mj_integratePos(model, result[t], delta, 1)
    return result


def project_initial_joint_velocity(
    backend, q, fps, limit, *, root_linear_limit=None, root_angular_limit=None
):
    """Closest whole-sequence hinge seed inside mechanical and speed bounds.

    Per-frame IK can change branches. Local trust regions cannot repair a
    multi-radian discontinuity in one step, so initialization has its own
    convex projection. Already feasible sequences are preserved exactly.

    Optional free-root translation uses the same convex projection; rotation
    clips adjacent body-local SO(3) increments to the actual hard velocity box.
    These operations only initialize the solve, never edit source targets.
    """
    result = q.copy()
    n = len(q)
    difference = sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n))
    identity = sparse.eye(n, format="csc")
    matrix = sparse.vstack([identity, difference], format="csc")
    for joint in backend.joints:
        source = q[:, joint.qpos_address]
        joint_limit = joint_speed_limit(backend, joint.name, limit)
        if np.max(np.abs(np.diff(source))) * fps <= joint_limit:
            continue
        bound = joint_limit / fps
        projection = solve_qp(
            identity,
            -source,
            matrix,
            np.r_[np.full(n, joint.lower), np.full(n - 1, -bound)],
            np.r_[np.full(n, joint.upper), np.full(n - 1, bound)],
        )
        result[:, joint.qpos_address] = projection.x
        print(
            "Initial velocity projection",
            joint.name,
            "max change",
            float(np.max(np.abs(projection.x - source))),
            flush=True,
        )
    if root_linear_limit is not None:
        bound = root_linear_limit / fps / np.sqrt(3)
        for k in range(3):
            source = result[:, k].copy()
            if np.max(np.abs(np.diff(source))) <= bound:
                continue
            result[:, k] = solve_qp(
                identity, -source, difference, np.full(n - 1, -bound), np.full(n - 1, bound)
            ).x
            print(
                "Initial root translation projection",
                k,
                "max change",
                float(abs(result[:, k] - source).max()),
                flush=True,
            )
    if root_angular_limit is not None:
        bound = root_angular_limit / fps / np.sqrt(3)
        changed = 0
        for t in range(1, n):
            previous = Rotation.from_quat(result[t - 1, 3:7], scalar_first=True)
            current = Rotation.from_quat(result[t, 3:7], scalar_first=True)
            delta = (previous.inv() * current).as_rotvec()
            maximum = float(abs(delta).max())
            if maximum > bound:
                # Same body-local angular increment used by MuJoCo and the
                # hard velocity rows. The whole-clip solve restores contacts
                # and optimizes this seed; no reference target is changed.
                result[t, 3:7] = (previous * Rotation.from_rotvec(delta * (bound / maximum))).as_quat(
                    scalar_first=True
                )
                changed += 1
        if changed:
            print("Initial root rotation projection", changed, "frames", flush=True)
    return result


def rotation_log_jacobians(vector):
    """Derivatives of Log(Exp(-a) Exp(vector) Exp(b)) at a=b=0."""
    angle = np.linalg.norm(vector)
    cross = skew(vector)
    coefficient = (
        1 / 12 + angle**2 / 720 if angle < 1e-4 else (1 - 0.5 * angle / np.tan(0.5 * angle)) / angle**2
    )
    common = np.eye(3) + coefficient * (cross @ cross)
    return -(common - 0.5 * cross), common + 0.5 * cross


def difference_system(model, dofs, previous, current):
    delta = np.zeros(model.nv)
    mujoco.mj_differentiatePos(model, delta, 1, previous, current)
    delta = delta[dofs]
    first, second = -np.eye(len(dofs)), np.eye(len(dofs))
    # The adapter's free joint is first. Hinge differences are already exact;
    # root rotations require Lie-group derivatives, not +/- identity.
    first[3:6, 3:6], second[3:6, 3:6] = rotation_log_jacobians(delta[3:6])
    return delta, first, second


def world_difference_system(model, dofs, previous, current):
    """Express adjacent root angular increments in a common world frame.

    MuJoCo's free-joint rotation increment uses the previous body's frame.
    Acceleration must compare angular velocities in the same coordinates.
    """
    delta, first, second = difference_system(model, dofs, previous, current)
    rotation = Rotation.from_quat(previous[3:7], scalar_first=True).as_matrix()
    angular = delta[3:6].copy()
    delta[3:6] = rotation @ angular
    first[3:6] = rotation @ first[3:6]
    first[3:6, 3:6] -= rotation @ skew(angular)
    second[3:6] = rotation @ second[3:6]
    return delta, first, second
