"""Flat-ground point-mass support; not a full robot dynamics certificate.

The default includes vertical acceleration and positive normal force. Its
division-free moment inequalities allow continuous body motion across support
changes. Angular-momentum rate and payload contact-force allocation are omitted.
Static COM and constant-height ZMP are retained only for explicit ablations.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from human2robot.retarget.omni._common import _support_polygon_with_jacobians
from human2robot.retarget.omni.kinematics import (
    G1_SOLE_LOCAL_POINTS,
    center_of_mass_and_jacobian,
)

from .robot_geometry import sole


def acceleration_stencil(frame, count, fps):
    middle = min(max(frame, 1), count - 2)
    return np.arange(middle - 1, middle + 2), np.array([1.0, -2.0, 1.0]) * fps**2


def support_geometry_tolerance(settings, margin, sole_points=G1_SOLE_LOCAL_POINTS):
    """Audit budget implied by the explicit stance position/axis tolerances.

    The support model uses ideal flat stance anchors. Actual sole vertices may
    differ within those specified tolerances; their support edge cannot be
    audited with a smaller, unrelated positional threshold.
    """
    extent = np.max(np.abs(sole_points), axis=0)
    rotation_extent = extent @ np.array([1.0, 2.0, 1.0]) + 2 * abs(margin)
    return (
        np.sqrt(2) * settings.stance_position_tolerance
        + np.sqrt(3) * settings.stance_axis_tolerance * rotation_extent
        + 0.0001
    )


def zmp_system(centers, jacobians, frame, fps, gravity=9.81):
    ids, weights = acceleration_stencil(frame, len(centers), fps)
    acceleration = weights @ centers[ids, :2]
    height = centers[frame, 2]
    point = centers[frame, :2] - height / gravity * acceleration
    derivatives = {int(i): -height / gravity * w * jacobians[i, :2] for i, w in zip(ids, weights)}
    derivatives.setdefault(frame, np.zeros_like(jacobians[frame, :2]))
    derivatives[frame] += jacobians[frame, :2] - np.outer(acceleration / gravity, jacobians[frame, 2])
    return point, derivatives


def anchor_polygon(anchors, segments, footprints=None):
    points, jacobians = [], []
    for side, segment in enumerate(segments):
        if segment < 0:
            continue
        rotation = Rotation.from_euler("z", anchors[segment, 2]).as_matrix()
        footprint = G1_SOLE_LOCAL_POINTS if footprints is None else footprints[side]
        local = (footprint @ rotation.T)[:, :2]
        world = local + anchors[segment, :2]
        jac = np.zeros((len(local), 2, 3 * len(anchors)))
        jac[:, 0, 3 * segment] = 1
        jac[:, 1, 3 * segment + 1] = 1
        jac[:, :, 3 * segment + 2] = np.column_stack([-local[:, 1], local[:, 0]])
        points.extend(world)
        jacobians.extend(jac)
    if not points:
        return np.zeros((0, 2)), np.zeros((0, 2, 3 * len(anchors)))
    return _support_polygon_with_jacobians(np.asarray(points), np.asarray(jacobians))


def polygon_system(point, polygon, jacobians):
    turn = np.array([[0.0, -1.0], [1.0, 0.0]])
    distances, normals, derivatives = [], [], []
    for i in range(len(polygon)):
        j = (i + 1) % len(polygon)
        edge = polygon[j] - polygon[i]
        length = np.linalg.norm(edge)
        if length < 1e-10:
            continue
        direction = edge / length
        normal = turn @ direction
        normal_jac = (
            turn @ (np.eye(2) - np.outer(direction, direction)) @ (jacobians[j] - jacobians[i]) / length
        )
        distances.append(normal @ (point - polygon[i]))
        normals.append(normal)
        derivatives.append((point - polygon[i]) @ normal_jac - normal @ jacobians[i])
    return np.asarray(distances), np.asarray(normals), np.asarray(derivatives)


def trajectory_centers(backend, q):
    centers, jacobians = [], []
    for pose in q:
        backend._forward(pose)
        center, jac = center_of_mass_and_jacobian(
            backend.model, backend.data, backend.robot_bodies, backend.dofs
        )
        centers.append(center)
        jacobians.append(jac)
    return np.asarray(centers), np.asarray(jacobians)


def trajectory_centers_only(backend, q):
    masses = np.asarray(backend.model.body_mass[backend.robot_bodies], dtype=np.float64)
    total_mass = float(np.sum(masses))
    if total_mass <= 0.0:
        raise ValueError("Robot subtree has zero total mass")
    centers = np.empty((len(q), 3), dtype=np.float64)
    for t, pose in enumerate(q):
        backend._forward(pose)
        centers[t] = np.sum(masses[:, None] * np.asarray(backend.data.xipos[backend.robot_bodies]), axis=0) / total_mass
    return centers


def _emit_support_constraints(opt, anchors, centers, jacobians, gravity, constraint):
    if opt.settings.balance_model == "variable_height_zmp":
        return add_variable_height_support(opt, anchors, centers, jacobians, gravity, constraint)
    for t in range(opt.n):
        point, derivatives = zmp_system(centers, jacobians, t, opt.fps, gravity)
        polygon, anchor_jac = anchor_polygon(
            anchors, opt.gait.segment_ids[t], [sole(opt.backend, s).support_points for s in ("left", "right")]
        )
        if len(polygon) < 3:
            continue
        distances, normals, rows = polygon_system(point, polygon, anchor_jac)
        blocks = [(opt.com_start + frame * 3, normals @ jac) for frame, jac in derivatives.items()]
        blocks.append((opt.anchor_start, rows))
        constraint(
            "dynamic_balance",
            blocks,
            opt.backend.config.minimum_com_support_margin_m - distances,
            np.inf,
            0.02,
        )
        ids, weights = acceleration_stencil(t, opt.n, opt.fps)
        acceleration = weights @ centers[ids, :2]
        floor = opt.provider.policy.model.geom("terrain").id
        friction = float(opt.provider.policy.model.geom_friction[floor, 0])
        limit = friction * gravity / np.sqrt(2)
        constraint(
            "horizontal_acceleration",
            [(opt.com_start + int(i) * 3, w * jacobians[i, :2]) for i, w in zip(ids, weights)],
            -limit - acceleration,
            limit - acceleration,
            gravity,
        )


def add_support_constraints(opt, q, anchors, constraint, hard):
    centers, jacobians = trajectory_centers(opt.backend, q)
    # Lift COM increments into three auxiliary variables per frame. Exact
    # linear linking preserves the SQP while keeping temporal dynamics sparse.
    for t, jac in enumerate(jacobians):
        hard.add([(t * opt.d, -jac), (opt.com_start + 3 * t, np.eye(3))], np.zeros(3))
    jacobians = np.tile(np.eye(3), (opt.n, 1, 1))
    gravity = -float(opt.model.opt.gravity[2])
    if gravity <= 0:
        raise ValueError("ZMP model requires downward gravity")
    return _emit_support_constraints(opt, anchors, centers, jacobians, gravity, constraint)


def support_violations_only(opt, centers, anchors):
    """Evaluate exact scaled dynamic support violations without CoM Jacobians."""
    gravity = -float(opt.model.opt.gravity[2])
    if gravity <= 0:
        raise ValueError("ZMP model requires downward gravity")
    dummy_jac = np.tile(np.eye(3), (opt.n, 1, 1))
    chunks = []

    def constraint(_label, _blocks, low, high=None, scale=1.0):
        low_s = np.atleast_1d(low).astype(np.float64) / scale
        high_s = low_s if high is None else np.broadcast_to(high, low_s.shape).astype(np.float64) / scale
        chunks.append(np.maximum(np.maximum(low_s, 0.0), np.maximum(-high_s, 0.0)))

    _emit_support_constraints(opt, anchors, centers, dummy_jac, gravity, constraint)
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)


def support_wrench_system(centers, jacobians, frame, fps, polygon, polygon_jac, margin, gravity=9.81):
    """Division-free point-mass moment balance, including vertical acceleration."""
    ids, weights = acceleration_stencil(frame, len(centers), fps)
    acceleration = weights @ centers[ids]
    force = gravity + acceleration[2]
    center = centers[frame]
    turn = np.array([[0.0, -1.0], [1.0, 0.0]])
    values, normal_rows, anchor_rows = [], [], []
    derivatives = {int(i): [] for i in {*ids, frame}}
    for i, start in enumerate(polygon):
        following = (i + 1) % len(polygon)
        edge = polygon[following] - start
        length = np.linalg.norm(edge)
        direction = edge / length
        normal = turn @ direction
        normal_jac = (
            turn
            @ (np.eye(2) - np.outer(direction, direction))
            @ (polygon_jac[following] - polygon_jac[i])
            / length
        )
        relative = center[:2] - start
        distance = normal @ relative - margin
        values.append(force * distance - center[2] * (normal @ acceleration[:2]))
        normal_rows.append(normal)
        for f in derivatives:
            row = np.zeros(jacobians.shape[-1])
            if f == frame:
                row += force * (normal @ jacobians[f, :2]) - (normal @ acceleration[:2]) * jacobians[f, 2]
            if f in ids:
                weight = weights[np.flatnonzero(ids == f)[0]]
                row += weight * (distance * jacobians[f, 2] - center[2] * (normal @ jacobians[f, :2]))
            derivatives[f].append(row)
        anchor_rows.append(
            (force * relative - center[2] * acceleration[:2]) @ normal_jac - force * normal @ polygon_jac[i]
        )
    return (
        np.asarray(values),
        {i: np.asarray(rows) for i, rows in derivatives.items()},
        np.asarray(anchor_rows),
        acceleration,
    )


def add_variable_height_support(opt, anchors, centers, jacobians, gravity, constraint):
    floor = opt.provider.policy.model.geom("terrain").id
    friction = float(opt.provider.policy.model.geom_friction[floor, 0]) / np.sqrt(2)
    for t in range(opt.n):
        polygon, anchor_jac = anchor_polygon(
            anchors, opt.gait.segment_ids[t], [sole(opt.backend, s).support_points for s in ("left", "right")]
        )
        if len(polygon) < 3:
            continue
        value, rows, anchor_rows, acceleration = support_wrench_system(
            centers,
            jacobians,
            t,
            opt.fps,
            polygon,
            anchor_jac,
            opt.backend.config.minimum_com_support_margin_m,
            gravity,
        )
        constraint(
            "dynamic_balance",
            [(opt.com_start + i * 3, row) for i, row in rows.items()] + [(opt.anchor_start, anchor_rows)],
            -value,
            np.inf,
            gravity * 0.02,
        )
        ids, weights = acceleration_stencil(t, opt.n, opt.fps)
        force = gravity + acceleration[2]
        constraint(
            "normal_force",
            [(opt.com_start + int(i) * 3, w * jacobians[i, 2:3]) for i, w in zip(ids, weights)],
            [0.1 * gravity - force],
            np.inf,
            gravity,
        )
        for sign in (-1, 1):
            value = sign * acceleration[:2] - friction * force
            constraint(
                "friction_acceleration",
                [
                    (opt.com_start + int(i) * 3, w * (sign * jacobians[i, :2] - friction * jacobians[i, 2:3]))
                    for i, w in zip(ids, weights)
                ],
                -np.inf * np.ones(2),
                -value,
                gravity,
            )
