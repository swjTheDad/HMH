"""MuJoCo kinematics and linearized feasibility constraints."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .types import KinematicPoint

G1_SOLE_RADIUS_M = 0.005
G1_SOLE_LOCAL_POINTS = np.asarray(
    [
        [-0.05, 0.025, -0.03],
        [-0.05, -0.025, -0.03],
        [0.12, 0.03, -0.03],
        [0.12, -0.03, -0.03],
    ],
    dtype=np.float64,
)
G1_SOLE_HEEL_INDICES = np.asarray([0, 1], dtype=np.int64)
G1_SOLE_TOE_INDICES = np.asarray([2, 3], dtype=np.int64)


@dataclass(frozen=True)
class ResolvedPoint:
    name: str
    body_id: int
    local_position: np.ndarray
    local_rotation: np.ndarray


@dataclass(frozen=True)
class JointCoordinate:
    name: str
    joint_id: int
    dof_address: int
    qpos_address: int
    lower: float
    upper: float


@dataclass(frozen=True)
class CollisionPair:
    label: str
    geom_a: int
    geom_b: int


@dataclass(frozen=True)
class CollisionLinearization:
    label: str
    distance: float
    jacobian: np.ndarray


def body_id(model: mujoco.MjModel, name: str) -> int:
    result = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))
    if result < 0:
        raise ValueError(f"MuJoCo model does not contain body {name!r}")
    return result


def resolve_points(model: mujoco.MjModel, points: dict[str, KinematicPoint]) -> dict[str, ResolvedPoint]:
    resolved: dict[str, ResolvedPoint] = {}
    for name, point in points.items():
        local_rotation = np.asarray(point.local_rotation, dtype=np.float64)
        if local_rotation.shape != (3, 3):
            raise ValueError(
                f"Kinematic frame {name!r} has local rotation shape {local_rotation.shape}, expected (3, 3)"
            )
        resolved[name] = ResolvedPoint(
            name=name,
            body_id=body_id(model, point.body_name),
            local_position=np.asarray(point.local_position, dtype=np.float64),
            local_rotation=local_rotation,
        )
    return resolved


def point_position(data: mujoco.MjData, point: ResolvedPoint) -> np.ndarray:
    rotation = np.asarray(data.xmat[point.body_id], dtype=np.float64).reshape(3, 3)
    return np.asarray(data.xpos[point.body_id], dtype=np.float64) + rotation @ point.local_position


def point_rotation(data: mujoco.MjData, point: ResolvedPoint) -> np.ndarray:
    body_rotation = np.asarray(data.xmat[point.body_id], dtype=np.float64).reshape(3, 3)
    return body_rotation @ point.local_rotation


def point_transform(data: mujoco.MjData, point: ResolvedPoint) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = point_rotation(data, point)
    transform[:3, 3] = point_position(data, point)
    return transform


def point_jacobian(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    point: ResolvedPoint,
    dofs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    jacobian_position = np.zeros((3, model.nv), dtype=np.float64)
    jacobian_rotation = np.zeros((3, model.nv), dtype=np.float64)
    world = point_position(data, point)
    mujoco.mj_jac(
        model,
        data,
        jacobian_position,
        jacobian_rotation,
        world,
        int(point.body_id),
    )
    return jacobian_position[:, dofs], jacobian_rotation[:, dofs]


def point_cloud_and_jacobian(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    points: dict[str, ResolvedPoint],
    names: tuple[str, ...],
    dofs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    positions = np.zeros((len(names), 3), dtype=np.float64)
    jacobian = np.zeros((3 * len(names), dofs.size), dtype=np.float64)
    for index, name in enumerate(names):
        point = points[name]
        positions[index] = point_position(data, point)
        jacobian[3 * index : 3 * index + 3], _ = point_jacobian(model, data, point, dofs)
    return positions, jacobian


def robot_dofs(model: mujoco.MjModel, root_body_name: str = "pelvis") -> np.ndarray:
    """Return only DoFs belonging to the robot root subtree, excluding objects."""

    root = body_id(model, root_body_name)

    def is_descendant(candidate: int) -> bool:
        current = int(candidate)
        while current > 0 and current != root:
            current = int(model.body_parentid[current])
        return current == root

    selected: list[int] = []
    for joint in range(model.njnt):
        if not is_descendant(int(model.jnt_bodyid[joint])):
            continue
        address = int(model.jnt_dofadr[joint])
        joint_type = int(model.jnt_type[joint])
        if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
            selected.extend(range(address, address + 6))
        elif joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
            selected.extend(range(address, address + 3))
        else:
            selected.append(address)
    return np.asarray(sorted(set(selected)), dtype=np.int64)


def joint_coordinates(model: mujoco.MjModel, dofs: np.ndarray) -> list[JointCoordinate]:
    selected = {int(value) for value in np.asarray(dofs, dtype=np.int64)}
    result: list[JointCoordinate] = []
    for joint in range(model.njnt):
        if int(model.jnt_type[joint]) not in {
            int(mujoco.mjtJoint.mjJNT_HINGE),
            int(mujoco.mjtJoint.mjJNT_SLIDE),
        }:
            continue
        dof = int(model.jnt_dofadr[joint])
        if dof not in selected:
            continue
        if bool(model.jnt_limited[joint]):
            lower, upper = np.asarray(model.jnt_range[joint], dtype=np.float64)
        else:
            lower, upper = -np.inf, np.inf
        result.append(
            JointCoordinate(
                name=model.joint(joint).name,
                joint_id=joint,
                dof_address=dof,
                qpos_address=int(model.jnt_qposadr[joint]),
                lower=float(lower),
                upper=float(upper),
            )
        )
    return result


def integrate_selected(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    dofs: np.ndarray,
    increment: np.ndarray,
) -> np.ndarray:
    result = np.asarray(qpos, dtype=np.float64).copy()
    velocity = np.zeros(model.nv, dtype=np.float64)
    velocity[np.asarray(dofs, dtype=np.int64)] = np.asarray(increment, dtype=np.float64)
    mujoco.mj_integratePos(model, result, velocity, 1.0)
    normalize_quaternions(model, result)
    return result


def differentiate_selected(
    model: mujoco.MjModel,
    first: np.ndarray,
    second: np.ndarray,
    dofs: np.ndarray,
) -> np.ndarray:
    velocity = np.zeros(model.nv, dtype=np.float64)
    mujoco.mj_differentiatePos(model, velocity, 1.0, first, second)
    return velocity[np.asarray(dofs, dtype=np.int64)]


def normalize_quaternions(model: mujoco.MjModel, qpos: np.ndarray) -> None:
    for joint in range(model.njnt):
        joint_type = int(model.jnt_type[joint])
        qpos_address = int(model.jnt_qposadr[joint])
        if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
            quat_slice = slice(qpos_address + 3, qpos_address + 7)
        elif joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
            quat_slice = slice(qpos_address, qpos_address + 4)
        else:
            continue
        norm = float(np.linalg.norm(qpos[quat_slice]))
        if norm <= 1.0e-12:
            raise ValueError(f"Joint {model.joint(joint).name!r} has a zero quaternion")
        qpos[quat_slice] /= norm


def clamp_joint_limits(qpos: np.ndarray, coordinates: list[JointCoordinate]) -> None:
    for coordinate in coordinates:
        qpos[coordinate.qpos_address] = np.clip(
            qpos[coordinate.qpos_address],
            coordinate.lower,
            coordinate.upper,
        )


def sole_points_and_jacobians(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    foot_body_id: int,
    dofs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rotation = np.asarray(data.xmat[foot_body_id], dtype=np.float64).reshape(3, 3)
    position = np.asarray(data.xpos[foot_body_id], dtype=np.float64)
    points = position[None] + G1_SOLE_LOCAL_POINTS @ rotation.T
    jacobians = np.zeros((G1_SOLE_LOCAL_POINTS.shape[0], 3, dofs.size), dtype=np.float64)
    for index, world in enumerate(points):
        jacobian_position = np.zeros((3, model.nv), dtype=np.float64)
        jacobian_rotation = np.zeros((3, model.nv), dtype=np.float64)
        mujoco.mj_jac(
            model,
            data,
            jacobian_position,
            jacobian_rotation,
            world,
            int(foot_body_id),
        )
        jacobians[index] = jacobian_position[:, dofs]
    return points, jacobians


def _collision_geoms_for_body(model: mujoco.MjModel, target_body: int) -> list[int]:
    return [
        geom
        for geom in range(model.ngeom)
        if int(model.geom_bodyid[geom]) == int(target_body)
        and (int(model.geom_contype[geom]) != 0 or int(model.geom_conaffinity[geom]) != 0)
    ]


def build_collision_pairs(
    model: mujoco.MjModel,
    body_pairs: tuple[tuple[str, str], ...],
    *,
    robot_root_body: str = "pelvis",
) -> tuple[list[CollisionPair], list[str]]:
    pairs: list[CollisionPair] = []
    warnings: list[str] = []
    seen: set[tuple[int, int]] = set()
    for first_name, second_name in body_pairs:
        first_id = body_id(model, first_name)
        second_id = body_id(model, second_name)
        first_geoms = _collision_geoms_for_body(model, first_id)
        second_geoms = _collision_geoms_for_body(model, second_id)
        if not first_geoms or not second_geoms:
            warnings.append(f"No enabled collision geoms for {first_name}<->{second_name}")
        for geom_a in first_geoms:
            for geom_b in second_geoms:
                key = (min(geom_a, geom_b), max(geom_a, geom_b))
                if key in seen:
                    continue
                seen.add(key)
                pairs.append(
                    CollisionPair(
                        label=f"self:{first_name}<->{second_name}:{geom_a}:{geom_b}",
                        geom_a=geom_a,
                        geom_b=geom_b,
                    )
                )

    root = body_id(model, robot_root_body)

    def robot_descendant(candidate: int) -> bool:
        current = int(candidate)
        while current > 0 and current != root:
            current = int(model.body_parentid[current])
        return current == root

    environment_geoms = [
        geom
        for geom in range(model.ngeom)
        if not robot_descendant(int(model.geom_bodyid[geom]))
        and (int(model.geom_contype[geom]) != 0 or int(model.geom_conaffinity[geom]) != 0)
    ]
    robot_geoms = [
        geom
        for geom in range(model.ngeom)
        if robot_descendant(int(model.geom_bodyid[geom]))
        and (int(model.geom_contype[geom]) != 0 or int(model.geom_conaffinity[geom]) != 0)
    ]
    for robot_geom in robot_geoms:
        for environment_geom in environment_geoms:
            key = (min(robot_geom, environment_geom), max(robot_geom, environment_geom))
            if key in seen:
                continue
            seen.add(key)
            robot_name = model.body(int(model.geom_bodyid[robot_geom])).name
            environment_name = model.body(int(model.geom_bodyid[environment_geom])).name or "world"
            pairs.append(
                CollisionPair(
                    label=(f"environment:{robot_name}<->{environment_name}:{robot_geom}:{environment_geom}"),
                    geom_a=robot_geom,
                    geom_b=environment_geom,
                )
            )
    return pairs, warnings


def _point_world_jacobian(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body: int,
    world: np.ndarray,
    dofs: np.ndarray,
) -> np.ndarray:
    jacobian_position = np.zeros((3, model.nv), dtype=np.float64)
    jacobian_rotation = np.zeros((3, model.nv), dtype=np.float64)
    mujoco.mj_jac(
        model,
        data,
        jacobian_position,
        jacobian_rotation,
        np.asarray(world, dtype=np.float64),
        int(body),
    )
    return jacobian_position[:, dofs]


def linearize_collisions(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pairs: list[CollisionPair],
    dofs: np.ndarray,
    *,
    detection_distance: float,
) -> list[CollisionLinearization]:
    result: list[CollisionLinearization] = []
    from_to = np.zeros(6, dtype=np.float64)
    for pair in pairs:
        from_to.fill(0.0)
        distance = float(
            mujoco.mj_geomDistance(
                model,
                data,
                int(pair.geom_a),
                int(pair.geom_b),
                float(detection_distance),
                from_to,
            )
        )
        if distance >= float(detection_distance):
            continue
        first = from_to[:3].copy()
        second = from_to[3:].copy()
        vector = first - second
        norm = float(np.linalg.norm(vector))
        if norm > 1.0e-10:
            normal = np.sign(distance if distance != 0.0 else 1.0) * vector / norm
        else:
            geom_a_type = int(model.geom_type[pair.geom_a])
            geom_b_type = int(model.geom_type[pair.geom_b])
            if geom_b_type == int(mujoco.mjtGeom.mjGEOM_PLANE):
                normal = np.asarray(data.geom_xmat[pair.geom_b], dtype=np.float64).reshape(3, 3)[:, 2]
            elif geom_a_type == int(mujoco.mjtGeom.mjGEOM_PLANE):
                normal = -np.asarray(data.geom_xmat[pair.geom_a], dtype=np.float64).reshape(3, 3)[:, 2]
            else:
                normal = np.zeros(3, dtype=np.float64)
        body_a = int(model.geom_bodyid[pair.geom_a])
        body_b = int(model.geom_bodyid[pair.geom_b])
        jacobian_a = _point_world_jacobian(model, data, body_a, first, dofs)
        jacobian_b = _point_world_jacobian(model, data, body_b, second, dofs)
        result.append(
            CollisionLinearization(
                label=pair.label,
                distance=distance,
                jacobian=normal @ (jacobian_a - jacobian_b),
            )
        )
    return result


def robot_body_ids(model: mujoco.MjModel, root_body_name: str = "pelvis") -> np.ndarray:
    root = body_id(model, root_body_name)
    result = []
    for candidate in range(1, model.nbody):
        current = candidate
        while current > 0 and current != root:
            current = int(model.body_parentid[current])
        if current == root:
            result.append(candidate)
    return np.asarray(result, dtype=np.int64)


def center_of_mass_and_jacobian(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    bodies: np.ndarray,
    dofs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    masses = np.asarray(model.body_mass[bodies], dtype=np.float64)
    total_mass = float(np.sum(masses))
    if total_mass <= 0.0:
        raise ValueError("Robot subtree has zero total mass")
    center = np.sum(masses[:, None] * np.asarray(data.xipos[bodies], dtype=np.float64), axis=0) / total_mass
    jacobian = np.zeros((3, dofs.size), dtype=np.float64)
    for body, mass in zip(bodies.tolist(), masses.tolist()):
        jacobian_position = np.zeros((3, model.nv), dtype=np.float64)
        jacobian_rotation = np.zeros((3, model.nv), dtype=np.float64)
        mujoco.mj_jacBodyCom(
            model,
            data,
            jacobian_position,
            jacobian_rotation,
            int(body),
        )
        jacobian += float(mass) * jacobian_position[:, dofs] / total_mass
    return center, jacobian


def support_polygon(points_xy: np.ndarray) -> np.ndarray:
    points = np.unique(np.asarray(points_xy, dtype=np.float64).reshape(-1, 2), axis=0)
    if points.shape[0] < 3:
        return points
    try:
        hull = ConvexHull(points)
        return points[hull.vertices]
    except QhullError:
        return points


def support_halfspaces(polygon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return inward unit normals and points for a CCW support polygon."""

    polygon = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    if polygon.shape[0] < 3:
        return np.zeros((0, 2)), np.zeros((0, 2))
    signed_area = 0.5 * np.sum(
        polygon[:, 0] * np.roll(polygon[:, 1], -1) - np.roll(polygon[:, 0], -1) * polygon[:, 1]
    )
    if signed_area < 0.0:
        polygon = polygon[::-1]
    normals = []
    starts = []
    for index in range(polygon.shape[0]):
        start = polygon[index]
        end = polygon[(index + 1) % polygon.shape[0]]
        edge = end - start
        norm = float(np.linalg.norm(edge))
        if norm <= 1.0e-10:
            continue
        normals.append(np.asarray([-edge[1], edge[0]], dtype=np.float64) / norm)
        starts.append(start)
    return np.asarray(normals), np.asarray(starts)


def support_margin(point_xy: np.ndarray, polygon: np.ndarray) -> float:
    normals, starts = support_halfspaces(polygon)
    if normals.shape[0] == 0:
        return float("nan")
    distances = np.sum(normals * (np.asarray(point_xy, dtype=np.float64) - starts), axis=1)
    return float(np.min(distances))
