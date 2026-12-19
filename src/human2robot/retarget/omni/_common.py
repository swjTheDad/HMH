"""Hierarchical OmniRetarget-style solver with exact dual-wrist constraints."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import mujoco
import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from .interaction import (
    KEYPOINT_NAMES,
    HumanKeypointMap,
    InteractionFrame,
    augment_near_ground_secondary_support,
    build_interaction_frame,
    complete_grounded_support_gaps,
    estimate_foot_contacts,
    estimate_morphology_scales,
    ground_anchor_grid,
    normalize_human_morphology,
    stable_support_anchor_mask,
)
from .kinematics import (
    G1_SOLE_HEEL_INDICES,
    G1_SOLE_LOCAL_POINTS,
    G1_SOLE_RADIUS_M,
    G1_SOLE_TOE_INDICES,
    JointCoordinate,
    body_id,
    build_collision_pairs,
    center_of_mass_and_jacobian,
    clamp_joint_limits,
    differentiate_selected,
    integrate_selected,
    joint_coordinates,
    linearize_collisions,
    point_cloud_and_jacobian,
    point_jacobian,
    point_position,
    point_rotation,
    point_transform,
    resolve_points,
    robot_body_ids,
    robot_dofs,
    sole_points_and_jacobians,
    support_margin,
)
from .mount import G1_XHAND_MOUNT_LOCAL_POSITION, G1_XHAND_MOUNT_LOCAL_ROTATION
from .types import (
    FootContactMode,
    FootContactSchedule,
    HardConstraintInfeasibleError,
    HardRetargetConfig,
    KinematicPoint,
    RetargetingResult,
    WristTargetTrajectory,
)


def default_g1_keypoints() -> dict[str, KinematicPoint]:
    """Semantic correspondence used by the G1 29-DoF model."""

    return {
        "pelvis": KinematicPoint("pelvis"),
        "chest": KinematicPoint("torso_link", (0.0, 0.0, 0.20)),
        "left_shoulder": KinematicPoint("left_shoulder_pitch_link"),
        "right_shoulder": KinematicPoint("right_shoulder_pitch_link"),
        "left_elbow": KinematicPoint("left_elbow_link"),
        "right_elbow": KinematicPoint("right_elbow_link"),
        "left_wrist": KinematicPoint(
            "left_wrist_yaw_link",
            tuple(G1_XHAND_MOUNT_LOCAL_POSITION["left"].tolist()),
            tuple(tuple(row) for row in G1_XHAND_MOUNT_LOCAL_ROTATION.tolist()),
        ),
        "right_wrist": KinematicPoint(
            "right_wrist_yaw_link",
            tuple(G1_XHAND_MOUNT_LOCAL_POSITION["right"].tolist()),
            tuple(tuple(row) for row in G1_XHAND_MOUNT_LOCAL_ROTATION.tolist()),
        ),
        "left_hip": KinematicPoint("left_hip_pitch_link"),
        "right_hip": KinematicPoint("right_hip_pitch_link"),
        "left_knee": KinematicPoint("left_knee_link"),
        "right_knee": KinematicPoint("right_knee_link"),
        "left_ankle": KinematicPoint("left_ankle_roll_link"),
        "right_ankle": KinematicPoint("right_ankle_roll_link"),
        "left_foot": KinematicPoint("left_ankle_roll_link", (0.12, 0.0, -0.03)),
        "right_foot": KinematicPoint("right_ankle_roll_link", (0.12, 0.0, -0.03)),
    }


@dataclass(frozen=True)
class _HardLinearization:
    particular: np.ndarray
    nullspace: np.ndarray
    wrist_rank: int
    foot_rank: int
    wrist_linear_residual: float
    foot_linear_residual: float


@dataclass(frozen=True)
class _ReducedSolve:
    increment: np.ndarray
    success: bool
    message: str
    inequality_violation: float
    trust_radius: float


@dataclass(frozen=True)
class _StepNormConstraint:
    """One true vector-norm bound on accumulated frame displacement."""

    local_indices: np.ndarray
    offset: np.ndarray
    limit: float
    label: str


@dataclass(frozen=True)
class _SupportFootAnchor:
    """Canonical flat-foot pose retained across one contact interval."""

    side: str
    interval_start_index: int
    interval_start_frame_id: int
    foot_position_world: np.ndarray
    sole_points_world: np.ndarray
    foot_rotation_world: np.ndarray
    locked: bool
    acquisition_weight: float = 0.0

    @property
    def toe_points_world(self) -> np.ndarray:
        return self.sole_points_world[G1_SOLE_TOE_INDICES]


@dataclass(frozen=True)
class _ObjectRelativeStanceTarget:
    """Robot root stance propagated by the interaction object's planar motion."""

    position_xy_world: np.ndarray
    yaw_world: float


def _rotation_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(target @ current.T).as_rotvec()


def _wrap_angle(value: float) -> float:
    """Wrap one angular residual to the shortest signed path."""

    return float((float(value) + np.pi) % (2.0 * np.pi) - np.pi)


def _cross_matrix(vector: np.ndarray) -> np.ndarray:
    """Return the matrix whose product with ``x`` is ``vector x x``."""

    x, y, z = np.asarray(vector, dtype=np.float64).reshape(3)
    return np.asarray(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=np.float64,
    )


def _support_polygon_with_jacobians(
    points_xy: np.ndarray,
    point_jacobians_xy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a CCW convex support polygon and matching point Jacobians."""

    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    jacobians = np.asarray(point_jacobians_xy, dtype=np.float64)
    if points.shape[0] != jacobians.shape[0]:
        raise ValueError("Support points and Jacobians have different lengths")
    if points.shape[0] == 0:
        return points, jacobians
    _, unique_indices = np.unique(points, axis=0, return_index=True)
    unique_indices = np.sort(unique_indices)
    points = points[unique_indices]
    jacobians = jacobians[unique_indices]
    if points.shape[0] >= 3:
        try:
            vertices = ConvexHull(points).vertices
            points = points[vertices]
            jacobians = jacobians[vertices]
        except QhullError:
            pass
    if points.shape[0] >= 3:
        signed_area = 0.5 * np.sum(
            points[:, 0] * np.roll(points[:, 1], -1) - np.roll(points[:, 0], -1) * points[:, 1]
        )
        if signed_area < 0.0:
            points = points[::-1]
            jacobians = jacobians[::-1]
    return points, jacobians


def _heading_yaw(rotation: np.ndarray) -> float:
    """Return ZYX yaw from a pelvis-local relative rotation."""

    matrix = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    return float(np.arctan2(matrix[1, 0], matrix[0, 0]))


def _heading_yaw_gradient(rotation: np.ndarray) -> np.ndarray:
    """Derivative of heading yaw for a left, pelvis-frame rotation increment."""

    forward = np.asarray(rotation, dtype=np.float64).reshape(3, 3)[:, 0]
    horizontal_squared = float(forward[0] ** 2 + forward[1] ** 2)
    if horizontal_squared <= 1.0e-8:
        # The heading itself is ill-conditioned near a vertical torso-forward
        # axis.  Retain the intuitive local-z approximation in that rare case.
        return np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    return np.asarray(
        [
            -forward[0] * forward[2] / horizontal_squared,
            -forward[1] * forward[2] / horizontal_squared,
            1.0,
        ],
        dtype=np.float64,
    )


def _pinv_particular_and_nullspace(
    matrix: np.ndarray,
    right_hand_side: np.ndarray,
    *,
    rcond: float,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    matrix = np.asarray(matrix, dtype=np.float64)
    right_hand_side = np.asarray(right_hand_side, dtype=np.float64).reshape(-1)
    if matrix.shape[0] == 0:
        return (
            np.zeros(matrix.shape[1], dtype=np.float64),
            np.eye(matrix.shape[1], dtype=np.float64),
            0,
            0.0,
        )
    u, singular_values, vt = np.linalg.svd(matrix, full_matrices=True)
    threshold = float(rcond) * (float(singular_values[0]) if singular_values.size else 1.0)
    rank = int(np.count_nonzero(singular_values > threshold))
    if rank:
        particular = vt[:rank].T @ ((u[:, :rank].T @ right_hand_side) / singular_values[:rank])
    else:
        particular = np.zeros(matrix.shape[1], dtype=np.float64)
    nullspace = vt[rank:].T.copy()
    residual = float(np.linalg.norm(matrix @ particular - right_hand_side, ord=np.inf))
    return particular, nullspace, rank, residual


def _torso_frame(points: np.ndarray) -> np.ndarray | None:
    index = {name: KEYPOINT_NAMES.index(name) for name in KEYPOINT_NAMES}
    left = points[index["left_shoulder"]]
    right = points[index["right_shoulder"]]
    up = points[index["chest"]] - points[index["pelvis"]]
    y_axis = left - right
    y_norm = float(np.linalg.norm(y_axis))
    up_norm = float(np.linalg.norm(up))
    if y_norm <= 1.0e-8 or up_norm <= 1.0e-8:
        return None
    y_axis /= y_norm
    up /= up_norm
    x_axis = np.cross(y_axis, up)
    x_norm = float(np.linalg.norm(x_axis))
    if x_norm <= 1.0e-8:
        return None
    x_axis /= x_norm
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= max(float(np.linalg.norm(z_axis)), 1.0e-12)
    return np.column_stack([x_axis, y_axis, z_axis])


def _heading_free_torso_up(
    points: np.ndarray,
    jacobians: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Torso unit direction in its horizontal shoulder frame, plus derivative.

    This measures global lean, including pelvis/root pitch, without tracking
    world heading or position. It remains well behaved at an upright torso.
    """
    ids = {
        name: KEYPOINT_NAMES.index(name) for name in ("pelvis", "chest", "left_shoulder", "right_shoulder")
    }
    v = points[ids["chest"]] - points[ids["pelvis"]]
    lateral = points[ids["left_shoulder"]] - points[ids["right_shoulder"]]
    length = float(np.linalg.norm(v))
    width = float(np.linalg.norm(lateral[:2]))
    if min(length, width) < 1.0e-8:
        return None
    up = v / length
    forward = np.array([lateral[1], -lateral[0], 0.0]) / width
    left = np.array([-forward[1], forward[0], 0.0])
    basis = np.stack([forward, left, [0.0, 0.0, 1.0]])
    value = basis @ up
    if jacobians is None:
        return value, None
    dv = jacobians[ids["chest"]] - jacobians[ids["pelvis"]]
    dl = jacobians[ids["left_shoulder"]] - jacobians[ids["right_shoulder"]]
    dup = (np.eye(3) - np.outer(up, up)) @ dv / length
    dyaw = (-lateral[1] * dl[0] + lateral[0] * dl[1]) / width**2
    derivative = basis @ dup
    derivative[0] += value[1] * dyaw
    derivative[1] -= value[0] * dyaw
    return value, derivative


def _pelvis_frame(points: np.ndarray) -> np.ndarray | None:
    index = {name: KEYPOINT_NAMES.index(name) for name in KEYPOINT_NAMES}
    left = points[index["left_hip"]]
    right = points[index["right_hip"]]
    up = points[index["chest"]] - points[index["pelvis"]]
    y_axis = left - right
    y_norm = float(np.linalg.norm(y_axis))
    up_norm = float(np.linalg.norm(up))
    if y_norm <= 1.0e-8 or up_norm <= 1.0e-8:
        return None
    y_axis /= y_norm
    up /= up_norm
    x_axis = np.cross(y_axis, up)
    x_norm = float(np.linalg.norm(x_axis))
    if x_norm <= 1.0e-8:
        return None
    x_axis /= x_norm
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= max(float(np.linalg.norm(z_axis)), 1.0e-12)
    return np.column_stack([x_axis, y_axis, z_axis])


def _source_ground_height(points: np.ndarray, contacts: dict[str, bool]) -> float:
    heights = [
        float(points[KEYPOINT_NAMES.index(f"{side}_foot"), 2]) for side in ("left", "right") if contacts[side]
    ]
    if not heights:
        heights = [
            float(points[KEYPOINT_NAMES.index("left_foot"), 2]),
            float(points[KEYPOINT_NAMES.index("right_foot"), 2]),
        ]
    return float(np.mean(heights))


def _contact_lookahead(mask: np.ndarray, horizon: int) -> np.ndarray:
    """Return a 0..1 soft landing phase before each hard contact onset."""

    values = np.asarray(mask, dtype=bool).reshape(-1)
    result = np.zeros(values.size, dtype=np.float64)
    horizon = max(int(horizon), 0)
    if horizon == 0:
        return result
    next_contact: int | None = None
    for frame in range(values.size - 1, -1, -1):
        if values[frame]:
            next_contact = frame
            continue
        if next_contact is None:
            continue
        distance = next_contact - frame
        if 1 <= distance <= horizon:
            result[frame] = float(horizon - distance + 1) / float(horizon)
    return result


def _support_anchor_lock_schedule(
    lock_allowed: np.ndarray,
    release_lookahead_frames: int,
) -> np.ndarray:
    """Release outgoing XY/yaw anchors shortly before stationary support ends.

    The independent contact-completion mask continues to ground the foot and
    include it in the support polygon.  Only the stale world-pose lock is
    removed, which gives the incoming foot a continuous acquisition interval
    instead of imposing an instantaneous two-anchor swap.
    """

    raw = np.asarray(lock_allowed, dtype=bool).reshape(-1)
    effective = raw.copy()
    horizon = max(int(release_lookahead_frames), 0)
    if horizon == 0:
        return effective
    for frame in range(raw.size):
        end = min(raw.size, frame + horizon + 1)
        if raw[frame] and np.any(~raw[frame + 1 : end]):
            effective[frame] = False
    return effective


def _support_transition_preview(
    left_contact: np.ndarray,
    right_contact: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preview the next nonempty support set after a support loss.

    A double-to-single transition must move COM over the future stance foot
    *before* the other foot lifts.  Likewise, a no-support detector gap should
    already prepare the next observed support.  Expanding support (single to
    double) needs no preview because it cannot reduce the support polygon.
    """

    left = np.asarray(left_contact, dtype=bool).reshape(-1)
    right = np.asarray(right_contact, dtype=bool).reshape(-1)
    if left.shape != right.shape:
        raise ValueError("Left/right support schedules have different lengths")
    preview_left = np.zeros_like(left)
    preview_right = np.zeros_like(right)
    scale = np.zeros(left.size, dtype=np.float64)
    horizon = max(int(horizon), 0)
    if horizon == 0:
        return preview_left, preview_right, scale
    for frame in range(left.size):
        current = (bool(left[frame]), bool(right[frame]))
        for distance in range(1, min(horizon, left.size - frame - 1) + 1):
            future = (
                bool(left[frame + distance]),
                bool(right[frame + distance]),
            )
            if not any(future):
                continue
            support_lost = any(
                current_side and not future_side for current_side, future_side in zip(current, future)
            )
            if any(current) and not support_lost:
                continue
            preview_left[frame], preview_right[frame] = future
            scale[frame] = float(horizon - distance + 1) / float(horizon)
            break
    return preview_left, preview_right, scale


def _linear_violation(values: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    below = np.maximum(np.asarray(lower) - np.asarray(values), 0.0)
    above = np.maximum(np.asarray(values) - np.asarray(upper), 0.0)
    return float(max(np.max(below, initial=0.0), np.max(above, initial=0.0)))


__all__ = [
    "dataclass",
    "replace",
    "Any",
    "mujoco",
    "np",
    "LinearConstraint",
    "minimize",
    "ConvexHull",
    "QhullError",
    "Rotation",
    "KEYPOINT_NAMES",
    "HumanKeypointMap",
    "InteractionFrame",
    "augment_near_ground_secondary_support",
    "build_interaction_frame",
    "complete_grounded_support_gaps",
    "estimate_foot_contacts",
    "estimate_morphology_scales",
    "ground_anchor_grid",
    "normalize_human_morphology",
    "stable_support_anchor_mask",
    "G1_SOLE_HEEL_INDICES",
    "G1_SOLE_LOCAL_POINTS",
    "G1_SOLE_RADIUS_M",
    "G1_SOLE_TOE_INDICES",
    "JointCoordinate",
    "body_id",
    "build_collision_pairs",
    "center_of_mass_and_jacobian",
    "clamp_joint_limits",
    "differentiate_selected",
    "integrate_selected",
    "joint_coordinates",
    "linearize_collisions",
    "point_cloud_and_jacobian",
    "point_jacobian",
    "point_position",
    "point_rotation",
    "point_transform",
    "resolve_points",
    "robot_body_ids",
    "robot_dofs",
    "sole_points_and_jacobians",
    "support_margin",
    "G1_XHAND_MOUNT_LOCAL_POSITION",
    "G1_XHAND_MOUNT_LOCAL_ROTATION",
    "FootContactMode",
    "FootContactSchedule",
    "HardConstraintInfeasibleError",
    "HardRetargetConfig",
    "KinematicPoint",
    "RetargetingResult",
    "WristTargetTrajectory",
]
