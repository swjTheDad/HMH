"""Typed contracts for the independent hard-end-effector retargeter."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np


class FootContactMode(StrEnum):
    """Explicit support state used by the anchored-foot state machine."""

    SWING = "SWING"
    FULL_CONTACT = "FULL_CONTACT"
    TOE_CONTACT = "TOE_CONTACT"
    # Retained only for the existing --no-full-foot-contact ablation.
    MEAN_CONTACT = "MEAN_CONTACT"


@dataclass(frozen=True)
class KinematicPoint:
    """A full frame rigidly attached to a MuJoCo body.

    Both local fields are expressed in the body frame.  A non-identity
    ``local_rotation`` lets the bare-G1 optimizer constrain the exact frame of
    a subsequently mounted end effector, rather than a hybrid palm point with
    the upstream wrist orientation.
    """

    body_name: str
    local_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    local_rotation: tuple[tuple[float, float, float], ...] = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )


@dataclass(frozen=True)
class HardRetargetConfig:
    """Numerical and physical settings for the side-path optimizer."""

    position_tolerance_m: float = 1.0e-4
    rotation_tolerance_rad: float = 1.0e-3
    contact_height_tolerance_m: float = 1.0e-4
    penetration_tolerance_m: float = 1.0e-5
    joint_limit_tolerance_rad: float = 1.0e-7
    collision_tolerance_m: float = 5.0e-4
    max_outer_iterations: int = 18
    max_hard_finalize_iterations: int = 24
    max_wrist_projection_iterations: int = 80
    max_projection_step: float = 0.16
    # The hard wrist projection still has access to every robot DoF, but an
    # opt-in reference-preserving metric can make changing the floating base,
    # waist, and legs more expensive than changing the arms.  Values of 1.0
    # recover the original unweighted Moore-Penrose projection exactly.
    wrist_projection_root_cost: float = 1.0
    wrist_projection_waist_cost: float = 1.0
    wrist_projection_leg_cost: float = 1.0
    wrist_projection_other_cost: float = 1.0
    trust_region: float = 0.12
    # Pose acquisition has no physical q[-1]. Retry only frame zero with a
    # larger numerical neighborhood, retaining all spatial constraints.
    initialize_from_constraints: bool = False
    nullspace_rcond: float = 1.0e-7
    quadratic_damping: float = 1.0e-7
    slsqp_max_iterations: int = 240
    slsqp_ftol: float = 1.0e-10
    interaction_weight: float = 10.0
    interaction_anchor_weight: float = 2.0
    balance_weight: float = 3.0
    balance_margin_m: float = 0.015
    # A hard bimanual contact with a ground-supported object (wheelbarrow,
    # chair, cart, etc.) transmits support through the wrists.  In that case a
    # feet-only support polygon is physically the wrong quasi-static model and
    # can move the pelvis through the hand plane to manufacture foot balance.
    # This opt-in mode augments the active sole polygon with the projected
    # midpoint of the two exact wrist anchors.  Keep it off for carried/free
    # objects such as a kettle.
    include_hard_wrist_support_in_balance: bool = False
    # Keep the projected robot COM inside the support polygon whenever at
    # least one foot is in contact.  This is a feasibility inequality solved
    # only after the exact wrist and support-foot equalities have been
    # eliminated; no balance correction is therefore allowed to move either
    # X-Hand target or a support anchor.  The soft margin above still pulls
    # the COM into the polygon interior.
    enforce_com_support_constraint: bool = True
    # A small negative corridor accounts for task-side support transmitted
    # through two hard-constrained hands (for example a grounded wheelbarrow)
    # and for the conservative point-sampled sole polygon.  Large excursions
    # remain infeasible; this is not an unconstrained balance loss.
    minimum_com_support_margin_m: float = -0.06
    com_support_constraint_tolerance_m: float = 2.0e-4
    # Preview an upcoming loss/transfer of support while the current support
    # set is still feasible.  This shifts weight onto the future stance foot
    # before liftoff instead of discovering an impossible COM jump at the
    # first single-support frame.
    balance_preview_weight: float = 300.0
    balance_preview_horizon_frames: int = 12
    # Whole-body temporal regularization is deliberately stronger than the
    # arm term.  Exact moving wrists need arm freedom, while root/waist/legs
    # must not absorb the task through frame-wise IK branch changes.
    velocity_weight: float = 20.0
    acceleration_weight: float = 10.0
    arm_velocity_weight: float = 20.0
    arm_acceleration_weight: float = 10.0
    robot_nominal_weight: float = 1.0e-4
    joint_limit_avoidance_weight: float = 5.0
    joint_limit_soft_margin_rad: float = 0.20
    # Opt-in, robot-intrinsic arm-reach regularization.  The two installed
    # X-Hand frames remain exact SE(3) equalities; these objectives are only
    # evaluated in their numerical null space.  No prior robot trajectory is
    # used.  Manipulability is measured from the side-specific 6x7 arm
    # Jacobian after scaling angular velocity by a characteristic length.
    natural_arm_reach: bool = False
    arm_manipulability_weight: float = 500.0
    # Preferred manipulability reserve used by the null-space objective.
    arm_minimum_singular_value: float = 0.020
    # A distinct, lower feasibility floor prevents a soft comfort target from
    # making an exact wrist + support-foot transition mathematically invalid.
    # Values below this threshold are genuinely close to a singular arm.
    arm_hard_minimum_singular_value: float = 0.010
    # Explicit numerical tolerance for the finite-difference 6x7 Jacobian
    # singular value; this does not lower the optimization target.
    arm_manipulability_tolerance: float = 2.0e-6
    # Treat the manipulability floor as a robot-feasibility inequality rather
    # than allowing a visual prior to buy its way through a near-singular arm.
    enforce_arm_manipulability_constraint: bool = True
    arm_jacobian_rotation_scale_m: float = 0.25
    arm_manipulability_fd_step_rad: float = 1.0e-4
    arm_reach_weight: float = 80.0
    arm_minimum_reach_ratio: float = 0.45
    arm_maximum_reach_ratio: float = 0.86
    arm_joint_margin_weight: float = 300.0
    arm_joint_margin_rad: float = 0.30
    arm_minimum_joint_margin_rad: float = 0.02
    # The URDF/MJCF joint limits remain hard constraints.  This additional
    # interior comfort margin is deliberately soft: promoting it to an
    # equality-like feasibility bound can reject an otherwise exact 6-D wrist
    # solution during support transitions.
    enforce_arm_joint_margin_constraint: bool = False
    # Keep a small extension reserve even when the exact wrist target could be
    # met with a nearly straight arm.  The softer reach interval below remains
    # the preferred range; this is only the hard feasibility ceiling.
    arm_hard_maximum_reach_ratio: float = 0.90
    enforce_arm_reach_reserve_constraint: bool = True
    arm_nominal_posture_weight: float = 0.50
    # Preserve the morphology-normalized human elbow's offset from the
    # shoulder--wrist chord.  This selects the semantically correct IK branch
    # without copying human or historical robot joint angles.
    arm_elbow_geometry_weight: float = 2.0
    arm_upper_arm_direction_weight: float = 10.0
    arm_forearm_direction_weight: float = 10.0
    # The G1 elbow's larger range from qpos0 defines its flexion direction.
    # Permit a small amount of opposite-direction hyperextension, but keep the
    # optimizer away from visually implausible reverse-elbow IK branches.
    arm_elbow_flexion_weight: float = 120.0
    arm_preferred_minimum_elbow_flexion_rad: float = 0.10
    arm_elbow_hyperextension_limit_rad: float = 0.10
    enforce_arm_elbow_hyperextension_constraint: bool = True
    # Select a natural redundant arm branch in an anatomy-derived shoulder
    # frame.  The external X-Hand wrist targets remain exact; these terms keep
    # the elbow/hand on their own side and prevent an elbow from unnecessarily
    # arching above both endpoints of the shoulder--wrist chain.  Strict front
    # bounds are opt-in because a forward-leaning manipulation may legitimately
    # place a fixed wrist behind the instantaneous shoulder plane.
    enforce_arm_workspace_constraint: bool = False
    arm_workspace_weight: float = 2000.0
    arm_wrist_min_front_m: float = -1.0
    arm_elbow_min_front_m: float = -1.0
    arm_wrist_min_lateral_m: float = 0.0
    arm_elbow_min_lateral_m: float = 0.0
    arm_wrist_preferred_front_m: float = -1.0
    arm_elbow_preferred_front_m: float = -1.0
    arm_wrist_preferred_lateral_m: float = 0.10
    arm_elbow_preferred_lateral_m: float = 0.10
    arm_elbow_max_endpoint_height_overshoot_m: float = 0.08
    arm_elbow_preferred_endpoint_height_overshoot_m: float = 0.0
    arm_elbow_height_envelope_weight: float = 5000.0
    # A morphology-independent branch constraint.  The cosine is measured
    # between torso-forward and shoulder-to-elbow, so -1 is a fully rearward
    # upper arm and +1 is fully forward.  It prevents a redundant shoulder
    # from wrapping behind the torso merely to satisfy an otherwise reachable
    # fixed wrist pose.
    arm_upper_arm_front_weight: float = 1000.0
    arm_preferred_minimum_upper_arm_front_cos: float = -0.20
    # Reject the almost fully rearward shoulder branch while retaining enough
    # room for exact, externally fixed wrist poses.  A stricter -0.55 bound was
    # empirically over-constraining in double support; the soft -0.20 target
    # still attracts the arm toward the torso-relative front/side workspace.
    arm_minimum_upper_arm_front_cos: float = -0.70
    enforce_arm_upper_arm_front_constraint: bool = True
    # A larger null-space capture radius is needed only while the neutral G1
    # seed is being reconciled with exact wrists plus a grounded support foot.
    # It is a solver feasibility radius, not a root-position prior; velocity
    # limits and temporal objectives still bound accepted trajectory motion.
    arm_naturalness_trust_region: float = 0.50
    pelvis_prior_weight: float = 0.04
    pelvis_horizontal_prior_weight: float = 0.0
    torso_prior_weight: float = 0.02
    # Opt-in object-relative stance inherited from a paired, validated G1
    # reference.  It preserves the initial robot-to-object reach reserve while
    # the object moves, but is optimized only inside the wrist/contact null
    # space and therefore can never relax either hard wrist target.
    object_relative_stance_position_weight: float = 0.0
    object_relative_stance_yaw_weight: float = 0.0
    # Bias only the first acquired support placement away from the dual-wrist
    # interaction anchor in the horizontal plane.  That placement becomes the
    # interval anchor; later frames are not repeatedly offset.
    initial_root_backward_offset_m: float = 0.0
    # Rotate the wrist-midpoint-away direction in the ground plane. This lets
    # search account for asymmetric arm reach and object geometry instead of
    # assuming a single sagittal ray.
    initial_root_backward_direction_offset_rad: float = 0.0
    initial_root_backward_weight: float = 80.0
    # Preserve the human pelvis-to-torso heading without forcing torso
    # roll/pitch or the robot's world-space root orientation.
    waist_yaw_prior_weight: float = 1.0
    waist_yaw_prior_min_arm_margin_rad: float = 0.20
    waist_yaw_prior_full_arm_margin_rad: float = 0.50
    # The morphology-normalized human torso defines an intrinsic task-facing
    # direction from its shoulder lateral axis and pelvis-to-chest up axis.
    # Keep the robot torso in the same forward hemisphere.  This is not a
    # world-yaw prior and does not borrow an old robot trajectory: the human
    # may turn freely, while a 180-degree redundant IK branch is inadmissible.
    enforce_torso_facing_constraint: bool = True
    minimum_torso_human_forward_cos: float = 0.0
    # Match human pelvis-to-chest inclination relative to gravity, expressed
    # in each body's own horizontal shoulder frame so world yaw remains free.
    torso_tilt_weight: float = 0.0
    swing_foot_height_weight: float = 80.0
    precontact_foot_weight: float = 10000.0
    precontact_lookahead_frames: int = 10
    ground_z: float = 0.0
    foot_contact_height_m: float = 0.04
    foot_contact_vertical_speed_m_s: float = 0.20
    foot_contact_horizontal_speed_m_s: float = 0.12
    adaptive_foot_contact_horizontal_speed: bool = True
    foot_contact_speed_noise_multiplier: float = 6.0
    foot_contact_horizontal_speed_cap_m_s: float = 0.60
    foot_contact_horizontal_reliability_noise_m_s: float = 0.05
    foot_contact_smoothing_window_s: float = 0.30
    support_contact_max_planar_excursion_m: float = 0.035
    minimum_foot_contact_duration_s: float = 0.10
    # Ground/contact evidence and no-skating anchor confidence are separate.
    # Only a sustained stationary interval becomes a hard world-pose lock;
    # shorter pulses remain grounded support without freezing XY/yaw.
    minimum_support_anchor_duration_s: float = 0.50
    # Contact completion is deliberately opt-in.  Near-ground alone is not
    # evidence of stance during stepping; treating long swing phases as
    # support can pin both feet and force the torso to cross the wrist plane.
    complete_grounded_support_gaps: bool = False
    complete_near_ground_secondary_support: bool = False
    support_completion_height_m: float = 0.10
    support_completion_switch_penalty_m: float = 0.03
    support_transition_overlap_frames: int = 6
    # Release the outgoing stationary XY/yaw anchor just before its detected
    # interval ends. Grounded overlap remains active for weight transfer.
    support_anchor_release_lookahead_frames: int = 1
    full_foot_contact: bool = True
    lock_support_foot_pose: bool = True
    support_anchor_position_tolerance_m: float = 1.0e-4
    support_anchor_rotation_tolerance_rad: float = 1.0e-3
    allow_tiptoe_fallback: bool = False
    max_tiptoe_heel_lift_m: float = 0.06
    max_tiptoe_angle_rad: float = 0.38
    # A forefoot contact is an area, not the zero-area line through the two
    # toe corner samples.  This depth builds a conservative rectangular patch
    # behind that line for support-polygon balance diagnostics/constraints.
    toe_support_patch_depth_m: float = 0.035
    heel_lift_weight: float = 200.0
    heel_velocity_weight: float = 20.0
    heel_acceleration_weight: float = 5.0
    toe_contact_min_duration_frames: int = 3
    toe_contact_exit_heel_height_m: float = 0.003
    enforce_joint_limits: bool = True
    enforce_velocity_limits: bool = True
    max_joint_velocity_rad_s: float = 25.0
    # Frame-domain continuity limits take precedence over the broad physical
    # velocity ceiling.  Every hinge group is explicit so future robot/task
    # variants can tune one group without silently leaving another unbounded.
    max_arm_step_rad: float = 0.10
    # The final sample has no future frame over which a rapidly changing hard
    # wrist target can be anticipated. Permit a bounded one-sided terminal
    # solve while keeping the normal trajectory cap unchanged.
    terminal_max_arm_step_rad: float = 0.16
    terminal_arm_step_relaxation_frames: int = 1
    max_leg_step_rad: float = 0.10
    max_other_joint_step_rad: float = 0.10
    # A separate field keeps the waist constraint explicit in diagnostics and
    # prevents waist IK branch jumps independently of FPS.
    max_waist_step_rad: float = 0.10
    max_root_linear_velocity_m_s: float = 8.0
    max_root_angular_velocity_rad_s: float = 15.0
    # True vector-norm limits, not independent XYZ/rotation-component caps.
    max_root_translation_step_m: float = 0.04
    max_root_rotation_step_rad: float = 0.10
    enforce_collision: bool = True
    collision_margin_m: float = 0.002
    collision_detection_distance_m: float = 0.08
    enforce_swing_foot_nonpenetration: bool = True
    morphology_align_to_wrist_midpoint: bool = True
    ground_anchor_radius_m: float = 0.65
    ground_anchor_grid_size: int = 3
    fail_on_infeasible: bool = True
    knee_branch_step_threshold_rad: float = 0.45
    self_collision_body_pairs: tuple[tuple[str, str], ...] = (
        ("left_knee_link", "right_knee_link"),
        ("left_hip_yaw_link", "right_hip_yaw_link"),
        ("torso_link", "left_knee_link"),
        ("torso_link", "right_knee_link"),
        ("pelvis", "left_knee_link"),
        ("pelvis", "right_knee_link"),
    )


@dataclass(frozen=True)
class WristTargetTrajectory:
    """Per-frame world transforms of the exact installed end-effector frames."""

    frames: np.ndarray
    left: np.ndarray
    right: np.ndarray
    fps: float
    source_semantics: str = "xhand_base_frame"
    metadata: dict[str, Any] = field(default_factory=dict)
    object_transforms: np.ndarray | None = None

    def __post_init__(self) -> None:
        frames = np.asarray(self.frames, dtype=np.int64).reshape(-1)
        left = np.asarray(self.left, dtype=np.float64)
        right = np.asarray(self.right, dtype=np.float64)
        if left.shape != (frames.size, 4, 4) or right.shape != (frames.size, 4, 4):
            raise ValueError(
                f"Wrist transforms must both have shape ({frames.size}, 4, 4), got {left.shape} and {right.shape}"
            )
        if frames.size == 0:
            raise ValueError("WristTargetTrajectory contains no frames")
        if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
            raise ValueError("Wrist targets contain non-finite values")
        if float(self.fps) <= 0.0:
            raise ValueError(f"fps must be positive, got {self.fps}")
        object_transforms = self.object_transforms
        if object_transforms is not None:
            object_transforms = np.asarray(object_transforms, dtype=np.float64)
            if object_transforms.shape != (frames.size, 4, 4):
                raise ValueError(
                    f"Object transforms must have shape ({frames.size}, 4, 4), got {object_transforms.shape}"
                )
            if not np.all(np.isfinite(object_transforms)):
                raise ValueError("Object transforms contain non-finite values")
        object.__setattr__(self, "frames", frames)
        object.__setattr__(self, "left", left)
        object.__setattr__(self, "right", right)
        object.__setattr__(self, "object_transforms", object_transforms)

    @property
    def dt(self) -> float:
        return 1.0 / float(self.fps)


@dataclass(frozen=True)
class FootContactSchedule:
    """Human-derived stationary-support semantics used to create robot anchors."""

    left: np.ndarray
    right: np.ndarray
    source: str = "provided"
    left_anchor_reset: np.ndarray | None = None
    right_anchor_reset: np.ndarray | None = None
    left_lock_allowed: np.ndarray | None = None
    right_lock_allowed: np.ndarray | None = None

    def __post_init__(self) -> None:
        left = np.asarray(self.left, dtype=bool).reshape(-1)
        right = np.asarray(self.right, dtype=bool).reshape(-1)
        if left.shape != right.shape:
            raise ValueError(f"Contact masks have different shapes: {left.shape}, {right.shape}")
        object.__setattr__(self, "left", left)
        object.__setattr__(self, "right", right)
        for side, contact in (("left", left), ("right", right)):
            supplied = getattr(self, f"{side}_anchor_reset")
            if supplied is None:
                reset = contact & ~np.r_[False, contact[:-1]]
            else:
                reset = np.asarray(supplied, dtype=bool).reshape(-1)
                if reset.shape != contact.shape:
                    raise ValueError(f"{side} anchor reset has shape {reset.shape}, expected {contact.shape}")
                reset &= contact
            object.__setattr__(self, f"{side}_anchor_reset", reset)
            supplied_lock = getattr(self, f"{side}_lock_allowed")
            if supplied_lock is None:
                lock_allowed = contact.copy()
            else:
                lock_allowed = np.asarray(supplied_lock, dtype=bool).reshape(-1)
                if lock_allowed.shape != contact.shape:
                    raise ValueError(
                        f"{side} lock-allowed mask has shape {lock_allowed.shape}, expected {contact.shape}"
                    )
                lock_allowed &= contact
            object.__setattr__(self, f"{side}_lock_allowed", lock_allowed)

    def for_frame(self, index: int) -> dict[str, bool]:
        return {"left": bool(self.left[index]), "right": bool(self.right[index])}

    def anchor_reset_for_frame(self, index: int) -> dict[str, bool]:
        assert self.left_anchor_reset is not None
        assert self.right_anchor_reset is not None
        return {
            "left": bool(self.left_anchor_reset[index]),
            "right": bool(self.right_anchor_reset[index]),
        }

    def lock_allowed_for_frame(self, index: int) -> dict[str, bool]:
        assert self.left_lock_allowed is not None
        assert self.right_lock_allowed is not None
        return {
            "left": bool(self.left_lock_allowed[index]),
            "right": bool(self.right_lock_allowed[index]),
        }


@dataclass
class RetargetingResult:
    """Complete numerical result and data needed by diagnostics/rendering."""

    qpos: np.ndarray
    frames: np.ndarray
    diagnostics: list[dict[str, Any]]
    summary: dict[str, Any]
    human_keypoints: np.ndarray
    normalized_human_keypoints: np.ndarray
    robot_keypoints: np.ndarray
    source_interaction_vertices: list[np.ndarray]
    target_interaction_vertices: list[np.ndarray]
    interaction_edges: list[np.ndarray]
    wrist_targets: dict[str, np.ndarray]
    wrist_actual: dict[str, np.ndarray]
    contacts: FootContactSchedule
    com: np.ndarray
    support_polygons: list[np.ndarray]
    morphology_scales: dict[str, float]
    feasible: bool


class HardConstraintInfeasibleError(RuntimeError):
    """Raised when a hard wrist/contact/feasibility constraint cannot be met."""

    def __init__(self, message: str, *, frame_index: int, frame_id: int, diagnostics: dict[str, Any]):
        super().__init__(message)
        self.frame_index = int(frame_index)
        self.frame_id = int(frame_id)
        self.diagnostics = diagnostics
