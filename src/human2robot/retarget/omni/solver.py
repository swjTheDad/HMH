"""Solver equations for the accepted grounded Omni solver."""

from __future__ import annotations

from ._common import (
    G1_SOLE_RADIUS_M,
    KEYPOINT_NAMES,
    Any,
    FootContactMode,
    FootContactSchedule,
    HardConstraintInfeasibleError,
    HardRetargetConfig,
    HumanKeypointMap,
    InteractionFrame,
    KinematicPoint,
    RetargetingResult,
    WristTargetTrajectory,
    _contact_lookahead,
    _ObjectRelativeStanceTarget,
    _pelvis_frame,
    _source_ground_height,
    _support_anchor_lock_schedule,
    _support_transition_preview,
    _SupportFootAnchor,
    _torso_frame,
    augment_near_ground_secondary_support,
    body_id,
    build_collision_pairs,
    build_interaction_frame,
    complete_grounded_support_gaps,
    default_g1_keypoints,
    differentiate_selected,
    estimate_foot_contacts,
    estimate_morphology_scales,
    ground_anchor_grid,
    integrate_selected,
    joint_coordinates,
    mujoco,
    normalize_human_morphology,
    np,
    point_rotation,
    replace,
    resolve_points,
    robot_body_ids,
    robot_dofs,
    stable_support_anchor_mask,
)
from .arms import ArmsMixin
from .constraints import ConstraintsMixin
from .diagnostics import DiagnosticsMixin
from .initialization import InitializationMixin
from .numerics import NumericsMixin
from .objectives import ObjectivesMixin
from .posture import PostureMixin
from .support import SupportMixin
from .wrist import WristMixin


class OmniStyleHardEndEffectorRetargeter(
    InitializationMixin,
    SupportMixin,
    WristMixin,
    PostureMixin,
    ArmsMixin,
    ObjectivesMixin,
    ConstraintsMixin,
    NumericsMixin,
    DiagnosticsMixin,
):
    """Solver component; state is owned by the solver instance."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        config: HardRetargetConfig | None = None,
        human_keypoint_map: HumanKeypointMap | None = None,
        robot_keypoints: dict[str, KinematicPoint] | None = None,
        left_wrist: KinematicPoint | None = None,
        right_wrist: KinematicPoint | None = None,
        left_foot_body: str = "left_ankle_roll_link",
        right_foot_body: str = "right_ankle_roll_link",
        robot_root_body: str = "pelvis",
        scene_constraints: Any | None = None,
    ) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.config = config or HardRetargetConfig()
        self.scene_constraints = scene_constraints
        if scene_constraints is not None and not self.config.enforce_collision:
            raise ValueError("A scene constraint provider requires enforce_collision=True")
        self._active_max_arm_step_rad = float(self.config.max_arm_step_rad)
        self.human_keypoint_map = human_keypoint_map or HumanKeypointMap()
        self.robot_keypoint_specs = robot_keypoints or default_g1_keypoints()
        missing = sorted(set(KEYPOINT_NAMES) - set(self.robot_keypoint_specs))
        if missing:
            raise ValueError(f"Robot keypoint correspondence is missing: {missing}")
        self.robot_points = resolve_points(self.model, self.robot_keypoint_specs)
        self.left_wrist = resolve_points(
            self.model,
            {"left_wrist": left_wrist or self.robot_keypoint_specs["left_wrist"]},
        )["left_wrist"]
        self.right_wrist = resolve_points(
            self.model,
            {"right_wrist": right_wrist or self.robot_keypoint_specs["right_wrist"]},
        )["right_wrist"]
        self.foot_body_ids = {
            "left": body_id(self.model, left_foot_body),
            "right": body_id(self.model, right_foot_body),
        }
        self.root_body_id = body_id(self.model, robot_root_body)
        self.dofs = robot_dofs(self.model, robot_root_body)
        if self.scene_constraints is not None and hasattr(self.scene_constraints, "configure_locked_bodies"):
            self.scene_constraints.configure_locked_bodies(
                [
                    self.model.body(self.left_wrist.body_id).name,
                    self.model.body(self.right_wrist.body_id).name,
                ]
            )
        self._dof_to_local = {int(dof): index for index, dof in enumerate(self.dofs.tolist())}
        self.joints = joint_coordinates(self.model, self.dofs)
        self.robot_bodies = robot_body_ids(self.model, robot_root_body)
        self.collision_pairs, self.collision_warnings = build_collision_pairs(
            self.model,
            self.config.self_collision_body_pairs,
            robot_root_body=robot_root_body,
        )
        self._root_qpos_address = self._find_root_qpos_address()
        self._root_dofs = self._find_root_dofs()
        ordered_root_dofs = tuple(sorted(self._root_dofs))
        self._root_translation_dofs = set(ordered_root_dofs[:3])
        self._root_rotation_dofs = set(ordered_root_dofs[3:])
        self._root_translation_local_columns = np.asarray(
            [self._dof_to_local[dof] for dof in ordered_root_dofs[:3]],
            dtype=np.int64,
        )
        self._root_rotation_local_columns = np.asarray(
            [self._dof_to_local[dof] for dof in ordered_root_dofs[3:]],
            dtype=np.int64,
        )
        self._pelvis_point = self.robot_points["pelvis"]
        self._chest_point = self.robot_points["chest"]
        self._left_knee = self._joint_by_name("left_knee_joint")
        self._right_knee = self._joint_by_name("right_knee_joint")
        self._waist_dofs = {
            int(joint.dof_address)
            for name in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
            if (joint := self._joint_by_name(name)) is not None
        }
        self._arm_dofs = {
            int(joint.dof_address)
            for joint in self.joints
            if joint.name.startswith(("left_", "right_"))
            and any(token in joint.name for token in ("shoulder", "elbow", "wrist"))
        }
        self._arm_joints_by_side = {
            side: tuple(
                joint
                for joint in self.joints
                if joint.name.startswith(f"{side}_")
                and any(token in joint.name for token in ("shoulder", "elbow", "wrist"))
            )
            for side in ("left", "right")
        }
        self._arm_local_columns = {
            side: np.asarray(
                [self._dof_to_local[joint.dof_address] for joint in self._arm_joints_by_side[side]],
                dtype=np.int64,
            )
            for side in ("left", "right")
        }
        self._arm_path_lengths_m = {
            side: self._kinematic_path_length(
                self.robot_points[f"{side}_shoulder"],
                getattr(self, f"{side}_wrist"),
            )
            for side in ("left", "right")
        }
        if self.config.arm_minimum_reach_ratio > self.config.arm_maximum_reach_ratio:
            raise ValueError("arm_minimum_reach_ratio cannot exceed arm_maximum_reach_ratio")
        if (
            self.config.arm_elbow_preferred_endpoint_height_overshoot_m
            > self.config.arm_elbow_max_endpoint_height_overshoot_m
        ):
            raise ValueError(
                "arm_elbow_preferred_endpoint_height_overshoot_m cannot exceed "
                "arm_elbow_max_endpoint_height_overshoot_m"
            )
        self._leg_dofs = {
            int(joint.dof_address)
            for joint in self.joints
            if joint.name.startswith(("left_", "right_"))
            and any(token in joint.name for token in ("hip", "knee", "ankle"))
        }
        self._leg_local_columns = {
            side: np.asarray(
                [
                    self._dof_to_local[joint.dof_address]
                    for joint in self.joints
                    if joint.name.startswith(f"{side}_")
                    and any(token in joint.name for token in ("hip", "knee", "ankle"))
                ],
                dtype=np.int64,
            )
            for side in ("left", "right")
        }
        self._yaw_prior_arm_joints = tuple(
            joint
            for side in ("left", "right")
            for suffix in (
                "shoulder_pitch_joint",
                "shoulder_roll_joint",
                "shoulder_yaw_joint",
                "elbow_joint",
            )
            if (joint := self._joint_by_name(f"{side}_{suffix}")) is not None
        )

    def retarget(
        self,
        human_joints: np.ndarray,
        wrist_targets: WristTargetTrajectory,
        *,
        foot_contacts: FootContactSchedule | None = None,
        qpos_seed: np.ndarray | None = None,
        safety_qpos_seed: np.ndarray | None = None,
        environment_points: np.ndarray | None = None,
        frame_callback: Any | None = None,
    ) -> RetargetingResult:
        """Solve a complete trajectory while preserving exact frame mapping."""

        human_joints = np.asarray(human_joints, dtype=np.float64)
        if human_joints.shape[0] != wrist_targets.frames.size:
            raise ValueError(
                f"Human trajectory has {human_joints.shape[0]} frames but wrist targets have "
                f"{wrist_targets.frames.size}"
            )
        human_keypoints = self.human_keypoint_map.extract(human_joints)
        if qpos_seed is not None:
            qpos_seed = np.asarray(qpos_seed, dtype=np.float64)
            if qpos_seed.shape != (wrist_targets.frames.size, self.model.nq):
                raise ValueError(
                    f"Expected qpos seed shape ({wrist_targets.frames.size}, {self.model.nq}), got {qpos_seed.shape}"
                )
        if safety_qpos_seed is not None:
            safety_qpos_seed = np.asarray(safety_qpos_seed, dtype=np.float64)
            if safety_qpos_seed.shape != (wrist_targets.frames.size, self.model.nq):
                raise ValueError(
                    "Expected safety qpos seed shape "
                    f"({wrist_targets.frames.size}, {self.model.nq}), "
                    f"got {safety_qpos_seed.shape}"
                )
        if foot_contacts is None:
            left_contact, right_contact = estimate_foot_contacts(
                human_keypoints,
                fps=wrist_targets.fps,
                height_threshold_m=self.config.foot_contact_height_m,
                vertical_speed_threshold_m_s=self.config.foot_contact_vertical_speed_m_s,
                horizontal_speed_threshold_m_s=(self.config.foot_contact_horizontal_speed_m_s),
                adaptive_horizontal_speed=(self.config.adaptive_foot_contact_horizontal_speed),
                horizontal_speed_noise_multiplier=(self.config.foot_contact_speed_noise_multiplier),
                horizontal_speed_cap_m_s=(self.config.foot_contact_horizontal_speed_cap_m_s),
                horizontal_reliability_noise_m_s=(self.config.foot_contact_horizontal_reliability_noise_m_s),
                smoothing_window_s=self.config.foot_contact_smoothing_window_s,
                maximum_planar_excursion_m=(self.config.support_contact_max_planar_excursion_m),
                minimum_contact_duration_s=self.config.minimum_foot_contact_duration_s,
            )
            left_lock_allowed = stable_support_anchor_mask(
                left_contact,
                fps=wrist_targets.fps,
                minimum_duration_s=(self.config.minimum_support_anchor_duration_s),
            )
            right_lock_allowed = stable_support_anchor_mask(
                right_contact,
                fps=wrist_targets.fps,
                minimum_duration_s=(self.config.minimum_support_anchor_duration_s),
            )
            left_anchor_reset = (
                left_lock_allowed
                & ~np.r_[
                    False,
                    left_lock_allowed[:-1],
                ]
            )
            right_anchor_reset = (
                right_lock_allowed
                & ~np.r_[
                    False,
                    right_lock_allowed[:-1],
                ]
            )
            support_completion = "raw"
            if self.config.complete_grounded_support_gaps:
                left_contact, right_contact = complete_grounded_support_gaps(
                    human_keypoints,
                    left_contact,
                    right_contact,
                    maximum_ground_relative_height_m=(self.config.support_completion_height_m),
                    switch_penalty_m=(self.config.support_completion_switch_penalty_m),
                    transition_overlap_frames=(self.config.support_transition_overlap_frames),
                )
                support_completion = (
                    "grounded_gap_completion_"
                    f"{self.config.support_completion_height_m:.3f}m_"
                    f"overlap_{self.config.support_transition_overlap_frames}f"
                )
            if self.config.complete_near_ground_secondary_support:
                left_contact, right_contact = augment_near_ground_secondary_support(
                    human_keypoints,
                    left_contact,
                    right_contact,
                    fps=wrist_targets.fps,
                    maximum_ground_relative_height_m=(self.config.support_completion_height_m),
                    maximum_vertical_speed_m_s=(self.config.foot_contact_vertical_speed_m_s),
                )
                support_completion += "_secondary_low_speed_support"
            foot_contacts = FootContactSchedule(
                left=left_contact,
                right=right_contact,
                source=(
                    "human_stationary_support_height_vertical_horizontal_speed_"
                    f"excursion_{self.config.support_contact_max_planar_excursion_m:.3f}m_"
                    "debounced_"
                    f"{self.config.minimum_foot_contact_duration_s:.3f}s_"
                    "anchor_confirmed_"
                    f"{self.config.minimum_support_anchor_duration_s:.3f}s_"
                    f"{support_completion}"
                ),
                left_anchor_reset=left_anchor_reset,
                right_anchor_reset=right_anchor_reset,
                left_lock_allowed=left_lock_allowed,
                right_lock_allowed=right_lock_allowed,
            )
        if foot_contacts.left.size != wrist_targets.frames.size:
            raise ValueError("Foot contact schedule length does not match wrist targets")

        qpos_nominal = np.asarray(self.model.qpos0, dtype=np.float64).copy()
        robot_reference = self._robot_keypoints(qpos_nominal)
        morphology = estimate_morphology_scales(human_keypoints, robot_reference)
        normalized_human = normalize_human_morphology(
            human_keypoints,
            morphology,
            wrist_targets.left[:, :3, 3],
            wrist_targets.right[:, :3, 3],
            align_to_wrist_midpoint=self.config.morphology_align_to_wrist_midpoint,
        )

        frame_count = wrist_targets.frames.size
        object_relative_stance_enabled = bool(
            self.config.object_relative_stance_position_weight > 0.0
            or self.config.object_relative_stance_yaw_weight > 0.0
        )
        object_relative_stance_targets = (
            self._build_object_relative_stance_targets(
                qpos_seed,
                wrist_targets.object_transforms,
            )
            if object_relative_stance_enabled
            else [None] * frame_count
        )
        if environment_points is not None:
            environment_points = np.asarray(environment_points, dtype=np.float64)
            if environment_points.ndim == 2:
                environment_points = np.repeat(environment_points[None], frame_count, axis=0)
            if environment_points.ndim != 3 or environment_points.shape[0] != frame_count:
                raise ValueError(
                    f"environment_points must have shape (A, 3) or (T, A, 3), got {environment_points.shape}"
                )

        interaction_frames: list[InteractionFrame] = []
        anchors_per_frame: list[np.ndarray] = []
        source_vertices_per_frame: list[np.ndarray] = []
        source_ground_heights = np.zeros(frame_count, dtype=np.float64)
        for frame in range(frame_count):
            contact_state = foot_contacts.for_frame(frame)
            source_ground_z = _source_ground_height(normalized_human[frame], contact_state)
            source_ground_heights[frame] = source_ground_z
            source_ground = ground_anchor_grid(
                normalized_human[frame, KEYPOINT_NAMES.index("pelvis"), :2],
                z=source_ground_z,
                radius=self.config.ground_anchor_radius_m,
                size=self.config.ground_anchor_grid_size,
            )
            target_ground = ground_anchor_grid(
                normalized_human[frame, KEYPOINT_NAMES.index("pelvis"), :2],
                z=self.config.ground_z,
                radius=self.config.ground_anchor_radius_m,
                size=self.config.ground_anchor_grid_size,
            )
            source_anchors = source_ground
            target_anchors = target_ground
            if environment_points is not None:
                source_anchors = np.vstack([source_anchors, environment_points[frame]])
                target_anchors = np.vstack([target_anchors, environment_points[frame]])
            source_vertices = np.vstack([normalized_human[frame], source_anchors])
            interaction_frames.append(
                build_interaction_frame(source_vertices, body_vertex_count=len(KEYPOINT_NAMES))
            )
            anchors_per_frame.append(target_anchors)
            source_vertices_per_frame.append(source_vertices)

        target0 = {"left": wrist_targets.left[0], "right": wrist_targets.right[0]}
        qpos = self._initialize_qpos(
            target0,
            normalized_human[0],
            None if qpos_seed is None else qpos_seed[0],
        )

        human_pelvis0 = _pelvis_frame(normalized_human[0])
        human_torso0 = _torso_frame(normalized_human[0])
        torso_relative_offset = None
        if human_pelvis0 is not None and human_torso0 is not None:
            self._forward(qpos)
            robot_relative0 = point_rotation(self.data, self._pelvis_point).T @ point_rotation(
                self.data,
                self._chest_point,
            )
            human_relative0 = human_pelvis0.T @ human_torso0
            torso_relative_offset = human_relative0.T @ robot_relative0

        qpos_output = np.zeros((frame_count, self.model.nq), dtype=np.float64)
        diagnostics: list[dict[str, Any]] = []
        robot_keypoints_output = np.zeros((frame_count, len(KEYPOINT_NAMES), 3), dtype=np.float64)
        target_vertices_output: list[np.ndarray] = []
        wrist_actual_output = {
            "left": np.zeros((frame_count, 4, 4), dtype=np.float64),
            "right": np.zeros((frame_count, 4, 4), dtype=np.float64),
        }
        com_output = np.zeros((frame_count, 3), dtype=np.float64)
        support_output: list[np.ndarray] = []
        feasible = True
        precontact_weights = {
            "left": _contact_lookahead(
                foot_contacts.left,
                self.config.precontact_lookahead_frames,
            ),
            "right": _contact_lookahead(
                foot_contacts.right,
                self.config.precontact_lookahead_frames,
            ),
        }
        assert foot_contacts.left_lock_allowed is not None
        assert foot_contacts.right_lock_allowed is not None
        effective_support_lock_allowed = {
            "left": _support_anchor_lock_schedule(
                foot_contacts.left_lock_allowed,
                self.config.support_anchor_release_lookahead_frames,
            ),
            "right": _support_anchor_lock_schedule(
                foot_contacts.right_lock_allowed,
                self.config.support_anchor_release_lookahead_frames,
            ),
        }
        (
            balance_preview_left,
            balance_preview_right,
            balance_preview_scales,
        ) = _support_transition_preview(
            foot_contacts.left,
            foot_contacts.right,
            self.config.balance_preview_horizon_frames,
        )
        support_anchors: dict[str, _SupportFootAnchor | None] = {
            "left": None,
            "right": None,
        }
        previous_contact_modes = {
            "left": FootContactMode.SWING,
            "right": FootContactMode.SWING,
        }
        toe_contact_ages = {"left": 0, "right": 0}
        initial_backward_offset_pending = bool(
            self.config.initial_root_backward_offset_m > 0.0 and self.config.lock_support_foot_pose
        )

        for frame in range(frame_count):
            terminal_start = max(
                frame_count - self.config.terminal_arm_step_relaxation_frames,
                0,
            )
            if self.scene_constraints is not None:
                self.scene_constraints.set_frame(frame)
            self._active_max_arm_step_rad = float(self.config.max_arm_step_rad)
            if frame >= terminal_start:
                self._active_max_arm_step_rad = max(
                    self._active_max_arm_step_rad,
                    float(self.config.terminal_max_arm_step_rad),
                )
            transported_seed_start: np.ndarray | None = None
            if frame > 0:
                previous_solution = qpos_output[frame - 1].copy()
                if qpos_seed is not None:
                    seed_delta = differentiate_selected(
                        self.model,
                        qpos_seed[frame - 1],
                        qpos_seed[frame],
                        self.dofs,
                    )
                    transported_seed_start = integrate_selected(
                        self.model,
                        previous_solution,
                        self.dofs,
                        seed_delta,
                    )
                # OmniRetarget's sequential solve warm-starts directly from
                # q[t-1].  Seed transport is retained only as a numerical
                # fallback and never enters the objective.
                qpos = previous_solution
            targets = {
                "left": wrist_targets.left[frame],
                "right": wrist_targets.right[frame],
            }
            contacts = foot_contacts.for_frame(frame)
            raw_support_lock_allowed = foot_contacts.lock_allowed_for_frame(frame)
            support_lock_allowed = {
                side: bool(effective_support_lock_allowed[side][frame]) for side in ("left", "right")
            }
            initial_backward_offset_applied = bool(initial_backward_offset_pending and any(contacts.values()))
            if initial_backward_offset_applied:
                # Build a one-time preferred support pose behind the unmodified
                # warm start.  It remains a soft acquisition target until the
                # first feasible pose is found; that actual pose, rather than an
                # infeasible requested offset, becomes the hard interval anchor.
                initial_backward_offset_pending = False
            anchor_qpos = (
                self._apply_initial_root_backward_offset(qpos, targets)
                if initial_backward_offset_applied
                else qpos
            )
            precontact = {side: float(precontact_weights[side][frame]) for side in ("left", "right")}
            balance_preview_contacts = {
                "left": bool(balance_preview_left[frame]),
                "right": bool(balance_preview_right[frame]),
            }
            balance_preview_scale = float(balance_preview_scales[frame])
            previous = qpos_output[frame - 1] if frame > 0 else None
            previous_previous = qpos_output[frame - 2] if frame > 1 else None
            previous_heel_heights = (
                {side: float(diagnostics[frame - 1][f"{side}_heel_height_m"]) for side in ("left", "right")}
                if frame > 0
                else None
            )
            previous_previous_heel_heights = (
                {side: float(diagnostics[frame - 2][f"{side}_heel_height_m"]) for side in ("left", "right")}
                if frame > 1
                else None
            )

            contact_onset = foot_contacts.anchor_reset_for_frame(frame)
            for side in ("left", "right"):
                if not contacts[side]:
                    support_anchors[side] = None
                    toe_contact_ages[side] = 0
                    continue
                existing_anchor = support_anchors[side]
                if existing_anchor is not None and existing_anchor.locked and not support_lock_allowed[side]:
                    # The stationary detector, not the grounded-gap completion,
                    # owns world-pose locking.  Once an observed stance interval
                    # ends, its overlap frames remain grounded and contribute to
                    # support, but the outgoing foot must be released before the
                    # incoming stance is acquired.  Keeping the stale anchor
                    # through this confidence-only overlap over-constrains an
                    # otherwise ordinary weight transfer and can lift both feet
                    # while exact wrist targets are maintained.
                    support_anchors[side] = self._make_support_foot_anchor(
                        qpos,
                        side,
                        interval_start_index=existing_anchor.interval_start_index,
                        interval_start_frame_id=(existing_anchor.interval_start_frame_id),
                        locked=False,
                    )
                if contact_onset[side] or support_anchors[side] is None:
                    support_anchors[side] = self._make_support_foot_anchor(
                        anchor_qpos,
                        side,
                        interval_start_index=frame,
                        interval_start_frame_id=int(wrist_targets.frames[frame]),
                        locked=False,
                        acquisition_weight=(
                            self.config.initial_root_backward_weight
                            if initial_backward_offset_applied
                            else 0.0
                        ),
                    )
            self._forward(qpos)

            # A height-only detector hit is not yet a stationary support foot.
            # Requiring all four sole points to be coplanar during a short,
            # unconfirmed touch can over-constrain the exact dual-wrist solve
            # and make the pelvis/root jump merely to flatten a passing foot.
            # Promote a contact to FULL_CONTACT only after the stationary
            # interval detector has granted world-pose locking; transient
            # touches remain grounded/non-penetrating through MEAN_CONTACT.
            # This preserves the requested no-skating semantics for genuine
            # support while avoiding fabricated support from near-ground feet.
            full_modes = {
                side: (
                    FootContactMode.FULL_CONTACT
                    if contacts[side] and self.config.full_foot_contact and support_lock_allowed[side]
                    else FootContactMode.MEAN_CONTACT
                    if contacts[side]
                    else FootContactMode.SWING
                )
                for side in ("left", "right")
            }
            base_starts: list[tuple[str, np.ndarray]] = [("previous_solution", qpos.copy())]
            for label, candidate_start in (
                (
                    "validated_safety_frame_fallback",
                    None if safety_qpos_seed is None else safety_qpos_seed[frame],
                ),
                ("seed_delta_transport_fallback", transported_seed_start),
                (
                    "absolute_frame_seed_fallback",
                    None if qpos_seed is None else qpos_seed[frame],
                ),
            ):
                if candidate_start is None:
                    continue
                if any(
                    np.linalg.norm(
                        differentiate_selected(
                            self.model,
                            existing,
                            candidate_start,
                            self.dofs,
                        )
                    )
                    <= 1.0e-8
                    for _, existing in base_starts
                ):
                    continue
                base_starts.append((label, np.asarray(candidate_start).copy()))

            candidates: list[
                tuple[
                    np.ndarray,
                    dict[str, Any],
                    dict[str, np.ndarray],
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                ]
            ] = []
            candidate_modes: list[dict[str, FootContactMode]] = []

            def solve_mode_candidates(
                modes: dict[str, FootContactMode],
                mode_starts: list[tuple[str, np.ndarray]],
                *,
                stop_after_feasible: bool,
                frame_index: int = frame,
                frame_targets: dict[str, np.ndarray] = targets,
                frame_contacts: dict[str, bool] = contacts,
                frame_precontact: dict[str, float] = precontact,
                frame_balance_preview_contacts: dict[str, bool] = (balance_preview_contacts),
                frame_balance_preview_scale: float = balance_preview_scale,
                previous_qpos: np.ndarray | None = previous,
                previous_previous_qpos: np.ndarray | None = previous_previous,
                heel_heights: dict[str, float] | None = previous_heel_heights,
                previous_heel_heights_2: dict[str, float] | None = (previous_previous_heel_heights),
                candidate_output: list[
                    tuple[
                        np.ndarray,
                        dict[str, Any],
                        dict[str, np.ndarray],
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                    ]
                ] = candidates,
                candidate_mode_output: list[dict[str, FootContactMode]] = candidate_modes,
                frame_stance_target: _ObjectRelativeStanceTarget | None = (
                    object_relative_stance_targets[frame]
                ),
            ) -> list[int]:
                indices: list[int] = []
                for label, start in mode_starts:
                    # Frame zero has no q[t-1], but it still needs a branch
                    # acquisition trust region.  Without one, all velocity/
                    # root-step constraints silently disappear and an SQP
                    # start that is only millimetres from the wrist target may
                    # rotate the entire robot into another IK branch.  Treat
                    # each numerical start as the acquisition reference on the
                    # first frame; later frames retain the true previous pose.
                    candidate_previous = (
                        previous_qpos
                        if previous_qpos is not None
                        else np.asarray(start, dtype=np.float64)
                        if self.config.enforce_velocity_limits
                        else None
                    )
                    solve_candidate = (
                        self._acquire_initial_frame_candidate
                        if frame_index == 0 and self.config.initialize_from_constraints
                        else self._solve_frame_candidate
                    )
                    candidate = solve_candidate(
                        start,
                        label=label,
                        targets=frame_targets,
                        interaction=interaction_frames[frame_index],
                        anchors=anchors_per_frame[frame_index],
                        normalized_human=normalized_human[frame_index],
                        contacts=frame_contacts,
                        precontact=frame_precontact,
                        balance_preview_contacts=(frame_balance_preview_contacts),
                        balance_preview_scale=frame_balance_preview_scale,
                        previous=candidate_previous,
                        previous_previous=previous_previous_qpos,
                        qpos_nominal=qpos_nominal,
                        torso_relative_offset=torso_relative_offset,
                        object_relative_stance_target=frame_stance_target,
                        dt=wrist_targets.dt,
                        foot_contact_modes=modes,
                        foot_anchors=support_anchors,
                        previous_heel_heights=heel_heights,
                        previous_previous_heel_heights=previous_heel_heights_2,
                    )
                    indices.append(len(candidate_output))
                    candidate_output.append(candidate)
                    candidate_mode_output.append(dict(modes))
                    if stop_after_feasible and bool(candidate[1]["frame_feasible"]):
                        break
                return indices

            # With a human-yaw prior, compare every established numerical
            # branch.  The legacy fast path still stops at the first feasible
            # branch when this opt-in prior is disabled.
            yaw_prior_active_this_frame = bool(
                self.config.waist_yaw_prior_weight > 0.0
                and self.config.initial_root_backward_offset_m <= 0.0
                and (
                    not self.config.lock_support_foot_pose
                    or (not any(contacts.values()) and max(precontact.values(), default=0.0) <= 0.0)
                )
            )
            safety_transition_active = bool(
                safety_qpos_seed is not None
                and not initial_backward_offset_pending
                and not initial_backward_offset_applied
            )
            safety_recovery_active = safety_transition_active
            contact_anchor_acquisition_active = any(contact_onset.values())
            stop_after_first_feasible = not (
                yaw_prior_active_this_frame or safety_transition_active or contact_anchor_acquisition_active
            )
            full_indices = solve_mode_candidates(
                full_modes,
                base_starts,
                stop_after_feasible=stop_after_first_feasible,
            )
            feasible_full_indices = [
                index for index in full_indices if bool(candidates[index][1]["frame_feasible"])
            ]

            def transition_candidate_score(
                index: int,
                *,
                candidate_values: list[
                    tuple[
                        np.ndarray,
                        dict[str, Any],
                        dict[str, np.ndarray],
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                    ]
                ] = candidates,
                recovery_active: bool = safety_recovery_active,
                frame_index: int = frame,
                safety_trajectory: np.ndarray | None = safety_qpos_seed,
                frame_contact_onset: dict[str, bool] = contact_onset,
            ) -> tuple[float, ...]:
                score = self._candidate_score(candidate_values[index][1])
                if any(frame_contact_onset.values()):
                    diagnostics_value = candidate_values[index][1]
                    sigma_reserve = (
                        float(diagnostics_value["minimum_arm_singular_value"])
                        if self.config.natural_arm_reach
                        else 0.0
                    )
                    support_margin = float(diagnostics_value["com_support_margin_m"])
                    if not np.isfinite(support_margin):
                        support_margin = -np.inf
                    # At a new hard anchor, all currently feasible starts are
                    # not equivalent: choose one with manipulability and COM
                    # interior reserve so the fixed stance remains feasible as
                    # the exact wrist target advances.  These terms come only
                    # after wrist/robot/foot/COM pass-fail fields.
                    score = (
                        *score[:8],
                        -sigma_reserve,
                        -support_margin,
                        *score[8:],
                    )
                if not recovery_active or safety_trajectory is None:
                    return score
                safety_distance = float(
                    np.linalg.norm(
                        differentiate_selected(
                            self.model,
                            safety_trajectory[frame_index],
                            candidate_values[index][0],
                            self.dofs,
                        )
                    )
                )
                # All hard wrist/robot/foot pass-fail terms remain ahead of
                # this distance.  Once they pass, move toward the validated
                # branch during pre-contact instead of ranking nanometre-scale
                # wrist residual differences as meaningful motion quality.
                return (*score[:6], safety_distance, *score[6:])

            best_full_index = min(
                full_indices,
                key=transition_candidate_score,
            )

            held_toe_sides = [
                side
                for side in ("left", "right")
                if contacts[side]
                and previous_contact_modes[side] == FootContactMode.TOE_CONTACT
                and (
                    toe_contact_ages[side] < self.config.toe_contact_min_duration_frames
                    or (
                        previous_heel_heights is not None
                        and previous_heel_heights[side] > self.config.toe_contact_exit_heel_height_m
                    )
                )
            ]
            selectable_indices: list[int] = []
            attempted_mode_keys = {
                tuple(candidate_modes[index][side] for side in ("left", "right")) for index in full_indices
            }

            if held_toe_sides:
                held_modes = dict(full_modes)
                for side in held_toe_sides:
                    held_modes[side] = FootContactMode.TOE_CONTACT
                held_starts = [
                    (
                        "toe_hysteresis_from_previous_solution",
                        base_starts[0][1].copy(),
                    ),
                    (
                        "toe_hysteresis_from_best_full_contact",
                        candidates[best_full_index][0].copy(),
                    ),
                ]
                held_indices = solve_mode_candidates(
                    held_modes,
                    held_starts,
                    stop_after_feasible=stop_after_first_feasible,
                )
                attempted_mode_keys.add(tuple(held_modes[side] for side in ("left", "right")))
                selectable_indices.extend(
                    index for index in held_indices if bool(candidates[index][1]["frame_feasible"])
                )
                if not selectable_indices:
                    selectable_indices.extend(feasible_full_indices)
            else:
                selectable_indices.extend(feasible_full_indices)

            need_toe_fallback = (
                not selectable_indices
                and self.config.full_foot_contact
                and self.config.allow_tiptoe_fallback
                and any(contacts.values())
            )
            if need_toe_fallback:
                contacting_sides = [side for side in ("left", "right") if contacts[side]]
                toe_subsets: list[tuple[str, ...]] = [(side,) for side in contacting_sides]
                if len(contacting_sides) == 2:
                    toe_subsets.append(tuple(contacting_sides))
                for toe_sides in toe_subsets:
                    toe_modes = dict(full_modes)
                    for side in toe_sides:
                        toe_modes[side] = FootContactMode.TOE_CONTACT
                    mode_key = tuple(toe_modes[side] for side in ("left", "right"))
                    if mode_key in attempted_mode_keys:
                        continue
                    attempted_mode_keys.add(mode_key)
                    side_label = "_".join(toe_sides)
                    toe_starts: list[tuple[str, np.ndarray]] = [
                        (
                            f"toe_{side_label}_from_best_full_contact",
                            candidates[best_full_index][0].copy(),
                        )
                    ]
                    for base_label, base_start in base_starts:
                        if any(
                            np.linalg.norm(
                                differentiate_selected(
                                    self.model,
                                    existing_start,
                                    base_start,
                                    self.dofs,
                                )
                            )
                            <= 1.0e-8
                            for _, existing_start in toe_starts
                        ):
                            continue
                        toe_starts.append((f"toe_{side_label}_from_{base_label}", base_start.copy()))
                    toe_indices = solve_mode_candidates(
                        toe_modes,
                        toe_starts,
                        stop_after_feasible=stop_after_first_feasible,
                    )
                    selectable_indices.extend(
                        index for index in toe_indices if bool(candidates[index][1]["frame_feasible"])
                    )

            selection_pool = selectable_indices or list(range(len(candidates)))
            selected_index = min(
                selection_pool,
                key=transition_candidate_score,
            )
            (
                qpos,
                frame_diagnostics,
                actual,
                target_vertices,
                center,
                polygon,
            ) = candidates[selected_index]
            selected_modes = candidate_modes[selected_index]

            # Once the first frame of a contact interval has found a feasible
            # placement, freeze that placement for the rest of the interval.
            # A toe-mode acquisition keeps the pre-solve forefoot anchor so
            # that heel lift cannot be disguised as horizontal foot motion.
            for side in ("left", "right"):
                if not contacts[side]:
                    continue
                anchor = support_anchors[side]
                if anchor is None or anchor.locked:
                    continue
                if not bool(frame_diagnostics["frame_feasible"]):
                    # Do not freeze an interval around a failed acquisition.
                    # Keeping the candidate anchor unlocked lets the next
                    # frame continue searching foot XY/yaw inside the exact
                    # wrist manifold instead of permanently inheriting the
                    # first infeasible support placement.
                    continue
                if not support_lock_allowed[side]:
                    # Ground-completion and overlap contacts are deliberately
                    # lower confidence than a stationary observed contact.
                    # They contribute ground/support constraints immediately,
                    # but do not become a no-skating world anchor until the
                    # original detector confirms a stationary interval.
                    continue
                if not self.config.lock_support_foot_pose:
                    # Keep interval metadata for diagnostics, but do not
                    # silently turn the explicit no-lock ablation back into a
                    # world-pose constraint after its first contact frame.
                    continue
                if selected_modes[side] == FootContactMode.FULL_CONTACT:
                    support_anchors[side] = self._make_support_foot_anchor(
                        qpos,
                        side,
                        interval_start_index=anchor.interval_start_index,
                        interval_start_frame_id=anchor.interval_start_frame_id,
                        locked=True,
                    )
                else:
                    support_anchors[side] = replace(anchor, locked=True)

            self._forward(qpos)
            frame_diagnostics.update(
                self._hard_foot_metrics(
                    contacts,
                    foot_contact_modes=selected_modes,
                    foot_anchors=support_anchors,
                )
            )
            frame_diagnostics["foot_contact_mode"] = "/".join(
                selected_modes[side].value for side in ("left", "right")
            )
            frame_diagnostics["tiptoe_fallback_used"] = any(
                mode == FootContactMode.TOE_CONTACT for mode in selected_modes.values()
            )
            frame_diagnostics.update(
                {
                    "active_max_arm_step_rad": self._active_max_arm_step_rad,
                    "balance_preview_left_contact": bool(balance_preview_contacts["left"]),
                    "balance_preview_right_contact": bool(balance_preview_contacts["right"]),
                    "balance_preview_scale": balance_preview_scale,
                    "left_support_lock_allowed": bool(support_lock_allowed["left"]),
                    "right_support_lock_allowed": bool(support_lock_allowed["right"]),
                    "left_support_lock_allowed_raw": bool(raw_support_lock_allowed["left"]),
                    "right_support_lock_allowed_raw": bool(raw_support_lock_allowed["right"]),
                    "left_support_anchor_release_preview": bool(
                        raw_support_lock_allowed["left"] and not support_lock_allowed["left"]
                    ),
                    "right_support_anchor_release_preview": bool(
                        raw_support_lock_allowed["right"] and not support_lock_allowed["right"]
                    ),
                }
            )
            frame_diagnostics["initial_root_backward_offset_applied_m"] = (
                float(self.config.initial_root_backward_offset_m) if initial_backward_offset_applied else 0.0
            )
            frame_diagnostics["initial_root_backward_direction_offset_rad"] = float(
                self.config.initial_root_backward_direction_offset_rad
            )
            for side in ("left", "right"):
                anchor = support_anchors[side]
                if anchor is None:
                    frame_diagnostics.update(
                        {
                            f"{side}_support_interval_start_index": -1,
                            f"{side}_support_interval_start_frame_id": -1,
                            f"{side}_support_anchor_locked": False,
                        }
                    )
                    continue
                toe_center = np.mean(anchor.toe_points_world, axis=0)
                frame_diagnostics.update(
                    {
                        f"{side}_support_interval_start_index": (anchor.interval_start_index),
                        f"{side}_support_interval_start_frame_id": (anchor.interval_start_frame_id),
                        f"{side}_support_anchor_locked": bool(anchor.locked),
                        f"{side}_toe_anchor_x_m": float(toe_center[0]),
                        f"{side}_toe_anchor_y_m": float(toe_center[1]),
                        f"{side}_toe_anchor_z_m": float(toe_center[2] - G1_SOLE_RADIUS_M),
                    }
                )
            self._update_frame_constraint_flags(frame_diagnostics)

            best_full_diagnostics = candidates[best_full_index][1]
            frame_diagnostics.update(
                {
                    "full_contact_counterfactual_tested": True,
                    "full_contact_counterfactual_feasible": bool(best_full_diagnostics["frame_feasible"]),
                    "full_contact_counterfactual_wrist_satisfied": bool(
                        best_full_diagnostics["wrist_hard_constraint_satisfied"]
                    ),
                    "full_contact_counterfactual_wrist_position_error_m": float(
                        best_full_diagnostics["wrist_max_position_error_m"]
                    ),
                    "full_contact_counterfactual_wrist_rotation_error_rad": float(
                        best_full_diagnostics["wrist_max_rotation_error_rad"]
                    ),
                    "toe_rise_necessary_for_feasibility": bool(
                        frame_diagnostics["tiptoe_fallback_used"]
                        and not best_full_diagnostics["frame_feasible"]
                    ),
                    "toe_rise_hysteresis_active": bool(held_toe_sides),
                    "candidate_attempts": [
                        {
                            "label": candidate[1]["numerical_start"],
                            "left_mode": candidate_modes[index]["left"].value,
                            "right_mode": candidate_modes[index]["right"].value,
                            "feasible": bool(candidate[1]["frame_feasible"]),
                            "wrist_position_error_m": float(candidate[1]["wrist_max_position_error_m"]),
                            "wrist_rotation_error_rad": float(candidate[1]["wrist_max_rotation_error_rad"]),
                            "reason": candidate[1].get("infeasible_reason"),
                        }
                        for index, candidate in enumerate(candidates)
                    ],
                }
            )
            frame_diagnostics["numerical_start_count"] = len(candidates)
            frame_diagnostics["selected_numerical_start"] = frame_diagnostics["numerical_start"]
            frame_diagnostics.update(
                {
                    "frame_index": frame,
                    "frame_id": int(wrist_targets.frames[frame]),
                    "left_contact": bool(contacts["left"]),
                    "right_contact": bool(contacts["right"]),
                    "left_precontact_phase": float(precontact["left"]),
                    "right_precontact_phase": float(precontact["right"]),
                    "source_human_ground_z_m": float(source_ground_heights[frame]),
                    "target_robot_ground_z_m": float(self.config.ground_z),
                }
            )
            frame_diagnostics.update(
                self._object_relative_stance_metrics(
                    qpos,
                    object_relative_stance_targets[frame],
                )
            )
            for side in ("left", "right"):
                if selected_modes[side] == FootContactMode.TOE_CONTACT:
                    toe_contact_ages[side] = (
                        toe_contact_ages[side] + 1
                        if previous_contact_modes[side] == FootContactMode.TOE_CONTACT
                        else 1
                    )
                else:
                    toe_contact_ages[side] = 0
                frame_diagnostics[f"{side}_toe_contact_age_frames"] = int(toe_contact_ages[side])
            previous_contact_modes = dict(selected_modes)
            qpos_output[frame] = qpos
            diagnostics.append(frame_diagnostics)
            if frame_callback is not None:
                frame_callback(frame, qpos.copy(), dict(frame_diagnostics))
            robot_keypoints_output[frame] = target_vertices[: len(KEYPOINT_NAMES)]
            target_vertices_output.append(target_vertices)
            wrist_actual_output["left"][frame] = actual["left"]
            wrist_actual_output["right"][frame] = actual["right"]
            com_output[frame] = center
            support_output.append(polygon)
            if not bool(frame_diagnostics["frame_feasible"]):
                feasible = False
                if self.config.fail_on_infeasible:
                    raise HardConstraintInfeasibleError(
                        (
                            "Hard retargeting constraints are infeasible at "
                            f"frame index {frame} (source frame {int(wrist_targets.frames[frame])})"
                        ),
                        frame_index=frame,
                        frame_id=int(wrist_targets.frames[frame]),
                        diagnostics=frame_diagnostics,
                    )

        self._add_motion_diagnostics(
            qpos_output,
            diagnostics,
            wrist_targets.dt,
            {"left": wrist_targets.left, "right": wrist_targets.right},
            normalized_human,
            torso_relative_offset,
        )
        summary = self._summarize(diagnostics, morphology.as_dict(), foot_contacts, feasible)
        return RetargetingResult(
            qpos=qpos_output,
            frames=wrist_targets.frames.copy(),
            diagnostics=diagnostics,
            summary=summary,
            human_keypoints=human_keypoints,
            normalized_human_keypoints=normalized_human,
            robot_keypoints=robot_keypoints_output,
            source_interaction_vertices=source_vertices_per_frame,
            target_interaction_vertices=target_vertices_output,
            interaction_edges=[frame.edges for frame in interaction_frames],
            wrist_targets={"left": wrist_targets.left.copy(), "right": wrist_targets.right.copy()},
            wrist_actual=wrist_actual_output,
            contacts=foot_contacts,
            com=com_output,
            support_polygons=support_output,
            morphology_scales=morphology.as_dict(),
            feasible=feasible,
        )
