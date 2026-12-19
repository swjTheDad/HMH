"""Diagnostics equations for the accepted grounded Omni solver."""

from __future__ import annotations

from ._common import (
    G1_SOLE_HEEL_INDICES,
    G1_SOLE_RADIUS_M,
    G1_SOLE_TOE_INDICES,
    Any,
    FootContactMode,
    FootContactSchedule,
    InteractionFrame,
    Rotation,
    _heading_yaw,
    _pelvis_frame,
    _SupportFootAnchor,
    _torso_frame,
    _wrap_angle,
    differentiate_selected,
    linearize_collisions,
    np,
    point_position,
    point_rotation,
    sole_points_and_jacobians,
)


class DiagnosticsMixin:
    """Diagnostics component; state is owned by the solver instance."""

    def _hard_foot_metrics(
        self,
        contacts: dict[str, bool],
        *,
        foot_contact_mode: str | FootContactMode | None = None,
        foot_contact_modes: dict[str, str | FootContactMode] | None = None,
        foot_anchors: dict[str, _SupportFootAnchor | None] | None = None,
    ) -> dict[str, Any]:
        modes = self._resolve_foot_contact_modes(
            contacts,
            foot_contact_mode=foot_contact_mode,
            foot_contact_modes=foot_contact_modes,
        )
        metrics: dict[str, Any] = {}
        maximum_contact_error = 0.0
        maximum_penetration = 0.0
        maximum_heel_lift = 0.0
        maximum_heel_lift_violation = 0.0
        maximum_tiptoe_angle = 0.0
        maximum_tiptoe_angle_violation = 0.0
        maximum_horizontal_drift = 0.0
        maximum_toe_anchor_drift = 0.0
        maximum_anchor_position_error = 0.0
        maximum_yaw_drift = 0.0
        for side, body in self.foot_body_ids.items():
            points, _ = sole_points_and_jacobians(
                self.model,
                self.data,
                body,
                self.dofs,
            )
            clearances = points[:, 2] - G1_SOLE_RADIUS_M - self.config.ground_z
            penetration = float(np.max(np.maximum(-clearances, 0.0)))
            maximum_penetration = max(maximum_penetration, penetration)
            toe_error = float(np.max(np.abs(clearances[G1_SOLE_TOE_INDICES])))
            heel_clearances = clearances[G1_SOLE_HEEL_INDICES]
            heel_height_mean = float(np.mean(heel_clearances))
            heel_lift = float(np.max(heel_clearances))
            mode = modes[side]
            anchor = None if foot_anchors is None else foot_anchors.get(side)
            heel_lift_violation = (
                max(heel_lift - self.config.max_tiptoe_heel_lift_m, 0.0)
                if mode == FootContactMode.TOE_CONTACT
                else 0.0
            )
            toe_rise_angle = (
                self._toe_rise_angle(side, anchor) if mode == FootContactMode.TOE_CONTACT else 0.0
            )
            toe_angle_violation = (
                max(-toe_rise_angle, toe_rise_angle - self.config.max_tiptoe_angle_rad, 0.0)
                if mode == FootContactMode.TOE_CONTACT
                else 0.0
            )
            horizontal_drift = 0.0
            toe_anchor_drift = 0.0
            anchor_position_error = 0.0
            yaw_drift = 0.0
            if anchor is not None and anchor.locked:
                rotation = np.asarray(self.data.xmat[body], dtype=np.float64).reshape(3, 3)
                relative = anchor.foot_rotation_world.T @ rotation
                yaw_drift = abs(float(Rotation.from_matrix(relative).as_euler("xyz", degrees=False)[2]))
                if mode == FootContactMode.FULL_CONTACT:
                    point_errors = points - anchor.sole_points_world
                    horizontal_drift = float(np.max(np.linalg.norm(point_errors[:, :2], axis=1)))
                    anchor_position_error = float(np.max(np.linalg.norm(point_errors, axis=1)))
                elif mode == FootContactMode.TOE_CONTACT:
                    toe_point_errors = points[G1_SOLE_TOE_INDICES] - anchor.toe_points_world
                    horizontal_drift = float(np.max(np.linalg.norm(toe_point_errors[:, :2], axis=1)))
                    toe_anchor_drift = float(np.max(np.linalg.norm(toe_point_errors, axis=1)))
                    anchor_position_error = toe_anchor_drift

            if mode == FootContactMode.TOE_CONTACT:
                contact_error = toe_error
                maximum_heel_lift = max(maximum_heel_lift, heel_lift)
                maximum_heel_lift_violation = max(
                    maximum_heel_lift_violation,
                    heel_lift_violation,
                )
                maximum_tiptoe_angle = max(maximum_tiptoe_angle, max(toe_rise_angle, 0.0))
                maximum_tiptoe_angle_violation = max(
                    maximum_tiptoe_angle_violation,
                    toe_angle_violation,
                )
            else:
                contact_error = float(np.max(np.abs(clearances))) if contacts[side] else 0.0
            maximum_contact_error = max(maximum_contact_error, contact_error)
            maximum_horizontal_drift = max(maximum_horizontal_drift, horizontal_drift)
            maximum_toe_anchor_drift = max(maximum_toe_anchor_drift, toe_anchor_drift)
            maximum_anchor_position_error = max(
                maximum_anchor_position_error,
                anchor_position_error,
            )
            maximum_yaw_drift = max(maximum_yaw_drift, yaw_drift)
            rotation = np.asarray(self.data.xmat[body], dtype=np.float64).reshape(3, 3)
            euler = Rotation.from_matrix(rotation).as_euler("xyz", degrees=False)
            metrics.update(
                {
                    f"{side}_foot_contact": float(contacts[side]),
                    f"{side}_contact_mode": mode.value,
                    f"{side}_foot_height_error_m": contact_error,
                    f"{side}_foot_ground_penetration_m": penetration,
                    f"{side}_foot_roll_rad": float(euler[0]),
                    f"{side}_foot_pitch_rad": float(euler[1]),
                    f"{side}_toe_height_error_m": toe_error if contacts[side] else 0.0,
                    f"{side}_heel_clearance_min_m": (
                        float(np.min(heel_clearances)) if contacts[side] else 0.0
                    ),
                    f"{side}_heel_clearance_max_m": heel_lift if contacts[side] else 0.0,
                    f"{side}_heel_height_m": heel_height_mean if contacts[side] else 0.0,
                    f"{side}_tiptoe_heel_lift_violation_m": heel_lift_violation,
                    f"{side}_toe_rise_angle_rad": toe_rise_angle,
                    f"{side}_toe_rise_angle_violation_rad": toe_angle_violation,
                    f"{side}_support_horizontal_drift_m": horizontal_drift,
                    f"{side}_toe_anchor_drift_m": toe_anchor_drift,
                    f"{side}_support_anchor_position_error_m": anchor_position_error,
                    f"{side}_support_yaw_drift_rad": yaw_drift,
                }
            )
        metrics["maximum_contact_foot_height_error_m"] = maximum_contact_error
        metrics["maximum_ground_penetration_m"] = maximum_penetration
        metrics["maximum_tiptoe_heel_lift_m"] = maximum_heel_lift
        metrics["maximum_tiptoe_heel_lift_violation_m"] = maximum_heel_lift_violation
        metrics["maximum_tiptoe_angle_rad"] = maximum_tiptoe_angle
        metrics["maximum_tiptoe_angle_violation_rad"] = maximum_tiptoe_angle_violation
        metrics["maximum_support_foot_horizontal_drift_m"] = maximum_horizontal_drift
        metrics["maximum_toe_anchor_drift_m"] = maximum_toe_anchor_drift
        metrics["maximum_support_anchor_position_error_m"] = maximum_anchor_position_error
        metrics["maximum_support_foot_yaw_drift_rad"] = maximum_yaw_drift
        return metrics

    def _feasibility_metrics(
        self,
        qpos: np.ndarray,
        previous: np.ndarray | None,
        dt: float,
    ) -> dict[str, float]:
        joint_violations = []
        joint_soft_margin_intrusions = []
        for joint in self.joints:
            value = float(qpos[joint.qpos_address])
            joint_violations.append(max(joint.lower - value, value - joint.upper, 0.0))
            half_range = 0.5 * (joint.upper - joint.lower)
            margin = min(self.config.joint_limit_soft_margin_rad, half_range)
            distance = min(value - joint.lower, joint.upper - value)
            joint_soft_margin_intrusions.append(max(margin - distance, 0.0))
        collision_minimum = self.config.collision_detection_distance_m
        collision_violation = 0.0
        collision_count = 0
        if self.collision_pairs:
            collisions = linearize_collisions(
                self.model,
                self.data,
                self.collision_pairs,
                self.dofs,
                detection_distance=self.config.collision_detection_distance_m,
            )
            for collision in collisions:
                collision_minimum = min(collision_minimum, collision.distance)
                violation = max(0.0, self.config.collision_margin_m - collision.distance)
                collision_violation = max(collision_violation, violation)
                collision_count += int(violation > self.config.collision_tolerance_m)
        if self.scene_constraints is not None:
            scene_metrics = self.scene_constraints.measure(qpos)
            collision_violation = max(collision_violation, scene_metrics["maximum_violation_m"])
            collision_count += scene_metrics["violation_count"]
        velocity_max = 0.0
        velocity_violation = 0.0
        velocity_violation_count = 0
        waist_step_max = 0.0
        waist_step_violation = 0.0
        root_translation_step = 0.0
        root_translation_step_violation = 0.0
        root_rotation_step = 0.0
        root_rotation_step_violation = 0.0
        if previous is not None:
            displacement = differentiate_selected(self.model, previous, qpos, self.dofs)
            velocity = displacement / dt
            velocity_max = float(np.max(np.abs(velocity)))
            root_translation_step = float(np.linalg.norm(displacement[self._root_translation_local_columns]))
            root_rotation_step = float(np.linalg.norm(displacement[self._root_rotation_local_columns]))
            if self.config.max_root_translation_step_m > 0.0:
                root_translation_step_violation = max(
                    root_translation_step - self.config.max_root_translation_step_m,
                    0.0,
                )
            if self.config.max_root_rotation_step_rad > 0.0:
                root_rotation_step_violation = max(
                    root_rotation_step - self.config.max_root_rotation_step_rad,
                    0.0,
                )
            for local, dof in enumerate(self.dofs.tolist()):
                step_limit = self._maximum_dof_step(int(dof), dt)
                limit = step_limit / dt
                excess = abs(float(velocity[local])) - limit
                velocity_violation = max(velocity_violation, excess)
                velocity_violation_count += int(excess > 1.0e-6)
                if int(dof) in self._waist_dofs:
                    step = abs(float(displacement[local]))
                    waist_step_max = max(waist_step_max, step)
                    waist_step_violation = max(waist_step_violation, step - step_limit)
        return {
            "joint_limit_violation_count": int(
                np.count_nonzero(np.asarray(joint_violations) > self.config.joint_limit_tolerance_rad)
            ),
            "maximum_joint_limit_violation_rad": float(max(joint_violations, default=0.0)),
            "maximum_joint_limit_soft_margin_intrusion_rad": float(
                max(joint_soft_margin_intrusions, default=0.0)
            ),
            "collision_violation_count": int(collision_count),
            "maximum_collision_violation_m": float(collision_violation),
            "minimum_collision_distance_m": float(collision_minimum),
            "maximum_abs_q_velocity": velocity_max,
            "maximum_velocity_violation": float(max(velocity_violation, 0.0)),
            "velocity_violation_count": int(velocity_violation_count),
            "maximum_waist_step_rad": float(waist_step_max),
            "maximum_waist_step_violation_rad": float(max(waist_step_violation, 0.0)),
            "root_translation_step_m": root_translation_step,
            "root_translation_step_violation_m": root_translation_step_violation,
            "root_rotation_step_rad": root_rotation_step,
            "root_rotation_step_violation_rad": root_rotation_step_violation,
        }

    def _update_frame_constraint_flags(self, metrics: dict[str, Any]) -> None:
        """Refresh the hierarchical hard-constraint verdict in-place."""

        wrist_ok = (
            metrics["wrist_max_position_error_m"] <= self.config.position_tolerance_m
            and metrics["wrist_max_rotation_error_rad"] <= self.config.rotation_tolerance_rad
        )
        support_lock_ok = (
            metrics["maximum_support_anchor_position_error_m"]
            <= self.config.support_anchor_position_tolerance_m + 1.0e-9
            and metrics["maximum_support_foot_yaw_drift_rad"]
            <= self.config.support_anchor_rotation_tolerance_rad + 1.0e-9
        )
        contact_ok = (
            metrics["maximum_contact_foot_height_error_m"] <= self.config.contact_height_tolerance_m + 1.0e-9
            and metrics["maximum_tiptoe_heel_lift_violation_m"]
            <= self.config.penetration_tolerance_m + 1.0e-9
            and support_lock_ok
            and metrics["maximum_tiptoe_angle_violation_rad"] <= self.config.rotation_tolerance_rad + 1.0e-9
        )
        penetration_ok = (
            metrics["maximum_ground_penetration_m"] <= self.config.penetration_tolerance_m + 1.0e-9
        )
        joint_ok = (
            metrics["maximum_joint_limit_violation_rad"] <= self.config.joint_limit_tolerance_rad + 1.0e-9
        )
        collision_ok = (
            not self.config.enforce_collision
            or metrics["maximum_collision_violation_m"] <= self.config.collision_tolerance_m + 1.0e-9
        )
        velocity_ok = not self.config.enforce_velocity_limits or (
            metrics["maximum_velocity_violation"] <= 1.0e-4 + 1.0e-9
            and metrics["root_translation_step_violation_m"] <= 2.0e-6 + 1.0e-9
            and metrics["root_rotation_step_violation_rad"] <= 2.0e-6 + 1.0e-9
        )
        balance_margin = float(metrics["com_support_margin_m"])
        balance_ok = (
            not self.config.enforce_com_support_constraint
            or not np.isfinite(balance_margin)
            or balance_margin
            >= self.config.minimum_com_support_margin_m - self.config.com_support_constraint_tolerance_m
        )
        arm_comfort_ok = not self.config.natural_arm_reach or (
            (
                not self.config.enforce_arm_manipulability_constraint
                or metrics["minimum_arm_singular_value"]
                >= self.config.arm_hard_minimum_singular_value - self.config.arm_manipulability_tolerance
            )
            and (
                not self.config.enforce_arm_reach_reserve_constraint
                or metrics["maximum_arm_hard_reach_reserve_violation"] <= 1.0e-7
            )
            and (
                not self.config.enforce_arm_joint_margin_constraint
                or metrics["maximum_arm_hard_joint_margin_violation_rad"]
                <= self.config.joint_limit_tolerance_rad + 1.0e-9
            )
            and (
                not self.config.enforce_arm_elbow_hyperextension_constraint
                or metrics["maximum_arm_elbow_hyperextension_violation_rad"]
                <= self.config.joint_limit_tolerance_rad + 1.0e-9
            )
            and (
                not self.config.enforce_arm_workspace_constraint
                or metrics["maximum_arm_workspace_violation_m"] <= self.config.position_tolerance_m + 1.0e-9
            )
            and (
                not self.config.enforce_arm_upper_arm_front_constraint
                or metrics["maximum_arm_upper_arm_front_violation"] <= 2.0e-6
            )
        )
        torso_facing_ok = (
            not self.config.enforce_torso_facing_constraint
            or float(metrics.get("torso_human_forward_cos", 1.0))
            >= self.config.minimum_torso_human_forward_cos - 2.0e-6
        )
        metrics.update(
            {
                "wrist_hard_constraint_satisfied": bool(wrist_ok),
                "foot_contact_constraint_satisfied": bool(contact_ok),
                "support_foot_lock_satisfied": bool(support_lock_ok),
                "ground_nonpenetration_satisfied": bool(penetration_ok),
                "joint_limit_constraint_satisfied": bool(joint_ok),
                "collision_constraint_satisfied": bool(collision_ok),
                "velocity_constraint_satisfied": bool(velocity_ok),
                "com_support_constraint_satisfied": bool(balance_ok),
                "arm_comfort_constraint_satisfied": bool(arm_comfort_ok),
                "torso_facing_constraint_satisfied": bool(torso_facing_ok),
                "frame_feasible": bool(
                    wrist_ok
                    and contact_ok
                    and penetration_ok
                    and joint_ok
                    and collision_ok
                    and velocity_ok
                    and balance_ok
                    and arm_comfort_ok
                    and torso_facing_ok
                ),
            }
        )

    def _frame_diagnostics(
        self,
        qpos: np.ndarray,
        targets: dict[str, np.ndarray],
        contacts: dict[str, bool],
        precontact: dict[str, float],
        previous: np.ndarray | None,
        dt: float,
        interaction: InteractionFrame,
        anchors: np.ndarray,
        solver_info: dict[str, Any],
        normalized_human: np.ndarray,
        torso_relative_offset: np.ndarray | None,
        *,
        foot_contact_mode: str | FootContactMode | None = None,
        foot_contact_modes: dict[str, str | FootContactMode] | None = None,
        foot_anchors: dict[str, _SupportFootAnchor | None] | None = None,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, float]:
        modes = self._resolve_foot_contact_modes(
            contacts,
            foot_contact_mode=foot_contact_mode,
            foot_contact_modes=foot_contact_modes,
        )
        _, _, wrist_metrics, actual = self._wrist_residual_jacobian(qpos, targets)
        arm_metrics = self._arm_naturalness_metrics()
        arm_metrics.update(self._arm_elbow_geometry_system(normalized_human)[2])
        arm_metrics.update(self._arm_workspace_state()[0])
        foot_metrics = self._hard_foot_metrics(
            contacts,
            foot_contact_modes=modes,
            foot_anchors=foot_anchors,
        )
        feasibility_metrics = self._feasibility_metrics(qpos, previous, dt)
        _, _, target_vertices, interaction_energy = self._interaction_system(interaction, anchors)
        _, _, center, polygon, balance_margin = self._balance_system(
            contacts,
            foot_contact_modes=modes,
        )
        position_errors = [
            wrist_metrics["left_wrist_position_error_m"],
            wrist_metrics["right_wrist_position_error_m"],
        ]
        rotation_errors = [
            wrist_metrics["left_wrist_rotation_error_rad"],
            wrist_metrics["right_wrist_rotation_error_rad"],
        ]
        yaw_metrics = self._waist_yaw_tracking_metrics(
            normalized_human,
            torso_relative_offset,
        )
        facing = self._torso_facing_state(normalized_human)
        torso_human_forward_cos = float("nan") if facing is None else float(facing[0])
        torso_facing_violation = (
            0.0
            if facing is None
            else max(
                self.config.minimum_torso_human_forward_cos - torso_human_forward_cos,
                0.0,
            )
        )
        contact_available = bool(
            not self.config.lock_support_foot_pose
            or (not any(contacts.values()) and max(precontact.values(), default=0.0) <= 0.0)
        )
        reachback_gate = bool(self.config.initial_root_backward_offset_m <= 0.0)
        yaw_metrics["waist_yaw_prior_contact_available"] = float(contact_available)
        yaw_metrics["waist_yaw_prior_effective_scale"] = float(contact_available and reachback_gate)
        yaw_metrics["waist_yaw_prior_disabled_by_initial_reachback"] = float(not reachback_gate)
        metrics: dict[str, Any] = {
            **wrist_metrics,
            **arm_metrics,
            **foot_metrics,
            **feasibility_metrics,
            **yaw_metrics,
            **solver_info,
            "wrist_mean_position_error_m": float(np.mean(position_errors)),
            "wrist_max_position_error_m": float(np.max(position_errors)),
            "wrist_mean_rotation_error_rad": float(np.mean(rotation_errors)),
            "wrist_max_rotation_error_rad": float(np.max(rotation_errors)),
            "interaction_energy": float(interaction_energy),
            "com_x_m": float(center[0]),
            "com_y_m": float(center[1]),
            "com_z_m": float(center[2]),
            "com_support_margin_m": float(balance_margin),
            "torso_human_forward_cos": torso_human_forward_cos,
            "torso_facing_constraint_violation": torso_facing_violation,
            "foot_contact_mode": "/".join(modes[side].value for side in ("left", "right")),
            "tiptoe_fallback_used": any(mode == FootContactMode.TOE_CONTACT for mode in modes.values()),
        }
        for side in ("left", "right"):
            anchor = None if foot_anchors is None else foot_anchors.get(side)
            if anchor is None:
                metrics.update(
                    {
                        f"{side}_support_interval_start_index": -1,
                        f"{side}_support_interval_start_frame_id": -1,
                        f"{side}_support_anchor_locked": False,
                    }
                )
                continue
            toe_center = np.mean(anchor.toe_points_world, axis=0)
            metrics.update(
                {
                    f"{side}_support_interval_start_index": anchor.interval_start_index,
                    f"{side}_support_interval_start_frame_id": anchor.interval_start_frame_id,
                    f"{side}_support_anchor_locked": bool(anchor.locked),
                    f"{side}_toe_anchor_x_m": float(toe_center[0]),
                    f"{side}_toe_anchor_y_m": float(toe_center[1]),
                    f"{side}_toe_anchor_z_m": float(toe_center[2] - G1_SOLE_RADIUS_M),
                }
            )
        self._update_frame_constraint_flags(metrics)
        return metrics, actual, target_vertices, center, polygon, balance_margin

    def _add_motion_diagnostics(
        self,
        qpos: np.ndarray,
        diagnostics: list[dict[str, Any]],
        dt: float,
        wrist_targets: dict[str, np.ndarray],
        normalized_human: np.ndarray,
        torso_relative_offset: np.ndarray | None,
    ) -> None:
        velocities = np.zeros((qpos.shape[0], self.dofs.size), dtype=np.float64)
        for frame in range(1, qpos.shape[0]):
            velocities[frame] = (
                differentiate_selected(
                    self.model,
                    qpos[frame - 1],
                    qpos[frame],
                    self.dofs,
                )
                / dt
            )
        accelerations = np.zeros_like(velocities)
        if qpos.shape[0] > 1:
            accelerations[1:] = np.diff(velocities, axis=0) / dt
        joint_step_channels: list[tuple[int, str, str]] = []
        for joint in self.joints:
            dof = int(joint.dof_address)
            if dof in self._arm_dofs:
                group = "arm"
            elif dof in self._leg_dofs:
                group = "leg"
            elif dof in self._waist_dofs:
                group = "waist"
            else:
                group = "other"
            joint_step_channels.append((self._dof_to_local[dof], joint.name, group))
        pelvis = np.zeros((qpos.shape[0], 3), dtype=np.float64)
        human_torso_yaw = np.full(qpos.shape[0], np.nan, dtype=np.float64)
        robot_torso_yaw = np.full(qpos.shape[0], np.nan, dtype=np.float64)
        waist_yaw_error = np.full(qpos.shape[0], np.nan, dtype=np.float64)
        waist_yaw_joint = self._joint_by_name("waist_yaw_joint")
        for frame, row in enumerate(qpos):
            self._forward(row)
            pelvis[frame] = point_position(self.data, self._pelvis_point)
            human_pelvis = _pelvis_frame(normalized_human[frame])
            human_torso = _torso_frame(normalized_human[frame])
            if torso_relative_offset is not None and human_pelvis is not None and human_torso is not None:
                target_relative = human_pelvis.T @ human_torso @ torso_relative_offset
                pelvis_rotation = point_rotation(self.data, self._pelvis_point)
                torso_rotation = point_rotation(self.data, self._chest_point)
                current_relative = pelvis_rotation.T @ torso_rotation
                human_torso_yaw[frame] = _heading_yaw(target_relative)
                robot_torso_yaw[frame] = _heading_yaw(current_relative)
                waist_yaw_error[frame] = _wrap_angle(robot_torso_yaw[frame] - human_torso_yaw[frame])
        pelvis_acceleration = np.zeros_like(pelvis)
        if qpos.shape[0] > 2:
            pelvis_acceleration[2:] = np.diff(pelvis, n=2, axis=0) / (dt**2)
        knee_values = {
            "left": (
                qpos[:, self._left_knee.qpos_address]
                if self._left_knee is not None
                else np.zeros(qpos.shape[0])
            ),
            "right": (
                qpos[:, self._right_knee.qpos_address]
                if self._right_knee is not None
                else np.zeros(qpos.shape[0])
            ),
        }
        wrist_linear_velocity: dict[str, np.ndarray] = {}
        wrist_linear_acceleration: dict[str, np.ndarray] = {}
        wrist_angular_velocity: dict[str, np.ndarray] = {}
        wrist_angular_acceleration: dict[str, np.ndarray] = {}
        heel_velocity: dict[str, np.ndarray] = {}
        heel_acceleration: dict[str, np.ndarray] = {}
        for side in ("left", "right"):
            transforms = np.asarray(wrist_targets[side], dtype=np.float64)
            linear_velocity = np.zeros((qpos.shape[0], 3), dtype=np.float64)
            angular_velocity = np.zeros((qpos.shape[0], 3), dtype=np.float64)
            if qpos.shape[0] > 1:
                linear_velocity[1:] = np.diff(transforms[:, :3, 3], axis=0) / dt
                for frame in range(1, qpos.shape[0]):
                    angular_velocity[frame] = (
                        Rotation.from_matrix(
                            transforms[frame, :3, :3] @ transforms[frame - 1, :3, :3].T
                        ).as_rotvec()
                        / dt
                    )
            linear_acceleration = np.zeros_like(linear_velocity)
            angular_acceleration = np.zeros_like(angular_velocity)
            if qpos.shape[0] > 1:
                linear_acceleration[1:] = np.diff(linear_velocity, axis=0) / dt
                angular_acceleration[1:] = np.diff(angular_velocity, axis=0) / dt
            wrist_linear_velocity[side] = linear_velocity
            wrist_linear_acceleration[side] = linear_acceleration
            wrist_angular_velocity[side] = angular_velocity
            wrist_angular_acceleration[side] = angular_acceleration
            heel_height = np.asarray([float(record[f"{side}_heel_height_m"]) for record in diagnostics])
            side_heel_velocity = np.zeros(qpos.shape[0], dtype=np.float64)
            side_heel_acceleration = np.zeros(qpos.shape[0], dtype=np.float64)
            if qpos.shape[0] > 1:
                side_heel_velocity[1:] = np.diff(heel_height) / dt
                side_heel_acceleration[1:] = np.diff(side_heel_velocity) / dt
            heel_velocity[side] = side_heel_velocity
            heel_acceleration[side] = side_heel_acceleration
        for frame, record in enumerate(diagnostics):
            record["q_velocity_l2"] = float(np.linalg.norm(velocities[frame]))
            record["q_velocity_max_abs"] = float(np.max(np.abs(velocities[frame])))
            record["q_acceleration_l2"] = float(np.linalg.norm(accelerations[frame]))
            record["q_acceleration_max_abs"] = float(np.max(np.abs(accelerations[frame])))
            joint_steps = [
                (abs(float(velocities[frame, local])) * dt, name, group)
                for local, name, group in joint_step_channels
            ]
            maximum_step, maximum_joint, maximum_group = max(
                joint_steps,
                default=(0.0, "", ""),
                key=lambda item: item[0],
            )
            record["maximum_hinge_joint_step_rad"] = maximum_step
            record["maximum_hinge_joint_step_name"] = maximum_joint
            record["maximum_hinge_joint_step_group"] = maximum_group
            record["hinge_joint_step_over_0_1_rad"] = bool(maximum_step > 0.1 + 1.0e-6)
            for group in ("arm", "leg", "waist", "other"):
                group_steps = [
                    (step, name) for step, name, channel_group in joint_steps if channel_group == group
                ]
                group_step, group_joint = max(
                    group_steps,
                    default=(0.0, ""),
                    key=lambda item: item[0],
                )
                record[f"maximum_{group}_joint_step_rad"] = group_step
                record[f"maximum_{group}_joint_step_name"] = group_joint
            record["pelvis_acceleration_m_s2"] = float(np.linalg.norm(pelvis_acceleration[frame]))
            record["human_torso_relative_yaw_rad"] = float(human_torso_yaw[frame])
            record["robot_torso_relative_yaw_rad"] = float(robot_torso_yaw[frame])
            record["waist_yaw_tracking_error_rad"] = float(waist_yaw_error[frame])
            record["waist_yaw_tracking_abs_error_rad"] = float(abs(waist_yaw_error[frame]))
            record["waist_yaw_joint_rad"] = (
                0.0 if waist_yaw_joint is None else float(qpos[frame, waist_yaw_joint.qpos_address])
            )
            for side in ("left", "right"):
                record[f"{side}_wrist_target_linear_velocity_m_s"] = float(
                    np.linalg.norm(wrist_linear_velocity[side][frame])
                )
                record[f"{side}_wrist_target_linear_acceleration_m_s2"] = float(
                    np.linalg.norm(wrist_linear_acceleration[side][frame])
                )
                record[f"{side}_wrist_target_angular_velocity_rad_s"] = float(
                    np.linalg.norm(wrist_angular_velocity[side][frame])
                )
                record[f"{side}_wrist_target_angular_acceleration_rad_s2"] = float(
                    np.linalg.norm(wrist_angular_acceleration[side][frame])
                )
                record[f"{side}_heel_velocity_m_s"] = float(heel_velocity[side][frame])
                record[f"{side}_heel_acceleration_m_s2"] = float(heel_acceleration[side][frame])
                previous_mode = (
                    FootContactMode.SWING.value
                    if frame == 0
                    else diagnostics[frame - 1][f"{side}_contact_mode"]
                )
                record[f"{side}_contact_mode_transition"] = bool(
                    record[f"{side}_contact_mode"] != previous_mode
                )
                step = 0.0 if frame == 0 else float(knee_values[side][frame] - knee_values[side][frame - 1])
                record[f"{side}_knee_step_rad"] = step
                record[f"{side}_knee_branch_discontinuity"] = bool(
                    abs(step) > self.config.knee_branch_step_threshold_rad
                )

    def _summarize(
        self,
        diagnostics: list[dict[str, Any]],
        morphology: dict[str, float],
        contacts: FootContactSchedule,
        feasible: bool,
    ) -> dict[str, Any]:
        def values(key: str) -> np.ndarray:
            return np.asarray([float(frame.get(key, 0.0)) for frame in diagnostics])

        def stats(key: str) -> dict[str, float | None]:
            array = values(key)
            finite = array[np.isfinite(array)]
            if finite.size == 0:
                return {"mean": None, "min": None, "max": None}
            return {
                "mean": float(np.mean(finite)),
                "min": float(np.min(finite)),
                "max": float(np.max(finite)),
            }

        def percentile(key: str, quantile: float) -> float | None:
            array = values(key)
            finite = array[np.isfinite(array)]
            if finite.size == 0:
                return None
            return float(np.percentile(finite, quantile))

        def mode_count(side: str, mode: FootContactMode) -> int:
            return int(
                np.count_nonzero([frame.get(f"{side}_contact_mode") == mode.value for frame in diagnostics])
            )

        def toe_intervals(side: str) -> list[dict[str, int]]:
            mask = np.asarray(
                [
                    frame.get(f"{side}_contact_mode") == FootContactMode.TOE_CONTACT.value
                    for frame in diagnostics
                ],
                dtype=bool,
            )
            intervals: list[dict[str, int]] = []
            start: int | None = None
            for index, active in enumerate(np.append(mask, False)):
                if active and start is None:
                    start = index
                elif not active and start is not None:
                    end = index - 1
                    intervals.append(
                        {
                            "start_index": int(start),
                            "end_index": int(end),
                            "start_frame_id": int(diagnostics[start]["frame_id"]),
                            "end_frame_id": int(diagnostics[end]["frame_id"]),
                            "duration_frames": int(end - start + 1),
                        }
                    )
                    start = None
            return intervals

        hinge_steps = values("maximum_hinge_joint_step_rad")
        worst_hinge_index = int(np.argmax(hinge_steps)) if hinge_steps.size else 0
        worst_hinge = diagnostics[worst_hinge_index] if diagnostics else {}

        return {
            "schema": "human-data-gen-omni-hard-wrist-retarget-summary-v2",
            "solver": "OmniStyleHardEndEffectorRetargeter",
            "formulation": (
                "OmniRetarget-style Delaunay interaction mesh and uniform Laplacian objective; "
                "dual-wrist SE(3) equality projection; anchored FULL/TOE support state machine; "
                "support-polygon COM, human-relative torso-facing, and robot-intrinsic arm branch inequalities; "
                "lower objectives solved in wrist/contact Jacobian null space"
            ),
            "frames": len(diagnostics),
            "feasible": bool(feasible),
            "infeasible_frame_count": int(
                np.count_nonzero([not bool(frame["frame_feasible"]) for frame in diagnostics])
            ),
            "wrist": {
                "position_tolerance_m": self.config.position_tolerance_m,
                "rotation_tolerance_rad": self.config.rotation_tolerance_rad,
                "left_position_error_m": stats("left_wrist_position_error_m"),
                "right_position_error_m": stats("right_wrist_position_error_m"),
                "left_rotation_error_rad": stats("left_wrist_rotation_error_rad"),
                "right_rotation_error_rad": stats("right_wrist_rotation_error_rad"),
                "mean_position_error_m": stats("wrist_mean_position_error_m"),
                "max_position_error_m": float(np.max(values("wrist_max_position_error_m"))),
                "mean_rotation_error_rad": stats("wrist_mean_rotation_error_rad"),
                "max_rotation_error_rad": float(np.max(values("wrist_max_rotation_error_rad"))),
                "projection_reference_metric": {
                    "root_cost": float(self.config.wrist_projection_root_cost),
                    "waist_cost": float(self.config.wrist_projection_waist_cost),
                    "leg_cost": float(self.config.wrist_projection_leg_cost),
                    "other_cost": float(self.config.wrist_projection_other_cost),
                    "arm_cost": 1.0,
                },
            },
            "torso_facing": {
                "constraint_enforced": bool(self.config.enforce_torso_facing_constraint),
                "minimum_human_forward_cos": float(self.config.minimum_torso_human_forward_cos),
                "human_forward_cos": stats("torso_human_forward_cos"),
                "maximum_violation": float(np.max(values("torso_facing_constraint_violation"))),
            },
            "arm_naturalness": {
                "enabled": bool(self.config.natural_arm_reach),
                "semantics": (
                    "installed-X-Hand side-specific 6x7 Jacobian, robot-tree reach "
                    "ratio, and arm joint-range margin; optimized only in the exact "
                    "dual-wrist/contact null space"
                ),
                "minimum_singular_value_target": float(self.config.arm_minimum_singular_value),
                "hard_minimum_singular_value": float(self.config.arm_hard_minimum_singular_value),
                "minimum_singular_value_tolerance": float(self.config.arm_manipulability_tolerance),
                "minimum_singular_value_constraint_enforced": bool(
                    self.config.enforce_arm_manipulability_constraint
                ),
                "jacobian_rotation_scale_m": float(self.config.arm_jacobian_rotation_scale_m),
                "reach_ratio_range": [
                    float(self.config.arm_minimum_reach_ratio),
                    float(self.config.arm_maximum_reach_ratio),
                ],
                "joint_margin_target_rad": float(self.config.arm_joint_margin_rad),
                "minimum_joint_margin_constraint_rad": float(self.config.arm_minimum_joint_margin_rad),
                "joint_margin_constraint_enforced": bool(self.config.enforce_arm_joint_margin_constraint),
                "hard_maximum_reach_ratio": float(self.config.arm_hard_maximum_reach_ratio),
                "reach_reserve_constraint_enforced": bool(self.config.enforce_arm_reach_reserve_constraint),
                "elbow_geometry_weight": float(self.config.arm_elbow_geometry_weight),
                "upper_arm_direction_weight": float(self.config.arm_upper_arm_direction_weight),
                "forearm_direction_weight": float(self.config.arm_forearm_direction_weight),
                "elbow_flexion_weight": float(self.config.arm_elbow_flexion_weight),
                "preferred_minimum_elbow_flexion_rad": float(
                    self.config.arm_preferred_minimum_elbow_flexion_rad
                ),
                "elbow_hyperextension_limit_rad": float(self.config.arm_elbow_hyperextension_limit_rad),
                "elbow_hyperextension_constraint_enforced": bool(
                    self.config.enforce_arm_elbow_hyperextension_constraint
                ),
                "workspace_constraint_enforced": bool(self.config.enforce_arm_workspace_constraint),
                "workspace_frame": (
                    "right-to-left shoulder axis; torso-up = orthogonalized "
                    "pelvis-to-shoulder-center; forward = lateral cross torso-up"
                ),
                "workspace_weight": float(self.config.arm_workspace_weight),
                "wrist_minimum_front_m": float(self.config.arm_wrist_min_front_m),
                "elbow_minimum_front_m": float(self.config.arm_elbow_min_front_m),
                "wrist_minimum_signed_lateral_m": float(self.config.arm_wrist_min_lateral_m),
                "elbow_minimum_signed_lateral_m": float(self.config.arm_elbow_min_lateral_m),
                "elbow_maximum_endpoint_height_overshoot_m": float(
                    self.config.arm_elbow_max_endpoint_height_overshoot_m
                ),
                "elbow_preferred_endpoint_height_overshoot_m": float(
                    self.config.arm_elbow_preferred_endpoint_height_overshoot_m
                ),
                "elbow_height_envelope_weight": float(self.config.arm_elbow_height_envelope_weight),
                "upper_arm_front_constraint_enforced": bool(
                    self.config.enforce_arm_upper_arm_front_constraint
                ),
                "upper_arm_front_weight": float(self.config.arm_upper_arm_front_weight),
                "preferred_minimum_upper_arm_front_cos": float(
                    self.config.arm_preferred_minimum_upper_arm_front_cos
                ),
                "minimum_upper_arm_front_cos": float(self.config.arm_minimum_upper_arm_front_cos),
                "left_upper_arm_front_cos": stats("left_upper_arm_workspace_front_cos"),
                "right_upper_arm_front_cos": stats("right_upper_arm_workspace_front_cos"),
                "maximum_upper_arm_front_violation": float(
                    np.max(values("maximum_arm_upper_arm_front_violation"))
                ),
                "left_wrist_workspace_front_m": stats("left_wrist_workspace_front_m"),
                "right_wrist_workspace_front_m": stats("right_wrist_workspace_front_m"),
                "left_elbow_workspace_front_m": stats("left_elbow_workspace_front_m"),
                "right_elbow_workspace_front_m": stats("right_elbow_workspace_front_m"),
                "left_wrist_workspace_signed_lateral_m": stats("left_wrist_workspace_lateral_m"),
                "right_wrist_workspace_signed_lateral_m": stats("right_wrist_workspace_lateral_m"),
                "left_elbow_workspace_signed_lateral_m": stats("left_elbow_workspace_lateral_m"),
                "right_elbow_workspace_signed_lateral_m": stats("right_elbow_workspace_lateral_m"),
                "left_elbow_endpoint_height_overshoot_m": stats(
                    "left_elbow_workspace_endpoint_height_overshoot_m"
                ),
                "right_elbow_endpoint_height_overshoot_m": stats(
                    "right_elbow_workspace_endpoint_height_overshoot_m"
                ),
                "maximum_workspace_violation_m": float(np.max(values("maximum_arm_workspace_violation_m"))),
                "workspace_satisfied_frame_count": int(
                    np.count_nonzero(
                        values("maximum_arm_workspace_violation_m")
                        <= self.config.position_tolerance_m + 1.0e-9
                    )
                ),
                "left_min_singular_value": stats("left_arm_min_singular_value"),
                "right_min_singular_value": stats("right_arm_min_singular_value"),
                "worst_min_singular_value": float(np.min(values("minimum_arm_singular_value"))),
                "left_condition_number": stats("left_arm_jacobian_condition_number"),
                "right_condition_number": stats("right_arm_jacobian_condition_number"),
                "worst_condition_number": float(np.max(values("maximum_arm_jacobian_condition_number"))),
                "left_reach_ratio": stats("left_arm_reach_ratio"),
                "right_reach_ratio": stats("right_arm_reach_ratio"),
                "left_elbow_chord_offset_error_m": stats("left_arm_elbow_chord_offset_error_m"),
                "right_elbow_chord_offset_error_m": stats("right_arm_elbow_chord_offset_error_m"),
                "left_upper_arm_direction_error": stats("left_upper_arm_direction_error"),
                "right_upper_arm_direction_error": stats("right_upper_arm_direction_error"),
                "left_forearm_direction_error": stats("left_forearm_direction_error"),
                "right_forearm_direction_error": stats("right_forearm_direction_error"),
                "left_signed_elbow_flexion_rad": stats("left_arm_signed_elbow_flexion_rad"),
                "right_signed_elbow_flexion_rad": stats("right_arm_signed_elbow_flexion_rad"),
                "maximum_elbow_hyperextension_violation_rad": float(
                    np.max(values("maximum_arm_elbow_hyperextension_violation_rad"))
                ),
                "maximum_elbow_flexion_reserve_deficit_rad": float(
                    np.max(values("maximum_arm_elbow_flexion_reserve_deficit_rad"))
                ),
                "maximum_reach_ratio_violation": float(np.max(values("maximum_arm_reach_ratio_violation"))),
                "maximum_hard_reach_reserve_violation": float(
                    np.max(values("maximum_arm_hard_reach_reserve_violation"))
                ),
                "left_joint_limit_margin_rad": stats("left_arm_joint_limit_margin_rad"),
                "right_joint_limit_margin_rad": stats("right_arm_joint_limit_margin_rad"),
                "minimum_joint_limit_margin_rad": float(np.min(values("minimum_arm_joint_limit_margin_rad"))),
                "maximum_hard_joint_margin_violation_rad": float(
                    np.max(values("maximum_arm_hard_joint_margin_violation_rad"))
                ),
                "quality_satisfied_frame_count": int(
                    np.count_nonzero([bool(frame["natural_arm_quality_satisfied"]) for frame in diagnostics])
                ),
            },
            "object_relative_stance": {
                "enabled": bool(
                    self.config.object_relative_stance_position_weight > 0.0
                    or self.config.object_relative_stance_yaw_weight > 0.0
                ),
                "position_weight": float(self.config.object_relative_stance_position_weight),
                "yaw_weight": float(self.config.object_relative_stance_yaw_weight),
                "position_error_m": stats("object_relative_stance_position_error_m"),
                "yaw_error_rad": stats("object_relative_stance_yaw_error_rad"),
                "semantics": (
                    "paired G1 initial root/object translation offset plus object "
                    "translation and yaw delta; optimized inside hard wrist/contact null space"
                ),
            },
            "foot": {
                "contact_schedule_source": contacts.source,
                "left_contact_frames": int(np.count_nonzero(contacts.left)),
                "right_contact_frames": int(np.count_nonzero(contacts.right)),
                "default_contact_mode": (
                    "confirmed_stationary_support=full, transient_touch=mean"
                    if self.config.full_foot_contact
                    else "mean"
                ),
                "tiptoe_fallback_enabled": bool(self.config.allow_tiptoe_fallback),
                "max_tiptoe_heel_lift_limit_m": self.config.max_tiptoe_heel_lift_m,
                "max_tiptoe_angle_limit_rad": self.config.max_tiptoe_angle_rad,
                "toe_support_patch_depth_m": (self.config.toe_support_patch_depth_m),
                "support_foot_pose_lock_enabled": bool(self.config.lock_support_foot_pose),
                "support_anchor_release_lookahead_frames": int(
                    self.config.support_anchor_release_lookahead_frames
                ),
                "support_anchor_release_preview_frame_count": int(
                    np.count_nonzero(
                        [
                            bool(
                                frame.get(
                                    "left_support_anchor_release_preview",
                                    False,
                                )
                                or frame.get(
                                    "right_support_anchor_release_preview",
                                    False,
                                )
                            )
                            for frame in diagnostics
                        ]
                    )
                ),
                "support_anchor_position_tolerance_m": (self.config.support_anchor_position_tolerance_m),
                "support_anchor_rotation_tolerance_rad": (self.config.support_anchor_rotation_tolerance_rad),
                "tiptoe_fallback_frame_count": int(
                    np.count_nonzero(
                        [bool(frame.get("tiptoe_fallback_used", False)) for frame in diagnostics]
                    )
                ),
                "tiptoe_fallback_frame_ids": [
                    int(frame["frame_id"])
                    for frame in diagnostics
                    if bool(frame.get("tiptoe_fallback_used", False))
                ],
                "left_mode_counts": {
                    mode.value: mode_count("left", mode)
                    for mode in (
                        FootContactMode.SWING,
                        FootContactMode.MEAN_CONTACT,
                        FootContactMode.FULL_CONTACT,
                        FootContactMode.TOE_CONTACT,
                    )
                },
                "right_mode_counts": {
                    mode.value: mode_count("right", mode)
                    for mode in (
                        FootContactMode.SWING,
                        FootContactMode.MEAN_CONTACT,
                        FootContactMode.FULL_CONTACT,
                        FootContactMode.TOE_CONTACT,
                    )
                },
                "left_toe_contact_intervals": toe_intervals("left"),
                "right_toe_contact_intervals": toe_intervals("right"),
                "toe_rise_necessary_frame_ids": [
                    int(frame["frame_id"])
                    for frame in diagnostics
                    if bool(frame.get("toe_rise_necessary_for_feasibility", False))
                ],
                "full_contact_counterfactual_infeasible_frame_ids": [
                    int(frame["frame_id"])
                    for frame in diagnostics
                    if not bool(frame.get("full_contact_counterfactual_feasible", True))
                ],
                "contact_height_error_m": stats("maximum_contact_foot_height_error_m"),
                "ground_penetration_m": stats("maximum_ground_penetration_m"),
                "support_horizontal_drift_m": stats("maximum_support_foot_horizontal_drift_m"),
                "toe_anchor_drift_m": stats("maximum_toe_anchor_drift_m"),
                "support_yaw_drift_rad": stats("maximum_support_foot_yaw_drift_rad"),
                "tiptoe_heel_lift_m": stats("maximum_tiptoe_heel_lift_m"),
                "tiptoe_heel_lift_violation_m": stats("maximum_tiptoe_heel_lift_violation_m"),
                "left_roll_rad": stats("left_foot_roll_rad"),
                "left_pitch_rad": stats("left_foot_pitch_rad"),
                "right_roll_rad": stats("right_foot_roll_rad"),
                "right_pitch_rad": stats("right_foot_pitch_rad"),
                "left_toe_rise_angle_rad": stats("left_toe_rise_angle_rad"),
                "right_toe_rise_angle_rad": stats("right_toe_rise_angle_rad"),
                "left_heel_velocity_m_s": stats("left_heel_velocity_m_s"),
                "right_heel_velocity_m_s": stats("right_heel_velocity_m_s"),
                "left_heel_acceleration_m_s2": stats("left_heel_acceleration_m_s2"),
                "right_heel_acceleration_m_s2": stats("right_heel_acceleration_m_s2"),
                "toe_contact_wrist_position_error_m": {
                    "max": float(
                        max(
                            (
                                frame["wrist_max_position_error_m"]
                                for frame in diagnostics
                                if bool(frame.get("tiptoe_fallback_used", False))
                            ),
                            default=0.0,
                        )
                    )
                },
                "toe_contact_wrist_rotation_error_rad": {
                    "max": float(
                        max(
                            (
                                frame["wrist_max_rotation_error_rad"]
                                for frame in diagnostics
                                if bool(frame.get("tiptoe_fallback_used", False))
                            ),
                            default=0.0,
                        )
                    )
                },
            },
            "robot_feasibility": {
                "max_joint_limit_violation_rad": float(np.max(values("maximum_joint_limit_violation_rad"))),
                "max_joint_limit_soft_margin_intrusion_rad": float(
                    np.max(values("maximum_joint_limit_soft_margin_intrusion_rad"))
                ),
                "max_collision_violation_m": float(np.max(values("maximum_collision_violation_m"))),
                "max_velocity_violation": float(np.max(values("maximum_velocity_violation"))),
                "velocity_violation_frame_count": int(np.count_nonzero(values("velocity_violation_count"))),
                "max_waist_step_limit_rad": float(self.config.max_waist_step_rad),
                "max_waist_step_rad": float(np.max(values("maximum_waist_step_rad"))),
                "max_waist_step_violation_rad": float(np.max(values("maximum_waist_step_violation_rad"))),
                "max_arm_step_limit_rad": float(self.config.max_arm_step_rad),
                "terminal_max_arm_step_limit_rad": float(self.config.terminal_max_arm_step_rad),
                "terminal_arm_step_relaxation_frames": int(self.config.terminal_arm_step_relaxation_frames),
                "max_leg_step_limit_rad": float(self.config.max_leg_step_rad),
                "max_other_joint_step_limit_rad": float(self.config.max_other_joint_step_rad),
                "max_root_translation_step_limit_m": float(self.config.max_root_translation_step_m),
                "max_root_translation_step_m": float(np.max(values("root_translation_step_m"))),
                "max_root_translation_step_violation_m": float(
                    np.max(values("root_translation_step_violation_m"))
                ),
                "max_root_rotation_step_limit_rad": float(self.config.max_root_rotation_step_rad),
                "max_root_rotation_step_rad": float(np.max(values("root_rotation_step_rad"))),
                "max_root_rotation_step_violation_rad": float(
                    np.max(values("root_rotation_step_violation_rad"))
                ),
                "collision_warnings": list(self.collision_warnings),
            },
            "waist_yaw_tracking": {
                "prior_weight": float(self.config.waist_yaw_prior_weight),
                "disabled_by_initial_reachback": bool(self.config.initial_root_backward_offset_m > 0.0),
                "semantics": (
                    "morphology-aligned human pelvis-to-torso heading; world root yaw remains free"
                ),
                "human_relative_yaw_rad": stats("human_torso_relative_yaw_rad"),
                "robot_relative_yaw_rad": stats("robot_torso_relative_yaw_rad"),
                "signed_error_rad": stats("waist_yaw_tracking_error_rad"),
                "absolute_error_rad": stats("waist_yaw_tracking_abs_error_rad"),
                "absolute_error_p95_rad": percentile(
                    "waist_yaw_tracking_abs_error_rad",
                    95.0,
                ),
                "arm_joint_limit_margin_rad": stats("waist_yaw_prior_arm_margin_rad"),
                "reachability_gate_scale": stats("waist_yaw_prior_reach_scale"),
                "contact_and_reach_effective_scale": stats("waist_yaw_prior_effective_scale"),
                "contact_available_frames": int(
                    np.count_nonzero(values("waist_yaw_prior_contact_available"))
                ),
                "minimum_arm_margin_rad": float(self.config.waist_yaw_prior_min_arm_margin_rad),
                "full_prior_arm_margin_rad": float(self.config.waist_yaw_prior_full_arm_margin_rad),
            },
            "motion": {
                "q_velocity_l2": stats("q_velocity_l2"),
                "q_velocity_max_abs": stats("q_velocity_max_abs"),
                "q_acceleration_l2": stats("q_acceleration_l2"),
                "maximum_hinge_joint_step_rad": stats("maximum_hinge_joint_step_rad"),
                "maximum_arm_joint_step_rad": stats("maximum_arm_joint_step_rad"),
                "maximum_leg_joint_step_rad": stats("maximum_leg_joint_step_rad"),
                "maximum_waist_joint_step_rad": stats("maximum_waist_joint_step_rad"),
                "maximum_other_joint_step_rad": stats("maximum_other_joint_step_rad"),
                "worst_hinge_joint_step": {
                    "frame_index": worst_hinge_index,
                    "frame_id": int(worst_hinge.get("frame_id", -1)),
                    "joint": str(worst_hinge.get("maximum_hinge_joint_step_name", "")),
                    "group": str(worst_hinge.get("maximum_hinge_joint_step_group", "")),
                    "step_rad": float(worst_hinge.get("maximum_hinge_joint_step_rad", 0.0)),
                },
                "hinge_joint_step_over_0_1_interval_count": int(
                    np.count_nonzero([bool(frame["hinge_joint_step_over_0_1_rad"]) for frame in diagnostics])
                ),
                "pelvis_acceleration_m_s2": stats("pelvis_acceleration_m_s2"),
                "root_translation_step_m": stats("root_translation_step_m"),
                "root_rotation_step_rad": stats("root_rotation_step_rad"),
                "left_knee_branch_discontinuities": int(
                    np.count_nonzero([frame["left_knee_branch_discontinuity"] for frame in diagnostics])
                ),
                "right_knee_branch_discontinuities": int(
                    np.count_nonzero([frame["right_knee_branch_discontinuity"] for frame in diagnostics])
                ),
                "left_wrist_target_linear_velocity_m_s": stats("left_wrist_target_linear_velocity_m_s"),
                "right_wrist_target_linear_velocity_m_s": stats("right_wrist_target_linear_velocity_m_s"),
                "left_wrist_target_angular_velocity_rad_s": stats("left_wrist_target_angular_velocity_rad_s"),
                "right_wrist_target_angular_velocity_rad_s": stats(
                    "right_wrist_target_angular_velocity_rad_s"
                ),
                "left_wrist_target_linear_acceleration_m_s2": stats(
                    "left_wrist_target_linear_acceleration_m_s2"
                ),
                "right_wrist_target_linear_acceleration_m_s2": stats(
                    "right_wrist_target_linear_acceleration_m_s2"
                ),
                "left_wrist_target_angular_acceleration_rad_s2": stats(
                    "left_wrist_target_angular_acceleration_rad_s2"
                ),
                "right_wrist_target_angular_acceleration_rad_s2": stats(
                    "right_wrist_target_angular_acceleration_rad_s2"
                ),
            },
            "interaction": {
                "energy": stats("interaction_energy"),
                "com_support_margin_m": stats("com_support_margin_m"),
                "hard_wrist_support_in_balance": bool(self.config.include_hard_wrist_support_in_balance),
                "com_support_constraint_enforced": bool(self.config.enforce_com_support_constraint),
                "minimum_com_support_margin_m": float(self.config.minimum_com_support_margin_m),
                "com_support_constraint_tolerance_m": float(self.config.com_support_constraint_tolerance_m),
                "balance_preview_weight": float(self.config.balance_preview_weight),
                "balance_preview_horizon_frames": int(self.config.balance_preview_horizon_frames),
                "balance_preview_active_frames": int(np.count_nonzero(values("balance_preview_scale") > 0.0)),
                "com_support_constraint_satisfied_frames": int(
                    np.count_nonzero(
                        [bool(frame["com_support_constraint_satisfied"]) for frame in diagnostics]
                    )
                ),
                "com_support_undefined_frames": int(
                    np.count_nonzero(~np.isfinite(values("com_support_margin_m")))
                ),
            },
            "morphology_scales": morphology,
            "priority": [
                "wrist_6d_equality",
                "joint_and_collision_feasibility",
                "support_foot_world_pose_lock_no_skating",
                "com_inside_active_support_polygon",
                "arm_torso_relative_front_branch_and_endpoint_envelope",
                "full_sole_contact_preferred",
                "bounded_toe_anchor_fallback_if_required",
                "paired_object_relative_robot_stance",
                "interaction_laplacian_geometry",
                "quasi_static_com_interior_margin",
                "temporal_regularization",
                "weak_body_priors",
            ],
        }
