"""Objectives equations for the accepted grounded Omni solver."""

from __future__ import annotations

from ._common import (
    G1_SOLE_HEEL_INDICES,
    G1_SOLE_RADIUS_M,
    KEYPOINT_NAMES,
    FootContactMode,
    InteractionFrame,
    _heading_free_torso_up,
    _ObjectRelativeStanceTarget,
    _rotation_error,
    _source_ground_height,
    _SupportFootAnchor,
    differentiate_selected,
    integrate_selected,
    mujoco,
    np,
    point_cloud_and_jacobian,
    point_jacobian,
    point_position,
    sole_points_and_jacobians,
)


class ObjectivesMixin:
    """Objectives component; state is owned by the solver instance."""

    def _soft_system(
        self,
        qpos: np.ndarray,
        interaction: InteractionFrame,
        anchors: np.ndarray,
        normalized_human: np.ndarray,
        contacts: dict[str, bool],
        precontact: dict[str, float],
        balance_preview_contacts: dict[str, bool],
        balance_preview_scale: float,
        previous: np.ndarray | None,
        previous_previous: np.ndarray | None,
        qpos_nominal: np.ndarray,
        torso_relative_offset: np.ndarray | None,
        object_relative_stance_target: _ObjectRelativeStanceTarget | None,
        *,
        foot_contact_mode: str | FootContactMode | None = None,
        foot_contact_modes: dict[str, str | FootContactMode] | None = None,
        foot_anchors: dict[str, _SupportFootAnchor | None] | None = None,
        previous_heel_heights: dict[str, float] | None = None,
        previous_previous_heel_heights: dict[str, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        modes = self._resolve_foot_contact_modes(
            contacts,
            foot_contact_mode=foot_contact_mode,
            foot_contact_modes=foot_contact_modes,
        )
        rows: list[np.ndarray] = []
        errors: list[np.ndarray] = []
        interaction_row, interaction_error, target_vertices, interaction_energy = self._interaction_system(
            interaction, anchors
        )
        rows.append(interaction_row)
        errors.append(interaction_error)
        balance_rows, balance_errors, center, _polygon, margin = self._balance_system(
            contacts,
            foot_contact_mode=foot_contact_mode,
            foot_contact_modes=modes,
        )
        rows.extend(balance_rows)
        errors.extend(balance_errors)
        if (
            balance_preview_scale > 0.0
            and any(balance_preview_contacts.values())
            and balance_preview_contacts != contacts
            and self.config.balance_preview_weight > 0.0
        ):
            preview_rows, preview_errors, _, _, _ = self._balance_system(
                balance_preview_contacts,
                foot_contact_mode=(
                    FootContactMode.FULL_CONTACT
                    if self.config.full_foot_contact
                    else FootContactMode.MEAN_CONTACT
                ),
                weight=(self.config.balance_preview_weight * float(balance_preview_scale)),
            )
            rows.extend(preview_rows)
            errors.extend(preview_errors)
        stance_rows, stance_errors = self._object_relative_stance_system(object_relative_stance_target)
        rows.extend(stance_rows)
        errors.extend(stance_errors)
        arm_rows, arm_errors, _arm_metrics = self._natural_arm_system(
            qpos,
            qpos_nominal,
            normalized_human,
        )
        rows.extend(arm_rows)
        errors.extend(arm_errors)

        # Swing-height imitation and landing preparation have different
        # semantics.  The former is a weak human-motion prior and may be
        # disabled for morphology-mismatched inputs; the latter prepares a
        # future hard contact and must remain available independently.
        source_ground_z = _source_ground_height(normalized_human, contacts)
        for side, in_contact in contacts.items():
            if in_contact:
                continue
            sole_points, sole_jacobians = sole_points_and_jacobians(
                self.model,
                self.data,
                self.foot_body_ids[side],
                self.dofs,
            )
            # Swing-height imitation is deliberately leg-local: it is only a
            # weak motion prior and must not drag the floating base around.
            # Landing preparation is different.  A future support constraint
            # can require morphology compensation through the pelvis/root
            # while both wrists remain exact.  Restricting that preparation to
            # one leg can leave the sole far above the ground until contact
            # onset, at which point the hard plane constraint becomes
            # unreachable within the per-frame trust region.  Therefore the
            # pre-contact rows below use the complete selected Jacobian.  The
            # reduced solve still projects them into the exact wrist null
            # space, so this cannot trade wrist accuracy for an easier landing.
            leg_jacobians = np.zeros_like(sole_jacobians)
            leg_columns = self._leg_local_columns[side]
            leg_jacobians[:, :, leg_columns] = sole_jacobians[:, :, leg_columns]
            if self.config.swing_foot_height_weight > 0.0:
                source_height = float(
                    normalized_human[KEYPOINT_NAMES.index(f"{side}_foot"), 2] - source_ground_z
                )
                desired_height = self.config.ground_z + G1_SOLE_RADIUS_M + max(source_height, 0.0)
                weight = np.sqrt(self.config.swing_foot_height_weight)
                rows.append(weight * np.mean(leg_jacobians[:, 2, :], axis=0, keepdims=True))
                errors.append(
                    np.asarray(
                        [weight * (desired_height - float(np.mean(sole_points[:, 2])))],
                        dtype=np.float64,
                    )
                )
            landing_phase = float(precontact.get(side, 0.0))
            if landing_phase > 0.0 and self.config.precontact_foot_weight > 0.0:
                landing_weight = np.sqrt(self.config.precontact_foot_weight * landing_phase)
                contact_height = self.config.ground_z + G1_SOLE_RADIUS_M
                rows.append(landing_weight * sole_jacobians[:, 2, :])
                errors.append(landing_weight * (contact_height - sole_points[:, 2]))

        for side, mode in modes.items():
            if mode != FootContactMode.TOE_CONTACT:
                continue
            sole_points, sole_jacobians = sole_points_and_jacobians(
                self.model,
                self.data,
                self.foot_body_ids[side],
                self.dofs,
            )
            heel_height = float(
                np.mean(sole_points[G1_SOLE_HEEL_INDICES, 2] - G1_SOLE_RADIUS_M - self.config.ground_z)
            )
            heel_jacobian = np.mean(
                sole_jacobians[G1_SOLE_HEEL_INDICES, 2, :],
                axis=0,
                keepdims=True,
            )
            if self.config.heel_lift_weight > 0.0:
                weight = np.sqrt(self.config.heel_lift_weight)
                rows.append(weight * heel_jacobian)
                errors.append(np.asarray([-weight * heel_height]))
            if previous_heel_heights is not None and self.config.heel_velocity_weight > 0.0:
                weight = np.sqrt(self.config.heel_velocity_weight)
                desired = float(previous_heel_heights[side])
                rows.append(weight * heel_jacobian)
                errors.append(np.asarray([weight * (desired - heel_height)]))
            if (
                previous_heel_heights is not None
                and previous_previous_heel_heights is not None
                and self.config.heel_acceleration_weight > 0.0
            ):
                weight = np.sqrt(self.config.heel_acceleration_weight)
                desired = 2.0 * float(previous_heel_heights[side]) - float(
                    previous_previous_heel_heights[side]
                )
                rows.append(weight * heel_jacobian)
                errors.append(np.asarray([weight * (desired - heel_height)]))

        if foot_anchors is not None:
            for side, in_contact in contacts.items():
                anchor = foot_anchors.get(side)
                if not in_contact or anchor is None or anchor.locked or anchor.acquisition_weight <= 0.0:
                    continue
                position_jacobian = np.zeros((3, self.model.nv), dtype=np.float64)
                rotation_jacobian = np.zeros((3, self.model.nv), dtype=np.float64)
                mujoco.mj_jacBody(
                    self.model,
                    self.data,
                    position_jacobian,
                    rotation_jacobian,
                    self.foot_body_ids[side],
                )
                current_position = np.asarray(
                    self.data.xpos[self.foot_body_ids[side]],
                    dtype=np.float64,
                )
                current_rotation = np.asarray(
                    self.data.xmat[self.foot_body_ids[side]],
                    dtype=np.float64,
                ).reshape(3, 3)
                weight = np.sqrt(anchor.acquisition_weight)
                rows.append(weight * position_jacobian[:2, self.dofs])
                errors.append(weight * (anchor.foot_position_world[:2] - current_position[:2]))
                rows.append(weight * rotation_jacobian[2:3, self.dofs])
                errors.append(
                    np.asarray(
                        [
                            weight
                            * _rotation_error(
                                anchor.foot_rotation_world,
                                current_rotation,
                            )[2]
                        ]
                    )
                )

        if (
            previous is not None
            and max(
                self.config.velocity_weight,
                self.config.arm_velocity_weight,
            )
            > 0.0
        ):
            delta = differentiate_selected(self.model, previous, qpos, self.dofs)
            weights = np.full(
                self.dofs.size,
                np.sqrt(self.config.velocity_weight),
                dtype=np.float64,
            )
            for local, dof in enumerate(self.dofs.tolist()):
                if int(dof) in self._arm_dofs:
                    weights[local] = np.sqrt(self.config.arm_velocity_weight)
            rows.append(weights[:, None] * np.eye(self.dofs.size))
            errors.append(-weights * delta)
        if (
            previous is not None
            and previous_previous is not None
            and max(
                self.config.acceleration_weight,
                self.config.arm_acceleration_weight,
            )
            > 0.0
        ):
            previous_velocity = differentiate_selected(
                self.model,
                previous_previous,
                previous,
                self.dofs,
            )
            prediction = integrate_selected(self.model, previous, self.dofs, previous_velocity)
            toward_prediction = differentiate_selected(self.model, qpos, prediction, self.dofs)
            weights = np.full(
                self.dofs.size,
                np.sqrt(self.config.acceleration_weight),
                dtype=np.float64,
            )
            for local, dof in enumerate(self.dofs.tolist()):
                if int(dof) in self._arm_dofs:
                    weights[local] = np.sqrt(self.config.arm_acceleration_weight)
            rows.append(weights[:, None] * np.eye(self.dofs.size))
            errors.append(weights * toward_prediction)

        if self.config.pelvis_prior_weight > 0.0:
            pelvis_target = normalized_human[KEYPOINT_NAMES.index("pelvis")]
            pelvis_current = point_position(self.data, self._pelvis_point)
            pelvis_jacobian, _ = point_jacobian(
                self.model,
                self.data,
                self._pelvis_point,
                self.dofs,
            )
            weight = np.sqrt(self.config.pelvis_prior_weight)
            rows.append(weight * pelvis_jacobian)
            errors.append(weight * (pelvis_target - pelvis_current))

        if self.config.pelvis_horizontal_prior_weight > 0.0:
            pelvis_target = normalized_human[KEYPOINT_NAMES.index("pelvis")]
            pelvis_current = point_position(self.data, self._pelvis_point)
            pelvis_jacobian, _ = point_jacobian(
                self.model,
                self.data,
                self._pelvis_point,
                self.dofs,
            )
            weight = np.sqrt(self.config.pelvis_horizontal_prior_weight)
            rows.append(weight * pelvis_jacobian[:2])
            errors.append(weight * (pelvis_target[:2] - pelvis_current[:2]))

        if self.config.torso_tilt_weight > 0.0:
            desired_tilt = _heading_free_torso_up(normalized_human)
            robot_points, robot_jacobian = point_cloud_and_jacobian(
                self.model,
                self.data,
                self.robot_points,
                KEYPOINT_NAMES,
                self.dofs,
            )
            current_tilt = _heading_free_torso_up(
                robot_points,
                robot_jacobian.reshape(len(KEYPOINT_NAMES), 3, -1),
            )
            if desired_tilt is not None and current_tilt is not None:
                weight = np.sqrt(self.config.torso_tilt_weight)
                rows.append(weight * current_tilt[1])
                errors.append(weight * (desired_tilt[0] - current_tilt[0]))

        torso_system = self._torso_prior_system(normalized_human, torso_relative_offset)
        if torso_system is not None:
            rows.append(torso_system[0])
            errors.append(torso_system[1])
        yaw_system = self._waist_yaw_prior_system(
            normalized_human,
            torso_relative_offset,
            enabled=(
                self.config.initial_root_backward_offset_m <= 0.0
                and (
                    not self.config.lock_support_foot_pose
                    or (not any(contacts.values()) and max(precontact.values(), default=0.0) <= 0.0)
                )
            ),
        )
        if yaw_system is not None:
            rows.append(yaw_system[0])
            errors.append(yaw_system[1])

        if self.config.robot_nominal_weight > 0.0:
            toward_nominal = differentiate_selected(self.model, qpos, qpos_nominal, self.dofs)
            mask = np.asarray([float(dof >= 6) for dof in self.dofs], dtype=np.float64)
            weight = np.sqrt(self.config.robot_nominal_weight) * mask
            rows.append(weight[:, None] * np.eye(self.dofs.size))
            errors.append(weight * toward_nominal)

        if self.config.joint_limit_avoidance_weight > 0.0 and self.config.joint_limit_soft_margin_rad > 0.0:
            weight = np.sqrt(self.config.joint_limit_avoidance_weight)
            for joint in self.joints:
                if not np.isfinite(joint.lower) or not np.isfinite(joint.upper):
                    continue
                half_range = 0.5 * (joint.upper - joint.lower)
                margin = min(self.config.joint_limit_soft_margin_rad, half_range)
                lower = joint.lower + margin
                upper = joint.upper - margin
                value = float(qpos[joint.qpos_address])
                target = float(np.clip(value, lower, upper))
                if abs(target - value) <= 1.0e-12:
                    continue
                row = np.zeros(self.dofs.size, dtype=np.float64)
                row[self._dof_to_local[joint.dof_address]] = weight
                rows.append(row[None])
                errors.append(np.asarray([weight * (target - value)]))

        metrics = {
            "interaction_energy": interaction_energy,
            "com_support_margin_m": float(margin),
        }
        return np.vstack(rows), np.concatenate(errors), target_vertices, center, metrics
