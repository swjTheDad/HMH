"""Constraints equations for the accepted grounded Omni solver."""

from __future__ import annotations

from ._common import (
    G1_SOLE_HEEL_INDICES,
    G1_SOLE_RADIUS_M,
    FootContactMode,
    _SupportFootAnchor,
    differentiate_selected,
    linearize_collisions,
    np,
    sole_points_and_jacobians,
)


class ConstraintsMixin:
    """Constraints component; state is owned by the solver instance."""

    def _constraint_rows(
        self,
        qpos: np.ndarray,
        contacts: dict[str, bool],
        previous: np.ndarray | None,
        dt: float,
        *,
        normalized_human: np.ndarray | None = None,
        foot_contact_mode: str | FootContactMode | None = None,
        foot_contact_modes: dict[str, str | FootContactMode] | None = None,
        foot_anchors: dict[str, _SupportFootAnchor | None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        modes = self._resolve_foot_contact_modes(
            contacts,
            foot_contact_mode=foot_contact_mode,
            foot_contact_modes=foot_contact_modes,
        )
        rows: list[np.ndarray] = []
        lower: list[float] = []
        upper: list[float] = []
        metrics: dict[str, float] = {}

        if self.config.enforce_torso_facing_constraint and normalized_human is not None:
            facing = self._torso_facing_state(normalized_human)
            if facing is not None:
                cosine, derivative = facing
                rows.append(derivative)
                lower.append(self.config.minimum_torso_human_forward_cos - cosine)
                upper.append(np.inf)
                metrics["torso_human_forward_cos"] = cosine

        if self.config.enforce_joint_limits:
            for joint in self.joints:
                if not np.isfinite(joint.lower) and not np.isfinite(joint.upper):
                    continue
                row = np.zeros(self.dofs.size, dtype=np.float64)
                row[self._dof_to_local[joint.dof_address]] = 1.0
                rows.append(row)
                lower.append(joint.lower - float(qpos[joint.qpos_address]))
                upper.append(joint.upper - float(qpos[joint.qpos_address]))

        if self.config.enforce_velocity_limits and previous is not None:
            delta = differentiate_selected(self.model, previous, qpos, self.dofs)
            for local, dof in enumerate(self.dofs.tolist()):
                limit = self._maximum_dof_step(int(dof), dt)
                row = np.zeros(self.dofs.size, dtype=np.float64)
                row[local] = 1.0
                rows.append(row)
                lower.append(-limit - float(delta[local]))
                upper.append(limit - float(delta[local]))

        if self.config.enforce_com_support_constraint and any(contacts.values()):
            (
                _center,
                _center_jacobian,
                _polygon,
                _normals,
                distances,
                distance_jacobians,
                margin,
            ) = self._balance_state(
                contacts,
                foot_contact_modes=modes,
            )
            for distance, distance_jacobian in zip(
                distances,
                distance_jacobians,
            ):
                rows.append(distance_jacobian)
                lower.append(self.config.minimum_com_support_margin_m - float(distance))
                upper.append(np.inf)
            metrics["com_support_margin_m"] = float(margin)
            metrics["com_support_constraint_violation_m"] = max(
                self.config.minimum_com_support_margin_m - float(margin),
                0.0,
            )

        if self.config.natural_arm_reach:
            if self.config.enforce_arm_manipulability_constraint:
                for side in ("left", "right"):
                    self._forward(qpos)
                    sigma = float(self._arm_singular_values(side)[-1])
                    gradient = self._arm_minimum_singular_value_gradient(
                        qpos,
                        side,
                        sigma,
                    )
                    rows.append(gradient)
                    lower.append(self.config.arm_hard_minimum_singular_value - sigma)
                    upper.append(np.inf)
            self._forward(qpos)
            if self.config.enforce_arm_reach_reserve_constraint:
                for side in ("left", "right"):
                    reach_ratio, _distance, derivative = self._arm_reach_state(side)
                    rows.append(derivative)
                    lower.append(-np.inf)
                    upper.append(self.config.arm_hard_maximum_reach_ratio - reach_ratio)
            if self.config.enforce_arm_joint_margin_constraint:
                for side in ("left", "right"):
                    for joint in self._arm_joints_by_side[side]:
                        if not np.isfinite(joint.lower) or not np.isfinite(joint.upper):
                            continue
                        margin = min(
                            self.config.arm_minimum_joint_margin_rad,
                            0.5 * (joint.upper - joint.lower),
                        )
                        row = np.zeros(self.dofs.size, dtype=np.float64)
                        row[self._dof_to_local[joint.dof_address]] = 1.0
                        value = float(qpos[joint.qpos_address])
                        rows.append(row)
                        lower.append(joint.lower + margin - value)
                        upper.append(joint.upper - margin - value)

        if self.config.natural_arm_reach and self.config.enforce_arm_elbow_hyperextension_constraint:
            flexion_floor = -self.config.arm_elbow_hyperextension_limit_rad
            for side in ("left", "right"):
                joint = self._joint_by_name(f"{side}_elbow_joint")
                if joint is None:
                    continue
                flexion, sign = self._signed_elbow_flexion(side)
                row = np.zeros(self.dofs.size, dtype=np.float64)
                row[self._dof_to_local[joint.dof_address]] = sign
                rows.append(row)
                lower.append(flexion_floor - flexion)
                upper.append(np.inf)

        if self.config.natural_arm_reach and self.config.enforce_arm_upper_arm_front_constraint:
            workspace_metrics, workspace_derivatives = self._arm_workspace_state()
            for side in ("left", "right"):
                key = f"{side}_upper_arm_workspace_front_cos"
                rows.append(workspace_derivatives[key])
                lower.append(self.config.arm_minimum_upper_arm_front_cos - float(workspace_metrics[key]))
                upper.append(np.inf)

        if self.config.natural_arm_reach and self.config.enforce_arm_workspace_constraint:
            workspace_metrics, workspace_derivatives = self._arm_workspace_state()
            workspace_minimums = self._arm_workspace_thresholds(preferred=False)
            for side in ("left", "right"):
                for (endpoint, axis), minimum in workspace_minimums.items():
                    key = f"{side}_{endpoint}_workspace_{axis}_m"
                    rows.append(workspace_derivatives[key])
                    lower.append(minimum - float(workspace_metrics[key]))
                    upper.append(np.inf)
            height_maximum = float(self.config.arm_elbow_max_endpoint_height_overshoot_m)
            for side in ("left", "right"):
                key = f"{side}_elbow_workspace_endpoint_height_overshoot_m"
                rows.append(workspace_derivatives[key])
                lower.append(-np.inf)
                upper.append(height_maximum - float(workspace_metrics[key]))

        for side, in_contact in contacts.items():
            mode = modes[side]
            enforce_nonpenetration = (not in_contact and self.config.enforce_swing_foot_nonpenetration) or (
                in_contact
                and mode
                in {
                    FootContactMode.MEAN_CONTACT,
                    FootContactMode.TOE_CONTACT,
                }
            )
            if not enforce_nonpenetration:
                continue
            points, jacobians = sole_points_and_jacobians(
                self.model,
                self.data,
                self.foot_body_ids[side],
                self.dofs,
            )
            clearances = points[:, 2] - G1_SOLE_RADIUS_M - self.config.ground_z
            for clearance, jacobian in zip(clearances, jacobians[:, 2, :]):
                rows.append(jacobian)
                # The geometric constraint is exactly z >= ground.  A small
                # tolerance is used only for diagnostics, never as an allowed
                # penetration depth.
                lower.append(-float(clearance))
                upper.append(np.inf)
            if in_contact and mode == FootContactMode.TOE_CONTACT:
                for index in G1_SOLE_HEEL_INDICES.tolist():
                    rows.append(jacobians[index, 2, :])
                    lower.append(-np.inf)
                    upper.append(self.config.max_tiptoe_heel_lift_m - float(clearances[index]))
                anchor = None if foot_anchors is None else foot_anchors.get(side)
                if anchor is not None:
                    toe_rise_angle = self._toe_rise_angle(side, anchor)
                    pitch_axis_world = anchor.foot_rotation_world[:, 1]
                    pitch_jacobian = pitch_axis_world @ self._foot_angular_jacobian(side)
                    rows.append(pitch_jacobian)
                    lower.append(-float(toe_rise_angle))
                    upper.append(self.config.max_tiptoe_angle_rad - float(toe_rise_angle))

        minimum_collision = self.config.collision_detection_distance_m
        if self.config.enforce_collision and self.collision_pairs:
            collisions = linearize_collisions(
                self.model,
                self.data,
                self.collision_pairs,
                self.dofs,
                detection_distance=self.config.collision_detection_distance_m,
            )
            for collision in collisions:
                minimum_collision = min(minimum_collision, collision.distance)
                rows.append(collision.jacobian)
                lower.append(self.config.collision_margin_m - collision.distance)
                upper.append(np.inf)
        metrics["minimum_collision_distance_m"] = float(minimum_collision)

        if self.scene_constraints is not None:
            scene_rows, scene_lower = self.scene_constraints.linearize(self.data.qpos, self.dofs)
            rows.extend(scene_rows)
            lower.extend(scene_lower)
            upper.extend([np.inf] * len(scene_lower))

        if not rows:
            return (
                np.zeros((0, self.dofs.size)),
                np.zeros(0),
                np.zeros(0),
                metrics,
            )
        return np.vstack(rows), np.asarray(lower), np.asarray(upper), metrics
