"""Numerics equations for the accepted grounded Omni solver."""

from __future__ import annotations

from ._common import (
    Any,
    FootContactMode,
    InteractionFrame,
    LinearConstraint,
    _HardLinearization,
    _linear_violation,
    _ObjectRelativeStanceTarget,
    _ReducedSolve,
    _StepNormConstraint,
    _SupportFootAnchor,
    clamp_joint_limits,
    differentiate_selected,
    integrate_selected,
    minimize,
    np,
    replace,
)


class NumericsMixin:
    """Numerics component; state is owned by the solver instance."""

    def _solve_reduced_step(
        self,
        objective_matrix: np.ndarray,
        objective_target: np.ndarray,
        hard: _HardLinearization,
        constraint_matrix: np.ndarray,
        constraint_lower: np.ndarray,
        constraint_upper: np.ndarray,
        step_norm_constraints: tuple[_StepNormConstraint, ...] = (),
    ) -> _ReducedSolve:
        d0 = hard.particular
        nullspace = hard.nullspace
        # ``d0`` is the minimum-norm hard-equality particular solution and is
        # orthogonal to ``nullspace``.  The trust budget for lower-priority
        # feasibility/objective motion therefore has to be added in
        # quadrature.  Using merely ``max(trust_region, ||d0||)`` leaves no
        # usable null-space radius whenever grounding the feet requires a
        # large particular step.
        particular_norm = float(np.linalg.norm(d0))
        nullspace_trust_region = float(self.config.trust_region)
        if self.config.natural_arm_reach:
            nullspace_trust_region = max(
                nullspace_trust_region,
                float(self.config.arm_naturalness_trust_region),
            )
        trust_radius = float(np.hypot(particular_norm, nullspace_trust_region))
        if nullspace.shape[1] == 0:
            values = constraint_matrix @ d0 if constraint_matrix.shape[0] else np.zeros(0)
            violation = _linear_violation(values, constraint_lower, constraint_upper)
            for constraint in step_norm_constraints:
                vector = constraint.offset + d0[constraint.local_indices]
                violation = max(
                    violation,
                    float(np.linalg.norm(vector)) - constraint.limit,
                )
            success = violation <= 1.0e-7 and float(np.linalg.norm(d0)) <= trust_radius + 1.0e-9
            return _ReducedSolve(d0, success, "zero-dimensional hard null space", violation, trust_radius)

        reduced_matrix = objective_matrix @ nullspace
        constant = objective_matrix @ d0 - objective_target
        damping = float(self.config.quadratic_damping)

        def objective(value: np.ndarray) -> float:
            increment = d0 + nullspace @ value
            residual = reduced_matrix @ value + constant
            return 0.5 * float(residual @ residual) + 0.5 * damping * float(increment @ increment)

        def gradient(value: np.ndarray) -> np.ndarray:
            increment = d0 + nullspace @ value
            residual = reduced_matrix @ value + constant
            return reduced_matrix.T @ residual + damping * (nullspace.T @ increment)

        constraints: list[Any] = []
        if constraint_matrix.shape[0]:
            reduced_constraints = constraint_matrix @ nullspace
            offset = constraint_matrix @ d0
            constraints.append(
                LinearConstraint(
                    reduced_constraints,
                    constraint_lower - offset,
                    constraint_upper - offset,
                )
            )

        for step_constraint in step_norm_constraints:
            indices = step_constraint.local_indices
            offset = step_constraint.offset
            limit = float(step_constraint.limit)

            def step_norm(
                value: np.ndarray,
                *,
                local_indices: np.ndarray = indices,
                base_offset: np.ndarray = offset,
                radius: float = limit,
            ) -> float:
                increment = d0 + nullspace @ value
                vector = base_offset + increment[local_indices]
                return radius**2 - float(vector @ vector)

            def step_norm_gradient(
                value: np.ndarray,
                *,
                local_indices: np.ndarray = indices,
                base_offset: np.ndarray = offset,
            ) -> np.ndarray:
                increment = d0 + nullspace @ value
                vector = base_offset + increment[local_indices]
                return -2.0 * (nullspace[local_indices].T @ vector)

            constraints.append(
                {
                    "type": "ineq",
                    "fun": step_norm,
                    "jac": step_norm_gradient,
                }
            )

        def trust(value: np.ndarray) -> float:
            increment = d0 + nullspace @ value
            return trust_radius**2 - float(increment @ increment)

        def trust_gradient(value: np.ndarray) -> np.ndarray:
            increment = d0 + nullspace @ value
            return -2.0 * (nullspace.T @ increment)

        constraints.append({"type": "ineq", "fun": trust, "jac": trust_gradient})
        result = minimize(
            objective,
            np.zeros(nullspace.shape[1], dtype=np.float64),
            jac=gradient,
            method="SLSQP",
            constraints=constraints,
            options={
                "maxiter": self.config.slsqp_max_iterations,
                "ftol": self.config.slsqp_ftol,
                "disp": False,
            },
        )
        increment = d0 + nullspace @ np.asarray(result.x, dtype=np.float64)
        values = constraint_matrix @ increment if constraint_matrix.shape[0] else np.zeros(0)
        violation = _linear_violation(values, constraint_lower, constraint_upper)
        for step_constraint in step_norm_constraints:
            vector = step_constraint.offset + increment[step_constraint.local_indices]
            violation = max(
                violation,
                float(np.linalg.norm(vector)) - step_constraint.limit,
            )
        trust_violation = max(0.0, float(np.linalg.norm(increment)) - trust_radius)
        violation = max(violation, trust_violation)
        success = bool(np.all(np.isfinite(increment)) and violation <= 2.0e-6)
        return _ReducedSolve(
            increment=increment,
            success=success,
            message=str(result.message),
            inequality_violation=float(violation),
            trust_radius=trust_radius,
        )

    def _finalize_hard_manifold(
        self,
        qpos: np.ndarray,
        targets: dict[str, np.ndarray],
        contacts: dict[str, bool],
        previous: np.ndarray | None,
        dt: float,
        normalized_human: np.ndarray,
        *,
        foot_contact_mode: str | FootContactMode | None = None,
        foot_contact_modes: dict[str, str | FootContactMode] | None = None,
        foot_anchors: dict[str, _SupportFootAnchor | None] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Project away residual hard errors after all soft optimization.

        Wrist reprojection after a soft/null-space step is nonlinear and can
        move a contacting sole by a fraction of a millimetre.  This final
        phase has no interaction, balance, temporal, or body-prior objective:
        it repeatedly solves only the wrist/foot equalities plus robot
        feasibility, choosing the minimum-norm feasible tangent step.
        """

        info: dict[str, Any] = {
            "hard_finalize_iterations": 0,
            "hard_finalize_succeeded": False,
            "hard_finalize_message": "not run",
            "hard_finalize_inequality_violation": 0.0,
        }
        identity = np.eye(self.dofs.size, dtype=np.float64)
        zero = np.zeros(self.dofs.size, dtype=np.float64)
        qpos, projected, _, wrist_metrics = self._project_wrist_manifold(qpos, targets)
        if not projected:
            info["hard_finalize_message"] = "initial wrist projection failed"
            return qpos, info
        for iteration in range(self.config.max_hard_finalize_iterations + 1):
            self._forward(qpos)
            _, _, wrist_metrics, _ = self._wrist_residual_jacobian(qpos, targets)
            foot_metrics = self._hard_foot_metrics(
                contacts,
                foot_contact_mode=foot_contact_mode,
                foot_contact_modes=foot_contact_modes,
                foot_anchors=foot_anchors,
            )
            constraint_matrix, lower, upper, _ = self._constraint_rows(
                qpos,
                contacts,
                previous,
                dt,
                normalized_human=normalized_human,
                foot_contact_mode=foot_contact_mode,
                foot_contact_modes=foot_contact_modes,
                foot_anchors=foot_anchors,
            )
            step_norm_constraints = self._step_norm_constraints(qpos, previous)
            current_violation = _linear_violation(
                np.zeros(constraint_matrix.shape[0], dtype=np.float64),
                lower,
                upper,
            )
            for constraint in step_norm_constraints:
                current_violation = max(
                    current_violation,
                    float(np.linalg.norm(constraint.offset)) - constraint.limit,
                )
            wrist_ready = self._wrist_merit(wrist_metrics) <= 1.0
            feet_ready = (
                foot_metrics["maximum_contact_foot_height_error_m"]
                <= self.config.contact_height_tolerance_m + 1.0e-9
                and foot_metrics["maximum_ground_penetration_m"]
                <= self.config.penetration_tolerance_m + 1.0e-9
                and foot_metrics["maximum_support_anchor_position_error_m"]
                <= self.config.support_anchor_position_tolerance_m + 1.0e-9
                and foot_metrics["maximum_support_foot_yaw_drift_rad"]
                <= self.config.support_anchor_rotation_tolerance_rad + 1.0e-9
                and foot_metrics["maximum_tiptoe_heel_lift_violation_m"]
                <= self.config.penetration_tolerance_m + 1.0e-9
                and foot_metrics["maximum_tiptoe_angle_violation_rad"]
                <= self.config.rotation_tolerance_rad + 1.0e-9
            )
            if wrist_ready and feet_ready and current_violation <= 2.0e-6:
                info.update(
                    {
                        "hard_finalize_iterations": iteration,
                        "hard_finalize_succeeded": True,
                        "hard_finalize_message": "hard manifold satisfied",
                        "hard_finalize_inequality_violation": float(current_violation),
                    }
                )
                return qpos, info
            if iteration >= self.config.max_hard_finalize_iterations:
                info.update(
                    {
                        "hard_finalize_iterations": iteration,
                        "hard_finalize_message": "hard manifold iteration limit reached",
                        "hard_finalize_inequality_violation": float(current_violation),
                    }
                )
                return qpos, info

            hard = self._hard_linearization(
                qpos,
                targets,
                contacts,
                foot_contact_mode=foot_contact_mode,
                foot_contact_modes=foot_contact_modes,
                foot_anchors=foot_anchors,
            )
            if hard.wrist_linear_residual > 1.0e-6 or hard.foot_linear_residual > 1.0e-5:
                info.update(
                    {
                        "hard_finalize_iterations": iteration,
                        "hard_finalize_message": "hard equality linearization is rank-infeasible",
                    }
                )
                return qpos, info
            reduced = self._solve_reduced_step(
                identity,
                zero,
                hard,
                constraint_matrix,
                lower,
                upper,
                step_norm_constraints,
            )
            info.update(
                {
                    "hard_finalize_iterations": iteration + 1,
                    "hard_finalize_message": reduced.message,
                    "hard_finalize_inequality_violation": reduced.inequality_violation,
                }
            )
            if not reduced.success:
                return qpos, info
            qpos = integrate_selected(self.model, qpos, self.dofs, reduced.increment)
            clamp_joint_limits(qpos, self.joints)
        return qpos, info

    def _solve_frame(
        self,
        qpos: np.ndarray,
        targets: dict[str, np.ndarray],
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
        dt: float,
        *,
        foot_contact_mode: str | FootContactMode | None = None,
        foot_contact_modes: dict[str, str | FootContactMode] | None = None,
        foot_anchors: dict[str, _SupportFootAnchor | None] | None = None,
        previous_heel_heights: dict[str, float] | None = None,
        previous_previous_heel_heights: dict[str, float] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        modes = self._resolve_foot_contact_modes(
            contacts,
            foot_contact_mode=foot_contact_mode,
            foot_contact_modes=foot_contact_modes,
        )
        qpos, projected, projection_iterations, projection_metrics = self._project_wrist_manifold(
            qpos,
            targets,
        )
        solver_info: dict[str, Any] = {
            "initial_wrist_projection_iterations": int(projection_iterations),
            "initial_wrist_projection_succeeded": bool(projected),
            "outer_iterations": 0,
            "last_reduced_solver_message": "not run",
            "last_reduced_inequality_violation": 0.0,
            "wrist_jacobian_rank": 0,
            "foot_constraint_rank": 0,
        }
        if not projected:
            solver_info["infeasible_reason"] = "dual-wrist projection did not converge"
            solver_info.update(projection_metrics)
            return qpos, solver_info

        for outer in range(self.config.max_outer_iterations):
            self._forward(qpos)
            hard = self._hard_linearization(
                qpos,
                targets,
                contacts,
                foot_contact_modes=modes,
                foot_anchors=foot_anchors,
            )
            solver_info.update(
                {
                    "outer_iterations": outer + 1,
                    "wrist_jacobian_rank": int(hard.wrist_rank),
                    "foot_constraint_rank": int(hard.foot_rank),
                    "wrist_linear_residual": float(hard.wrist_linear_residual),
                    "foot_linear_residual": float(hard.foot_linear_residual),
                }
            )
            if hard.wrist_linear_residual > 1.0e-6 or hard.foot_linear_residual > 1.0e-5:
                solver_info["infeasible_reason"] = "hard equality linearization is rank-infeasible"
                break
            objective_matrix, objective_target, _, _, _ = self._soft_system(
                qpos,
                interaction,
                anchors,
                normalized_human,
                contacts,
                precontact,
                balance_preview_contacts,
                balance_preview_scale,
                previous,
                previous_previous,
                qpos_nominal,
                torso_relative_offset,
                object_relative_stance_target,
                foot_contact_modes=modes,
                foot_anchors=foot_anchors,
                previous_heel_heights=previous_heel_heights,
                previous_previous_heel_heights=previous_previous_heel_heights,
            )
            constraint_matrix, constraint_lower, constraint_upper, _ = self._constraint_rows(
                qpos,
                contacts,
                previous,
                dt,
                normalized_human=normalized_human,
                foot_contact_modes=modes,
                foot_anchors=foot_anchors,
            )
            step_norm_constraints = self._step_norm_constraints(qpos, previous)
            reduced = self._solve_reduced_step(
                objective_matrix,
                objective_target,
                hard,
                constraint_matrix,
                constraint_lower,
                constraint_upper,
                step_norm_constraints,
            )
            solver_info.update(
                {
                    "last_reduced_solver_message": reduced.message,
                    "last_reduced_inequality_violation": reduced.inequality_violation,
                    "last_trust_radius": reduced.trust_radius,
                }
            )
            if not reduced.success:
                solver_info["infeasible_reason"] = "reduced feasibility problem did not converge"
                break
            old_qpos = qpos.copy()
            qpos = integrate_selected(self.model, qpos, self.dofs, reduced.increment)
            clamp_joint_limits(qpos, self.joints)
            qpos, projected, reproject_iterations, _ = self._project_wrist_manifold(qpos, targets)
            solver_info["last_wrist_reprojection_iterations"] = int(reproject_iterations)
            if not projected:
                solver_info["infeasible_reason"] = "post-nullspace wrist reprojection failed"
                break
            step = differentiate_selected(self.model, old_qpos, qpos, self.dofs)
            self._forward(qpos)
            foot_metrics = self._hard_foot_metrics(
                contacts,
                foot_contact_modes=modes,
                foot_anchors=foot_anchors,
            )
            if (
                float(np.linalg.norm(step)) <= 2.0e-5
                and foot_metrics["maximum_contact_foot_height_error_m"]
                <= self.config.contact_height_tolerance_m
            ):
                break
        qpos, finalize_info = self._finalize_hard_manifold(
            qpos,
            targets,
            contacts,
            previous,
            dt,
            normalized_human,
            foot_contact_modes=modes,
            foot_anchors=foot_anchors,
        )
        solver_info.update(finalize_info)
        if bool(finalize_info["hard_finalize_succeeded"]):
            # A lower-priority SQP step may fail while the exact manifold is
            # still reachable.  In that case the hard-only finalizer is the
            # authoritative feasibility result.
            solver_info.pop("infeasible_reason", None)
        else:
            solver_info.setdefault("infeasible_reason", "final hard-manifold projection failed")
        return qpos, solver_info

    def _candidate_score(self, diagnostics: dict[str, Any]) -> tuple[float, ...]:
        """Lexicographic score used only to choose between numerical starts."""

        wrist_ratio = max(
            float(diagnostics["wrist_max_position_error_m"]) / self.config.position_tolerance_m,
            float(diagnostics["wrist_max_rotation_error_rad"]) / self.config.rotation_tolerance_rad,
        )
        robot_ratios = [
            float(diagnostics["maximum_joint_limit_violation_rad"])
            / max(self.config.joint_limit_tolerance_rad, 1.0e-8),
            float(diagnostics["maximum_ground_penetration_m"])
            / max(self.config.penetration_tolerance_m, 1.0e-8),
        ]
        if self.config.enforce_collision:
            robot_ratios.append(
                float(diagnostics["maximum_collision_violation_m"])
                / max(self.config.collision_tolerance_m, 1.0e-8)
            )
        if self.config.enforce_velocity_limits:
            robot_ratios.extend(
                [
                    float(diagnostics["maximum_velocity_violation"]) / 1.0e-4,
                    float(diagnostics["root_translation_step_violation_m"]) / 2.0e-6,
                    float(diagnostics["root_rotation_step_violation_rad"]) / 2.0e-6,
                ]
            )
        robot_ratio = max(robot_ratios, default=0.0)
        foot_ratio = max(
            float(diagnostics["maximum_contact_foot_height_error_m"])
            / self.config.contact_height_tolerance_m,
            float(diagnostics["maximum_tiptoe_heel_lift_violation_m"])
            / max(self.config.penetration_tolerance_m, 1.0e-8),
            float(diagnostics["maximum_support_anchor_position_error_m"])
            / self.config.support_anchor_position_tolerance_m,
            float(diagnostics["maximum_support_foot_yaw_drift_rad"])
            / self.config.support_anchor_rotation_tolerance_rad,
            float(diagnostics["maximum_tiptoe_angle_violation_rad"])
            / max(self.config.rotation_tolerance_rad, 1.0e-8),
        )
        toe_count = sum(
            diagnostics[f"{side}_contact_mode"] == FootContactMode.TOE_CONTACT.value
            for side in ("left", "right")
        )
        support_margin_value = float(diagnostics["com_support_margin_m"])
        balance_ratio = (
            max(
                self.config.minimum_com_support_margin_m - support_margin_value,
                0.0,
            )
            / max(self.config.com_support_constraint_tolerance_m, 1.0e-8)
            if self.config.enforce_com_support_constraint and np.isfinite(support_margin_value)
            else 0.0
        )
        if self.config.natural_arm_reach:
            singularity_ratio = max(
                self.config.arm_minimum_singular_value - float(diagnostics["minimum_arm_singular_value"]),
                0.0,
            ) / max(self.config.arm_minimum_singular_value, 1.0e-8)
            reach_ratio = float(diagnostics["maximum_arm_reach_ratio_violation"]) / max(
                self.config.arm_maximum_reach_ratio - self.config.arm_minimum_reach_ratio,
                1.0e-8,
            )
            margin_ratio = max(
                self.config.arm_joint_margin_rad - float(diagnostics["minimum_arm_joint_limit_margin_rad"]),
                0.0,
            ) / max(self.config.arm_joint_margin_rad, 1.0e-8)
            aggregate_margin_deficit = sum(
                max(
                    self.config.arm_joint_margin_rad
                    - float(diagnostics[f"{side}_arm_joint_limit_margin_rad"]),
                    0.0,
                )
                for side in ("left", "right")
            ) / max(2.0 * self.config.arm_joint_margin_rad, 1.0e-8)
            hyperextension_ratio = float(diagnostics["maximum_arm_elbow_hyperextension_violation_rad"]) / max(
                self.config.arm_elbow_hyperextension_limit_rad, 0.10
            )
            flexion_reserve_ratio = float(diagnostics["maximum_arm_elbow_flexion_reserve_deficit_rad"]) / max(
                self.config.arm_preferred_minimum_elbow_flexion_rad,
                0.10,
            )
            natural_arm_violation = max(
                singularity_ratio,
                reach_ratio,
                margin_ratio,
                hyperextension_ratio,
                flexion_reserve_ratio,
                float(diagnostics["maximum_arm_hard_reach_reserve_violation"])
                / max(self.config.arm_hard_maximum_reach_ratio, 1.0e-8),
                float(diagnostics["maximum_arm_hard_joint_margin_violation_rad"])
                / max(self.config.arm_minimum_joint_margin_rad, 1.0e-8),
                (
                    float(diagnostics["maximum_arm_workspace_violation_m"])
                    / max(self.config.position_tolerance_m, 1.0e-8)
                    if self.config.enforce_arm_workspace_constraint
                    else 0.0
                ),
                (
                    float(diagnostics["maximum_arm_upper_arm_front_violation"]) / 2.0e-6
                    if self.config.enforce_arm_upper_arm_front_constraint
                    else 0.0
                ),
            )
        else:
            natural_arm_violation = 0.0
            aggregate_margin_deficit = 0.0
        yaw_enabled = self.config.waist_yaw_prior_weight > 0.0
        arm_margin = float(diagnostics.get("waist_yaw_prior_arm_margin_rad", np.inf))
        effective_yaw_scale = float(diagnostics.get("waist_yaw_prior_effective_scale", 0.0))
        arm_margin_deficit = (
            max(
                float(self.config.waist_yaw_prior_min_arm_margin_rad) - arm_margin,
                0.0,
            )
            if yaw_enabled and effective_yaw_scale > 0.0
            else 0.0
        )
        yaw_error = (
            float(diagnostics.get("waist_yaw_tracking_abs_error_rad", 0.0)) * effective_yaw_scale
            if yaw_enabled
            else 0.0
        )
        return (
            float(wrist_ratio > 1.0),
            max(wrist_ratio - 1.0, 0.0),
            float(robot_ratio > 1.0),
            max(robot_ratio - 1.0, 0.0),
            float(foot_ratio > 1.0),
            max(foot_ratio - 1.0, 0.0),
            float(balance_ratio > 1.0),
            max(balance_ratio - 1.0, 0.0),
            natural_arm_violation,
            aggregate_margin_deficit,
            arm_margin_deficit,
            yaw_error,
            wrist_ratio,
            foot_ratio,
            float(toe_count),
            float(diagnostics["maximum_tiptoe_heel_lift_m"]),
            float(diagnostics["maximum_joint_limit_soft_margin_intrusion_rad"]),
            float(diagnostics["interaction_energy"]),
        )

    def _acquire_initial_frame_candidate(self, start: np.ndarray, **kwargs: Any):
        """Find a feasible initial pose without treating qpos0 as a time sample.

        Each retry starts from the same robot-derived pose. Only the numerical
        neighborhood changes; wrist, ground, balance and joint constraints do
        not. Normal frame-to-frame settings are restored even on exceptions.
        """
        original_config = self.config
        candidates = []
        kwargs = {**kwargs, "previous": None, "previous_previous": None}
        try:
            for attempt in range(5):
                self.config = replace(
                    original_config,
                    trust_region=original_config.trust_region * 2**attempt,
                )
                candidate = self._solve_frame_candidate(start.copy(), **kwargs)
                candidate[1].update(
                    initial_pose_acquisition=True,
                    initial_pose_acquisition_attempts=attempt + 1,
                    initial_pose_acquisition_trust_region=self.config.trust_region,
                )
                candidates.append(candidate)
                if candidate[1]["frame_feasible"]:
                    return candidate
            return min(candidates, key=lambda item: self._candidate_score(item[1]))
        finally:
            self.config = original_config

    def _solve_frame_candidate(
        self,
        start: np.ndarray,
        *,
        label: str,
        targets: dict[str, np.ndarray],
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
        dt: float,
        foot_contact_mode: str | FootContactMode | None = None,
        foot_contact_modes: dict[str, str | FootContactMode] | None = None,
        foot_anchors: dict[str, _SupportFootAnchor | None] | None = None,
        previous_heel_heights: dict[str, float] | None = None,
        previous_previous_heel_heights: dict[str, float] | None = None,
    ) -> tuple[
        np.ndarray,
        dict[str, Any],
        dict[str, np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        solved, solver_info = self._solve_frame(
            start,
            targets,
            interaction,
            anchors,
            normalized_human,
            contacts,
            precontact,
            balance_preview_contacts,
            balance_preview_scale,
            previous,
            previous_previous,
            qpos_nominal,
            torso_relative_offset,
            object_relative_stance_target,
            dt,
            foot_contact_mode=foot_contact_mode,
            foot_contact_modes=foot_contact_modes,
            foot_anchors=foot_anchors,
            previous_heel_heights=previous_heel_heights,
            previous_previous_heel_heights=previous_previous_heel_heights,
        )
        diagnostics, actual, vertices, center, polygon, _ = self._frame_diagnostics(
            solved,
            targets,
            contacts,
            precontact,
            previous,
            dt,
            interaction,
            anchors,
            solver_info,
            normalized_human,
            torso_relative_offset,
            foot_contact_mode=foot_contact_mode,
            foot_contact_modes=foot_contact_modes,
            foot_anchors=foot_anchors,
        )
        diagnostics["numerical_start"] = label
        return solved, diagnostics, actual, vertices, center, polygon
