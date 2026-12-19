"""Wrist equations for the accepted grounded Omni solver."""

from __future__ import annotations

from ._common import (
    FootContactMode,
    _HardLinearization,
    _pinv_particular_and_nullspace,
    _rotation_error,
    _SupportFootAnchor,
    clamp_joint_limits,
    integrate_selected,
    np,
    point_jacobian,
    point_transform,
)


class WristMixin:
    """Wrist component; state is owned by the solver instance."""

    def _wrist_residual_jacobian(
        self,
        qpos: np.ndarray,
        targets: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, np.ndarray]]:
        self._forward(qpos)
        residuals = []
        jacobians = []
        metrics: dict[str, float] = {}
        actual: dict[str, np.ndarray] = {}
        for side, point in (("left", self.left_wrist), ("right", self.right_wrist)):
            target = np.asarray(targets[side], dtype=np.float64)
            current = point_transform(self.data, point)
            position_error = target[:3, 3] - current[:3, 3]
            rotation_error = _rotation_error(target[:3, :3], current[:3, :3])
            jacobian_position, jacobian_rotation = point_jacobian(
                self.model,
                self.data,
                point,
                self.dofs,
            )
            residuals.extend([position_error, rotation_error])
            jacobians.extend([jacobian_position, jacobian_rotation])
            metrics[f"{side}_wrist_position_error_m"] = float(np.linalg.norm(position_error))
            metrics[f"{side}_wrist_rotation_error_rad"] = float(np.linalg.norm(rotation_error))
            metrics[f"{side}_xhand_base_position_error_m"] = metrics[f"{side}_wrist_position_error_m"]
            metrics[f"{side}_xhand_base_rotation_error_rad"] = metrics[f"{side}_wrist_rotation_error_rad"]
            actual[side] = current
        residual = np.concatenate(residuals)
        jacobian = np.vstack(jacobians)
        return residual, jacobian, metrics, actual

    def _wrist_merit(self, metrics: dict[str, float]) -> float:
        position = (
            max(
                metrics["left_wrist_position_error_m"],
                metrics["right_wrist_position_error_m"],
            )
            / self.config.position_tolerance_m
        )
        rotation = (
            max(
                metrics["left_wrist_rotation_error_rad"],
                metrics["right_wrist_rotation_error_rad"],
            )
            / self.config.rotation_tolerance_rad
        )
        return float(max(position, rotation))

    def _project_wrist_manifold(
        self,
        qpos: np.ndarray,
        targets: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, bool, int, dict[str, float]]:
        qpos = np.asarray(qpos, dtype=np.float64).copy()
        # Transporting a previous solution by a seed delta can cross a hinge
        # bound before the first Newton step.  Projection itself is always
        # performed on the joint-feasible side of that boundary.
        clamp_joint_limits(qpos, self.joints)
        projection_costs = self._wrist_projection_costs()
        inverse_costs = 1.0 / projection_costs
        last_metrics: dict[str, float] = {}
        for iteration in range(self.config.max_wrist_projection_iterations + 1):
            residual, jacobian, metrics, _ = self._wrist_residual_jacobian(qpos, targets)
            last_metrics = metrics
            if self._wrist_merit(metrics) <= 1.0:
                return qpos, True, iteration, metrics
            if iteration >= self.config.max_wrist_projection_iterations:
                break
            row_scale = np.asarray([1.0, 1.0, 1.0, 0.25, 0.25, 0.25] * 2)
            scaled_jacobian = row_scale[:, None] * jacobian
            scaled_residual = row_scale * residual
            (
                metric_increment,
                metric_nullspace,
                _,
                linear_residual,
            ) = _pinv_particular_and_nullspace(
                scaled_jacobian * inverse_costs[None],
                scaled_residual,
                rcond=self.config.nullspace_rcond,
            )
            # The minimum-norm wrist projection can run an arm hinge directly
            # into its bound and then stall there after clamp_joint_limits().
            # Use the exact linear wrist null space to recenter only arm
            # coordinates that have entered their configured soft-limit band.
            # This is a local feasibility correction, not a reference-pose
            # prior: it depends solely on the robot's own joint range and
            # leaves the linearized dual-wrist residual unchanged.
            if metric_nullspace.shape[1] > 0 and self.config.joint_limit_soft_margin_rad > 0.0:
                desired = np.zeros(self.dofs.size, dtype=np.float64)
                weights = np.zeros(self.dofs.size, dtype=np.float64)
                for joint in self.joints:
                    if joint.dof_address not in self._arm_dofs:
                        continue
                    if not np.isfinite(joint.lower) or not np.isfinite(joint.upper):
                        continue
                    half_range = 0.5 * (joint.upper - joint.lower)
                    margin = min(self.config.joint_limit_soft_margin_rad, half_range)
                    value = float(qpos[joint.qpos_address])
                    target = float(
                        np.clip(
                            value,
                            joint.lower + margin,
                            joint.upper - margin,
                        )
                    )
                    correction = target - value
                    if abs(correction) <= 1.0e-12:
                        continue
                    local = self._dof_to_local[joint.dof_address]
                    desired[local] = correction
                    weights[local] = 1.0
                if np.any(weights > 0.0):
                    physical_nullspace = inverse_costs[:, None] * metric_nullspace
                    system = weights[:, None] * physical_nullspace
                    rhs = weights * (desired - inverse_costs * metric_increment)
                    null_coordinates, *_ = np.linalg.lstsq(system, rhs, rcond=self.config.nullspace_rcond)
                    null_increment = metric_nullspace @ null_coordinates
                    physical_null_increment = inverse_costs * null_increment
                    null_norm = float(np.linalg.norm(physical_null_increment))
                    maximum_null_norm = 0.5 * self.config.max_projection_step
                    if null_norm > maximum_null_norm > 0.0:
                        null_increment *= maximum_null_norm / null_norm
                    metric_increment = metric_increment + null_increment
            increment = inverse_costs * metric_increment
            if not np.all(np.isfinite(increment)) or linear_residual > 5.0e-3:
                break
            norm = float(np.linalg.norm(increment))
            if norm > self.config.max_projection_step:
                increment *= self.config.max_projection_step / norm
            old_merit = self._wrist_merit(metrics)
            accepted = False
            for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
                candidate = integrate_selected(
                    self.model,
                    qpos,
                    self.dofs,
                    alpha * increment,
                )
                clamp_joint_limits(candidate, self.joints)
                _, _, candidate_metrics, _ = self._wrist_residual_jacobian(candidate, targets)
                if self._wrist_merit(candidate_metrics) < old_merit - 1.0e-8:
                    qpos = candidate
                    accepted = True
                    break
            if not accepted:
                break
        return qpos, False, self.config.max_wrist_projection_iterations, last_metrics

    def _hard_linearization(
        self,
        qpos: np.ndarray,
        targets: dict[str, np.ndarray],
        contacts: dict[str, bool],
        *,
        foot_contact_mode: str | FootContactMode | None = None,
        foot_contact_modes: dict[str, str | FootContactMode] | None = None,
        foot_anchors: dict[str, _SupportFootAnchor | None] | None = None,
    ) -> _HardLinearization:
        residual, wrist_jacobian, _, _ = self._wrist_residual_jacobian(qpos, targets)
        row_scale = np.asarray([1.0, 1.0, 1.0, 0.25, 0.25, 0.25] * 2)
        wrist_particular, wrist_nullspace, wrist_rank, wrist_residual = _pinv_particular_and_nullspace(
            row_scale[:, None] * wrist_jacobian,
            row_scale * residual,
            rcond=self.config.nullspace_rcond,
        )
        foot_jacobian, foot_error = self._foot_equalities(
            contacts,
            foot_contact_mode=foot_contact_mode,
            foot_contact_modes=foot_contact_modes,
            foot_anchors=foot_anchors,
        )
        if foot_jacobian.shape[0] == 0:
            return _HardLinearization(
                particular=wrist_particular,
                nullspace=wrist_nullspace,
                wrist_rank=wrist_rank,
                foot_rank=0,
                wrist_linear_residual=wrist_residual,
                foot_linear_residual=0.0,
            )
        reduced_foot = foot_jacobian @ wrist_nullspace
        reduced_error = foot_error - foot_jacobian @ wrist_particular
        foot_particular, foot_nullspace, foot_rank, foot_residual = _pinv_particular_and_nullspace(
            reduced_foot,
            reduced_error,
            rcond=self.config.nullspace_rcond,
        )
        return _HardLinearization(
            particular=wrist_particular + wrist_nullspace @ foot_particular,
            nullspace=wrist_nullspace @ foot_nullspace,
            wrist_rank=wrist_rank,
            foot_rank=foot_rank,
            wrist_linear_residual=wrist_residual,
            foot_linear_residual=foot_residual,
        )
