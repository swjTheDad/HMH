"""Initialization equations for the accepted grounded Omni solver."""

from __future__ import annotations

from ._common import (
    G1_SOLE_RADIUS_M,
    KEYPOINT_NAMES,
    Any,
    JointCoordinate,
    Rotation,
    _StepNormConstraint,
    _wrap_angle,
    clamp_joint_limits,
    differentiate_selected,
    mujoco,
    np,
    point_cloud_and_jacobian,
    point_position,
    sole_points_and_jacobians,
)


class InitializationMixin:
    """Initialization component; state is owned by the solver instance."""

    def _maximum_dof_step(self, dof: int, dt: float) -> float:
        """Return the active hard displacement limit for one generalized DOF."""

        if int(dof) in self._root_translation_dofs:
            return float(self.config.max_root_linear_velocity_m_s * dt)
        if int(dof) in self._root_rotation_dofs:
            return float(self.config.max_root_angular_velocity_rad_s * dt)
        limit = float(self.config.max_joint_velocity_rad_s * dt)
        if int(dof) in self._waist_dofs and self.config.max_waist_step_rad > 0.0:
            limit = min(limit, float(self.config.max_waist_step_rad))
        elif int(dof) in self._arm_dofs and self._active_max_arm_step_rad > 0.0:
            limit = min(limit, self._active_max_arm_step_rad)
        elif int(dof) in self._leg_dofs and self.config.max_leg_step_rad > 0.0:
            limit = min(limit, float(self.config.max_leg_step_rad))
        elif self.config.max_other_joint_step_rad > 0.0:
            limit = min(limit, float(self.config.max_other_joint_step_rad))
        return limit

    def _step_norm_constraints(
        self,
        qpos: np.ndarray,
        previous: np.ndarray | None,
    ) -> tuple[_StepNormConstraint, ...]:
        """Build true root translation/rotation frame-step constraints."""

        if previous is None or not self.config.enforce_velocity_limits:
            return ()
        delta = differentiate_selected(self.model, previous, qpos, self.dofs)
        constraints: list[_StepNormConstraint] = []
        for label, indices, limit in (
            (
                "root_translation",
                self._root_translation_local_columns,
                self.config.max_root_translation_step_m,
            ),
            (
                "root_rotation",
                self._root_rotation_local_columns,
                self.config.max_root_rotation_step_rad,
            ),
        ):
            if limit <= 0.0:
                continue
            constraints.append(
                _StepNormConstraint(
                    local_indices=indices,
                    offset=delta[indices].copy(),
                    limit=float(limit),
                    label=label,
                )
            )
        return tuple(constraints)

    def _find_root_qpos_address(self) -> int:
        for joint in range(self.model.njnt):
            if int(self.model.jnt_bodyid[joint]) != self.root_body_id:
                continue
            if int(self.model.jnt_type[joint]) == int(mujoco.mjtJoint.mjJNT_FREE):
                return int(self.model.jnt_qposadr[joint])
        raise ValueError(f"Robot root body {self.model.body(self.root_body_id).name!r} has no free joint")

    def _find_root_dofs(self) -> set[int]:
        for joint in range(self.model.njnt):
            if int(self.model.jnt_bodyid[joint]) != self.root_body_id:
                continue
            if int(self.model.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_FREE):
                continue
            start = int(self.model.jnt_dofadr[joint])
            return set(range(start, start + 6))
        raise ValueError(f"Robot root body {self.model.body(self.root_body_id).name!r} has no free joint")

    def _wrist_projection_costs(self) -> np.ndarray:
        """Return the diagonal reference-change metric for hard wrist IK."""

        costs = np.ones(self.dofs.size, dtype=np.float64)
        for local, raw_dof in enumerate(self.dofs.tolist()):
            dof = int(raw_dof)
            if dof in self._root_dofs:
                costs[local] = self.config.wrist_projection_root_cost
            elif dof in self._waist_dofs:
                costs[local] = self.config.wrist_projection_waist_cost
            elif dof in self._leg_dofs:
                costs[local] = self.config.wrist_projection_leg_cost
            elif dof not in self._arm_dofs:
                costs[local] = self.config.wrist_projection_other_cost
        if np.any(~np.isfinite(costs)) or np.any(costs <= 0.0):
            raise ValueError("All wrist projection costs must be finite and positive")
        return costs

    def _joint_by_name(self, name: str) -> JointCoordinate | None:
        return next((joint for joint in self.joints if joint.name == name), None)

    def _kinematic_path_length(self, start: Any, end: Any) -> float:
        """Return a configuration-invariant upper bound on endpoint reach.

        The bound is the sum of fixed body offsets along the MuJoCo tree plus
        the installed X-Hand mount offset.  It is robot-intrinsic and therefore
        does not import a stance, root position, or joint angle from an older
        trajectory.
        """

        length = float(np.linalg.norm(end.local_position))
        body = int(end.body_id)
        while body != int(start.body_id) and body != 0:
            length += float(np.linalg.norm(self.model.body_pos[body]))
            body = int(self.model.body_parentid[body])
        if body != int(start.body_id):
            raise ValueError(f"Kinematic point {end.name!r} is not below {start.name!r}")
        if length <= 1.0e-8:
            raise ValueError(f"Degenerate arm path length for {end.name!r}")
        return length

    def _forward(self, qpos: np.ndarray) -> None:
        self.data.qpos[:] = np.asarray(qpos, dtype=np.float64)
        mujoco.mj_forward(self.model, self.data)

    def _robot_keypoints(self, qpos: np.ndarray) -> np.ndarray:
        self._forward(qpos)
        positions, _ = point_cloud_and_jacobian(
            self.model,
            self.data,
            self.robot_points,
            KEYPOINT_NAMES,
            self.dofs,
        )
        return positions

    def _initialize_qpos(
        self,
        targets: dict[str, np.ndarray],
        normalized_human: np.ndarray,
        qpos_seed: np.ndarray | None,
    ) -> np.ndarray:
        if qpos_seed is not None:
            qpos = np.asarray(qpos_seed, dtype=np.float64).copy()
            if qpos.shape != (self.model.nq,):
                raise ValueError(f"Expected qpos seed with shape ({self.model.nq},), got {qpos.shape}")
        else:
            qpos = np.asarray(self.model.qpos0, dtype=np.float64).copy()
            self._forward(qpos)
            if self.config.natural_arm_reach:
                robot_left = point_position(self.data, self.left_wrist)
                robot_right = point_position(self.data, self.right_wrist)
                robot_lateral = robot_left[:2] - robot_right[:2]
                target_lateral = targets["left"][:2, 3] - targets["right"][:2, 3]
                if np.linalg.norm(robot_lateral) > 1.0e-8 and np.linalg.norm(target_lateral) > 1.0e-8:
                    yaw_delta = _wrap_angle(
                        float(np.arctan2(target_lateral[1], target_lateral[0]))
                        - float(np.arctan2(robot_lateral[1], robot_lateral[0]))
                    )
                    quaternion_address = self._root_qpos_address + 3
                    quaternion_wxyz = qpos[quaternion_address : quaternion_address + 4]
                    root_rotation = Rotation.from_quat(quaternion_wxyz[[1, 2, 3, 0]])
                    aligned_xyzw = (Rotation.from_euler("z", yaw_delta) * root_rotation).as_quat()
                    qpos[quaternion_address : quaternion_address + 4] = aligned_xyzw[[3, 0, 1, 2]]
                    self._forward(qpos)
            current_midpoint = 0.5 * (
                point_position(self.data, self.left_wrist) + point_position(self.data, self.right_wrist)
            )
            target_midpoint = 0.5 * (targets["left"][:3, 3] + targets["right"][:3, 3])
            qpos[self._root_qpos_address : self._root_qpos_address + 3] += target_midpoint - current_midpoint
            if not self.config.natural_arm_reach:
                # Retain the original side-path initialization exactly unless
                # the robot-intrinsic arm mode is requested.  Natural-arm mode
                # must not choose its reach branch from an absolute human
                # pelvis position; the exact X-Hand targets and G1 morphology
                # are sufficient.
                source_pelvis = normalized_human[KEYPOINT_NAMES.index("pelvis")]
                qpos[self._root_qpos_address : self._root_qpos_address + 2] += 0.25 * (
                    source_pelvis[:2] - qpos[self._root_qpos_address : self._root_qpos_address + 2]
                )
        clamp_joint_limits(qpos, self.joints)
        self._forward(qpos)
        clearances = []
        for foot_body in self.foot_body_ids.values():
            points, _ = sole_points_and_jacobians(
                self.model,
                self.data,
                foot_body,
                self.dofs,
            )
            clearances.extend(points[:, 2] - G1_SOLE_RADIUS_M - self.config.ground_z)
        if clearances:
            qpos[self._root_qpos_address + 2] -= float(np.min(clearances))
        return qpos

    def _apply_initial_root_backward_offset(
        self,
        qpos: np.ndarray,
        targets: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Move a startup pose horizontally away from its interaction anchor."""

        offset = float(self.config.initial_root_backward_offset_m)
        shifted = np.asarray(qpos, dtype=np.float64).copy()
        if offset <= 0.0:
            return shifted
        root_xy = shifted[self._root_qpos_address : self._root_qpos_address + 2]
        direction_xy: np.ndarray
        if targets is not None:
            wrist_midpoint_xy = 0.5 * (
                np.asarray(targets["left"], dtype=np.float64)[:2, 3]
                + np.asarray(targets["right"], dtype=np.float64)[:2, 3]
            )
            # This direction remains meaningful when the pelvis/root yaw is
            # itself the quantity that needs repair.
            direction_xy = root_xy - wrist_midpoint_xy
        else:
            self._forward(shifted)
            root_rotation = np.asarray(
                self.data.xmat[self.root_body_id],
                dtype=np.float64,
            ).reshape(3, 3)
            direction_xy = -np.asarray(root_rotation[:2, 0], dtype=np.float64)
        norm = float(np.linalg.norm(direction_xy))
        if norm <= 1.0e-8:
            raise ValueError("Cannot infer a horizontal startup backward direction")
        direction_xy = direction_xy / norm
        angle = float(self.config.initial_root_backward_direction_offset_rad)
        if angle != 0.0:
            cosine = float(np.cos(angle))
            sine = float(np.sin(angle))
            direction_xy = np.asarray(
                [
                    cosine * direction_xy[0] - sine * direction_xy[1],
                    sine * direction_xy[0] + cosine * direction_xy[1],
                ],
                dtype=np.float64,
            )
        shifted[self._root_qpos_address : self._root_qpos_address + 2] += offset * direction_xy
        return shifted
