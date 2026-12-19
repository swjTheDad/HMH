"""Posture equations for the accepted grounded Omni solver."""

from __future__ import annotations

from ._common import (
    KEYPOINT_NAMES,
    InteractionFrame,
    _cross_matrix,
    _heading_yaw,
    _heading_yaw_gradient,
    _ObjectRelativeStanceTarget,
    _pelvis_frame,
    _rotation_error,
    _torso_frame,
    _wrap_angle,
    np,
    point_cloud_and_jacobian,
    point_jacobian,
    point_position,
    point_rotation,
)


class PostureMixin:
    """Posture component; state is owned by the solver instance."""

    def _interaction_system(
        self,
        interaction: InteractionFrame,
        anchors: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        robot_points, robot_jacobian = point_cloud_and_jacobian(
            self.model,
            self.data,
            self.robot_points,
            KEYPOINT_NAMES,
            self.dofs,
        )
        target_vertices = np.vstack([robot_points, anchors])
        vertex_jacobian = np.zeros((3 * target_vertices.shape[0], self.dofs.size), dtype=np.float64)
        vertex_jacobian[: robot_jacobian.shape[0]] = robot_jacobian
        laplacian_xyz = np.kron(interaction.laplacian, np.eye(3, dtype=np.float64))
        laplacian_jacobian = laplacian_xyz @ vertex_jacobian
        current_laplacian = interaction.laplacian @ target_vertices
        residual = (interaction.source_laplacian - current_laplacian).reshape(-1)
        vertex_weights = np.full(target_vertices.shape[0], self.config.interaction_anchor_weight)
        vertex_weights[: interaction.body_vertex_count] = self.config.interaction_weight
        weights = np.repeat(np.sqrt(np.maximum(vertex_weights, 0.0)), 3)
        energy = float(np.sum((weights * residual) ** 2))
        return weights[:, None] * laplacian_jacobian, weights * residual, target_vertices, energy

    def _torso_prior_system(
        self,
        human_keypoints: np.ndarray,
        initial_relative_offset: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if self.config.torso_prior_weight <= 0.0 or initial_relative_offset is None:
            return None
        human_pelvis = _pelvis_frame(human_keypoints)
        human_torso = _torso_frame(human_keypoints)
        if human_pelvis is None or human_torso is None:
            return None
        target_relative = human_pelvis.T @ human_torso @ initial_relative_offset
        pelvis_rotation = point_rotation(self.data, self._pelvis_point)
        torso_rotation = point_rotation(self.data, self._chest_point)
        current_relative = pelvis_rotation.T @ torso_rotation
        error_local = _rotation_error(target_relative, current_relative)
        _, pelvis_jacobian = point_jacobian(
            self.model,
            self.data,
            self._pelvis_point,
            self.dofs,
        )
        _, torso_jacobian = point_jacobian(
            self.model,
            self.data,
            self._chest_point,
            self.dofs,
        )
        relative_jacobian = pelvis_rotation.T @ (torso_jacobian - pelvis_jacobian)
        weight = np.sqrt(self.config.torso_prior_weight)
        return weight * relative_jacobian, weight * error_local

    def _waist_yaw_prior_system(
        self,
        human_keypoints: np.ndarray,
        initial_relative_offset: np.ndarray | None,
        *,
        enabled: bool = True,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Track human pelvis-to-torso heading without constraining roll/pitch.

        The target is a morphology-aligned relative rotation, not a copied
        SMPL-X joint angle.  This row is later projected into the exact
        wrist/contact null space together with every other soft objective.
        """

        if not enabled or self.config.waist_yaw_prior_weight <= 0.0 or initial_relative_offset is None:
            return None
        human_pelvis = _pelvis_frame(human_keypoints)
        human_torso = _torso_frame(human_keypoints)
        if human_pelvis is None or human_torso is None:
            return None
        target_relative = human_pelvis.T @ human_torso @ initial_relative_offset
        pelvis_rotation = point_rotation(self.data, self._pelvis_point)
        torso_rotation = point_rotation(self.data, self._chest_point)
        current_relative = pelvis_rotation.T @ torso_rotation
        target_yaw = _heading_yaw(target_relative)
        current_yaw = _heading_yaw(current_relative)
        yaw_error = _wrap_angle(target_yaw - current_yaw)
        _, pelvis_jacobian = point_jacobian(
            self.model,
            self.data,
            self._pelvis_point,
            self.dofs,
        )
        _, torso_jacobian = point_jacobian(
            self.model,
            self.data,
            self._chest_point,
            self.dofs,
        )
        relative_jacobian = pelvis_rotation.T @ (torso_jacobian - pelvis_jacobian)
        yaw_jacobian = _heading_yaw_gradient(current_relative) @ relative_jacobian
        # This prior is enabled only in unsupported, non-precontact frames.
        # The floating root can recover arm reach there, so no arm-margin
        # attenuation is needed. Support phases retain the established
        # feasible branch instead.
        weight = np.sqrt(self.config.waist_yaw_prior_weight)
        return weight * yaw_jacobian[None], np.asarray([weight * yaw_error])

    def _waist_yaw_arm_margin(self) -> float:
        if not self._yaw_prior_arm_joints:
            return np.inf
        return float(
            min(
                min(
                    float(self.data.qpos[joint.qpos_address]) - joint.lower,
                    joint.upper - float(self.data.qpos[joint.qpos_address]),
                )
                for joint in self._yaw_prior_arm_joints
            )
        )

    def _waist_yaw_prior_reach_scale(self) -> float:
        margin = self._waist_yaw_arm_margin()
        if not np.isfinite(margin):
            return 1.0
        lower = float(self.config.waist_yaw_prior_min_arm_margin_rad)
        upper = max(
            float(self.config.waist_yaw_prior_full_arm_margin_rad),
            lower + 1.0e-8,
        )
        unit = float(np.clip((margin - lower) / (upper - lower), 0.0, 1.0))
        return unit * unit * (3.0 - 2.0 * unit)

    def _waist_yaw_tracking_metrics(
        self,
        human_keypoints: np.ndarray,
        initial_relative_offset: np.ndarray | None,
    ) -> dict[str, float]:
        unavailable = {
            "human_torso_relative_yaw_rad": np.nan,
            "robot_torso_relative_yaw_rad": np.nan,
            "waist_yaw_tracking_error_rad": np.nan,
            "waist_yaw_tracking_abs_error_rad": np.nan,
            "waist_yaw_prior_arm_margin_rad": np.nan,
            "waist_yaw_prior_reach_scale": 0.0,
        }
        if initial_relative_offset is None:
            return unavailable
        human_pelvis = _pelvis_frame(human_keypoints)
        human_torso = _torso_frame(human_keypoints)
        if human_pelvis is None or human_torso is None:
            return unavailable
        target_relative = human_pelvis.T @ human_torso @ initial_relative_offset
        pelvis_rotation = point_rotation(self.data, self._pelvis_point)
        torso_rotation = point_rotation(self.data, self._chest_point)
        current_relative = pelvis_rotation.T @ torso_rotation
        target_yaw = _heading_yaw(target_relative)
        current_yaw = _heading_yaw(current_relative)
        error = _wrap_angle(current_yaw - target_yaw)
        return {
            "human_torso_relative_yaw_rad": target_yaw,
            "robot_torso_relative_yaw_rad": current_yaw,
            "waist_yaw_tracking_error_rad": error,
            "waist_yaw_tracking_abs_error_rad": abs(error),
            "waist_yaw_prior_arm_margin_rad": self._waist_yaw_arm_margin(),
            "waist_yaw_prior_reach_scale": self._waist_yaw_prior_reach_scale(),
        }

    def _torso_facing_state(
        self,
        normalized_human: np.ndarray,
    ) -> tuple[float, np.ndarray] | None:
        """Return human/robot forward cosine and its robot-DoF derivative.

        Both headings are body intrinsic.  The human axis comes from the
        morphology-normalized shoulder/pelvis geometry and the robot axis is
        the chest frame's local +X axis.  Consequently this constraint follows
        legitimate human turns but rejects a globally reversed IK branch.
        """

        human_frame = _torso_frame(normalized_human)
        if human_frame is None:
            return None
        human_forward = human_frame[:, 0]
        robot_rotation = point_rotation(self.data, self._chest_point)
        robot_forward = robot_rotation[:, 0]
        _, angular_jacobian = point_jacobian(
            self.model,
            self.data,
            self._chest_point,
            self.dofs,
        )
        cosine = float(human_forward @ robot_forward)
        derivative = human_forward @ (-_cross_matrix(robot_forward) @ angular_jacobian)
        return cosine, np.asarray(derivative, dtype=np.float64)

    def _build_object_relative_stance_targets(
        self,
        qpos_reference: np.ndarray | None,
        object_transforms: np.ndarray | None,
    ) -> list[_ObjectRelativeStanceTarget | None]:
        """Propagate the paired reference stance with object translation/yaw.

        This intentionally mirrors the useful part of the pre-Omni CARI4D G1
        stabilizer: retain the initial robot/object translation offset and add
        only the object's yaw delta.  Pitch/roll of a tilted wheelbarrow never
        rotates the robot root, and root height remains governed by feet.
        """

        enabled = bool(
            self.config.object_relative_stance_position_weight > 0.0
            or self.config.object_relative_stance_yaw_weight > 0.0
        )
        if not enabled:
            frame_count = 0 if object_transforms is None else len(object_transforms)
            return [None] * frame_count
        if qpos_reference is None:
            raise ValueError(
                "Object-relative stance requires a paired qpos seed from the same "
                "validated package as the wrist targets"
            )
        if object_transforms is None:
            raise ValueError("Object-relative stance requires object_transform in the wrist target package")
        object_transforms = np.asarray(object_transforms, dtype=np.float64)
        if qpos_reference.shape[0] != object_transforms.shape[0]:
            raise ValueError("Paired qpos and object transforms have different frame counts")

        self._forward(qpos_reference[0])
        reference_position = point_position(self.data, self._pelvis_point)
        reference_yaw = _heading_yaw(point_rotation(self.data, self._pelvis_point))
        object_positions = object_transforms[:, :3, 3]
        object_yaws = np.unwrap(
            np.asarray(
                [_heading_yaw(transform[:3, :3]) for transform in object_transforms],
                dtype=np.float64,
            )
        )
        translation_offset = reference_position[:2] - object_positions[0, :2]
        yaw_offset = reference_yaw - float(object_yaws[0])
        return [
            _ObjectRelativeStanceTarget(
                position_xy_world=object_positions[frame, :2] + translation_offset,
                yaw_world=_wrap_angle(float(object_yaws[frame]) + yaw_offset),
            )
            for frame in range(object_transforms.shape[0])
        ]

    def _object_relative_stance_system(
        self,
        target: _ObjectRelativeStanceTarget | None,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        rows: list[np.ndarray] = []
        errors: list[np.ndarray] = []
        if target is None:
            return rows, errors
        pelvis_position = point_position(self.data, self._pelvis_point)
        position_jacobian, rotation_jacobian = point_jacobian(
            self.model,
            self.data,
            self._pelvis_point,
            self.dofs,
        )
        if self.config.object_relative_stance_position_weight > 0.0:
            weight = np.sqrt(self.config.object_relative_stance_position_weight)
            rows.append(weight * position_jacobian[:2])
            errors.append(weight * (target.position_xy_world - pelvis_position[:2]))
        if self.config.object_relative_stance_yaw_weight > 0.0:
            pelvis_rotation = point_rotation(self.data, self._pelvis_point)
            current_yaw = _heading_yaw(pelvis_rotation)
            yaw_jacobian = _heading_yaw_gradient(pelvis_rotation) @ rotation_jacobian
            weight = np.sqrt(self.config.object_relative_stance_yaw_weight)
            rows.append(weight * yaw_jacobian[None])
            errors.append(np.asarray([weight * _wrap_angle(target.yaw_world - current_yaw)]))
        return rows, errors

    def _object_relative_stance_metrics(
        self,
        qpos: np.ndarray,
        target: _ObjectRelativeStanceTarget | None,
    ) -> dict[str, float | bool]:
        if target is None:
            return {
                "object_relative_stance_enabled": False,
                "object_relative_stance_position_error_m": np.nan,
                "object_relative_stance_yaw_error_rad": np.nan,
            }
        self._forward(qpos)
        position = point_position(self.data, self._pelvis_point)
        yaw = _heading_yaw(point_rotation(self.data, self._pelvis_point))
        return {
            "object_relative_stance_enabled": True,
            "object_relative_stance_target_x_m": float(target.position_xy_world[0]),
            "object_relative_stance_target_y_m": float(target.position_xy_world[1]),
            "object_relative_stance_target_yaw_rad": float(target.yaw_world),
            "object_relative_stance_position_error_m": float(
                np.linalg.norm(target.position_xy_world - position[:2])
            ),
            "object_relative_stance_yaw_error_rad": abs(_wrap_angle(target.yaw_world - yaw)),
        }
