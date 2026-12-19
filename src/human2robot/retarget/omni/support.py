"""Support equations for the accepted grounded Omni solver."""

from __future__ import annotations

from ._common import (
    G1_SOLE_HEEL_INDICES,
    G1_SOLE_LOCAL_POINTS,
    G1_SOLE_RADIUS_M,
    G1_SOLE_TOE_INDICES,
    FootContactMode,
    Rotation,
    _rotation_error,
    _support_polygon_with_jacobians,
    _SupportFootAnchor,
    center_of_mass_and_jacobian,
    mujoco,
    np,
    point_jacobian,
    point_position,
    sole_points_and_jacobians,
    support_margin,
)


class SupportMixin:
    """Support component; state is owned by the solver instance."""

    def _make_support_foot_anchor(
        self,
        qpos: np.ndarray,
        side: str,
        *,
        interval_start_index: int,
        interval_start_frame_id: int,
        locked: bool,
        acquisition_weight: float = 0.0,
    ) -> _SupportFootAnchor:
        """Build a horizontal canonical anchor without changing current foot XY/yaw."""

        self._forward(qpos)
        body = self.foot_body_ids[side]
        points, _ = sole_points_and_jacobians(
            self.model,
            self.data,
            body,
            self.dofs,
        )
        rotation = np.asarray(self.data.xmat[body], dtype=np.float64).reshape(3, 3)
        yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        yaw_rotation = Rotation.from_euler("z", yaw).as_matrix()
        flat_offsets = (yaw_rotation @ G1_SOLE_LOCAL_POINTS.T).T
        body_anchor = np.zeros(3, dtype=np.float64)
        body_anchor[:2] = np.mean(points[:, :2], axis=0) - np.mean(flat_offsets[:, :2], axis=0)
        body_anchor[2] = self.config.ground_z + G1_SOLE_RADIUS_M - float(flat_offsets[0, 2])
        sole_points = body_anchor[None] + flat_offsets
        return _SupportFootAnchor(
            side=side,
            interval_start_index=int(interval_start_index),
            interval_start_frame_id=int(interval_start_frame_id),
            foot_position_world=body_anchor,
            sole_points_world=sole_points,
            foot_rotation_world=yaw_rotation,
            locked=bool(locked),
            acquisition_weight=max(float(acquisition_weight), 0.0),
        )

    def _foot_angular_jacobian(self, side: str) -> np.ndarray:
        jacobian_position = np.zeros((3, self.model.nv), dtype=np.float64)
        jacobian_rotation = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacBody(
            self.model,
            self.data,
            jacobian_position,
            jacobian_rotation,
            self.foot_body_ids[side],
        )
        return jacobian_rotation[:, self.dofs]

    def _toe_rise_angle(self, side: str, anchor: _SupportFootAnchor | None) -> float:
        if anchor is None:
            return 0.0
        rotation = np.asarray(
            self.data.xmat[self.foot_body_ids[side]],
            dtype=np.float64,
        ).reshape(3, 3)
        relative = anchor.foot_rotation_world.T @ rotation
        return float(Rotation.from_matrix(relative).as_euler("xyz", degrees=False)[1])

    def _resolve_foot_contact_modes(
        self,
        contacts: dict[str, bool],
        *,
        foot_contact_mode: str | FootContactMode | None = None,
        foot_contact_modes: dict[str, str | FootContactMode] | None = None,
    ) -> dict[str, FootContactMode]:
        aliases = {
            "full": FootContactMode.FULL_CONTACT,
            "FULL_CONTACT": FootContactMode.FULL_CONTACT,
            "toe": FootContactMode.TOE_CONTACT,
            "TOE_CONTACT": FootContactMode.TOE_CONTACT,
            "mean": FootContactMode.MEAN_CONTACT,
            "MEAN_CONTACT": FootContactMode.MEAN_CONTACT,
            "swing": FootContactMode.SWING,
            "SWING": FootContactMode.SWING,
        }
        default_raw: str | FootContactMode = foot_contact_mode or (
            FootContactMode.FULL_CONTACT if self.config.full_foot_contact else FootContactMode.MEAN_CONTACT
        )

        def resolve(raw: str | FootContactMode) -> FootContactMode:
            if isinstance(raw, FootContactMode):
                return raw
            try:
                return aliases[str(raw)]
            except KeyError as error:
                raise ValueError(f"Unsupported foot contact mode: {raw!r}") from error

        resolved: dict[str, FootContactMode] = {}
        for side, in_contact in contacts.items():
            if not in_contact:
                resolved[side] = FootContactMode.SWING
                continue
            raw = default_raw if foot_contact_modes is None else foot_contact_modes.get(side, default_raw)
            mode = resolve(raw)
            if mode == FootContactMode.SWING:
                raise ValueError(f"Contact foot {side!r} cannot use SWING mode")
            resolved[side] = mode
        return resolved

    def _foot_equalities(
        self,
        contacts: dict[str, bool],
        *,
        foot_contact_mode: str | FootContactMode | None = None,
        foot_contact_modes: dict[str, str | FootContactMode] | None = None,
        foot_anchors: dict[str, _SupportFootAnchor | None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        modes = self._resolve_foot_contact_modes(
            contacts,
            foot_contact_mode=foot_contact_mode,
            foot_contact_modes=foot_contact_modes,
        )
        rows = []
        errors = []
        desired_center_height = self.config.ground_z + G1_SOLE_RADIUS_M
        active_swing_point: tuple[str, int] | None = None
        if not any(contacts.values()) and self.config.enforce_swing_foot_nonpenetration:
            deepest_clearance = 0.0
            for side in ("left", "right"):
                points, _ = sole_points_and_jacobians(
                    self.model,
                    self.data,
                    self.foot_body_ids[side],
                    self.dofs,
                )
                clearances = points[:, 2] - desired_center_height
                index = int(np.argmin(clearances))
                if float(clearances[index]) < deepest_clearance - 1.0e-9:
                    deepest_clearance = float(clearances[index])
                    active_swing_point = (side, index)
        for side, in_contact in contacts.items():
            points, jacobians = sole_points_and_jacobians(
                self.model,
                self.data,
                self.foot_body_ids[side],
                self.dofs,
            )
            if not in_contact:
                if active_swing_point is not None and active_swing_point[0] == side:
                    index = active_swing_point[1]
                    # One deepest point supplies the active boundary when both
                    # feet are nominally swing.  Existing support is never
                    # over-constrained by also pinning the other foot.
                    rows.append(jacobians[index, 2, :][None])
                    errors.append(np.asarray([desired_center_height - points[index, 2]]))
                continue
            mode = modes[side]
            anchor = None if foot_anchors is None else foot_anchors.get(side)
            if mode == FootContactMode.FULL_CONTACT:
                if self.config.lock_support_foot_pose and anchor is not None and anchor.locked:
                    position_jacobian_full = np.zeros(
                        (3, self.model.nv),
                        dtype=np.float64,
                    )
                    rotation_jacobian_full = np.zeros(
                        (3, self.model.nv),
                        dtype=np.float64,
                    )
                    mujoco.mj_jacBody(
                        self.model,
                        self.data,
                        position_jacobian_full,
                        rotation_jacobian_full,
                        self.foot_body_ids[side],
                    )
                    position_jacobian = position_jacobian_full[:, self.dofs]
                    rotation_jacobian = rotation_jacobian_full[:, self.dofs]
                    current_position = np.asarray(
                        self.data.xpos[self.foot_body_ids[side]],
                        dtype=np.float64,
                    )
                    current_rotation = np.asarray(
                        self.data.xmat[self.foot_body_ids[side]],
                        dtype=np.float64,
                    ).reshape(3, 3)
                    rows.extend([position_jacobian, rotation_jacobian])
                    errors.extend(
                        [
                            anchor.foot_position_world - current_position,
                            _rotation_error(
                                anchor.foot_rotation_world,
                                current_rotation,
                            ),
                        ]
                    )
                else:
                    # The interval's first full-contact solve chooses a feasible
                    # XY/yaw placement; that solved pose becomes the fixed anchor.
                    rows.append(jacobians[:, 2, :])
                    errors.append(desired_center_height - points[:, 2])
            elif mode == FootContactMode.TOE_CONTACT:
                toe_jacobians = jacobians[G1_SOLE_TOE_INDICES]
                toe_points = points[G1_SOLE_TOE_INDICES]
                if anchor is not None:
                    toe_center_jacobian = np.mean(toe_jacobians, axis=0)
                    current_rotation = np.asarray(
                        self.data.xmat[self.foot_body_ids[side]],
                        dtype=np.float64,
                    ).reshape(3, 3)
                    angular_jacobian = self._foot_angular_jacobian(side)
                    fixed_rotation_axes = anchor.foot_rotation_world[:, [0, 2]].T
                    rows.extend(
                        [
                            toe_center_jacobian,
                            fixed_rotation_axes @ angular_jacobian,
                        ]
                    )
                    errors.extend(
                        [
                            np.mean(anchor.toe_points_world, axis=0) - np.mean(toe_points, axis=0),
                            fixed_rotation_axes
                            @ _rotation_error(
                                anchor.foot_rotation_world,
                                current_rotation,
                            ),
                        ]
                    )
                else:
                    rows.append(toe_jacobians[:, 2, :])
                    errors.append(desired_center_height - toe_points[:, 2])
            else:
                rows.append(np.mean(jacobians[:, 2, :], axis=0, keepdims=True))
                errors.append(np.asarray([desired_center_height - float(np.mean(points[:, 2]))]))
        if not rows:
            return np.zeros((0, self.dofs.size)), np.zeros(0)
        return np.vstack(rows), np.concatenate(errors)

    def _balance_state(
        self,
        contacts: dict[str, bool],
        *,
        foot_contact_mode: str | FootContactMode | None = None,
        foot_contact_modes: dict[str, str | FootContactMode] | None = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        float,
    ]:
        """Return COM and differentiable active support-polygon geometry.

        Support-edge motion matters at contact acquisition: moving an unlocked
        foot can stabilize the pose even when moving the COM alone cannot.  We
        therefore differentiate each signed edge distance through both the COM
        and the sole vertices.  Once a support foot is locked, the hard foot
        null space naturally makes the vertex contribution vanish.
        """

        modes = self._resolve_foot_contact_modes(
            contacts,
            foot_contact_mode=foot_contact_mode,
            foot_contact_modes=foot_contact_modes,
        )
        center, center_jacobian = center_of_mass_and_jacobian(
            self.model,
            self.data,
            self.robot_bodies,
            self.dofs,
        )
        support_points: list[np.ndarray] = []
        support_jacobians: list[np.ndarray] = []
        for side, in_contact in contacts.items():
            if not in_contact:
                continue
            points, jacobians = sole_points_and_jacobians(
                self.model,
                self.data,
                self.foot_body_ids[side],
                self.dofs,
            )
            if modes[side] == FootContactMode.TOE_CONTACT:
                toe_points = points[G1_SOLE_TOE_INDICES]
                toe_jacobians = jacobians[G1_SOLE_TOE_INDICES]
                heel_points = points[G1_SOLE_HEEL_INDICES]
                heel_jacobians = jacobians[G1_SOLE_HEEL_INDICES]
                sole_length = float(
                    np.mean(G1_SOLE_LOCAL_POINTS[G1_SOLE_TOE_INDICES, 0])
                    - np.mean(G1_SOLE_LOCAL_POINTS[G1_SOLE_HEEL_INDICES, 0])
                )
                rear_fraction = float(
                    np.clip(
                        self.config.toe_support_patch_depth_m / sole_length,
                        0.0,
                        1.0,
                    )
                )
                rear_points = toe_points + rear_fraction * (heel_points - toe_points)
                rear_jacobians = toe_jacobians + rear_fraction * (heel_jacobians - toe_jacobians)
                contact_points = np.vstack([toe_points, rear_points])
                contact_jacobians = np.concatenate(
                    [toe_jacobians, rear_jacobians],
                    axis=0,
                )
            else:
                contact_points = points
                contact_jacobians = jacobians
            support_points.append(contact_points[:, :2])
            support_jacobians.append(contact_jacobians[:, :2])
        if self.config.include_hard_wrist_support_in_balance and support_points:
            # The wrist targets are exact SE(3) anchors, so their translational
            # Jacobian vanishes after projection into the dual-wrist null
            # space.  Keeping the full midpoint Jacobian here is still
            # important: it makes this routine correct before reduction and
            # documents that balance is built from the actual installed
            # X-Hand frames rather than an unrelated world-space constant.
            wrist_positions: list[np.ndarray] = []
            wrist_jacobians: list[np.ndarray] = []
            for side in ("left", "right"):
                wrist = getattr(self, f"{side}_wrist")
                wrist_positions.append(point_position(self.data, wrist))
                position_jacobian, _ = point_jacobian(
                    self.model,
                    self.data,
                    wrist,
                    self.dofs,
                )
                wrist_jacobians.append(position_jacobian)
            wrist_midpoint = np.mean(wrist_positions, axis=0)
            wrist_midpoint_jacobian = np.mean(wrist_jacobians, axis=0)
            support_points.append(wrist_midpoint[None, :2])
            support_jacobians.append(wrist_midpoint_jacobian[None, :2])
        if not support_points:
            empty_polygon = np.zeros((0, 2), dtype=np.float64)
            empty_edges = np.zeros((0, self.dofs.size), dtype=np.float64)
            return (
                center,
                center_jacobian,
                empty_polygon,
                empty_polygon,
                np.zeros(0, dtype=np.float64),
                empty_edges,
                float("nan"),
            )
        polygon, polygon_jacobians = _support_polygon_with_jacobians(
            np.vstack(support_points),
            np.concatenate(support_jacobians, axis=0),
        )
        if polygon.shape[0] < 3:
            return (
                center,
                center_jacobian,
                polygon,
                np.zeros((0, 2), dtype=np.float64),
                np.zeros(0, dtype=np.float64),
                np.zeros((0, self.dofs.size), dtype=np.float64),
                float("nan"),
            )
        quarter_turn = np.asarray([[0.0, -1.0], [1.0, 0.0]])
        normals: list[np.ndarray] = []
        distances: list[float] = []
        distance_jacobians: list[np.ndarray] = []
        for index in range(polygon.shape[0]):
            next_index = (index + 1) % polygon.shape[0]
            start = polygon[index]
            start_jacobian = polygon_jacobians[index]
            edge = polygon[next_index] - start
            edge_jacobian = polygon_jacobians[next_index] - start_jacobian
            edge_length = float(np.linalg.norm(edge))
            if edge_length <= 1.0e-10:
                continue
            edge_direction = edge / edge_length
            edge_direction_jacobian = (
                (np.eye(2, dtype=np.float64) - np.outer(edge_direction, edge_direction))
                @ edge_jacobian
                / edge_length
            )
            normal = quarter_turn @ edge_direction
            normal_jacobian = quarter_turn @ edge_direction_jacobian
            relative = center[:2] - start
            distance = float(normal @ relative)
            distance_jacobian = normal @ (center_jacobian[:2] - start_jacobian) + relative @ normal_jacobian
            normals.append(normal)
            distances.append(distance)
            distance_jacobians.append(distance_jacobian)
        distance_array = np.asarray(distances, dtype=np.float64)
        margin = float(np.min(distance_array)) if distance_array.size else support_margin(center[:2], polygon)
        return (
            center,
            center_jacobian,
            polygon,
            np.asarray(normals, dtype=np.float64),
            distance_array,
            np.asarray(distance_jacobians, dtype=np.float64),
            margin,
        )

    def _balance_system(
        self,
        contacts: dict[str, bool],
        *,
        foot_contact_mode: str | FootContactMode | None = None,
        foot_contact_modes: dict[str, str | FootContactMode] | None = None,
        weight: float | None = None,
        target_margin_m: float | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray, float]:
        (
            center,
            _center_jacobian,
            polygon,
            _normals,
            distances,
            distance_jacobians,
            margin,
        ) = self._balance_state(
            contacts,
            foot_contact_mode=foot_contact_mode,
            foot_contact_modes=foot_contact_modes,
        )
        rows: list[np.ndarray] = []
        errors: list[np.ndarray] = []
        effective_weight = max(
            self.config.balance_weight if weight is None else float(weight),
            0.0,
        )
        target_margin = self.config.balance_margin_m if target_margin_m is None else float(target_margin_m)
        for distance, distance_jacobian in zip(
            distances,
            distance_jacobians,
        ):
            if float(distance) >= target_margin or effective_weight <= 0.0:
                continue
            rows.append(np.sqrt(effective_weight) * distance_jacobian[None])
            errors.append(np.asarray([np.sqrt(effective_weight) * (target_margin - float(distance))]))
        return rows, errors, center, polygon, margin
