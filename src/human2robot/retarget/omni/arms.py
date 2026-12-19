"""Arms equations for the accepted grounded Omni solver."""

from __future__ import annotations

from ._common import (
    KEYPOINT_NAMES,
    _cross_matrix,
    differentiate_selected,
    integrate_selected,
    np,
    point_jacobian,
    point_position,
)


class ArmsMixin:
    """Arms component; state is owned by the solver instance."""

    def _scaled_arm_jacobian(self, side: str) -> np.ndarray:
        """Return the installed-X-Hand 6x7 Jacobian used for reach quality."""

        point = getattr(self, f"{side}_wrist")
        position, rotation = point_jacobian(
            self.model,
            self.data,
            point,
            self.dofs,
        )
        columns = self._arm_local_columns[side]
        return np.vstack(
            [
                position[:, columns],
                self.config.arm_jacobian_rotation_scale_m * rotation[:, columns],
            ]
        )

    def _arm_singular_values(self, side: str) -> np.ndarray:
        jacobian = self._scaled_arm_jacobian(side)
        if jacobian.shape[1] == 0:
            return np.zeros(6, dtype=np.float64)
        return np.linalg.svd(jacobian, compute_uv=False)

    def _arm_joint_limit_margin(self, side: str) -> float:
        margins = [
            min(
                float(self.data.qpos[joint.qpos_address]) - joint.lower,
                joint.upper - float(self.data.qpos[joint.qpos_address]),
            )
            for joint in self._arm_joints_by_side[side]
            if np.isfinite(joint.lower) and np.isfinite(joint.upper)
        ]
        return float(min(margins, default=np.inf))

    def _signed_elbow_flexion(self, side: str) -> tuple[float, float]:
        """Return flexion from robot neutral and its intrinsic positive sign."""

        joint = self._joint_by_name(f"{side}_elbow_joint")
        if joint is None:
            return 0.0, 1.0
        neutral = float(self.model.qpos0[joint.qpos_address])
        positive_span = joint.upper - neutral
        negative_span = neutral - joint.lower
        sign = 1.0 if positive_span >= negative_span else -1.0
        value = float(self.data.qpos[joint.qpos_address])
        return sign * (value - neutral), sign

    def _arm_reach_state(
        self,
        side: str,
    ) -> tuple[float, float, np.ndarray]:
        shoulder = self.robot_points[f"{side}_shoulder"]
        wrist = getattr(self, f"{side}_wrist")
        shoulder_position = point_position(self.data, shoulder)
        wrist_position = point_position(self.data, wrist)
        delta = wrist_position - shoulder_position
        distance = float(np.linalg.norm(delta))
        path_length = self._arm_path_lengths_m[side]
        if distance <= 1.0e-10:
            derivative = np.zeros(self.dofs.size, dtype=np.float64)
        else:
            shoulder_jacobian, _ = point_jacobian(
                self.model,
                self.data,
                shoulder,
                self.dofs,
            )
            wrist_jacobian, _ = point_jacobian(
                self.model,
                self.data,
                wrist,
                self.dofs,
            )
            derivative = (delta / distance) @ (wrist_jacobian - shoulder_jacobian) / path_length
        return distance / path_length, distance, derivative

    def _arm_naturalness_metrics(
        self,
        qpos: np.ndarray | None = None,
    ) -> dict[str, float | bool]:
        if qpos is not None:
            self._forward(qpos)
        metrics: dict[str, float | bool] = {
            "natural_arm_reach_enabled": bool(self.config.natural_arm_reach),
        }
        minimum_sigma = np.inf
        maximum_condition = 0.0
        maximum_reach_violation = 0.0
        maximum_hard_reach_violation = 0.0
        minimum_joint_margin = np.inf
        maximum_hard_joint_margin_violation = 0.0
        maximum_hyperextension_violation = 0.0
        maximum_elbow_flexion_reserve_deficit = 0.0
        for side in ("left", "right"):
            singular_values = self._arm_singular_values(side)
            sigma_min = float(singular_values[-1])
            sigma_max = float(singular_values[0])
            condition = sigma_max / max(sigma_min, 1.0e-12)
            reach_ratio, reach_distance, _ = self._arm_reach_state(side)
            reach_violation = max(
                self.config.arm_minimum_reach_ratio - reach_ratio,
                reach_ratio - self.config.arm_maximum_reach_ratio,
                0.0,
            )
            hard_reach_violation = max(
                reach_ratio - self.config.arm_hard_maximum_reach_ratio,
                0.0,
            )
            joint_margin = self._arm_joint_limit_margin(side)
            hard_joint_margin_violation = max(
                self.config.arm_minimum_joint_margin_rad - joint_margin,
                0.0,
            )
            elbow_flexion, _ = self._signed_elbow_flexion(side)
            hyperextension_violation = max(
                -self.config.arm_elbow_hyperextension_limit_rad - elbow_flexion,
                0.0,
            )
            flexion_reserve_deficit = max(
                self.config.arm_preferred_minimum_elbow_flexion_rad - elbow_flexion,
                0.0,
            )
            sigma_deficit = max(
                self.config.arm_minimum_singular_value - sigma_min,
                0.0,
            )
            metrics.update(
                {
                    f"{side}_arm_min_singular_value": sigma_min,
                    f"{side}_arm_max_singular_value": sigma_max,
                    f"{side}_arm_jacobian_condition_number": condition,
                    f"{side}_arm_manipulability_deficit": sigma_deficit,
                    f"{side}_arm_reach_ratio": reach_ratio,
                    f"{side}_arm_reach_distance_m": reach_distance,
                    f"{side}_arm_kinematic_path_length_m": self._arm_path_lengths_m[side],
                    f"{side}_arm_reach_ratio_violation": reach_violation,
                    f"{side}_arm_hard_reach_reserve_violation": (hard_reach_violation),
                    f"{side}_arm_joint_limit_margin_rad": joint_margin,
                    f"{side}_arm_hard_joint_margin_violation_rad": (hard_joint_margin_violation),
                    f"{side}_arm_signed_elbow_flexion_rad": elbow_flexion,
                    f"{side}_arm_elbow_hyperextension_violation_rad": (hyperextension_violation),
                    f"{side}_arm_elbow_flexion_reserve_deficit_rad": (flexion_reserve_deficit),
                }
            )
            minimum_sigma = min(minimum_sigma, sigma_min)
            maximum_condition = max(maximum_condition, condition)
            maximum_reach_violation = max(maximum_reach_violation, reach_violation)
            maximum_hard_reach_violation = max(
                maximum_hard_reach_violation,
                hard_reach_violation,
            )
            minimum_joint_margin = min(minimum_joint_margin, joint_margin)
            maximum_hard_joint_margin_violation = max(
                maximum_hard_joint_margin_violation,
                hard_joint_margin_violation,
            )
            maximum_hyperextension_violation = max(
                maximum_hyperextension_violation,
                hyperextension_violation,
            )
            maximum_elbow_flexion_reserve_deficit = max(
                maximum_elbow_flexion_reserve_deficit,
                flexion_reserve_deficit,
            )
        sigma_tolerance = float(self.config.arm_manipulability_tolerance)
        metrics.update(
            {
                "minimum_arm_singular_value": float(minimum_sigma),
                "maximum_arm_jacobian_condition_number": float(maximum_condition),
                "maximum_arm_reach_ratio_violation": float(maximum_reach_violation),
                "maximum_arm_hard_reach_reserve_violation": float(maximum_hard_reach_violation),
                "minimum_arm_joint_limit_margin_rad": float(minimum_joint_margin),
                "maximum_arm_hard_joint_margin_violation_rad": float(maximum_hard_joint_margin_violation),
                "maximum_arm_elbow_hyperextension_violation_rad": float(maximum_hyperextension_violation),
                "maximum_arm_elbow_flexion_reserve_deficit_rad": float(maximum_elbow_flexion_reserve_deficit),
                "natural_arm_quality_satisfied": bool(
                    minimum_sigma >= self.config.arm_minimum_singular_value - sigma_tolerance
                    and maximum_reach_violation <= 1.0e-9
                    and minimum_joint_margin >= self.config.arm_joint_margin_rad - 1.0e-9
                    and maximum_hyperextension_violation <= 1.0e-9
                ),
                "natural_arm_feasibility_satisfied": bool(
                    minimum_sigma >= self.config.arm_hard_minimum_singular_value - sigma_tolerance
                    and maximum_hard_reach_violation <= 1.0e-9
                    and maximum_hard_joint_margin_violation <= 1.0e-9
                    and maximum_hyperextension_violation <= 1.0e-9
                ),
            }
        )
        return metrics

    def _arm_minimum_singular_value_gradient(
        self,
        qpos: np.ndarray,
        side: str,
        sigma_at_qpos: float,
    ) -> np.ndarray:
        """Numerically differentiate the arm's weakest Jacobian direction."""

        step = float(self.config.arm_manipulability_fd_step_rad)
        gradient = np.zeros(self.dofs.size, dtype=np.float64)
        samples: list[tuple[int, float, float]] = []
        for local in self._arm_local_columns[side].tolist():
            increment = np.zeros(self.dofs.size, dtype=np.float64)
            increment[int(local)] = step
            plus = integrate_selected(self.model, qpos, self.dofs, increment)
            self._forward(plus)
            sigma_plus = float(self._arm_singular_values(side)[-1])
            minus = integrate_selected(self.model, qpos, self.dofs, -increment)
            self._forward(minus)
            sigma_minus = float(self._arm_singular_values(side)[-1])
            gradient[int(local)] = (sigma_plus - sigma_minus) / (2.0 * step)
            samples.append((int(local), sigma_plus, sigma_minus))
        self._forward(qpos)

        # At an exact rank-loss cusp the centered derivative can be zero even
        # though either signed perturbation improves manipulability.  Choose a
        # deterministic one-sided escape direction, preferring the joint-range
        # interior when both signs are equally useful.
        if float(np.linalg.norm(gradient)) <= 1.0e-9 and samples:
            best: tuple[float, int, float] | None = None
            joints_by_local = {
                self._dof_to_local[joint.dof_address]: joint for joint in self._arm_joints_by_side[side]
            }
            for local, sigma_plus, sigma_minus in samples:
                plus_gain = sigma_plus - sigma_at_qpos
                minus_gain = sigma_minus - sigma_at_qpos
                if plus_gain > minus_gain + 1.0e-12:
                    signed_gain = plus_gain
                elif minus_gain > plus_gain + 1.0e-12:
                    signed_gain = -minus_gain
                else:
                    joint = joints_by_local[local]
                    center = 0.5 * (joint.lower + joint.upper)
                    direction = np.sign(center - float(self.data.qpos[joint.qpos_address]))
                    signed_gain = float(direction or 1.0) * max(
                        plus_gain,
                        minus_gain,
                    )
                candidate = (abs(signed_gain), local, signed_gain)
                if best is None or candidate[0] > best[0]:
                    best = candidate
            if best is not None and best[0] > 1.0e-12:
                gradient[best[1]] = best[2] / step
        return gradient

    def _arm_workspace_thresholds(
        self,
        *,
        preferred: bool,
    ) -> dict[tuple[str, str], float]:
        """Return front/same-side bounds in the anatomy-derived shoulder frame."""

        if preferred:
            return {
                ("wrist", "front"): max(
                    self.config.arm_wrist_preferred_front_m,
                    self.config.arm_wrist_min_front_m,
                ),
                ("elbow", "front"): max(
                    self.config.arm_elbow_preferred_front_m,
                    self.config.arm_elbow_min_front_m,
                ),
                ("wrist", "lateral"): max(
                    self.config.arm_wrist_preferred_lateral_m,
                    self.config.arm_wrist_min_lateral_m,
                ),
                ("elbow", "lateral"): max(
                    self.config.arm_elbow_preferred_lateral_m,
                    self.config.arm_elbow_min_lateral_m,
                ),
            }
        return {
            ("wrist", "front"): self.config.arm_wrist_min_front_m,
            ("elbow", "front"): self.config.arm_elbow_min_front_m,
            ("wrist", "lateral"): self.config.arm_wrist_min_lateral_m,
            ("elbow", "lateral"): self.config.arm_elbow_min_lateral_m,
        }

    def _arm_workspace_state(
        self,
    ) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """Linearize arm half-spaces in a morphology-derived torso frame.

        The right-to-left shoulder axis defines positive lateral.  The
        pelvis-to-shoulder-center vector, orthogonalized against that axis,
        defines torso-up; ``lateral x torso_up`` defines forward.  The frame
        follows arbitrary root translation, yaw, lean, and roll, so an arm is
        classified as rearward only relative to the robot's own torso.
        """

        left_shoulder = self.robot_points["left_shoulder"]
        right_shoulder = self.robot_points["right_shoulder"]
        left_position = point_position(self.data, left_shoulder)
        right_position = point_position(self.data, right_shoulder)
        left_jacobian, _ = point_jacobian(
            self.model,
            self.data,
            left_shoulder,
            self.dofs,
        )
        right_jacobian, _ = point_jacobian(
            self.model,
            self.data,
            right_shoulder,
            self.dofs,
        )
        shoulder_vector = left_position - right_position
        shoulder_width = float(np.linalg.norm(shoulder_vector))
        if shoulder_width <= 1.0e-6:
            raise ValueError("Arm workspace is undefined because the shoulder width is zero")
        lateral = shoulder_vector / shoulder_width
        shoulder_vector_jacobian = left_jacobian - right_jacobian
        lateral_jacobian = (
            (np.eye(3, dtype=np.float64) - np.outer(lateral, lateral))
            @ shoulder_vector_jacobian
            / shoulder_width
        )
        center = 0.5 * (left_position + right_position)
        center_jacobian = 0.5 * (left_jacobian + right_jacobian)
        pelvis_position = point_position(self.data, self._pelvis_point)
        pelvis_jacobian, _ = point_jacobian(
            self.model,
            self.data,
            self._pelvis_point,
            self.dofs,
        )
        torso_vector = center - pelvis_position
        torso_vector_jacobian = center_jacobian - pelvis_jacobian
        lateral_component = float(lateral @ torso_vector)
        lateral_component_jacobian = torso_vector @ lateral_jacobian + lateral @ torso_vector_jacobian
        torso_up_vector = torso_vector - lateral * lateral_component
        torso_up_vector_jacobian = (
            torso_vector_jacobian
            - lateral_jacobian * lateral_component
            - np.outer(lateral, lateral_component_jacobian)
        )
        torso_height = float(np.linalg.norm(torso_up_vector))
        if torso_height <= 1.0e-6:
            raise ValueError("Arm workspace is undefined because pelvis-to-shoulder height is zero")
        torso_up = torso_up_vector / torso_height
        torso_up_jacobian = (
            (np.eye(3, dtype=np.float64) - np.outer(torso_up, torso_up))
            @ torso_up_vector_jacobian
            / torso_height
        )
        forward = np.cross(lateral, torso_up)
        forward_jacobian = (
            -_cross_matrix(torso_up) @ lateral_jacobian + _cross_matrix(lateral) @ torso_up_jacobian
        )

        metrics: dict[str, float] = {
            "arm_workspace_shoulder_width_m": shoulder_width,
            "arm_workspace_pelvis_shoulder_height_m": torso_height,
        }
        derivatives: dict[str, np.ndarray] = {}
        shoulder_positions = {
            "left": left_position,
            "right": right_position,
        }
        shoulder_jacobians = {
            "left": left_jacobian,
            "right": right_jacobian,
        }
        minimums = self._arm_workspace_thresholds(preferred=False)
        maximum_violation = 0.0
        for side, side_sign in (("left", 1.0), ("right", -1.0)):
            for endpoint in ("wrist", "elbow"):
                point = (
                    getattr(self, f"{side}_wrist")
                    if endpoint == "wrist"
                    else self.robot_points[f"{side}_elbow"]
                )
                position = point_position(self.data, point)
                jacobian, _ = point_jacobian(
                    self.model,
                    self.data,
                    point,
                    self.dofs,
                )
                relative = position - center
                relative_jacobian = jacobian - center_jacobian
                front = float(forward @ relative)
                front_jacobian = forward @ relative_jacobian + relative @ forward_jacobian
                lateral_value = float(side_sign * (lateral @ relative))
                lateral_value_jacobian = side_sign * (
                    lateral @ relative_jacobian + relative @ lateral_jacobian
                )
                for axis, value, derivative in (
                    ("front", front, front_jacobian),
                    ("lateral", lateral_value, lateral_value_jacobian),
                ):
                    key = f"{side}_{endpoint}_workspace_{axis}_m"
                    violation = max(minimums[(endpoint, axis)] - value, 0.0)
                    metrics[key] = value
                    metrics[f"{key}_violation_m"] = violation
                    derivatives[key] = np.asarray(derivative, dtype=np.float64)
                    maximum_violation = max(maximum_violation, violation)
            wrist_position = point_position(self.data, getattr(self, f"{side}_wrist"))
            wrist_jacobian, _ = point_jacobian(
                self.model,
                self.data,
                getattr(self, f"{side}_wrist"),
                self.dofs,
            )
            elbow_position = point_position(
                self.data,
                self.robot_points[f"{side}_elbow"],
            )
            elbow_jacobian, _ = point_jacobian(
                self.model,
                self.data,
                self.robot_points[f"{side}_elbow"],
                self.dofs,
            )
            upper_arm = elbow_position - shoulder_positions[side]
            upper_arm_length = float(np.linalg.norm(upper_arm))
            if upper_arm_length <= 1.0e-8:
                raise ValueError(f"{side} upper-arm workspace direction is undefined")
            upper_arm_direction = upper_arm / upper_arm_length
            upper_arm_jacobian = (
                (np.eye(3, dtype=np.float64) - np.outer(upper_arm_direction, upper_arm_direction))
                @ (elbow_jacobian - shoulder_jacobians[side])
                / upper_arm_length
            )
            upper_arm_front_cos = float(forward @ upper_arm_direction)
            upper_arm_front_cos_jacobian = (
                forward @ upper_arm_jacobian + upper_arm_direction @ forward_jacobian
            )
            upper_arm_key = f"{side}_upper_arm_workspace_front_cos"
            upper_arm_violation = max(
                self.config.arm_minimum_upper_arm_front_cos - upper_arm_front_cos,
                0.0,
            )
            metrics[upper_arm_key] = upper_arm_front_cos
            metrics[f"{upper_arm_key}_violation"] = upper_arm_violation
            derivatives[upper_arm_key] = np.asarray(
                upper_arm_front_cos_jacobian,
                dtype=np.float64,
            )
            if shoulder_positions[side][2] >= wrist_position[2]:
                endpoint_height = float(shoulder_positions[side][2])
                endpoint_height_jacobian = shoulder_jacobians[side][2]
            else:
                endpoint_height = float(wrist_position[2])
                endpoint_height_jacobian = wrist_jacobian[2]
            height_overshoot = float(elbow_position[2] - endpoint_height)
            height_overshoot_jacobian = elbow_jacobian[2] - endpoint_height_jacobian
            height_key = f"{side}_elbow_workspace_endpoint_height_overshoot_m"
            height_violation = max(
                height_overshoot - self.config.arm_elbow_max_endpoint_height_overshoot_m,
                0.0,
            )
            metrics[height_key] = height_overshoot
            metrics[f"{height_key}_violation_m"] = height_violation
            derivatives[height_key] = np.asarray(
                height_overshoot_jacobian,
                dtype=np.float64,
            )
            maximum_violation = max(maximum_violation, height_violation)
        metrics["maximum_arm_workspace_violation_m"] = maximum_violation
        metrics["maximum_arm_upper_arm_front_violation"] = max(
            float(metrics[f"{side}_upper_arm_workspace_front_cos_violation"]) for side in ("left", "right")
        )
        return metrics, derivatives

    def _arm_elbow_geometry_system(
        self,
        normalized_human: np.ndarray,
    ) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, float]]:
        """Preserve each elbow's bend vector without copying joint angles.

        The chord-midpoint representation is invariant to a common shoulder,
        elbow, and wrist translation.  The wrist endpoint itself remains a
        hard X-Hand frame; this soft relation only selects a natural redundant
        arm branch around that fixed anchor.
        """

        rows: list[np.ndarray] = []
        errors: list[np.ndarray] = []
        metrics: dict[str, float] = {}
        index = {name: KEYPOINT_NAMES.index(name) for name in KEYPOINT_NAMES}
        chord_weight = (
            np.sqrt(self.config.arm_elbow_geometry_weight)
            if self.config.natural_arm_reach and self.config.arm_elbow_geometry_weight > 0.0
            else 0.0
        )
        upper_weight = (
            np.sqrt(self.config.arm_upper_arm_direction_weight)
            if self.config.natural_arm_reach and self.config.arm_upper_arm_direction_weight > 0.0
            else 0.0
        )
        forearm_weight = (
            np.sqrt(self.config.arm_forearm_direction_weight)
            if self.config.natural_arm_reach and self.config.arm_forearm_direction_weight > 0.0
            else 0.0
        )
        for side in ("left", "right"):
            shoulder = self.robot_points[f"{side}_shoulder"]
            elbow = self.robot_points[f"{side}_elbow"]
            wrist = getattr(self, f"{side}_wrist")
            shoulder_position = point_position(self.data, shoulder)
            elbow_position = point_position(self.data, elbow)
            wrist_position = point_position(self.data, wrist)
            current_offset = elbow_position - 0.5 * (shoulder_position + wrist_position)
            human_shoulder = normalized_human[index[f"{side}_shoulder"]]
            human_elbow = normalized_human[index[f"{side}_elbow"]]
            human_wrist = normalized_human[index[f"{side}_wrist"]]
            target_offset = human_elbow - 0.5 * (human_shoulder + human_wrist)
            error = target_offset - current_offset
            metrics[f"{side}_arm_elbow_chord_offset_error_m"] = float(np.linalg.norm(error))
            metrics[f"{side}_arm_elbow_chord_offset_m"] = float(np.linalg.norm(current_offset))
            metrics[f"{side}_human_elbow_chord_offset_m"] = float(np.linalg.norm(target_offset))
            if max(chord_weight, upper_weight, forearm_weight) <= 0.0:
                continue
            shoulder_jacobian, _ = point_jacobian(
                self.model,
                self.data,
                shoulder,
                self.dofs,
            )
            elbow_jacobian, _ = point_jacobian(
                self.model,
                self.data,
                elbow,
                self.dofs,
            )
            wrist_jacobian, _ = point_jacobian(
                self.model,
                self.data,
                wrist,
                self.dofs,
            )
            if chord_weight > 0.0:
                rows.append(chord_weight * (elbow_jacobian - 0.5 * (shoulder_jacobian + wrist_jacobian)))
                errors.append(chord_weight * error)

            for label, proximal, distal, target_vector, direction_weight in (
                (
                    "upper_arm",
                    shoulder_position,
                    elbow_position,
                    human_elbow - human_shoulder,
                    upper_weight,
                ),
                (
                    "forearm",
                    elbow_position,
                    wrist_position,
                    human_wrist - human_elbow,
                    forearm_weight,
                ),
            ):
                current_vector = distal - proximal
                current_length = float(np.linalg.norm(current_vector))
                target_length = float(np.linalg.norm(target_vector))
                if current_length <= 1.0e-8 or target_length <= 1.0e-8:
                    metrics[f"{side}_{label}_direction_error"] = np.nan
                    continue
                current_direction = current_vector / current_length
                target_direction = target_vector / target_length
                direction_error = target_direction - current_direction
                metrics[f"{side}_{label}_direction_error"] = float(np.linalg.norm(direction_error))
                if direction_weight <= 0.0:
                    continue
                if label == "upper_arm":
                    segment_jacobian = elbow_jacobian - shoulder_jacobian
                else:
                    segment_jacobian = wrist_jacobian - elbow_jacobian
                projector = np.eye(3, dtype=np.float64) - np.outer(
                    current_direction,
                    current_direction,
                )
                direction_jacobian = projector @ segment_jacobian / current_length
                rows.append(direction_weight * direction_jacobian)
                errors.append(direction_weight * direction_error)
        return rows, errors, metrics

    def _natural_arm_system(
        self,
        qpos: np.ndarray,
        qpos_nominal: np.ndarray,
        normalized_human: np.ndarray,
    ) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, float | bool]]:
        """Linearize robot-intrinsic arm quality on the hard-wrist manifold."""

        self._forward(qpos)
        metrics = self._arm_naturalness_metrics()
        if not self.config.natural_arm_reach:
            return [], [], metrics
        rows: list[np.ndarray] = []
        errors: list[np.ndarray] = []
        elbow_rows, elbow_errors, elbow_metrics = self._arm_elbow_geometry_system(normalized_human)
        rows.extend(elbow_rows)
        errors.extend(elbow_errors)
        metrics.update(elbow_metrics)
        workspace_metrics, workspace_derivatives = self._arm_workspace_state()
        metrics.update(workspace_metrics)
        upper_arm_front_weight = np.sqrt(self.config.arm_upper_arm_front_weight)
        upper_arm_front_target = max(
            self.config.arm_preferred_minimum_upper_arm_front_cos,
            self.config.arm_minimum_upper_arm_front_cos,
        )
        if upper_arm_front_weight > 0.0:
            for side in ("left", "right"):
                key = f"{side}_upper_arm_workspace_front_cos"
                value = float(workspace_metrics[key])
                if value >= upper_arm_front_target - 1.0e-12:
                    continue
                joint_margin = float(metrics[f"{side}_arm_joint_limit_margin_rad"])
                margin_scale = float(
                    np.clip(
                        (joint_margin - self.config.arm_minimum_joint_margin_rad)
                        / max(
                            self.config.arm_joint_margin_rad - self.config.arm_minimum_joint_margin_rad,
                            1.0e-8,
                        ),
                        0.0,
                        1.0,
                    )
                )
                if margin_scale <= 0.0:
                    continue
                side_weight = upper_arm_front_weight * np.sqrt(margin_scale)
                rows.append(side_weight * workspace_derivatives[key][None])
                errors.append(np.asarray([side_weight * (upper_arm_front_target - value)]))
        if self.config.arm_workspace_weight > 0.0:
            weight = np.sqrt(self.config.arm_workspace_weight)
            preferred = self._arm_workspace_thresholds(preferred=True)
            for side in ("left", "right"):
                for (endpoint, axis), target in preferred.items():
                    key = f"{side}_{endpoint}_workspace_{axis}_m"
                    value = float(workspace_metrics[key])
                    if value >= target - 1.0e-12:
                        continue
                    rows.append(weight * workspace_derivatives[key][None])
                    errors.append(np.asarray([weight * (target - value)]))
            height_target = float(self.config.arm_elbow_preferred_endpoint_height_overshoot_m)
            height_weight = np.sqrt(self.config.arm_elbow_height_envelope_weight)
            for side in ("left", "right"):
                key = f"{side}_elbow_workspace_endpoint_height_overshoot_m"
                value = float(workspace_metrics[key])
                if value <= height_target + 1.0e-12 or height_weight <= 0.0:
                    continue
                rows.append(height_weight * workspace_derivatives[key][None])
                errors.append(np.asarray([height_weight * (height_target - value)]))
        for side in ("left", "right"):
            sigma = float(metrics[f"{side}_arm_min_singular_value"])
            sigma_deficit = max(
                self.config.arm_minimum_singular_value - sigma,
                0.0,
            )
            if sigma_deficit > 0.0 and self.config.arm_manipulability_weight > 0.0:
                gradient = self._arm_minimum_singular_value_gradient(
                    qpos,
                    side,
                    sigma,
                )
                if float(np.linalg.norm(gradient)) > 1.0e-10:
                    weight = np.sqrt(self.config.arm_manipulability_weight)
                    rows.append(weight * gradient[None])
                    errors.append(np.asarray([weight * sigma_deficit]))
            self._forward(qpos)
            reach_ratio, _distance, reach_derivative = self._arm_reach_state(side)
            reach_target = float(
                np.clip(
                    reach_ratio,
                    self.config.arm_minimum_reach_ratio,
                    self.config.arm_maximum_reach_ratio,
                )
            )
            if abs(reach_target - reach_ratio) > 1.0e-12 and self.config.arm_reach_weight > 0.0:
                weight = np.sqrt(self.config.arm_reach_weight)
                rows.append(weight * reach_derivative[None])
                errors.append(np.asarray([weight * (reach_target - reach_ratio)]))

        if self.config.arm_joint_margin_weight > 0.0:
            weight = np.sqrt(self.config.arm_joint_margin_weight)
            for side in ("left", "right"):
                for joint in self._arm_joints_by_side[side]:
                    if not np.isfinite(joint.lower) or not np.isfinite(joint.upper):
                        continue
                    margin = min(
                        self.config.arm_joint_margin_rad,
                        0.5 * (joint.upper - joint.lower),
                    )
                    value = float(qpos[joint.qpos_address])
                    target = float(
                        np.clip(
                            value,
                            joint.lower + margin,
                            joint.upper - margin,
                        )
                    )
                    if abs(target - value) <= 1.0e-12:
                        continue
                    row = np.zeros(self.dofs.size, dtype=np.float64)
                    row[self._dof_to_local[joint.dof_address]] = weight
                    rows.append(row[None])
                    errors.append(np.asarray([weight * (target - value)]))

        if self.config.arm_elbow_flexion_weight > 0.0:
            weight = np.sqrt(self.config.arm_elbow_flexion_weight)
            flexion_target = self.config.arm_preferred_minimum_elbow_flexion_rad
            for side in ("left", "right"):
                joint = self._joint_by_name(f"{side}_elbow_joint")
                if joint is None:
                    continue
                flexion, sign = self._signed_elbow_flexion(side)
                if flexion >= flexion_target - 1.0e-12:
                    continue
                row = np.zeros(self.dofs.size, dtype=np.float64)
                row[self._dof_to_local[joint.dof_address]] = weight * sign
                rows.append(row[None])
                errors.append(np.asarray([weight * (flexion_target - flexion)]))

        if self.config.arm_nominal_posture_weight > 0.0:
            toward_nominal = differentiate_selected(
                self.model,
                qpos,
                qpos_nominal,
                self.dofs,
            )
            mask = np.asarray(
                [float(int(dof) in self._arm_dofs) for dof in self.dofs],
                dtype=np.float64,
            )
            weight = np.sqrt(self.config.arm_nominal_posture_weight) * mask
            rows.append(weight[:, None] * np.eye(self.dofs.size))
            errors.append(weight * toward_nominal)
        self._forward(qpos)
        return rows, errors, metrics
