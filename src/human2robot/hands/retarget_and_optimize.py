"""Bounded X-Hand contact optimization, using the generic source-contact profile."""

from __future__ import annotations

from .kinematics import (
    CONTACT_BAND_WEIGHT,
    CONTACT_TARGET_M,
    DENSE_CONTACT_SAMPLE_POINTS,
    DENSE_CONTACT_WEIGHT,
    JOINT_POSE_PRIOR_WEIGHT,
    JOINT_POSE_SOFT_PULL_WEIGHT,
    JOINT_POSE_TEMPORAL_WEIGHT,
    JOINTS,
    LEFT_ACTIVE,
    LEFT_TIP_LINKS,
    MANO_TIP_VIDS,
    PALM_ORIENT_PRIOR_WEIGHT,
    RIGHT_ACTIVE,
    RIGHT_TIP_LINKS,
    SOFT_ACTIVATION_EPS,
    SOFT_CONTACT_ENGAGE_WEIGHT,
    SOFT_PRIOR_PULL_WEIGHT,
    SOFT_WARMSTART_BLEND,
    URDF_LEFT,
    URDF_RIGHT,
    WRIST_ROT,
    WRIST_ROT_PRIOR_WEIGHT,
    WRIST_ROT_SOFT_PULL_WEIGHT,
    WRIST_ROT_TEMPORAL_WEIGHT,
    WRIST_XYZ,
    Callable,
    Dict,
    HandResult,
    Optional,
    Path,
    Tuple,
    _blend_theta,
    _build_hand_mesh,
    _extract_tips,
    _fk_tips,
    _fk_world,
    _jitter_theta,
    _joint_bounds,
    _mano_palm_frame,
    _palm_alignment_metrics,
    _palm_orientation_error,
    _penetration_residual,
    _rotation_error,
    _smoothstep01,
    _solve_retarget_only,
    _source_contact_residual,
    _source_contact_wrist_residual,
    _URDFTree,
    cKDTree,
    collision_meshes_from_object,
    dataclass,
    deepest_convex_union_penetration,
    json,
    least_squares,
    np,
    sample_points,
    trimesh,
)


@dataclass
class HandContactProblem:
    residual: Callable[[np.ndarray], np.ndarray]
    terms: Callable[[np.ndarray], dict[str, np.ndarray]]
    initial: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def build_retarget_contact_problem(
    urdf: _URDFTree,
    side: str,
    theta_init: np.ndarray,
    mano_joints: np.ndarray,
    mano_vertices: np.ndarray,
    obj_points: np.ndarray,
    source_contact_anchors_world: Optional[np.ndarray] = None,
    source_contact_anchor_weights: Optional[np.ndarray] = None,
    finger_contact_targets_world: Optional[np.ndarray] = None,
    finger_contact_weights: Optional[np.ndarray] = None,
    collision_meshes: tuple[trimesh.Trimesh, ...] = tuple(),
    contact_weight: float = 1.0,
    retarget_weight: float = 0.25,
    dense_contact_weight: float = DENSE_CONTACT_WEIGHT,
    dense_contact_sample_points: int = DENSE_CONTACT_SAMPLE_POINTS,
    penetration_weight: float = 0.0,
    penetration_margin_m: float = 0.003,
    penetration_sample_points: int = 32,
    restart_seed: Optional[int] = None,
    wrist_xyz_jitter_m: float = 0.0,
    wrist_rot_jitter_rad: float = 0.0,
    joint_jitter_rad: float = 0.0,
    theta_prev: Optional[np.ndarray] = None,
    temporal_weight: float = 0.0,
    warmstart_blend: float = 0.0,
    prior_pull_weight: float = 0.0,
    wrist_rot_prior_weight: float = WRIST_ROT_PRIOR_WEIGHT,
    wrist_rot_temporal_weight: float = WRIST_ROT_TEMPORAL_WEIGHT,
    joint_pose_prior_weight: float = JOINT_POSE_PRIOR_WEIGHT,
    joint_pose_temporal_weight: float = JOINT_POSE_TEMPORAL_WEIGHT,
    palm_orient_prior_weight: float = PALM_ORIENT_PRIOR_WEIGHT,
    wrist_position_weight: float = 1.0,
    regional_contact_weight: float = 0.0,
    topology_gated_contact: bool = False,
) -> HandContactProblem:
    """Expose the existing hand objective for standalone or whole-body solving."""
    active = LEFT_ACTIVE if side == "left" else RIGHT_ACTIVE
    (lo_q, hi_q) = _joint_bounds(urdf, active)
    lb = np.concatenate([theta_init[WRIST_XYZ] - 0.15, np.full(3, -np.pi), lo_q])
    ub = np.concatenate([theta_init[WRIST_XYZ] + 0.15, np.full(3, np.pi), hi_q])
    rng = np.random.default_rng(restart_seed) if restart_seed is not None else None
    theta_start = theta_init.astype(np.float64).copy()
    if theta_prev is not None and (temporal_weight > 0.0 or warmstart_blend > 0.0):
        blend = max(
            np.clip(temporal_weight / (1.0 + temporal_weight), 0.0, 0.8),
            float(np.clip(warmstart_blend, 0.0, 0.85)),
        )
        theta_start = _blend_theta(theta_start, theta_prev.astype(np.float64), blend)
    theta_start = _jitter_theta(
        theta_start,
        rng,
        wrist_xyz_jitter_m=wrist_xyz_jitter_m,
        wrist_rot_jitter_rad=wrist_rot_jitter_rad,
        joint_jitter_rad=joint_jitter_rad,
    )
    theta_clipped = np.clip(theta_start, lb + 1e-06, ub - 1e-06)
    tip_targets = mano_vertices[MANO_TIP_VIDS]
    target_palm_frame = _mano_palm_frame(mano_joints, side == "left")
    obj_tree = cKDTree(obj_points)
    region_targets = (
        np.asarray(finger_contact_targets_world, dtype=np.float64)
        if finger_contact_targets_world is not None
        else np.zeros((5, 3), dtype=np.float64)
    )
    region_weights = (
        np.clip(np.asarray(finger_contact_weights, dtype=np.float64), 0.0, 1.0)
        if finger_contact_weights is not None
        else np.ones(5, dtype=np.float64)
    )
    if region_targets.shape != (5, 3) or region_weights.shape != (5,):
        raise ValueError(
            f"Expected five finger region targets/weights, got {region_targets.shape}/{region_weights.shape}"
        )
    tip_links = LEFT_TIP_LINKS if side == "left" else RIGHT_TIP_LINKS
    temporal_scale = np.concatenate([np.full(3, 7.5), np.full(3, 3.0), np.full(len(active), 0.45)])

    def terms(theta: np.ndarray) -> dict[str, np.ndarray]:
        (T_world, T_pose) = _fk_world(urdf, side, theta)
        tips = _extract_tips(T_world, tip_links)
        r_retarget = (tips - tip_targets).reshape(-1) * retarget_weight
        near_idx = obj_tree.query(tips, k=1)[1]
        near_pts = obj_points[near_idx]
        near_dist = np.linalg.norm(tips - near_pts, axis=1)
        contact_gate = region_weights if topology_gated_contact else np.ones(5, dtype=np.float64)
        r_contact = ((tips - near_pts) * contact_gate[:, None]).reshape(-1) * contact_weight
        r_contact_band = np.maximum(near_dist - CONTACT_TARGET_M, 0.0) * contact_gate * CONTACT_BAND_WEIGHT
        r_region = ((tips - region_targets) * region_weights[:, None]).reshape(-1) * regional_contact_weight
        r_wrist_current = (T_pose[:3, 3] - mano_joints[0]) * wrist_position_weight
        reg = np.concatenate(
            [
                (theta[WRIST_XYZ] - theta_init[WRIST_XYZ]) * 5.0,
                _rotation_error(theta[WRIST_ROT], theta_init[WRIST_ROT]) * wrist_rot_prior_weight,
                (theta[JOINTS] - theta_init[JOINTS]) * joint_pose_prior_weight,
            ]
        )
        r_palm = (
            _palm_orientation_error(T_world, T_pose, side, target_palm_frame, tips) * palm_orient_prior_weight
        )
        r_temporal = np.zeros(0, dtype=np.float64)
        if theta_prev is not None and temporal_weight > 0.0:
            r_temporal = np.concatenate(
                [
                    (theta[WRIST_XYZ] - theta_prev[WRIST_XYZ])
                    * (temporal_scale[WRIST_XYZ] * temporal_weight),
                    _rotation_error(theta[WRIST_ROT], theta_prev[WRIST_ROT])
                    * (wrist_rot_temporal_weight * temporal_weight),
                    (theta[JOINTS] - theta_prev[JOINTS]) * (joint_pose_temporal_weight * temporal_weight),
                ]
            )
        r_prev_soft = np.zeros(0, dtype=np.float64)
        if theta_prev is not None and prior_pull_weight > 0.0:
            r_prev_soft = np.concatenate(
                [
                    (theta[WRIST_XYZ] - theta_prev[WRIST_XYZ]) * (2.5 * prior_pull_weight),
                    _rotation_error(theta[WRIST_ROT], theta_prev[WRIST_ROT])
                    * (WRIST_ROT_SOFT_PULL_WEIGHT * prior_pull_weight),
                    (theta[JOINTS] - theta_prev[JOINTS]) * (JOINT_POSE_SOFT_PULL_WEIGHT * prior_pull_weight),
                ]
            )
        r_dense = _source_contact_residual(
            urdf.path,
            T_world,
            source_contact_anchors_world,
            source_contact_anchor_weights,
            dense_contact_weight=dense_contact_weight,
            dense_contact_sample_points=dense_contact_sample_points,
        )
        r_dense_wrist = _source_contact_wrist_residual(
            urdf.path,
            T_world,
            T_pose[:3, 3],
            mano_joints[0],
            source_contact_anchors_world,
            source_contact_anchor_weights,
            dense_contact_weight=dense_contact_weight,
            dense_contact_sample_points=dense_contact_sample_points,
        )
        r_pen = _penetration_residual(
            urdf.path,
            T_world,
            collision_meshes,
            penetration_weight=penetration_weight,
            penetration_margin_m=penetration_margin_m,
            penetration_sample_points=penetration_sample_points,
        )
        return dict(
            source_fingertips=r_retarget,
            source_wrist=r_wrist_current,
            surface_contact=r_contact,
            contact_band=r_contact_band,
            source_contact_points=r_region,
            source_pose_regularization=reg,
            source_palm_orientation=r_palm,
            temporal=r_temporal,
            previous_soft_pull=r_prev_soft,
            source_surface_coverage=r_dense,
            source_contact_wrist_relation=r_dense_wrist,
            penetration=r_pen,
        )

    def res(theta: np.ndarray) -> np.ndarray:
        return np.concatenate(list(terms(theta).values()))

    return HandContactProblem(res, terms, theta_clipped, lb, ub)


def _solve_retarget_plus_contact(*args, **kwargs) -> np.ndarray:
    problem = build_retarget_contact_problem(*args, **kwargs)
    out = least_squares(
        problem.residual,
        problem.initial,
        bounds=(problem.lower, problem.upper),
        max_nfev=120,
        method="trf",
        xtol=1e-07,
        ftol=1e-07,
    )
    return out.x


def _combined_bounds(
    urdf_l: _URDFTree,
    urdf_r: _URDFTree,
    theta_left: np.ndarray,
    theta_right: np.ndarray,
    transl_margin: float = 0.12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    (lo_l, hi_l) = _joint_bounds(urdf_l, LEFT_ACTIVE)
    (lo_r, hi_r) = _joint_bounds(urdf_r, RIGHT_ACTIVE)
    lb_l = np.concatenate([theta_left[WRIST_XYZ] - transl_margin, np.full(3, -np.pi), lo_l])
    ub_l = np.concatenate([theta_left[WRIST_XYZ] + transl_margin, np.full(3, np.pi), hi_l])
    lb_r = np.concatenate([theta_right[WRIST_XYZ] - transl_margin, np.full(3, -np.pi), lo_r])
    ub_r = np.concatenate([theta_right[WRIST_XYZ] + transl_margin, np.full(3, np.pi), hi_r])
    lb = np.concatenate([lb_l, lb_r], axis=0)
    ub = np.concatenate([ub_l, ub_r], axis=0)
    theta0 = np.concatenate([theta_left, theta_right], axis=0)
    theta0 = np.clip(theta0, lb + 1e-06, ub - 1e-06)
    return (theta0, lb, ub)


def _solve_bimanual_joint_contact(
    urdf_l: _URDFTree,
    urdf_r: _URDFTree,
    theta_left_init: np.ndarray,
    theta_right_init: np.ndarray,
    left_mano_joints: np.ndarray,
    right_mano_joints: np.ndarray,
    left_mano_vertices: np.ndarray,
    right_mano_vertices: np.ndarray,
    obj_points: np.ndarray,
    collision_meshes: tuple[trimesh.Trimesh, ...],
    left_source_contact_anchors_world: Optional[np.ndarray] = None,
    right_source_contact_anchors_world: Optional[np.ndarray] = None,
    left_source_contact_anchor_weights: Optional[np.ndarray] = None,
    right_source_contact_anchor_weights: Optional[np.ndarray] = None,
    contact_weight: float = 1.0,
    retarget_weight: float = 0.45,
    dense_contact_weight: float = DENSE_CONTACT_WEIGHT,
    dense_contact_sample_points: int = DENSE_CONTACT_SAMPLE_POINTS,
    seed_reg_weight: float = 1.0,
    bimanual_coupling_weight: float = 0.35,
    contact_balance_weight: float = 0.25,
    penetration_weight: float = 0.0,
    penetration_margin_m: float = 0.003,
    penetration_sample_points: int = 32,
    restart_seed: Optional[int] = None,
    wrist_xyz_jitter_m: float = 0.0,
    wrist_rot_jitter_rad: float = 0.0,
    joint_jitter_rad: float = 0.0,
    theta_left_prev: Optional[np.ndarray] = None,
    theta_right_prev: Optional[np.ndarray] = None,
    temporal_weight: float = 0.0,
    left_activation_weight: float = 1.0,
    right_activation_weight: float = 1.0,
    bimanual_blend: float = 1.0,
    wrist_rot_prior_weight: float = WRIST_ROT_PRIOR_WEIGHT,
    wrist_rot_temporal_weight: float = WRIST_ROT_TEMPORAL_WEIGHT,
    joint_pose_prior_weight: float = JOINT_POSE_PRIOR_WEIGHT,
    joint_pose_temporal_weight: float = JOINT_POSE_TEMPORAL_WEIGHT,
    palm_orient_prior_weight: float = PALM_ORIENT_PRIOR_WEIGHT,
) -> Tuple[np.ndarray, np.ndarray]:
    """Joint LS over both hands. Shared contact + wrist/tip-centroid coupling."""
    obj_tree = cKDTree(obj_points)
    (theta0, lb, ub) = _combined_bounds(urdf_l, urdf_r, theta_left_init, theta_right_init)
    pair_blend = float(np.clip(bimanual_blend, 0.0, 1.0))
    if (
        (temporal_weight > 0.0 or pair_blend > 0.0)
        and theta_left_prev is not None
        and (theta_right_prev is not None)
    ):
        blend = max(
            np.clip(temporal_weight / (1.0 + temporal_weight), 0.0, 0.8), SOFT_WARMSTART_BLEND * pair_blend
        )
        theta0[:18] = _blend_theta(theta0[:18], theta_left_prev.astype(np.float64), blend)
        theta0[18:] = _blend_theta(theta0[18:], theta_right_prev.astype(np.float64), blend)
        theta0 = np.clip(theta0, lb + 1e-06, ub - 1e-06)
    if restart_seed is not None:
        rng = np.random.default_rng(restart_seed)
        theta0[:18] = _jitter_theta(
            theta0[:18],
            rng,
            wrist_xyz_jitter_m=wrist_xyz_jitter_m,
            wrist_rot_jitter_rad=wrist_rot_jitter_rad,
            joint_jitter_rad=joint_jitter_rad,
        )
        theta0[18:] = _jitter_theta(
            theta0[18:],
            rng,
            wrist_xyz_jitter_m=wrist_xyz_jitter_m,
            wrist_rot_jitter_rad=wrist_rot_jitter_rad,
            joint_jitter_rad=joint_jitter_rad,
        )
        theta0 = np.clip(theta0, lb + 1e-06, ub - 1e-06)
    left_tip_targets = left_mano_vertices[MANO_TIP_VIDS]
    right_tip_targets = right_mano_vertices[MANO_TIP_VIDS]
    left_wrist_target = left_mano_joints[0]
    right_wrist_target = right_mano_joints[0]
    left_palm_target = _mano_palm_frame(left_mano_joints, True)
    right_palm_target = _mano_palm_frame(right_mano_joints, False)
    (left_seed_tips, _) = _fk_tips(urdf_l, "left", theta_left_init)
    (right_seed_tips, _) = _fk_tips(urdf_r, "right", theta_right_init)
    wrist_delta_seed = theta_left_init[WRIST_XYZ] - theta_right_init[WRIST_XYZ]
    tip_center_delta_seed = left_seed_tips.mean(axis=0) - right_seed_tips.mean(axis=0)
    reg_scale = np.concatenate(
        [
            np.full(3, 5.5 * seed_reg_weight),
            np.full(3, 2.5 * seed_reg_weight),
            np.full(len(LEFT_ACTIVE), 0.45 * seed_reg_weight),
        ]
    )
    temporal_scale = np.concatenate([np.full(3, 7.5), np.full(3, 3.0), np.full(len(LEFT_ACTIVE), 0.45)])

    def _side_residual(
        urdf: _URDFTree,
        urdf_path: Path,
        side: str,
        theta: np.ndarray,
        theta_init: np.ndarray,
        theta_prev: Optional[np.ndarray],
        tip_targets: np.ndarray,
        wrist_target: np.ndarray,
        palm_target: np.ndarray,
        source_contact_anchors_world: Optional[np.ndarray],
        source_contact_anchor_weights: Optional[np.ndarray],
        activation_weight: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        (T_world, T_pose) = _fk_world(urdf, side, theta)
        tip_links = LEFT_TIP_LINKS if side == "left" else RIGHT_TIP_LINKS
        tips = _extract_tips(T_world, tip_links)
        near_idx = obj_tree.query(tips, k=1)[1]
        near_pts = obj_points[near_idx]
        near_dist = np.linalg.norm(tips - near_pts, axis=1)
        phase = float(np.clip(activation_weight, 0.0, 1.0))
        contact_scale = contact_weight * phase
        band_scale = CONTACT_BAND_WEIGHT * phase
        dense_scale = dense_contact_weight * phase
        pen_scale = penetration_weight * phase
        r_seed = np.concatenate(
            [
                (theta[WRIST_XYZ] - theta_init[WRIST_XYZ]) * reg_scale[WRIST_XYZ],
                _rotation_error(theta[WRIST_ROT], theta_init[WRIST_ROT])
                * (wrist_rot_prior_weight * seed_reg_weight),
                (theta[JOINTS] - theta_init[JOINTS]) * (joint_pose_prior_weight * seed_reg_weight),
            ]
        )
        residuals = [
            (tips - tip_targets).reshape(-1) * retarget_weight,
            (T_pose[:3, 3] - wrist_target) * (0.55 * retarget_weight),
            _palm_orientation_error(T_world, T_pose, side, palm_target, tips) * palm_orient_prior_weight,
            r_seed,
            (tips - near_pts).reshape(-1) * contact_scale,
            np.maximum(near_dist - CONTACT_TARGET_M, 0.0) * band_scale,
        ]
        if theta_prev is not None and temporal_weight > 0.0:
            residuals.append(
                np.concatenate(
                    [
                        (theta[WRIST_XYZ] - theta_prev[WRIST_XYZ])
                        * (temporal_scale[WRIST_XYZ] * temporal_weight),
                        _rotation_error(theta[WRIST_ROT], theta_prev[WRIST_ROT])
                        * (wrist_rot_temporal_weight * temporal_weight),
                        (theta[JOINTS] - theta_prev[JOINTS]) * (joint_pose_temporal_weight * temporal_weight),
                    ]
                )
            )
        if theta_prev is not None and phase > 0.0:
            pull = SOFT_PRIOR_PULL_WEIGHT * phase
            residuals.append(
                np.concatenate(
                    [
                        (theta[WRIST_XYZ] - theta_prev[WRIST_XYZ]) * (2.5 * pull),
                        _rotation_error(theta[WRIST_ROT], theta_prev[WRIST_ROT])
                        * (WRIST_ROT_SOFT_PULL_WEIGHT * pull),
                        (theta[JOINTS] - theta_prev[JOINTS]) * (JOINT_POSE_SOFT_PULL_WEIGHT * pull),
                    ]
                )
            )
        residuals.append(
            _source_contact_residual(
                urdf_path,
                T_world,
                source_contact_anchors_world,
                source_contact_anchor_weights,
                dense_contact_weight=dense_scale,
                dense_contact_sample_points=dense_contact_sample_points,
            )
        )
        residuals.append(
            _source_contact_wrist_residual(
                urdf_path,
                T_world,
                T_pose[:3, 3],
                wrist_target,
                source_contact_anchors_world,
                source_contact_anchor_weights,
                dense_contact_weight=dense_scale,
                dense_contact_sample_points=dense_contact_sample_points,
            )
        )
        residuals.append(
            _penetration_residual(
                urdf_path,
                T_world,
                collision_meshes,
                penetration_weight=pen_scale,
                penetration_margin_m=penetration_margin_m,
                penetration_sample_points=penetration_sample_points,
            )
        )
        r = np.concatenate(residuals)
        return (r, tips, near_dist)

    def res(theta: np.ndarray) -> np.ndarray:
        theta_left = theta[:18]
        theta_right = theta[18:]
        (r_left, tips_left, dist_left) = _side_residual(
            urdf_l,
            urdf_l.path,
            "left",
            theta_left,
            theta_left_init,
            theta_left_prev,
            left_tip_targets,
            left_wrist_target,
            left_palm_target,
            left_source_contact_anchors_world,
            left_source_contact_anchor_weights,
            float(left_activation_weight),
        )
        (r_right, tips_right, dist_right) = _side_residual(
            urdf_r,
            urdf_r.path,
            "right",
            theta_right,
            theta_right_init,
            theta_right_prev,
            right_tip_targets,
            right_wrist_target,
            right_palm_target,
            right_source_contact_anchors_world,
            right_source_contact_anchor_weights,
            float(right_activation_weight),
        )
        wrist_delta = theta_left[WRIST_XYZ] - theta_right[WRIST_XYZ]
        tip_center_delta = tips_left.mean(axis=0) - tips_right.mean(axis=0)
        return np.concatenate(
            [
                r_left,
                r_right,
                (wrist_delta - wrist_delta_seed) * (bimanual_coupling_weight * pair_blend),
                (tip_center_delta - tip_center_delta_seed) * (0.75 * bimanual_coupling_weight * pair_blend),
                np.array([dist_left.mean() - dist_right.mean()]) * (contact_balance_weight * pair_blend),
            ]
        )

    out = least_squares(res, theta0, bounds=(lb, ub), max_nfev=90, method="trf", xtol=1e-07, ftol=1e-07)
    return (out.x[:18], out.x[18:])


def _make_hand_result(
    urdf: _URDFTree,
    side: str,
    theta: np.ndarray,
    mano_vertices: np.ndarray,
    obj_tree: cKDTree,
    active: bool,
    retarget_err: float,
) -> HandResult:
    (tips, T_pose) = _fk_tips(urdf, side, theta)
    (contact_d, _) = obj_tree.query(tips, k=1)
    urdf_path = urdf.path
    (mesh_v, mesh_f) = _build_hand_mesh(urdf_path, urdf, side, theta)
    return HandResult(
        side=side,
        active=active,
        qpos=theta.astype(np.float32),
        hand_link_pose=T_pose.astype(np.float32),
        tip_world=tips.astype(np.float32),
        mano_tip_target=mano_vertices[MANO_TIP_VIDS].astype(np.float32),
        contact_distance=contact_d.astype(np.float32),
        retarget_tip_err_m=retarget_err,
        contact_mean_dist_m=float(np.mean(contact_d)),
        mesh_verts=mesh_v.astype(np.float32),
        mesh_faces=mesh_f.astype(np.int32),
    )


def _recover_hand_penetration(
    *,
    urdf: _URDFTree,
    side: str,
    result: HandResult,
    mano_vertices: np.ndarray,
    obj_tree: cKDTree,
    collision_meshes: tuple[trimesh.Trimesh, ...],
    trigger_depth_m: float = 0.003,
    target_depth_m: float = 0.0005,
    max_translation_m: float = 0.0045,
) -> tuple[HandResult, dict[str, object]]:
    """Translate a solved wrist along the deepest proxy face normal when needed."""
    query = sample_points(result.mesh_verts, 1200)
    (before_depth, _) = deepest_convex_union_penetration(query, collision_meshes)
    report: dict[str, object] = {
        "applied": False,
        "before_max_depth_mm": float(before_depth * 1000.0),
        "after_max_depth_mm": float(before_depth * 1000.0),
        "translation_world_m": [0.0, 0.0, 0.0],
        "contact_preserved": True,
    }
    if not collision_meshes or before_depth <= trigger_depth_m:
        return (result, report)
    current = result
    total_translation = np.zeros(3, dtype=np.float64)

    def contact_ok(candidate: HandResult) -> bool:
        return not current.active or (
            float(candidate.contact_distance.min(initial=np.inf)) < 0.01
            and int((candidate.contact_distance < 0.025).sum()) >= 2
        )

    for _ in range(2):
        current_query = sample_points(current.mesh_verts, 1200)
        (depth, normal) = deepest_convex_union_penetration(current_query, collision_meshes)
        if depth <= target_depth_m or np.linalg.norm(normal) < 0.5:
            break
        remaining_translation = max_translation_m - float(np.linalg.norm(total_translation))
        if remaining_translation <= 1e-07:
            break
        requested = min(remaining_translation, depth - target_depth_m + 0.00025)
        accepted: HandResult | None = None
        accepted_translation = np.zeros(3, dtype=np.float64)
        accepted_depth = depth
        for scale in (1.0, 0.75, 0.5, 0.25):
            translation = normal * (requested * scale)
            candidate_total = total_translation + translation
            if np.linalg.norm(candidate_total) > max_translation_m + 1e-09:
                continue
            theta = current.qpos.astype(np.float64).copy()
            theta[WRIST_XYZ] += translation
            candidate = _make_hand_result(
                urdf, side, theta, mano_vertices, obj_tree, current.active, current.retarget_tip_err_m
            )
            (candidate_depth, _) = deepest_convex_union_penetration(
                sample_points(candidate.mesh_verts, 1200), collision_meshes
            )
            if contact_ok(candidate) and candidate_depth < accepted_depth - 1e-06:
                accepted = candidate
                accepted_translation = translation
                accepted_depth = candidate_depth
                break
        if accepted is None:
            report["contact_preserved"] = False
            break
        current = accepted
        total_translation += accepted_translation
    fallback_applied = False
    (current_depth, _) = deepest_convex_union_penetration(
        sample_points(current.mesh_verts, 1200), collision_meshes
    )
    if current_depth > trigger_depth_m:
        axes = np.eye(3, dtype=np.float64)
        directions = [sign * axis for axis in axes for sign in (-1.0, 1.0)]
        directions.extend(
            (
                np.asarray((x, y, z), dtype=np.float64) / np.sqrt(3.0)
                for x in (-1.0, 1.0)
                for y in (-1.0, 1.0)
                for z in (-1.0, 1.0)
            )
        )
        step = 0.00025
        for _ in range(24):
            improved = False
            for direction in directions:
                translation = direction * step
                candidate_total = total_translation + translation
                if np.linalg.norm(candidate_total) > max_translation_m:
                    continue
                theta = current.qpos.astype(np.float64).copy()
                theta[WRIST_XYZ] += translation
                candidate = _make_hand_result(
                    urdf, side, theta, mano_vertices, obj_tree, current.active, current.retarget_tip_err_m
                )
                (candidate_depth, _) = deepest_convex_union_penetration(
                    sample_points(candidate.mesh_verts, 1200), collision_meshes
                )
                if contact_ok(candidate) and candidate_depth < current_depth - 1e-07:
                    current = candidate
                    current_depth = candidate_depth
                    total_translation = candidate_total
                    improved = True
                    fallback_applied = True
            if current_depth <= trigger_depth_m * 0.98:
                break
            if not improved:
                step *= 0.5
                if step < 1e-06:
                    break
    (after_depth, _) = deepest_convex_union_penetration(
        sample_points(current.mesh_verts, 1200), collision_meshes
    )
    report.update(
        {
            "applied": bool(np.linalg.norm(total_translation) > 0.0),
            "after_max_depth_mm": float(after_depth * 1000.0),
            "translation_world_m": total_translation.tolist(),
            "fallback_translation_search_applied": fallback_applied,
            "contact_preserved": contact_ok(current),
        }
    )
    return (current, report)


def _retarget_side(
    urdf: _URDFTree,
    side: str,
    mano_joints: np.ndarray,
    mano_vertices: np.ndarray,
    obj_points: np.ndarray,
    active: bool,
    activation_weight: float = 1.0,
    source_contact_anchors_world: Optional[np.ndarray] = None,
    source_contact_anchor_weights: Optional[np.ndarray] = None,
    finger_contact_targets_world: Optional[np.ndarray] = None,
    finger_contact_weights: Optional[np.ndarray] = None,
    collision_meshes: tuple[trimesh.Trimesh, ...] = tuple(),
    contact_weight: float = 1.0,
    retarget_weight: float = 0.25,
    dense_contact_weight: float = DENSE_CONTACT_WEIGHT,
    dense_contact_sample_points: int = DENSE_CONTACT_SAMPLE_POINTS,
    penetration_weight: float = 0.0,
    penetration_margin_m: float = 0.003,
    penetration_sample_points: int = 32,
    restart_seed: Optional[int] = None,
    wrist_xyz_jitter_m: float = 0.0,
    wrist_rot_jitter_rad: float = 0.0,
    joint_jitter_rad: float = 0.0,
    theta_prev: Optional[np.ndarray] = None,
    temporal_weight: float = 0.0,
    inactive_retarget_alpha: float = 0.0,
    wrist_rot_prior_weight: float = WRIST_ROT_PRIOR_WEIGHT,
    wrist_rot_temporal_weight: float = WRIST_ROT_TEMPORAL_WEIGHT,
    joint_pose_prior_weight: float = JOINT_POSE_PRIOR_WEIGHT,
    joint_pose_temporal_weight: float = JOINT_POSE_TEMPORAL_WEIGHT,
    palm_orient_prior_weight: float = PALM_ORIENT_PRIOR_WEIGHT,
    wrist_position_weight: float = 1.0,
    regional_contact_weight: float = 0.0,
    topology_gated_contact: bool = False,
) -> HandResult:
    theta_retarget = _solve_retarget_only(
        urdf, side, mano_joints, mano_vertices, wrist_position_weight=wrist_position_weight
    )
    (tips_r, _) = _fk_tips(urdf, side, theta_retarget)
    retarget_err = float(np.linalg.norm(tips_r - mano_vertices[MANO_TIP_VIDS], axis=1).mean())
    phase = float(np.clip(activation_weight, 0.0, 1.0))
    if active or phase >= SOFT_CONTACT_ENGAGE_WEIGHT:
        theta = _solve_retarget_plus_contact(
            urdf,
            side,
            theta_retarget,
            mano_joints,
            mano_vertices,
            obj_points,
            source_contact_anchors_world=source_contact_anchors_world,
            source_contact_anchor_weights=source_contact_anchor_weights,
            finger_contact_targets_world=finger_contact_targets_world,
            finger_contact_weights=finger_contact_weights,
            collision_meshes=collision_meshes,
            contact_weight=contact_weight * phase,
            retarget_weight=retarget_weight,
            dense_contact_weight=dense_contact_weight * phase,
            dense_contact_sample_points=dense_contact_sample_points,
            penetration_weight=penetration_weight * phase,
            penetration_margin_m=penetration_margin_m,
            penetration_sample_points=penetration_sample_points,
            restart_seed=restart_seed,
            wrist_xyz_jitter_m=wrist_xyz_jitter_m,
            wrist_rot_jitter_rad=wrist_rot_jitter_rad,
            joint_jitter_rad=joint_jitter_rad,
            theta_prev=theta_prev,
            temporal_weight=temporal_weight,
            warmstart_blend=SOFT_WARMSTART_BLEND * phase,
            prior_pull_weight=SOFT_PRIOR_PULL_WEIGHT * phase,
            wrist_rot_prior_weight=wrist_rot_prior_weight,
            wrist_rot_temporal_weight=wrist_rot_temporal_weight,
            joint_pose_prior_weight=joint_pose_prior_weight,
            joint_pose_temporal_weight=joint_pose_temporal_weight,
            palm_orient_prior_weight=palm_orient_prior_weight,
            wrist_position_weight=wrist_position_weight,
            regional_contact_weight=regional_contact_weight,
            topology_gated_contact=topology_gated_contact,
        )
    elif theta_prev is not None and phase > SOFT_ACTIVATION_EPS and (inactive_retarget_alpha < 1.0 - 1e-06):
        ramp = _smoothstep01(
            (phase - SOFT_ACTIVATION_EPS) / max(SOFT_CONTACT_ENGAGE_WEIGHT - SOFT_ACTIVATION_EPS, 1e-06)
        )
        theta = _blend_theta(theta_prev.astype(np.float64), theta_retarget, ramp)
    elif theta_prev is not None and inactive_retarget_alpha > 0.0:
        alpha = (
            1.0
            if inactive_retarget_alpha >= 1.0 - 1e-06
            else float(np.clip(inactive_retarget_alpha * (0.35 + 0.65 * phase), 0.0, 1.0))
        )
        theta = _blend_theta(theta_prev.astype(np.float64), theta_retarget, alpha)
    else:
        theta = (
            theta_prev.astype(np.float64).copy()
            if theta_prev is not None and temporal_weight > 0.0
            else theta_retarget
        )
    return _make_hand_result(urdf, side, theta, mano_vertices, cKDTree(obj_points), active, retarget_err)


def retarget_and_optimize(
    mano_npz_path: str | Path,
    object_npz_path: str | Path,
    out_dir: Optional[str | Path] = None,
    task_profile: str = "default",
    hand_package: str | Path | None = None,
    joint_bimanual: bool = False,
    left_activation_weight: float = 1.0,
    right_activation_weight: float = 1.0,
    bimanual_blend: float = 1.0,
    contact_weight: float = 1.0,
    retarget_weight: float = 0.25,
    dense_contact_weight: float = DENSE_CONTACT_WEIGHT,
    dense_contact_sample_points: int = DENSE_CONTACT_SAMPLE_POINTS,
    seed_reg_weight: float = 1.0,
    bimanual_coupling_weight: float = 0.35,
    contact_balance_weight: float = 0.25,
    penetration_weight: float = 0.0,
    penetration_margin_m: float = 0.003,
    penetration_sample_points: int = 32,
    restart_seed: Optional[int] = None,
    wrist_xyz_jitter_m: float = 0.0,
    wrist_rot_jitter_rad: float = 0.0,
    joint_jitter_rad: float = 0.0,
    left_qpos_prior: Optional[np.ndarray] = None,
    right_qpos_prior: Optional[np.ndarray] = None,
    temporal_weight: float = 0.0,
    inactive_retarget_alpha: float = 0.0,
    wrist_rot_prior_weight: float = WRIST_ROT_PRIOR_WEIGHT,
    wrist_rot_temporal_weight: float = WRIST_ROT_TEMPORAL_WEIGHT,
    joint_pose_prior_weight: float = JOINT_POSE_PRIOR_WEIGHT,
    joint_pose_temporal_weight: float = JOINT_POSE_TEMPORAL_WEIGHT,
    palm_orient_prior_weight: float = PALM_ORIENT_PRIOR_WEIGHT,
) -> Dict[str, HandResult]:
    """Solve both hands; return {"left": HandResult, "right": HandResult}.

    If joint_bimanual and both hands are active, solve in one joint LS.
    Active flags come from mano_pregrasp.npz (default True).
    """
    mano_path = Path(mano_npz_path)
    obj_path = Path(object_npz_path)
    out_dir = Path(out_dir) if out_dir is not None else obj_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    mano = dict(np.load(mano_path, allow_pickle=True))
    obj = dict(np.load(obj_path, allow_pickle=True))
    urdf_l = _URDFTree(Path(hand_package) / "urdf/xhand_left.urdf" if hand_package else URDF_LEFT)
    urdf_r = _URDFTree(Path(hand_package) / "urdf/xhand_right.urdf" if hand_package else URDF_RIGHT)
    obj_world = np.asarray(
        obj.get("contact_surface_points_world", obj["obj_world_vertices"]), dtype=np.float64
    )
    if (
        obj_world.ndim != 2
        or obj_world.shape[1] != 3
        or (not len(obj_world))
        or (not np.isfinite(obj_world).all())
    ):
        raise ValueError("Object contact query points must be finite nonempty (N, 3)")
    (collision_meshes, penetration_mesh_source) = collision_meshes_from_object(obj)
    left_prior_active = bool(int(mano.get("left_active", np.int32(1))))
    right_prior_active = bool(int(mano.get("right_active", np.int32(1))))
    left_source_contact_anchors_world = mano.get("left_contact_anchors_world")
    right_source_contact_anchors_world = mano.get("right_contact_anchors_world")
    left_source_contact_anchor_weights = mano.get("left_contact_anchor_weights")
    right_source_contact_anchor_weights = mano.get("right_contact_anchor_weights")
    left_finger_contact_targets_world = mano.get("left_finger_contact_targets_world")
    right_finger_contact_targets_world = mano.get("right_finger_contact_targets_world")
    left_finger_contact_weights = mano.get("left_finger_contact_weights")
    right_finger_contact_weights = mano.get("right_finger_contact_weights")
    if task_profile == "source_contact":
        wrist_position_weight = 2.0
        regional_contact_weight = 12.0
        topology_gated_contact = True
        retarget_weight = max(float(retarget_weight), 1.0)
        left_effective_temporal_weight = float(temporal_weight)
        right_effective_temporal_weight = float(temporal_weight)
        left_contact_temporal_strength = 0.0
        right_contact_temporal_strength = 0.0
        if joint_bimanual:
            raise ValueError(
                "source_contact requires independent per-hand solves; the joint solver does not yet preserve finger regions"
            )
    elif task_profile == "default":
        wrist_position_weight = 1.0
        regional_contact_weight = 0.0
        topology_gated_contact = False
        left_effective_temporal_weight = float(temporal_weight)
        right_effective_temporal_weight = float(temporal_weight)
        left_contact_temporal_strength = 0.0
        right_contact_temporal_strength = 0.0
    else:
        raise ValueError(f"Unknown X-Hand task profile: {task_profile!r}")
    left_activation_phase = float(np.clip(left_activation_weight, 0.0, 1.0))
    right_activation_phase = float(np.clip(right_activation_weight, 0.0, 1.0))
    pair_blend = float(np.clip(bimanual_blend, 0.0, 1.0))
    if (
        joint_bimanual
        and left_activation_phase > SOFT_ACTIVATION_EPS
        and (right_activation_phase > SOFT_ACTIVATION_EPS)
    ):
        left_joints = mano["left_joints"].astype(np.float64)
        right_joints = mano["right_joints"].astype(np.float64)
        left_vertices = mano["left_vertices"].astype(np.float64)
        right_vertices = mano["right_vertices"].astype(np.float64)
        left_seed = _solve_retarget_only(
            urdf_l, "left", left_joints, left_vertices, wrist_position_weight=wrist_position_weight
        )
        right_seed = _solve_retarget_only(
            urdf_r, "right", right_joints, right_vertices, wrist_position_weight=wrist_position_weight
        )
        (left_seed_tips, _) = _fk_tips(urdf_l, "left", left_seed)
        (right_seed_tips, _) = _fk_tips(urdf_r, "right", right_seed)
        left_retarget_err = float(
            np.linalg.norm(left_seed_tips - left_vertices[MANO_TIP_VIDS], axis=1).mean()
        )
        right_retarget_err = float(
            np.linalg.norm(right_seed_tips - right_vertices[MANO_TIP_VIDS], axis=1).mean()
        )
        (left_theta, right_theta) = _solve_bimanual_joint_contact(
            urdf_l,
            urdf_r,
            left_seed,
            right_seed,
            left_joints,
            right_joints,
            left_vertices,
            right_vertices,
            obj_world,
            collision_meshes,
            left_source_contact_anchors_world=left_source_contact_anchors_world,
            right_source_contact_anchors_world=right_source_contact_anchors_world,
            left_source_contact_anchor_weights=left_source_contact_anchor_weights,
            right_source_contact_anchor_weights=right_source_contact_anchor_weights,
            contact_weight=contact_weight,
            retarget_weight=max(retarget_weight, 0.35),
            dense_contact_weight=dense_contact_weight,
            dense_contact_sample_points=dense_contact_sample_points,
            seed_reg_weight=seed_reg_weight,
            bimanual_coupling_weight=bimanual_coupling_weight,
            contact_balance_weight=contact_balance_weight,
            penetration_weight=penetration_weight,
            penetration_margin_m=penetration_margin_m,
            penetration_sample_points=penetration_sample_points,
            restart_seed=restart_seed,
            wrist_xyz_jitter_m=wrist_xyz_jitter_m,
            wrist_rot_jitter_rad=wrist_rot_jitter_rad,
            joint_jitter_rad=joint_jitter_rad,
            theta_left_prev=left_qpos_prior,
            theta_right_prev=right_qpos_prior,
            temporal_weight=max(left_effective_temporal_weight, right_effective_temporal_weight),
            left_activation_weight=left_activation_phase,
            right_activation_weight=right_activation_phase,
            bimanual_blend=pair_blend,
            wrist_rot_prior_weight=wrist_rot_prior_weight,
            wrist_rot_temporal_weight=wrist_rot_temporal_weight,
            joint_pose_prior_weight=joint_pose_prior_weight,
            joint_pose_temporal_weight=joint_pose_temporal_weight,
            palm_orient_prior_weight=palm_orient_prior_weight,
        )
        obj_tree = cKDTree(obj_world)
        left = _make_hand_result(
            urdf_l, "left", left_theta, left_vertices, obj_tree, left_prior_active, left_retarget_err
        )
        right = _make_hand_result(
            urdf_r, "right", right_theta, right_vertices, obj_tree, right_prior_active, right_retarget_err
        )
        optimization_mode = "joint_bimanual"
    else:
        common = dict(
            collision_meshes=collision_meshes,
            contact_weight=contact_weight,
            retarget_weight=retarget_weight,
            penetration_weight=penetration_weight,
            penetration_margin_m=penetration_margin_m,
            penetration_sample_points=penetration_sample_points,
            restart_seed=restart_seed,
            wrist_xyz_jitter_m=wrist_xyz_jitter_m,
            wrist_rot_jitter_rad=wrist_rot_jitter_rad,
            joint_jitter_rad=joint_jitter_rad,
            inactive_retarget_alpha=inactive_retarget_alpha,
            wrist_rot_prior_weight=wrist_rot_prior_weight,
            wrist_rot_temporal_weight=wrist_rot_temporal_weight,
            joint_pose_prior_weight=joint_pose_prior_weight,
            joint_pose_temporal_weight=joint_pose_temporal_weight,
            palm_orient_prior_weight=palm_orient_prior_weight,
        )
        left = _retarget_side(
            urdf_l,
            "left",
            mano["left_joints"].astype(np.float64),
            mano["left_vertices"].astype(np.float64),
            obj_world,
            active=left_prior_active,
            activation_weight=left_activation_phase,
            source_contact_anchors_world=left_source_contact_anchors_world,
            source_contact_anchor_weights=left_source_contact_anchor_weights,
            finger_contact_targets_world=left_finger_contact_targets_world,
            finger_contact_weights=left_finger_contact_weights,
            theta_prev=left_qpos_prior,
            temporal_weight=left_effective_temporal_weight,
            dense_contact_weight=dense_contact_weight,
            dense_contact_sample_points=dense_contact_sample_points,
            wrist_position_weight=wrist_position_weight,
            regional_contact_weight=regional_contact_weight,
            topology_gated_contact=topology_gated_contact,
            **common,
        )
        right = _retarget_side(
            urdf_r,
            "right",
            mano["right_joints"].astype(np.float64),
            mano["right_vertices"].astype(np.float64),
            obj_world,
            active=right_prior_active,
            activation_weight=right_activation_phase,
            source_contact_anchors_world=right_source_contact_anchors_world,
            source_contact_anchor_weights=right_source_contact_anchor_weights,
            finger_contact_targets_world=right_finger_contact_targets_world,
            finger_contact_weights=right_finger_contact_weights,
            theta_prev=right_qpos_prior,
            temporal_weight=right_effective_temporal_weight,
            dense_contact_weight=dense_contact_weight,
            dense_contact_sample_points=dense_contact_sample_points,
            wrist_position_weight=wrist_position_weight,
            regional_contact_weight=regional_contact_weight,
            topology_gated_contact=topology_gated_contact,
            **common,
        )
        optimization_mode = "independent"
    obj_tree = cKDTree(obj_world)
    (left, left_penetration_recovery) = _recover_hand_penetration(
        urdf=urdf_l,
        side="left",
        result=left,
        mano_vertices=mano["left_vertices"].astype(np.float64),
        obj_tree=obj_tree,
        collision_meshes=collision_meshes,
    )
    (right, right_penetration_recovery) = _recover_hand_penetration(
        urdf=urdf_r,
        side="right",
        result=right,
        mano_vertices=mano["right_vertices"].astype(np.float64),
        obj_tree=obj_tree,
        collision_meshes=collision_meshes,
    )
    np.savez_compressed(
        out_dir / "xhand_grasp.npz",
        object_name=str(obj["object_name"]),
        left_qpos=left.qpos,
        right_qpos=right.qpos,
        left_hand_link_pose=left.hand_link_pose,
        right_hand_link_pose=right.hand_link_pose,
        left_mesh_verts=left.mesh_verts,
        left_mesh_faces=left.mesh_faces,
        right_mesh_verts=right.mesh_verts,
        right_mesh_faces=right.mesh_faces,
        left_tip_world=left.tip_world,
        right_tip_world=right.tip_world,
        left_mano_tip_target=left.mano_tip_target,
        right_mano_tip_target=right.mano_tip_target,
        left_contact_distance=left.contact_distance,
        right_contact_distance=right.contact_distance,
        left_finger_contact_targets_world=np.asarray(
            left_finger_contact_targets_world
            if left_finger_contact_targets_world is not None
            else np.zeros((5, 3)),
            dtype=np.float32,
        ),
        right_finger_contact_targets_world=np.asarray(
            right_finger_contact_targets_world
            if right_finger_contact_targets_world is not None
            else np.zeros((5, 3)),
            dtype=np.float32,
        ),
        left_finger_contact_weights=np.asarray(
            left_finger_contact_weights if left_finger_contact_weights is not None else np.zeros(5),
            dtype=np.float32,
        ),
        right_finger_contact_weights=np.asarray(
            right_finger_contact_weights if right_finger_contact_weights is not None else np.zeros(5),
            dtype=np.float32,
        ),
        left_active=np.int32(left.active),
        right_active=np.int32(right.active),
        left_activation_weight=np.float32(left_activation_phase),
        right_activation_weight=np.float32(right_activation_phase),
        bimanual_blend=np.float32(pair_blend),
        obj_pos=obj["obj_pos"],
        obj_rot=obj["obj_rot"],
        object_scale=obj["object_scale"],
        active_joint_order_left=np.array(LEFT_ACTIVE),
        active_joint_order_right=np.array(RIGHT_ACTIVE),
    )
    left_palm_metrics = _palm_alignment_metrics(
        urdf_l, "left", left.qpos.astype(np.float64), mano["left_joints"].astype(np.float64)
    )
    right_palm_metrics = _palm_alignment_metrics(
        urdf_r, "right", right.qpos.astype(np.float64), mano["right_joints"].astype(np.float64)
    )
    summary = {
        "object_name": str(obj["object_name"]),
        "task_profile": task_profile,
        "optimization_mode": optimization_mode,
        "left_active": bool(left.active),
        "right_active": bool(right.active),
        "left_retarget_tip_err_m": left.retarget_tip_err_m,
        "right_retarget_tip_err_m": right.retarget_tip_err_m,
        "left_contact_mean_m": left.contact_mean_dist_m,
        "right_contact_mean_m": right.contact_mean_dist_m,
        "left_dense_contact_anchor_count": int(len(left_source_contact_anchors_world))
        if left_source_contact_anchors_world is not None
        else 0,
        "right_dense_contact_anchor_count": int(len(right_source_contact_anchors_world))
        if right_source_contact_anchors_world is not None
        else 0,
        "left_activation_weight": float(left_activation_phase),
        "right_activation_weight": float(right_activation_phase),
        "bimanual_blend": float(pair_blend),
        "dense_contact_weight": float(dense_contact_weight),
        "dense_contact_sample_points": int(dense_contact_sample_points),
        "wrist_position_weight": float(wrist_position_weight),
        "regional_contact_weight": float(regional_contact_weight),
        "topology_gated_contact": bool(topology_gated_contact),
        "left_finger_contact_weights": np.asarray(left_finger_contact_weights, dtype=np.float64).tolist()
        if left_finger_contact_weights is not None
        else [0.0] * 5,
        "right_finger_contact_weights": np.asarray(right_finger_contact_weights, dtype=np.float64).tolist()
        if right_finger_contact_weights is not None
        else [0.0] * 5,
        "penetration_term_active": bool(collision_meshes and penetration_weight > 0.0),
        "penetration_mesh_source": penetration_mesh_source,
        "penetration_proxy_part_count": int(len(collision_meshes)),
        "penetration_recovery": {"left": left_penetration_recovery, "right": right_penetration_recovery},
        "task_penetration_limit_mm": float(3.0),
        "penetration_weight": float(penetration_weight),
        "restart_seed": None if restart_seed is None else int(restart_seed),
        "temporal_weight": float(temporal_weight),
        "left_effective_temporal_weight": float(left_effective_temporal_weight),
        "right_effective_temporal_weight": float(right_effective_temporal_weight),
        "left_contact_temporal_strength": float(left_contact_temporal_strength),
        "right_contact_temporal_strength": float(right_contact_temporal_strength),
        "wrist_rot_prior_weight": float(wrist_rot_prior_weight),
        "wrist_rot_temporal_weight": float(wrist_rot_temporal_weight),
        "joint_pose_prior_weight": float(joint_pose_prior_weight),
        "joint_pose_temporal_weight": float(joint_pose_temporal_weight),
        "palm_orient_prior_weight": float(palm_orient_prior_weight),
        "left_palm_orient_err_deg": left_palm_metrics["palm_orient_err_deg"],
        "right_palm_orient_err_deg": right_palm_metrics["palm_orient_err_deg"],
        "left_palm_normal_dot": left_palm_metrics["palm_normal_dot"],
        "right_palm_normal_dot": right_palm_metrics["palm_normal_dot"],
        "used_left_qpos_prior": bool(left_qpos_prior is not None),
        "used_right_qpos_prior": bool(right_qpos_prior is not None),
    }
    (out_dir / "xhand_grasp_summary.json").write_text(json.dumps(summary, indent=2))
    return {"left": left, "right": right}


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--mano_npz", required=True)
    p.add_argument("--object_npz", required=True)
    p.add_argument("--out_dir", default="")
    p.add_argument("--dense_contact_weight", type=float, default=DENSE_CONTACT_WEIGHT)
    p.add_argument("--dense_contact_sample_points", type=int, default=DENSE_CONTACT_SAMPLE_POINTS)
    p.add_argument("--penetration_weight", type=float, default=0.0)
    p.add_argument("--penetration_margin_m", type=float, default=0.003)
    p.add_argument("--penetration_sample_points", type=int, default=32)
    p.add_argument("--restart_seed", type=int, default=None)
    p.add_argument("--wrist_xyz_jitter_m", type=float, default=0.0)
    p.add_argument("--wrist_rot_jitter_rad", type=float, default=0.0)
    p.add_argument("--joint_jitter_rad", type=float, default=0.0)
    p.add_argument("--wrist_rot_prior_weight", type=float, default=WRIST_ROT_PRIOR_WEIGHT)
    p.add_argument("--wrist_rot_temporal_weight", type=float, default=WRIST_ROT_TEMPORAL_WEIGHT)
    p.add_argument("--joint_pose_prior_weight", type=float, default=JOINT_POSE_PRIOR_WEIGHT)
    p.add_argument("--joint_pose_temporal_weight", type=float, default=JOINT_POSE_TEMPORAL_WEIGHT)
    p.add_argument("--palm_orient_prior_weight", type=float, default=PALM_ORIENT_PRIOR_WEIGHT)
    args = p.parse_args()
    retarget_and_optimize(
        args.mano_npz,
        args.object_npz,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        dense_contact_weight=args.dense_contact_weight,
        dense_contact_sample_points=args.dense_contact_sample_points,
        penetration_weight=args.penetration_weight,
        penetration_margin_m=args.penetration_margin_m,
        penetration_sample_points=args.penetration_sample_points,
        restart_seed=args.restart_seed,
        wrist_xyz_jitter_m=args.wrist_xyz_jitter_m,
        wrist_rot_jitter_rad=args.wrist_rot_jitter_rad,
        joint_jitter_rad=args.joint_jitter_rad,
        wrist_rot_prior_weight=args.wrist_rot_prior_weight,
        wrist_rot_temporal_weight=args.wrist_rot_temporal_weight,
        joint_pose_prior_weight=args.joint_pose_prior_weight,
        joint_pose_temporal_weight=args.joint_pose_temporal_weight,
        palm_orient_prior_weight=args.palm_orient_prior_weight,
    )

__all__ = [
    "LEFT_ACTIVE",
    "RIGHT_ACTIVE",
    "DENSE_CONTACT_WEIGHT",
    "DENSE_CONTACT_SAMPLE_POINTS",
    "HandResult",
    "retarget_and_optimize",
]
