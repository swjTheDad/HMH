"""Independent FK audit of all constraints, including frozen-target collisions."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from human2robot.data.contracts import load_task
from human2robot.data.transforms import diagnostic_json
from human2robot.retarget.gait.audit import stats
from human2robot.retarget.omni.kinematics import (
    point_position,
    point_rotation,
    support_margin,
)
from human2robot.retarget.pipeline import prepare_backend

from .balance import acceleration_stencil, support_geometry_tolerance, trajectory_centers, zmp_system
from .footsteps import width_system
from .optimizer import ConstrainedTrajectory, Settings
from .robot_geometry import joint_speed_limit, sole, support_state


def measure(opt, q):
    cfg = opt.settings
    foot_shapes = [sole(opt.backend, side) for side in ("left", "right")]
    support_tolerance = support_geometry_tolerance(
        cfg, opt.backend.config.minimum_com_support_margin_m, np.vstack([s.points for s in foot_shapes])
    )
    centers, center_jac = trajectory_centers(opt.backend, q)
    dynamic_margins, com_acceleration = [], []
    pos, rot = opt.ankle_states(q)
    floor_penetration = 0.0
    for side, shape in enumerate(foot_shapes):
        points = np.einsum("tij,kj->tki", rot[:, side], shape.points) + pos[:, side, None]
        floor_penetration = max(floor_penetration, float(np.max(shape.radii - points[..., 2])))
    joint_violation = max(
        max(0, j.lower - q[:, j.qpos_address].min(), q[:, j.qpos_address].max() - j.upper)
        for j in opt.backend.joints
    )
    natural_violation = max(
        max(
            0,
            opt.natural_limits[j.name][0] - q[:, j.qpos_address].min(),
            q[:, j.qpos_address].max() - opt.natural_limits[j.name][1],
        )
        for j in opt.backend.joints
    )
    wrist, angles, reach, self_violation, margins = [], [], [], [], []
    scene, fixed, details = [], [], []
    velocity = []
    step_widths, source_frame_widths, pelvis_path = [], [], []
    for t, pose in enumerate(q):
        opt.backend._forward(pose)
        pelvis_path.append(point_position(opt.data, opt.backend._pelvis_point))
        step_points = np.array(
            [
                point_position(opt.data, opt.backend.robot_points["left_hip"]),
                point_position(opt.data, opt.backend.robot_points["right_hip"]),
                pos[t, 0],
                pos[t, 1],
            ]
        )
        step_widths.append(width_system(step_points))
        source_frame_widths.append(width_system(step_points, reference_axis=opt.width_axes[t]))
        if t:
            v = np.zeros(opt.model.nv)
            mujoco.mj_differentiatePos(opt.model, v, 1 / opt.fps, q[t - 1], pose)
            v[3:6] = Rotation.from_quat(q[t - 1, 3:7], scalar_first=True).apply(v[3:6])
            velocity.append(v[opt.backend.dofs])
        for side in ("left", "right"):
            point = opt.backend.robot_points[side + "_wrist"]
            target = getattr(opt.targets, side)[t]
            wrist.append(point_position(opt.data, point) - target[:3, 3])
            angles.append(
                np.linalg.norm(
                    Rotation.from_matrix(target[:3, :3] @ point_rotation(opt.data, point).T).as_rotvec()
                )
            )
            reach.append(opt.backend._arm_reach_state(side)[0])
        contacts = {s: bool(opt.gait.contacts[t, i]) for i, s in enumerate(("left", "right"))}
        support = support_state(opt.backend, contacts)
        margins.append(support[-1])
        ids, weights = acceleration_stencil(t, len(q), opt.fps)
        acc = weights @ centers[ids]
        com_acceleration.append(acc)
        if cfg.balance_model == "variable_height_zmp":
            force = -opt.model.opt.gravity[2] + acc[2]
            point = centers[t, :2] - centers[t, 2] * acc[:2] / max(force, 1e-9)
        else:
            point, _ = zmp_system(centers, center_jac, t, opt.fps, -opt.model.opt.gravity[2])
        dynamic_margins.append(support_margin(point, support[2]))
        opt.self_oracle.update(opt.data)
        sv = []
        for pair in opt.self_pairs:
            distance, _ = opt.self_oracle.distance(pair.geom_a, pair.geom_b)
            sv.append(max(0, opt.backend.config.collision_margin_m - distance))
        self_violation.append(max(sv, default=0))
        opt.provider.set_frame(t)
        opt.provider._update(pose)
        samples = opt.provider.policy.samples()
        for invariant, values in ((False, scene), (True, fixed)):
            selected = [s for s in samples if ((s["a"], s["b"]) in opt.provider.invariant_pairs) == invariant]
            worst = max(selected, key=lambda s: s["violation"], default=None)
            values.append(worst["violation"] if worst else 0)
            if worst and worst["violation"] > 0.001:
                m = opt.provider.policy.model
                details.append(
                    {
                        "frame": t,
                        "fixed_target": invariant,
                        "geoms": [m.geom(worst[k]).name for k in ("a", "b")],
                        "bodies": [m.body(int(m.geom_bodyid[worst[k]])).name for k in ("a", "b")],
                        **{k: worst[k] for k in ("distance", "margin", "violation", "rules")},
                    }
                )
    velocity = np.asarray(velocity)
    joint_columns = [i for i, d in enumerate(opt.backend.dofs) if int(d) >= 6]
    leg_columns = [
        opt.local[j.dof_address]
        for j in opt.backend.joints
        if any(part in j.name for part in ("hip_", "knee_", "ankle_"))
    ]
    waist_columns = [opt.local[j.dof_address] for j in opt.backend.joints if "waist_" in j.name]
    acceleration = np.diff(velocity, axis=0) * opt.fps
    gravity = -float(opt.model.opt.gravity[2])
    floor = opt.provider.policy.model.geom("terrain").id
    horizontal_limit = float(opt.provider.policy.model.geom_friction[floor, 0]) * gravity / np.sqrt(2)
    normal_force = gravity + np.asarray(com_acceleration)[:, 2]
    friction_violation = float(
        np.maximum(
            np.abs(np.asarray(com_acceleration)[:, :2]) - horizontal_limit / gravity * normal_force[:, None],
            0,
        ).max()
    )
    drift, anchor_z, tilt, source_stance_excursion = [], [], [], []
    for segment in opt.gait.segments:
        a, b, s = segment["start"], segment["end"], segment["side"]
        drift.extend(np.linalg.norm(pos[a:b, s, :2] - pos[a, s, :2], axis=1))
        anchor_z.extend(np.abs(pos[a:b, s, 2] - foot_shapes[s].ankle_height))
        tilt.extend(np.arccos(np.clip(rot[a:b, s, 2, 2], -1, 1)))
        source_stance_excursion.append(
            float(
                np.linalg.norm(
                    opt.source_human[a:b, 14 + s, :2] - opt.source_human[a, 14 + s, :2], axis=1
                ).max()
            )
        )
    result = {
        "source_pelvis_horizontal_error_m": stats(
            np.linalg.norm(np.asarray(pelvis_path)[:, :2] - opt.source_human[:, 0, :2], axis=1)
        ),
        "source_pelvis_height_error_m": stats(
            np.abs(np.asarray(pelvis_path)[:, 2] - opt.source_human[:, 0, 2])
        ),
        "source_tracking_semantics": "Original world path; height differs with morphology. Soft fidelity metric, independent of constraint feasibility.",
        "collision_backend": cfg.collision_backend,
        "wrist_position_norm_m": stats(np.linalg.norm(wrist, axis=1)),
        "wrist_axis_error_max_m": float(np.abs(wrist).max()),
        "wrist_rotation_rad": stats(angles),
        "reach_ratio": stats(reach),
        "stance_drift_m": stats(drift),
        "source_stance_foot_excursion_m": stats(source_stance_excursion),
        "step_width_min_m": float(min(step_widths)),
        "step_width_source_min_m": float(opt.width_targets.min()),
        "step_width_bound_violation_max_m": float(np.maximum(opt.width_minimum - step_widths, 0).max()),
        "source_frame_step_width_min_m": float(min(source_frame_widths)),
        "source_frame_step_width_bound_violation_max_m": float(
            np.maximum(opt.width_minimum - source_frame_widths, 0).max()
        ),
        "stance_height_error_m": stats(anchor_z),
        "stance_tilt_rad": stats(tilt),
        "floor_penetration_max_m": floor_penetration,
        "joint_limit_violation_max_rad": float(joint_violation),
        "natural_joint_limit_violation_max_rad": float(natural_violation),
        "joint_velocity_rad_s": stats(np.abs(velocity[:, joint_columns])),
        "joint_velocity_limit_violation_max_rad_s": max(
            0.0,
            max(
                float(np.abs(velocity[:, opt.local[j.dof_address]]).max())
                - joint_speed_limit(opt.backend, j.name, cfg.joint_velocity_limit)
                for j in opt.backend.joints
            ),
        ),
        "leg_velocity_rad_s": stats(np.abs(velocity[:, leg_columns])),
        "leg_acceleration_rad_s2": stats(np.abs(acceleration[:, leg_columns])),
        "waist_acceleration_max_rad_s2": float(np.abs(acceleration[:, waist_columns]).max(initial=0)),
        "root_speed_m_s": stats(np.linalg.norm(velocity[:, :3], axis=1)),
        "root_linear_acceleration_m_s2": stats(np.linalg.norm(acceleration[:, :3], axis=1)),
        "root_angular_speed_rad_s": stats(np.linalg.norm(velocity[:, 3:6], axis=1)),
        "root_angular_acceleration_rad_s2": stats(np.linalg.norm(acceleration[:, 3:6], axis=1)),
        "com_margin_min_m": float(np.nanmin(margins)),
        "balance_model": cfg.balance_model,
        "configured_support_margin_m": opt.backend.config.minimum_com_support_margin_m,
        "support_geometry_audit_tolerance_m": float(support_tolerance),
        "balance_model_scope": "Bare robot point-mass approximation on flat ground; angular-momentum rate, payload contact-force allocation and actuator limits need physical validation.",
        "normal_force_ratio_min": float(normal_force.min() / gravity),
        "friction_acceleration_violation_max_m_s2": friction_violation,
        "zmp_approximation_margin_min_m": float(np.nanmin(dynamic_margins)),
        "horizontal_com_acceleration_m_s2": stats(
            np.linalg.norm(np.asarray(com_acceleration)[:, :2], axis=1)
        ),
        "horizontal_com_acceleration_component_max_m_s2": float(
            np.abs(np.asarray(com_acceleration)[:, :2]).max()
        ),
        "horizontal_com_acceleration_component_limit_m_s2": horizontal_limit,
        "vertical_com_acceleration_m_s2": stats(np.abs(np.asarray(com_acceleration)[:, 2])),
        "controlled_scene_policy_violation_m": stats(scene),
        "fixed_target_scene_policy_violation_m": stats(fixed),
        "self_collision_margin_violation_m": stats(self_violation),
        "worst_scene_pairs": sorted(details, key=lambda x: x["violation"], reverse=True)[:30],
        "dynamics_validated": False,
        "visual_review_required": True,
    }
    wrist_pos_budget = (
        0.001 if cfg.wrist_position_tolerance <= 0.0005 else float(np.sqrt(3) * cfg.wrist_position_tolerance + 0.001)
    )
    wrist_rot_budget = (
        0.003 if cfg.wrist_axis_tolerance <= 0.001 else float(2.2 * cfg.wrist_axis_tolerance + 0.005)
    )
    result["body_numerical_checks"] = {
        "wrist_position": result["wrist_position_norm_m"]["max"] < wrist_pos_budget,
        "wrist_rotation": max(angles) < wrist_rot_budget,
        "reach95": max(reach) <= cfg.reach_ratio + 1e-4,
        "stance_drift": max(drift, default=0) < 0.003,
        "body_step_order": result["step_width_bound_violation_max_m"] < 0.001,
        "source_step_order": result["source_frame_step_width_bound_violation_max_m"] < 0.001,
        "floor": floor_penetration < 0.001,
        "joint_limits": joint_violation < 1e-5,
        "elbow_direction": natural_violation < 1e-5,
        "controlled_collision": max(scene) < 0.002,
        "self_collision": max(self_violation) < 0.002,
        "joint_speed": result["joint_velocity_limit_violation_max_rad_s"] <= 1e-4,
        "root_speed": result["root_speed_m_s"]["max"] <= cfg.root_velocity_limit + 1e-4,
        "root_angular_speed": result["root_angular_speed_rad_s"]["max"]
        <= cfg.root_angular_velocity_limit + 1e-4,
        "root_angular_acceleration": result["root_angular_acceleration_rad_s2"]["max"]
        <= cfg.root_angular_acceleration_limit + 0.02,
        "root_linear_acceleration": result["root_linear_acceleration_m_s2"]["max"]
        <= cfg.root_linear_acceleration_limit + 0.02,
        "leg_acceleration": result["leg_acceleration_rad_s2"]["max"] <= cfg.leg_acceleration_limit + 0.02,
        "waist_acceleration": result["waist_acceleration_max_rad_s2"] <= cfg.waist_acceleration_limit + 0.02,
        "support_margin": (
            result["zmp_approximation_margin_min_m"]
            if cfg.balance_model in ("lip_zmp", "variable_height_zmp")
            else result["com_margin_min_m"]
        )
        >= opt.backend.config.minimum_com_support_margin_m - support_tolerance,
    }
    result["body_numerical_passed"] = all(result["body_numerical_checks"].values())
    if cfg.balance_model == "lip_zmp":
        result["body_numerical_checks"]["horizontal_acceleration"] = (
            result["horizontal_com_acceleration_component_max_m_s2"] <= horizontal_limit + 0.02
        )
        result["body_numerical_passed"] = all(result["body_numerical_checks"].values())
    elif cfg.balance_model == "variable_height_zmp":
        result["body_numerical_checks"].update(
            normal_force=result["normal_force_ratio_min"] >= 0.1 - 0.002,
            friction=friction_violation <= 0.02,
        )
        result["body_numerical_passed"] = all(result["body_numerical_checks"].values())
    result["fixed_targets_passed"] = max(fixed) < 0.002
    return result


def run(task_path, motions, output):
    task = load_task(task_path)
    settings_path = task.output_dir / "settings.json"
    config = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    config.setdefault("balance_model", "static_com")
    settings = Settings(**config)
    backend, provider, targets, human = prepare_backend(
        task, task.inputs.source_scene, task.inputs.source_scene_motion, output.parent / "audit_backend"
    )
    opt = ConstrainedTrajectory(backend, provider, human, targets, settings)
    reports = {}
    for path in motions:
        motion = np.load(path)
        np.testing.assert_array_equal(motion["frames"], targets.frames)
        np.testing.assert_allclose(motion["fps"], targets.fps, rtol=0, atol=1e-9)
        reports[str(path)] = measure(opt, motion["g1_qpos"])
    output.write_text(json.dumps(diagnostic_json(reports), ensure_ascii=False, indent=2) + "\n")
    print(output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("motions", nargs="+", type=Path)
    args = parser.parse_args()
    run(args.task, args.motions, args.output)
