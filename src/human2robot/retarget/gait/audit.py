"""Independent FK measurements, including all grounded feet and contact segments."""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from human2robot.retarget.omni.interaction import KEYPOINT_NAMES
from human2robot.retarget.omni.kinematics import (
    G1_SOLE_LOCAL_POINTS,
    G1_SOLE_RADIUS_M,
    point_position,
    point_rotation,
)


def stats(a):
    a = np.asarray(a, float).reshape(-1)
    a = a[np.isfinite(a)]
    return (
        {"mean": float(a.mean()), "p95": float(np.percentile(a, 95)), "max": float(a.max())}
        if len(a)
        else {"mean": None, "p95": None, "max": None}
    )


def audit_gait(opt, before, after, anchors, output):
    report = {
        "scope": "kinematic gait/contact audit; not dynamic validation",
        "fps": opt.fps,
        "frames": opt.n,
        "source_contact_report": opt.gait.report,
    }
    traces = {}
    for name, trajectory in [("before", before), ("after", after)]:
        pos, rot = opt.ankle_states(trajectory)
        soles = np.einsum("tsij,kj->tski", rot, G1_SOLE_LOCAL_POINTS) + pos[:, :, None]
        low = soles[..., 2].min(2) - G1_SOLE_RADIUS_M
        stance_speeds = []
        drifts = []
        segment_rows = []
        v = np.diff(pos[..., :2], axis=0) * opt.fps
        for seg in opt.gait.segments:
            a, b, s = seg["start"], seg["end"], seg["side"]
            speed = np.linalg.norm(v[a : b - 1, s], axis=1)
            drift = np.linalg.norm(pos[a:b, s, :2] - pos[a, s, :2], axis=1)
            stance_speeds.extend(speed)
            drifts.extend(drift)
            segment_rows.append(
                {
                    **seg,
                    "drift_max_m": float(drift.max()),
                    "speed_max_m_s": float(speed.max()) if len(speed) else 0,
                }
            )
        foot_v = np.linalg.norm(np.diff(soles[..., :2], axis=0), axis=-1) * opt.fps
        near = (soles[..., 2] - G1_SOLE_RADIUS_M) < 0.015
        near_pair = near[1:] & near[:-1]
        angles = []
        wp = []
        wr = []
        collision = []
        constant = []
        limits = []
        com = []
        for t, q in enumerate(trajectory):
            opt.backend._forward(q)
            points = opt.backend._robot_keypoints(q)
            for side in ("left", "right"):
                for a, b in ((side + "_hip", side + "_knee"), (side + "_knee", side + "_ankle")):
                    a, b = KEYPOINT_NAMES.index(a), KEYPOINT_NAMES.index(b)
                    robot = points[b] - points[a]
                    human = opt.human[t, b] - opt.human[t, a]
                    angles.append(
                        np.degrees(
                            np.arccos(
                                np.clip(robot @ human / np.linalg.norm(robot) / np.linalg.norm(human), -1, 1)
                            )
                        )
                    )
                p = opt.backend.robot_points[side + "_wrist"]
                target = getattr(opt.targets, side)[t]
                wp.append(np.linalg.norm(point_position(opt.data, p) - target[:3, 3]))
                wr.append(
                    np.linalg.norm(
                        Rotation.from_matrix(target[:3, :3] @ point_rotation(opt.data, p).T).as_rotvec()
                    )
                )
            contacts = {s: bool(opt.gait.contacts[t, j]) for j, s in enumerate(("left", "right"))}
            com.append(opt.backend._balance_state(contacts, foot_contact_mode="full")[-1])
            limits.append(
                max(
                    [
                        max(0, j.lower - q[j.qpos_address], q[j.qpos_address] - j.upper)
                        for j in opt.backend.joints
                    ]
                )
            )
            opt.provider.set_frame(t)
            opt.provider._update(q)
            samples = opt.provider.policy.samples()
            moving = [s for s in samples if (s["a"], s["b"]) not in opt.provider.invariant_pairs]
            fixed = [s for s in samples if (s["a"], s["b"]) in opt.provider.invariant_pairs]
            collision.append(max([max(0, -s["distance"]) for s in moving], default=0))
            constant.append(max([max(0, -s["distance"]) for s in fixed], default=0))
        result = {
            "stance_horizontal_speed_m_s": stats(stance_speeds),
            "stance_drift_m": stats(drifts),
            "all_near_ground_contact_point_speed_m_s": stats(foot_v[near_pair]),
            "leg_direction_error_deg": stats(angles),
            "wrist_position_error_m": stats(wp),
            "wrist_rotation_error_rad": stats(wr),
            "foot_penetration_max_m": float(max(0, -low.min())),
            "both_feet_above_1cm_frames": int((low.min(1) > 0.01).sum()),
            "controllable_scene_penetration_max_m": float(max(collision)),
            "fixed_target_scene_penetration_max_m": float(max(constant)),
            "joint_limit_violation_max_rad": float(max(limits)),
            "joint_velocity_max_rad_s": float(np.max(np.abs(np.diff(trajectory[:, 7:], axis=0))) * opt.fps),
            "root_linear_velocity_max_m_s": float(
                np.linalg.norm(np.diff(trajectory[:, :3], axis=0), axis=1).max() * opt.fps
            ),
            "com_support_margin_min_m": float(np.nanmin(com)),
            "stance_segments": segment_rows,
        }
        report[name] = result
        traces[name] = {"ankles": pos, "soles": soles, "low": low, "velocity": v, "rotation": rot}
    err = []
    for k, seg in enumerate(opt.gait.segments):
        a, b, s = seg["start"], seg["end"], seg["side"]
        err.extend(np.linalg.norm(traces["after"]["ankles"][a:b, s, :2] - anchors[k, :2], axis=1))
    report["after"]["optimized_stance_anchor_error_m"] = stats(err)
    r = report["after"]
    report["gait_refinement_gate_passed"] = bool(
        r["wrist_position_error_m"]["max"] < 0.001
        and r["stance_drift_m"]["max"] < 0.003
        and r["foot_penetration_max_m"] < 0.001
        and r["controllable_scene_penetration_max_m"] < 0.002
        and r["joint_limit_violation_max_rad"] < 1e-5
    )
    report["kinematic_gate_passed"] = bool(
        report["gait_refinement_gate_passed"]
        and r["fixed_target_scene_penetration_max_m"] < 0.002
        and r["wrist_rotation_error_rad"]["max"] < 0.001
        and r["com_support_margin_min_m"] >= opt.backend.config.minimum_com_support_margin_m - 0.0002
        and r["joint_velocity_max_rad_s"] <= opt.backend.config.max_joint_velocity_rad_s
    )
    report["dynamics_validated"] = False
    (output / "gait_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        output / "gait_audit_traces.npz",
        **{f"{name}_{k}": v for name, trace in traces.items() for k, v in trace.items()},
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(3, 2, figsize=(13, 9), sharex=True)
    t = np.arange(opt.n) / opt.fps
    for s, label in enumerate(("left", "right")):
        axs[0, s].plot(t, opt.gait.confidence[:, s], label="Source support likelihood")
        axs[0, s].step(t, opt.gait.contacts[:, s], where="post", label="Decoded support")
        for name, trace in traces.items():
            axs[1, s].plot(t, trace["low"][:, s] * 100, label=name)
            axs[2, s].plot(t[1:], np.linalg.norm(trace["velocity"][:, s], axis=1), label=name)
        axs[0, s].set_title(label + " foot")
        axs[1, s].set_ylabel("Lowest sole height (cm)")
        axs[2, s].set_ylabel("Planar ankle speed (m/s)")
        axs[2, s].set_xlabel("Time (s)")
        for ax in axs[:, s]:
            ax.legend()
            ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "gait_diagnostics.png", dpi=130)
    plt.close(fig)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k in ("kinematic_gate_passed", "before", "after")}, indent=2
        ),
        flush=True,
    )
    return report
