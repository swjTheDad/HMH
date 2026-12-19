"""Build v5 clips with wrench-derived bilateral arm + finger C^2 preload and pre-release taper.

Preserves reference trajectories, audited start_frames, visual physics priors,
and dual-layer scene_agent room XMLs while isolating all outputs strictly inside
the configured Stage B work root.
"""

from __future__ import annotations

import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from campaign_paths import (
    CLIPS,
    CONFIGS_DIR,
    EPISODES,
    REFS,
    ROOT,
    RUNS,
    SOURCE,
    SUITES,
    digest,
    read_json,
    resolve_prior,
    write_json,
)
from cpu_physics import FLEX, MANIFEST, ClipAudit, rot_error
from scipy.spatial import ConvexHull

ARM_JOINTS = {
    0: (
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
    ),
    1: (
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ),
}


def cubic_basis(u: np.ndarray) -> np.ndarray:
    a = np.abs(u)
    return np.where(
        a < 1.0,
        (4.0 - 6.0 * a * a + 3.0 * a**3) / 6.0,
        np.where(a < 2.0, np.maximum(2.0 - a, 0.0) ** 3 / 6.0, 0.0),
    )


def release_taper_envelope(phase_col: np.ndarray, lead_frames: int = 8) -> np.ndarray:
    """Smoothly ramp preload down to 0 ahead of contact release (1 -> 0 transition),
    while keeping normal ramp-in at grasp onset so placed/leaning objects are never
    bumped during hand withdrawal.
    """
    T = len(phase_col)
    active = phase_col > 0.5
    env = active.astype(np.float64)
    # Detect release frames r where active[r-1] == True and active[r] == False
    for r in range(1, T):
        if active[r - 1] and not active[r]:
            lo = max(0, r - lead_frames)
            for t in range(lo, r):
                # Cosine taper reaching 0 at r - 1
                frac = (r - 1 - t) / max(1, lead_frames - 1)
                env[t] = min(env[t], 0.5 * (1.0 - np.cos(np.pi * np.clip(frac, 0.0, 1.0))))
    return env


def select_preload_inward_dir(
    best_n: np.ndarray | None, obj_com: np.ndarray, best_p: np.ndarray
) -> np.ndarray:
    """Return unit contact-preload direction: pure local inward surface normal when available,
    falling back to the object-CoM ray only when no nearby hull face was matched.
    """
    u_com = np.asarray(obj_com, dtype=np.float64) - np.asarray(best_p, dtype=np.float64)
    u_norm = float(np.linalg.norm(u_com))
    u_com = u_com / u_norm if u_norm > 1e-6 else np.zeros(3, dtype=np.float64)
    if best_n is not None:
        d_in = np.asarray(best_n, dtype=np.float64)
        dn = float(np.linalg.norm(d_in))
        if dn > 1e-6:
            return d_in / dn
    return u_com


def select_best_preload_candidate(
    metrics: dict[str, dict],
    *,
    cf_equiv_tol: float = 0.005,
) -> str:
    """Select preload candidate under paired equivalence tolerance without forbidden lower-body contact regression."""
    m0 = metrics["v4_orig"]
    sr0 = float(m0["success_rate"])
    cf0 = float(m0["completion_fraction_mean"])
    gp0 = m0["metrics_until_failure"]["object_pos"]["grasp"]["mean"]
    gr0 = m0["metrics_until_failure"]["object_rot"]["grasp"]["mean"]
    lb0 = int(m0.get("failure_causes", {}).get("lower_body_contact", 0))

    eligible: list[tuple[tuple[float, float, float], str]] = []
    for cname, m in metrics.items():
        if cname == "v4_orig":
            continue
        sr = float(m["success_rate"])
        cf = float(m["completion_fraction_mean"])
        gp = m["metrics_until_failure"]["object_pos"]["grasp"]["mean"]
        gr = m["metrics_until_failure"]["object_rot"]["grasp"]["mean"]
        lb = int(m.get("failure_causes", {}).get("lower_body_contact", 0))
        if gp is None or gr is None or gp0 is None or gr0 is None:
            continue
        if lb > lb0:
            continue
        cf_ok = (sr > sr0) or (sr == sr0 and cf >= cf0 - cf_equiv_tol)
        err_ok = (gp <= gp0 + 1e-4 and gr <= gr0 + 1e-3) and (
            gp < gp0 - 2e-4 or gr < gr0 - 2e-3 or cf > cf0 + cf_equiv_tol
        )
        if cf_ok and err_ok:
            cf_eff = cf0 if abs(cf - cf0) <= cf_equiv_tol else cf
            score = (sr, cf_eff, -(float(gp) + 0.08 * float(gr)))
            eligible.append((score, cname))
    return max(eligible)[1] if eligible else "v4_orig"


WAIST_JOINTS = (
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
)


def compute_bare_upper_gravity_offset_knot(
    m_bare: mj.MjModel,
    d_bare: mj.MjData,
    bare_hinge_qadrs: np.ndarray,
    root_pos_w: np.ndarray,
    root_quat_w: np.ndarray,
    joint_pos: np.ndarray,
    joint_names: list[str],
    kp_by_joint: dict[str, float],
    effort_by_joint: dict[str, float],
    soft_limits: dict[str, tuple[float, float]],
    support_joint_pos: np.ndarray,
    cap_rad: float,
) -> dict[str, float]:
    """Compute static bare-robot open-chain upper-body PD feed-forward offset `qfrc_bias / kp`
    for waist + 7-DoF arms without double-counting free-object load or closed-chain leg support.
    """
    if cap_rad <= 0.0:
        return {}
    mj.mj_resetData(m_bare, d_bare)
    qn = np.asarray(root_quat_w, dtype=np.float64)
    d_bare.qpos[:3] = np.asarray(root_pos_w, dtype=np.float64)
    d_bare.qpos[3:7] = qn / max(float(np.linalg.norm(qn)), 1e-12)
    d_bare.qpos[bare_hinge_qadrs] = np.asarray(joint_pos, dtype=np.float64)
    d_bare.qvel[:] = 0.0
    mj.mj_forward(m_bare, d_bare)

    upper_joints = WAIST_JOINTS + ARM_JOINTS[0] + ARM_JOINTS[1]
    out: dict[str, float] = {}
    for jname in upper_joints:
        dof = int(m_bare.joint(jname).dofadr[0])
        kp = max(float(kp_by_joint[jname]), 1e-6)
        eff = float(effort_by_joint.get(jname, np.inf))
        band = min(float(cap_rad), 0.65 * eff / kp, 0.145)
        raw_dq = float(d_bare.qfrc_bias[dof]) / kp
        col = joint_names.index(jname)
        lo, hi = soft_limits[jname]
        vals = support_joint_pos[:, col]
        max_pos = max(0.0, (hi - 0.015) - float(vals.max()))
        max_neg = max(0.0, float(vals.min()) - (lo + 0.015))
        out[jname] = float(np.clip(raw_dq, -min(band, max_neg), min(band, max_pos)))
    return out


def build_wrench_arm_finger_preload(
    a: ClipAudit,
    *,
    take_up: float = 0.12,
    squeeze_force_n: float = 0.0,
    support_share: float = 0.0,
    arm_cap_rad: float = 0.0,
    upper_gravity_comp_cap_rad: float = 0.0,
    use_release_taper: bool = True,
) -> np.ndarray:
    """Project finger pad closure + bilateral palm squeeze/support wrench onto
    coupled finger flexors (+/-0.15 rad) and 7-DoF arm joints (+/-arm_cap_rad)
    using a knot-bounded C^2 cubic B-spline.
    """
    robot, z = a.robot, a.z
    m, d, names = robot.m, robot.d, robot.names
    manifest = read_json(MANIFEST)
    mimics = manifest["mimic"]
    force_prior = float(resolve_prior(a.family)["target_grip_force_n"])
    finger_band = float(np.nextafter(np.float32(0.15), np.float32(0.0)))
    arm_band = float(np.nextafter(np.float32(arm_cap_rad), np.float32(0.0))) if arm_cap_rad > 0 else 0.0

    # Soft limit factor 0.98 matches a3_robot_cfg(soft_limit_factor=0.98)
    soft_limits = {}
    for j_idx in range(m.njnt):
        if m.jnt_type[j_idx] == mj.mjtJoint.mjJNT_HINGE:
            jn = m.joint(j_idx).name.split("/")[-1]
            lo, hi = m.jnt_range[j_idx]
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo) * 0.98
            soft_limits[jn] = (mid - half, mid + half)

    hulls = {}
    for g in robot.obj_geoms:
        mesh = m.geom_dataid[g]
        lo = m.mesh_vertadr[mesh]
        verts = m.mesh_vert[lo : lo + m.mesh_vertnum[mesh]]
        hulls[g] = ConvexHull(verts).equations

    active_fingers = [n for n in robot.act_names if n.endswith(FLEX)]
    digits = []
    for name in active_fingers:
        stem = name.split("_")
        body = m.body(f"robot/{stem[0]}_{stem[1]}_dip_link").id
        pip_name = f"robot/{stem[0]}_{stem[1]}_pip_link"
        pip_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, pip_name)
        body_set = {body} | ({pip_id} if pip_id >= 0 else set())
        geoms = [i for i in range(m.ngeom) if m.geom_bodyid[i] in body_set and m.geom_contype[i]]
        coupled = [(name, 1.0)] + [
            (p, float(rule["multiplier"])) for p, rule in mimics.items() if rule["joint"] == name
        ]
        lo, hi = m.joint("robot/" + name).range
        sign = 1 if abs(hi) >= abs(lo) else -1
        digits.append((name, body, geoms, coupled, sign))

    palm_bodies = [
        m.body("robot/left_wrist_yaw_link").id,
        m.body("robot/right_wrist_yaw_link").id,
    ]
    hand_geoms = {
        0: [i for i, k in enumerate(robot.geom_class) if k == "left" and m.geom_contype[i]],
        1: [i for i, k in enumerate(robot.geom_class) if k == "right" and m.geom_contype[i]],
    }

    # Finite-difference reference object linear acceleration (clamped against noise)
    dt = 1.0 / float(a.clip["fps"])
    vel = z["object_lin_vel_w"].astype(np.float64)
    acc = np.gradient(vel, dt, axis=0)
    acc = np.clip(acc, -5.0, 5.0)
    grav = np.array([0.0, 0.0, -9.81], dtype=np.float64)

    taper = np.column_stack(
        [
            release_taper_envelope(z["contact_phase"][:, 0]) if use_release_taper else z["contact_phase"][:, 0],
            release_taper_envelope(z["contact_phase"][:, 1]) if use_release_taper else z["contact_phase"][:, 1],
        ]
    )

    spacing = 5
    knots = np.arange(-2 * spacing, a.T + 2 * spacing, spacing)
    coeff = np.zeros((len(knots), len(names)), dtype=np.float64)

    grav_band = (
        float(np.nextafter(np.float32(upper_gravity_comp_cap_rad), np.float32(0.0)))
        if upper_gravity_comp_cap_rad > 0.0
        else 0.0
    )
    m_bare = d_bare = bare_qadrs = None
    kp_by_joint: dict[str, float] = {}
    effort_by_joint: dict[str, float] = {}
    if grav_band > 0.0:
        m_bare = mj.MjModel.from_xml_path(str(MANIFEST.parent / "robot.xml"))
        d_bare = mj.MjData(m_bare)
        bare_qadrs = np.array([int(m_bare.joint(jn).qposadr[0]) for jn in names], dtype=int)
        for jname in WAIST_JOINTS + ARM_JOINTS[0] + ARM_JOINTS[1]:
            act_idx = robot.act_names.index(jname)
            kp_by_joint[jname] = float(m.actuator_gainprm[act_idx, 0])
            effort_by_joint[jname] = (
                float(abs(m.actuator_forcerange[act_idx, 1]))
                if m.actuator_forcelimited[act_idx]
                else float("inf")
            )

    for i, center in enumerate(knots):
        f = int(np.clip(center, 0, a.T - 1))
        support = slice(max(0, center - 2 * spacing + 1), min(a.T, center + 2 * spacing))
        if support.start >= support.stop:
            continue
        robot.reset(f, still=True)

        # 0. Open-chain bare-robot upper-body static gravity feed-forward (zero object double-counting)
        if grav_band > 0.0 and m_bare is not None and d_bare is not None and bare_qadrs is not None:
            grav_offsets = compute_bare_upper_gravity_offset_knot(
                m_bare,
                d_bare,
                bare_qadrs,
                z["root_pos_w"][f],
                z["root_quat_w"][f],
                z["joint_pos"][f],
                names,
                kp_by_joint,
                effort_by_joint,
                soft_limits,
                z["joint_pos"][support],
                grav_band,
            )
            for jname, dq_g in grav_offsets.items():
                coeff[i, names.index(jname)] = dq_g

        # 1. Coupled finger flexors
        pads = []
        for name, body, geoms, coupled, sign in digits:
            h = int(name.startswith("R_"))
            w_rel = float(taper[f, h])
            if w_rel <= 1e-3:
                continue
            best = 0.06
            normal = point = None
            for hg in geoms:
                center_w = d.geom_xpos[hg]
                for og, equations in hulls.items():
                    R = d.geom_xmat[og].reshape(3, 3)
                    x = (center_w - d.geom_xpos[og]) @ R
                    dist = equations[:, :3] @ x + equations[:, 3]
                    face = int(dist.argmax())
                    if dist[face] < best:
                        best = float(dist[face])
                        normal = -(R @ equations[face, :3])
                        point = center_w + best * normal
            leverage = 0.0
            if normal is not None:
                jac = np.zeros((3, m.nv))
                mj.mj_jac(m, d, jac, None, point, body)
                unit_tau = jac.T @ normal
                leverage = sum(mult * unit_tau[m.joint("robot/" + n).dofadr[0]] for n, mult in coupled)
            proximity = float(np.exp(-((max(0.0, best) / 0.018) ** 2)))
            pads.append((name, h, w_rel, coupled, sign, leverage, proximity))

        for name, h, w_rel, coupled, sign, leverage, proximity in pads:
            if "_thumb_" in name:
                share = proximity / 2.0
            else:
                total = sum(p[-1] for p in pads if p[1] == h and "_thumb_" not in p[0])
                share = 0.5 * proximity / max(total, 1.0)
            kp = m.actuator_gainprm[robot.act_names.index(name), 0]
            delta = w_rel * (take_up + max(0.0, sign * leverage * force_prior * share / kp))
            for n, mult in coupled:
                lo, hi = soft_limits[n]
                values = z["joint_pos"][support, names.index(n)]
                margin = hi - values.max() if sign * mult > 0 else values.min() - lo
                delta = min(delta, max(0.0, margin) / abs(mult), finger_band / abs(mult))
            for n, mult in coupled:
                coeff[i, names.index(n)] = sign * delta * mult

        # 2. Bilateral / active-hand 7-DoF arm wrench projection
        if arm_band > 0.0 and (squeeze_force_n > 0.0 or support_share > 0.0):
            active_h = [h for h in (0, 1) if taper[f, h] > 1e-3]
            if not active_h:
                continue
            obj_com = d.xipos[robot.obj].copy()
            # Check whether object is still resting on floor/room or airborne/supported by hands
            depth, _ = robot.geometry()
            env_supported = max(depth["object_floor"], depth["object_room"]) > 2e-4
            sup_scale = 0.35 if env_supported else 1.0
            f_sup_total = robot.mass * (acc[f] - grav) * support_share * sup_scale

            palm_pos = {h: d.xpos[palm_bodies[h]].copy() for h in active_h}
            inward_dirs = {}
            best_pts = {}
            for h in active_h:
                # Find nearest hand-hull point and inward surface normal across whole hand
                best_d = 0.08
                best_n = None
                best_p = palm_pos[h]
                for hg in hand_geoms[h]:
                    cw = d.geom_xpos[hg]
                    for og, equations in hulls.items():
                        R = d.geom_xmat[og].reshape(3, 3)
                        x = (cw - d.geom_xpos[og]) @ R
                        dist = equations[:, :3] @ x + equations[:, 3]
                        face = int(dist.argmax())
                        if dist[face] < best_d:
                            best_d = float(dist[face])
                            best_n = -(R @ equations[face, :3])
                            best_p = cw + best_d * best_n
                inward_dirs[h] = select_preload_inward_dir(best_n, obj_com, best_p)
                best_pts[h] = best_p

            # Apply inward squeeze primarily when hands oppose each other (bimanual)
            # or mild inward seating on single-hand shaft grasps
            bimanual_opposed = (
                len(active_h) == 2 and float(np.dot(inward_dirs[0], inward_dirs[1])) < -0.15
            )
            sq_mag = squeeze_force_n if bimanual_opposed else (0.25 * squeeze_force_n)

            for h in active_h:
                w_rel = float(taper[f, h])
                f_des = w_rel * (sq_mag * inward_dirs[h] + f_sup_total / len(active_h))
                jacp = np.zeros((3, m.nv))
                mj.mj_jac(m, d, jacp, None, best_pts[h], palm_bodies[h])
                tau_arm = jacp.T @ f_des
                for jname in ARM_JOINTS[h]:
                    dof = m.joint("robot/" + jname).dofadr[0]
                    act_idx = robot.act_names.index(jname)
                    kp = float(m.actuator_gainprm[act_idx, 0])
                    raw_dq = float(tau_arm[dof]) / (kp + 25.0)
                    lo, hi = soft_limits[jname]
                    values = z["joint_pos"][support, names.index(jname)]
                    # Keep 0.015 rad safety margin inside soft limits for residual policy authority!
                    max_pos = max(0.0, (hi - 0.015) - float(values.max()))
                    max_neg = max(0.0, float(values.min()) - (lo + 0.015))
                    dq = np.clip(raw_dq, -min(arm_band, max_neg), min(arm_band, max_pos))
                    col_j = names.index(jname)
                    combined = coeff[i, col_j] + dq
                    total_cap = float(np.nextafter(np.float32(0.15), np.float32(0.0)))
                    coeff[i, col_j] = np.clip(
                        combined,
                        -min(total_cap, max_neg),
                        min(total_cap, max_pos),
                    )

    weights = cubic_basis((np.arange(a.T)[:, None] - knots[None, :]) / spacing)
    assert np.allclose(weights.sum(1), 1.0)
    offset = (weights @ coeff).astype(np.float32)
    assert np.isfinite(offset).all()
    assert float(np.abs(offset).max()) <= 0.15 + 1e-6
    return offset


def stable(probe: dict) -> bool:
    return probe["position_drift_max_m"] <= 0.008 and probe["angle_drift_max_rad"] <= 0.05


def held(probe: dict) -> bool:
    return (
        probe["position_drift_max_m"] <= 0.018
        and probe["angle_drift_max_rad"] <= 0.22
        and probe["angle_drift_end_rad"] <= 0.14
        and probe["terminal_speed_m_s"] <= 0.025
        and probe["terminal_angular_speed_rad_s"] <= 0.12
        and sum(probe["final_100ms_normal_force_N"]) > 0.2
    )


def static_full_body_probe(a: ClipAudit, frame: int, offset: np.ndarray) -> dict:
    """0.8s static hold probe on the FULL 51-actuator robot so arm + finger preloads
    are both active simultaneously."""
    model = a.robot
    model.scale_mass(1.0)
    model.reset(frame, still=True)
    model.control(frame, offset[frame])
    d, m, j = model.d, model.m, model.oq
    p0, q0 = d.qpos[j : j + 3].copy(), d.qpos[j + 3 : j + 7].copy()
    pos, rot, forces, upward = [], [], [], []
    for _ in range(40):
        mj.mj_step(m, d, nstep=4)
        pos.append(float(np.linalg.norm(d.qpos[j : j + 3] - p0)))
        rot.append(rot_error(d.qpos[j + 3 : j + 7], q0))
        normal, wrench = model.hand_wrenches()
        forces.append(normal)
        upward.append(wrench[:, 2].sum())
    return {
        "duration_s": 0.8,
        "position_drift_max_m": max(pos),
        "angle_drift_max_rad": max(rot),
        "position_drift_end_m": pos[-1],
        "angle_drift_end_rad": rot[-1],
        "terminal_speed_m_s": float(np.linalg.norm(d.qvel[model.ov : model.ov + 3])),
        "terminal_angular_speed_rad_s": float(np.linalg.norm(d.qvel[model.ov + 3 : model.ov + 6])),
        "final_100ms_normal_force_N": np.mean(forces[-5:], axis=0).tolist(),
        "final_100ms_hand_vertical_force_N": float(np.mean(upward[-5:])),
    }


def replay(a: ClipAudit, model, start: int, end: int, offset: np.ndarray, *, wrist_track=None) -> dict:
    z, m, d = a.z, model.m, model.d
    initial_wrists = None if wrist_track is None else tuple(v[start] for v in wrist_track)
    model.reset(start, wrists=initial_wrists)
    poses, angles, normal_forces = [], [], []
    for f in range(start, end):
        model.control(f, offset[f])
        force = np.zeros(2)
        for sub in range(4):
            if wrist_track is not None:
                p, q = wrist_track
                h = (sub + 1) / 4.0
                ids = m.body_mocapid[model.wrists]
                d.mocap_pos[ids] = (1.0 - h) * p[f] + h * p[f + 1]
                same = np.where((q[f] * q[f + 1]).sum(-1, keepdims=True) < 0, -1.0, 1.0)
                blend = (1.0 - h) * q[f] + h * same * q[f + 1]
                d.mocap_quat[ids] = blend / np.linalg.norm(blend, axis=1, keepdims=True)
            mj.mj_step(m, d)
            local_force, _ = model.hand_wrenches()
            force += local_force / 4.0
        j = model.oq
        poses.append(np.linalg.norm(d.qpos[j : j + 3] - z["object_pos_w"][f + 1]))
        angles.append(rot_error(d.qpos[j + 3 : j + 7], z["object_quat_w"][f + 1]))
        normal_forces.append(force)
    pos, rot, force = map(np.asarray, (poses, angles, normal_forces))
    phase = z["contact_phase"][start:end].astype(bool)
    active = phase.any(1)
    touch = ((force > 0.2) | ~phase).all(1)
    hold = active & touch & (pos <= 0.05) & (rot <= 0.25)
    loose_hold = active & touch & (pos <= 0.15) & (rot <= 0.60)
    failed = (pos > 0.30) | (rot > 1.0)
    first_fail = int(np.where(failed)[0][0] + 1) if failed.any() else len(pos) + 1
    return {
        "start_frame": start,
        "end_frame": end,
        "steps": len(pos),
        "active_steps": int(active.sum()),
        "retained_steps": int(hold.sum()),
        "loose_retained_steps": int(loose_hold.sum()),
        "retained_fraction": float(hold.sum() / max(1, active.sum())),
        "all_requested_hands_loaded_fraction": float((active & touch).sum() / max(1, active.sum())),
        "first_object_failure_step": first_fail,
        "object_pos_mean_m": float(pos.mean()),
        "object_rot_mean_rad": float(rot.mean()),
        "final_position_error_m": float(pos[-1]),
    }


def audit_episode(ep: str) -> dict:
    folder = RUNS / "preparation" / ep
    a = ClipAudit(ep)
    reset_rec = read_json(folder / "reset_audit.json")
    f = int(reset_rec["start_frame"])
    bare_probe = reset_rec["held_probe"]["bare"]

    variants = {
        "default": a.legacy,
        "finger_taper": build_wrench_arm_finger_preload(
            a, take_up=0.12, squeeze_force_n=0.0, support_share=0.0, arm_cap_rad=0.0, use_release_taper=True
        ),
        "arm_finger_light": build_wrench_arm_finger_preload(
            a, take_up=0.12, squeeze_force_n=14.0, support_share=0.6, arm_cap_rad=0.045, use_release_taper=True
        ),
        "arm_finger_medium": build_wrench_arm_finger_preload(
            a, take_up=0.12, squeeze_force_n=22.0, support_share=0.8, arm_cap_rad=0.065, use_release_taper=True
        ),
        "arm_finger_strong": build_wrench_arm_finger_preload(
            a, take_up=0.12, squeeze_force_n=30.0, support_share=1.0, arm_cap_rad=0.085, use_release_taper=True
        ),
    }
    np.savez_compressed(folder / "tested_offsets_v5.npz", **variants)

    static_wrist = {k: a.static_probe(f, v) for k, v in variants.items()}
    static_body = {k: static_full_body_probe(a, f, v) for k, v in variants.items()}

    wrist_track = tuple(np.stack(col) for col in zip(*(a.wrist_poses(t) for t in range(a.T))))
    active_frames = np.where(a.z["contact_phase"][f:, :].any(1))[0] + f
    starts = sorted(
        set([f, *[min(int(active_frames[(len(active_frames) - 1) * n // 3]), a.T - 4) for n in (1, 2)]])
    )

    records = []
    for scale in (0.9, 1.0, 1.1):
        a.hands.scale_mass(scale)
        for s in starts:
            end = min(s + 50, a.T - 1)
            vals = {k: replay(a, a.hands, s, end, off, wrist_track=wrist_track) for k, off in variants.items()}
            records.append({"model": "wrist_replay", "window": f"{s}:{end}", "mass_scale": scale, **vals})

        a.robot.scale_mass(scale)
        # Multi-window full-body probes (where arm+finger preload actually acts!)
        for s in starts:
            end = min(s + 60, a.T - 1)
            vals = {k: replay(a, a.robot, s, end, off, wrist_track=None) for k, off in variants.items()}
            records.append({"model": "full_body_window", "window": f"{s}:{end}", "mass_scale": scale, **vals})

        # Full-clip full-body replay from audited start_frame
        vals_full = {k: replay(a, a.robot, f, a.T - 1, off, wrist_track=None) for k, off in variants.items()}
        records.append({"model": "full_body", "window": f"{f}:{a.T-1}", "mass_scale": scale, **vals_full})
    a.hands.scale_mass(1.0)
    a.robot.scale_mass(1.0)

    def pooled_retention(kind: str, key: str, field: str = "retained_steps") -> float:
        sub = [r[key] for r in records if r["model"] == kind]
        return sum(r[field] for r in sub) / max(1, sum(r["active_steps"] for r in sub))

    def pooled_survival(kind: str, key: str) -> float:
        sub = [r[key] for r in records if r["model"] == kind]
        return sum(r["first_object_failure_step"] for r in sub) / max(1, sum(r["steps"] for r in sub))

    summary_scores = {}
    for k in variants:
        summary_scores[k] = {
            "wrist_strict_retention": pooled_retention("wrist_replay", k, "retained_steps"),
            "body_win_strict_retention": pooled_retention("full_body_window", k, "retained_steps"),
            "body_win_loose_retention": pooled_retention("full_body_window", k, "loose_retained_steps"),
            "body_full_strict_retention": pooled_retention("full_body", k, "retained_steps"),
            "body_full_loose_retention": pooled_retention("full_body", k, "loose_retained_steps"),
            "body_full_survival_frac": pooled_survival("full_body", k),
            "body_win_survival_frac": pooled_survival("full_body_window", k),
        }

    base = summary_scores["default"]
    eligible = []
    for k in variants:
        if k == "default":
            continue
        if not (stable(bare_probe) or held(static_wrist[k]) or held(static_body[k])):
            continue
        sc = summary_scores[k]
        # Require non-degraded whole-body loose retention & survival, and meaningful gain
        # on either multi-window body retention, full-clip survival, or wrist retention
        composite_k = (
            0.35 * sc["body_win_loose_retention"]
            + 0.30 * sc["body_full_survival_frac"]
            + 0.20 * sc["body_win_strict_retention"]
            + 0.15 * sc["wrist_strict_retention"]
        )
        composite_base = (
            0.35 * base["body_win_loose_retention"]
            + 0.30 * base["body_full_survival_frac"]
            + 0.20 * base["body_win_strict_retention"]
            + 0.15 * base["wrist_strict_retention"]
        )
        if composite_k >= composite_base + 0.002 and sc["body_full_survival_frac"] >= base["body_full_survival_frac"] - 0.01:
            eligible.append((composite_k, k))

    selected = max(eligible)[1] if eligible else "finger_taper"
    # Verify finger_taper fallback is statically valid and doesn't regress default
    if selected == "finger_taper":
        sc_ft = summary_scores["finger_taper"]
        if sc_ft["body_full_survival_frac"] < base["body_full_survival_frac"] - 0.005:
            selected = "default"

    out = {
        "episode": ep,
        "selected": selected,
        "scores": summary_scores,
        "retention": {
            kind: {k: pooled_retention(kind, k) for k in variants}
            for kind in ("wrist_replay", "full_body_window", "full_body")
        },
        "static_at_selected_start": static_wrist,
        "static_full_body_at_selected_start": static_body,
        "max_offset_rad": {k: float(np.abs(v).max()) for k, v in variants.items()},
        "max_arm_offset_rad": {
            k: float(
                np.abs(
                    v[:, [a.robot.names.index(jn) for h in (0, 1) for jn in ARM_JOINTS[h]]]
                ).max()
            )
            for k, v in variants.items()
        },
        "replays": records,
    }
    write_json(folder / "preload_audit_v5.json", out)
    print(
        f"{ep}: selected={selected:18s} "
        f"body_win_loose={100*base['body_win_loose_retention']:.1f}%->{100*summary_scores[selected]['body_win_loose_retention']:.1f}%  "
        f"body_surv={100*base['body_full_survival_frac']:.1f}%->{100*summary_scores[selected]['body_full_survival_frac']:.1f}%  "
        f"wrist={100*base['wrist_strict_retention']:.1f}%->{100*summary_scores[selected]['wrist_strict_retention']:.1f}%  "
        f"max_arm={out['max_arm_offset_rad'][selected]:.3f}rad",
        flush=True,
    )
    return out


def publish_v5_clips() -> None:
    from supermimic.tasks.a3.assets import a3_manifest
    from supermimic.tasks.a3.env_cfg import A3Clip, clip_initial_state

    rules = a3_manifest()["mimic"]
    docs = {}
    for family, eps in SUITES.items():
        trials = {ep: read_json(RUNS / "preparation" / ep / "preload_audit_v5.json") for ep in eps}
        # Always include explicit preload_offset table across the suite for uniform loading
        include_table = True
        for ep, trial in trials.items():
            folder = RUNS / "preparation" / ep
            r = read_json(folder / "reset_audit.json")
            f = int(r["start_frame"])
            cpath = CLIPS / ep / "clip.json"
            clip = read_json(cpath)
            motion = CLIPS / ep / "motion_objwm.npz"
            assert str(ROOT) in str(motion.resolve()), f"Unsafe motion path {motion}"
            clip["motion_file"] = str(motion.resolve())

            z = dict(np.load(motion))
            names = z["joint_names"].tolist()
            raw = dict(np.load(REFS / ep / "reference_50hz/motion_50hz.npz"))
            raw_names = raw["physical_joint_names"].tolist()
            for n in names:
                j = names.index(n)
                for field in ("joint_pos", "joint_vel"):
                    if n in rules:
                        rule = rules[n]
                        expected = z[field][:, names.index(rule["joint"])] * np.float32(rule["multiplier"])
                    else:
                        expected = raw["physical_" + field][:, raw_names.index(n)]
                    assert np.array_equal(z[field][:, j], expected)

            selected = trial["selected"]
            with np.load(folder / "tested_offsets_v5.npz") as tested:
                desired = tested[selected].astype(np.float32)
            z["preload_offset"] = desired
            tmp = motion.with_suffix(".tmp.npz")
            with tmp.open("wb") as fh:
                np.savez_compressed(fh, **z)
            tmp.replace(motion)

            clip["start_frame"] = f
            clip.update(clip_initial_state(z, names, f))
            clip["reset_audit"] = {
                "file": str(folder / "reset_audit.json"),
                "start_frame": f,
                "physical_support": r["support"],
                "selected_depth_m": r["selected_geometry"]["depth_m"],
            }
            clip["grip_control"] = {
                "selected": selected,
                "explicit_table": include_table,
                "max_arm_offset_rad": trial["max_arm_offset_rad"][selected],
                "max_offset_rad": trial["max_offset_rad"][selected],
                "audit": str(folder / "preload_audit_v5.json"),
            }
            write_json(cpath, clip)
            docs[ep] = {
                "episode": ep,
                "family": family,
                "frames": clip["frames"],
                "fps": clip["fps"],
                "clip": str(cpath.relative_to(ROOT)),
                "clip_sha256": digest(cpath),
                "motion_file": str(motion.relative_to(ROOT)),
                "motion_sha256": digest(motion),
                "stage_a_sha256": clip["provenance"]["motion_50hz_sha256"],
                "stage_a_reference": clip["provenance"]["stage_a_reference"],
                "start_frame": f,
                "packager_start_frame": r["packager_start"],
                "selected_geometry": r["selected_geometry"],
                "selected_support": r["support"],
                "selected_static_probe": trial["static_at_selected_start"][selected],
                "selected_static_full_body_probe": trial["static_full_body_at_selected_start"][selected],
                "bare_frame0": r["frame0_bare_gravity"],
                "preload": clip["grip_control"],
                "retention_trials": trial["retention"],
                "preload_scores": trial["scores"],
                "max_preload_rad": float(np.abs(desired).max()),
                "max_arm_preload_rad": trial["max_arm_offset_rad"][selected],
                "object_mass_kg": clip["object"]["mass_kg"],
                "part_mass_fractions": clip["object"]["part_mass_fractions"],
                "soft_parts": clip["object"]["soft_parts"],
                "materials": clip["materials"],
                "material_sha256": digest(clip["materials"]),
                "room_xmls": {item["xml"]: digest(item["xml"]) for item in clip["environment"]},
                "mimic": clip["provenance"]["native_mimic"],
                "fk_check": clip["provenance"]["fk_check"],
                "kinematic_scene_passed": clip["provenance"]["stage_a_validation"]["kinematic_scene_passed"],
            }

        suite_doc = {
            "schema": "supermimic-objwm-a3-suite/v1",
            "family": family,
            "suite": f"{family}_6clip_v5",
            "clips": [f"{ep}/clip.json" for ep in eps],
        }
        suite_path = CLIPS / f"{family}_6clip_v5.json"
        write_json(suite_path, suite_doc)
        # Keep _v4 suite file pointing to local clips too for compatibility
        write_json(CLIPS / f"{family}_6clip_v4.json", {**suite_doc, "suite": f"{family}_6clip_v4"})
        loaded_suite = A3Clip.load(suite_path)
        assert [docs[e]["start_frame"] for e in eps] == list(loaded_suite.clip_start_offsets)

    write_json(
        CLIPS / "manifest_12clips.json",
        {
            "schema": "supermimic-v5-campaign-manifest/v1",
            "episode_count": len(docs),
            "source": str(SOURCE),
            "visual_priors_sha256": digest(
                os.environ.get("A3_PHYSICS_PRIORS", str(CONFIGS_DIR / "visual_physics_priors.json"))
            ),
            "suites": {f: f"clips/{f}_6clip_v5.json" for f in SUITES},
            "episodes": docs,
            "warp_cpu_preflight": None,
            "warp_gpu_preflight": None,
        },
    )


def bootstrap_local_paths() -> None:
    """Optionally seed preparation caches from A3_V4_CAMPAIGN_ROOT (read-only) when provided,
    and point every clip.json strictly at the local work root's motion_objwm.npz before auditing."""
    v4_env = os.environ.get("A3_V4_CAMPAIGN_ROOT", "").strip()
    v4_prep = Path(v4_env) / "runs/preparation" if v4_env else None
    v5_prep = RUNS / "preparation"
    if v4_prep is not None and v4_prep.is_dir() and not (v5_prep / "cpu_models/box.xml").is_file():
        shutil.copytree(v4_prep, v5_prep, dirs_exist_ok=True)
    for ep in EPISODES:
        cpath = CLIPS / ep / "clip.json"
        doc = read_json(cpath)
        doc["motion_file"] = str((CLIPS / ep / "motion_objwm.npz").resolve())
        write_json(cpath, doc)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("episodes", nargs="*", default=EPISODES)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    bootstrap_local_paths()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(audit_episode, args.episodes))
    publish_v5_clips()


if __name__ == "__main__":
    main()
