"""Unified Stage A -> Stage B clip packager and reset certifier for Joint V3.

Converts accepted Stage A V3 references (``reference_50hz/motion_50hz.npz``) into
Stage B Universal V2 bundles (``motion_objwm.npz`` + ``clip.json``) with:
  1. Exact 63-joint native ordering, FP32 mimic enforcement, explicit ``contact_phase``,
     explicit ``stance_phase``, and ``frame_kind`` (``prefix | source | settle``).
  2. One universal, physics-driven wrench ``preload_offset`` (coupled finger pads +
     mild bilateral palm squeeze/support with causal onset and cosine release taper;
     zero per-clip preset search).
  3. Coverage-preserving reset certification on the actual Stage B V2 plant:
     - ``free_rest`` (preferred): earliest balanced pre-contact frame where the bare
       object rests stably under gravity (preserves 100% of approach & grasp).
     - ``grasp_start`` (fallback when bare object leans/floats before grasp): earliest
       balanced preloaded frame near grasp onset where the actuated V2 plant holds the
       object stably without throwing away the manipulation task.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from supermimic.tasks.a3.assets import (
    A3_DERIVED_DIR,
    ObjectAsset,
    a3_controller_parameters,
    a3_native_spec,
    apply_materials,
    environment_spec,
    load_materials,
    object_spec,
    strip_libccd_flag,
)
from supermimic.tasks.a3.env_cfg import clip_initial_state

REPO_ROOT = Path(__file__).resolve().parents[1]
PRIORS_PATH = REPO_ROOT / "configs" / "visual_physics_priors.json"

FLEX_SUFFIXES = (
    "thumb_mcp_joint",
    "index_pip_joint",
    "middle_pip_joint",
    "ring_pip_joint",
    "pinky_pip_joint",
)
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

SUITES = {
    "t2": [f"t2_0{i}" for i in range(1, 7)],
    "t3": [f"t3_0{i}" for i in range(1, 7)],
    "c1_sol": ["c1_01", "c1_03", "c1_05", "c1_07"],
    "c1_neon": ["c1_02", "c1_04", "c1_06", "c1_08"],
}


def cubic_basis(u: np.ndarray) -> np.ndarray:
    a = np.abs(u)
    return np.where(
        a < 1.0,
        (4.0 - 6.0 * a * a + 3.0 * a**3) / 6.0,
        np.where(a < 2.0, np.maximum(2.0 - a, 0.0) ** 3 / 6.0, 0.0),
    )


def release_taper_envelope(phase_col: np.ndarray, lead_frames: int = 8) -> np.ndarray:
    """Smoothly ramp preload down to 0 ahead of contact release (1 -> 0 transition)."""
    T = len(phase_col)
    active = phase_col > 0.5
    env = active.astype(np.float64)
    for r in range(1, T):
        if active[r - 1] and not active[r]:
            lo = max(0, r - lead_frames)
            for t in range(lo, r):
                frac = (r - 1 - t) / max(1, lead_frames - 1)
                env[t] = min(env[t], 0.5 * (1.0 - np.cos(np.pi * np.clip(frac, 0.0, 1.0))))
    return env


def resolve_prior(obj_name: str) -> dict:
    from e2e_paths import resolve_prior as _resolve
    doc = _resolve(obj_name)
    doc["materials_abs"] = doc["materials_file"]
    return doc


def build_v2_cpu_model(clip: dict) -> tuple[mj.MjModel, dict]:
    """Build exact Stage B V2 CPU MuJoCo model matching ``body_finger_v2`` & clip materials."""
    obj_doc = clip["object"]
    asset = ObjectAsset(
        name=obj_doc["name"],
        body=obj_doc["body"],
        free_joint=obj_doc.get("free_joint"),
        visual_mesh=Path(obj_doc["visual_mesh"]),
        collision_meshes=tuple(Path(p) for p in obj_doc["collision_meshes"]),
        mass_kg=float(obj_doc["mass_kg"]),
        friction=tuple(float(x) for x in obj_doc["friction"]),
        part_mass_fractions=tuple(float(x) for x in obj_doc.get("part_mass_fractions", ())),
        soft_parts=tuple(int(x) for x in obj_doc.get("soft_parts", ())),
        xml=obj_doc.get("xml"),
        articulated_joint_names=tuple(obj_doc.get("articulated_joint_names") or ()),
    )
    spec = mj.MjSpec()
    spec.option.timestep = 0.005
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.gravity = [0.0, 0.0, -9.81]
    spec.worldbody.add_geom(
        name="terrain",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[10.0, 10.0, 0.1],
        friction=[0.8, 0.005, 0.0001],
    )
    robot_spec = a3_native_spec()
    ctrl_params = a3_controller_parameters(pd_mode="body_finger_v2")
    # Ensure all 51 actuated joints have explicit position/PD actuators matching Stage B V2.
    existing_act_joints = {a.target for a in robot_spec.actuators}
    for jname, p in ctrl_params.items():
        if jname not in existing_act_joints:
            act = robot_spec.add_actuator()
            act.name = jname
            act.target = jname
            act.trntype = mj.mjtTrn.mjTRN_JOINT
            act.gaintype = mj.mjtGain.mjGAIN_FIXED
            act.biastype = mj.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = float(p["stiffness"])
            act.biasprm[:3] = [0.0, -float(p["stiffness"]), -float(p["damping"])]
            act.forcerange = [-float(p["effort_limit"]), float(p["effort_limit"])]
            act.forcelimited = mj.mjtLimited.mjLIMITED_TRUE
    spec.attach(robot_spec, prefix="robot/", frame=spec.worldbody.add_frame())
    spec.attach(object_spec(asset), prefix=asset.name + "/", frame=spec.worldbody.add_frame())
    for e in clip.get("environment", []):
        f = spec.worldbody.add_frame()
        f.pos = e["position"]
        yaw = float(e.get("yaw", 0.0))
        f.quat = [float(np.cos(yaw / 2.0)), 0.0, 0.0, float(np.sin(yaw / 2.0))]
        spec.attach(environment_spec(e["xml"], e["name"]), prefix=e["name"] + "/", frame=f)

    # Apply exact Stage B contact materials (including all explicit shell/support pairs) and native CCD.
    mat_path = Path(clip["materials"])
    if mat_path.is_file():
        env_names = tuple(e["name"] for e in clip.get("environment", []))
        apply_materials(spec, load_materials(mat_path), asset.name, env_names)
    strip_libccd_flag(spec)

    m = spec.compile()
    act_names = []
    for ai in range(m.nu):
        jid = int(m.actuator_trnid[ai, 0])
        jname = m.joint(jid).name.split("/")[-1]
        act_names.append(jname)
        p = ctrl_params[jname]
        dof = int(m.jnt_dofadr[jid])
        m.dof_armature[dof] = float(p["armature"])
        m.actuator_gainprm[ai, 0] = float(p["stiffness"])
        m.actuator_biasprm[ai, 0] = 0.0
        m.actuator_biasprm[ai, 1] = -float(p["stiffness"])
        m.actuator_biasprm[ai, 2] = -float(p["damping"])
        m.actuator_forcerange[ai] = [-float(p["effort_limit"]), float(p["effort_limit"])]
        m.actuator_forcelimited[ai] = 1
    for eq_i in range(m.neq):
        if m.eq_type[eq_i] == mj.mjtEq.mjEQ_JOINT:
            j1 = int(m.eq_obj1id[eq_i])
            if j1 >= 0 and m.joint(j1).name.startswith("robot/"):
                m.eq_solref[eq_i, 0] = 0.012
                m.eq_solref[eq_i, 1] = 1.0
                m.eq_solimp[eq_i, :5] = [0.97, 0.995, 0.001, 0.5, 2.0]

    obj_joint_ids = [m.joint(f"{asset.name}/{jn}").id for jn in asset.articulated_joint_names]
    meta = {
        "act_names": act_names,
        "obj_name": asset.name,
        "obj_body": m.body(f"{asset.name}/{asset.body}").id,
        "obj_qadr": int(m.joint(f"{asset.name}/{asset.free_joint}").qposadr[0]) if asset.free_joint else None,
        "obj_vadr": int(m.joint(f"{asset.name}/{asset.free_joint}").dofadr[0]) if asset.free_joint else None,
        "obj_joint_ids": obj_joint_ids,
        "obj_joint_qadrs": [int(m.jnt_qposadr[j]) for j in obj_joint_ids],
        "obj_joint_vadrs": [int(m.jnt_dofadr[j]) for j in obj_joint_ids],
        "root_qadr": int(m.joint("robot/free_joint").qposadr[0]),
        "root_vadr": int(m.joint("robot/free_joint").dofadr[0]),
        "obj_geoms": [
            g for g in range(m.ngeom) if (m.geom(g).name or "").startswith(asset.name + "/") and m.geom_contype[g]
        ],
    }
    return m, meta


def _set_cpu_obj_state(m: mj.MjModel, d: mj.MjData, meta: dict, motion: dict, frame: int, *, with_vel: bool = False) -> None:
    o_qadr = meta["obj_qadr"]
    if o_qadr is not None:
        d.qpos[o_qadr : o_qadr + 3] = motion["object_pos_w"][frame]
        d.qpos[o_qadr + 3 : o_qadr + 7] = motion["object_quat_w"][frame]
        if with_vel:
            o_vadr = meta["obj_vadr"]
            d.qvel[o_vadr : o_vadr + 3] = motion["object_lin_vel_w"][frame]
            qo = motion["object_quat_w"][frame].astype(float)
            R_o = Rotation.from_quat([qo[1], qo[2], qo[3], qo[0]]).as_matrix()
            d.qvel[o_vadr + 3 : o_vadr + 6] = R_o.T @ motion["object_ang_vel_w"][frame].astype(float)
    if meta["obj_joint_qadrs"] and "object_joint_pos" in motion:
        d.qpos[meta["obj_joint_qadrs"]] = motion["object_joint_pos"][frame]
        if with_vel and "object_joint_vel" in motion:
            d.qvel[meta["obj_joint_vadrs"]] = motion["object_joint_vel"][frame]


def compute_universal_wrench_preload(
    m: mj.MjModel,
    meta: dict,
    motion: dict,
    target_grip_force_n: float = 12.0,
    take_up: float = 0.12,
    squeeze_force_n: float = 14.0,
    support_share: float = 0.60,
    arm_cap_rad: float = 0.045,
) -> np.ndarray:
    """Single universal C^2 wrench-derived preload across coupled fingers + bilateral arms."""
    d = mj.MjData(m)
    names = [str(x) for x in motion["joint_names"]]
    act_names = meta["act_names"]
    T = len(motion["joint_pos"])
    qadrs = np.array([int(m.joint("robot/" + n).qposadr[0]) for n in names], dtype=int)
    manifest = json.loads((A3_DERIVED_DIR / "manifest.json").read_text())
    mimics = manifest["mimic"]

    finger_band = float(np.nextafter(np.float32(0.15), np.float32(0.0)))
    arm_band = float(np.nextafter(np.float32(arm_cap_rad), np.float32(0.0)))
    soft_limits = {}
    for jn in names:
        lo, hi = m.joint("robot/" + jn).range
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo) * 0.98
        soft_limits[jn] = (mid - half, mid + half)

    hulls = {}
    for g in meta["obj_geoms"]:
        mesh = m.geom_dataid[g]
        if mesh >= 0:
            lo = m.mesh_vertadr[mesh]
            verts = m.mesh_vert[lo : lo + m.mesh_vertnum[mesh]]
            hulls[g] = ConvexHull(verts).equations

    digits = []
    for name in [n for n in act_names if n.endswith(FLEX_SUFFIXES)]:
        stem = name.split("_")
        body = m.body(f"robot/{stem[0]}_{stem[1]}_dip_link").id
        pip_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, f"robot/{stem[0]}_{stem[1]}_pip_link")
        body_set = {body} | ({pip_id} if pip_id >= 0 else set())
        geoms = [i for i in range(m.ngeom) if m.geom_bodyid[i] in body_set and m.geom_contype[i]]
        coupled = [(name, 1.0)] + [
            (p, float(rule["multiplier"])) for p, rule in mimics.items() if rule["joint"] == name
        ]
        lo, hi = m.joint("robot/" + name).range
        sign = 1 if abs(hi) >= abs(lo) else -1
        digits.append((name, body, geoms, coupled, sign))

    thumb_aux = []
    for name in [n for n in act_names if n.endswith(("thumb_roll_joint", "thumb_abad_joint"))]:
        side_p = name.split("_")[0]
        body = m.body(f"robot/{side_p}_thumb_dip_link").id
        pip_id = m.body(f"robot/{side_p}_thumb_pip_link").id
        geoms = [i for i in range(m.ngeom) if m.geom_bodyid[i] in {body, pip_id} and m.geom_contype[i]]
        thumb_aux.append((name, body, geoms))

    palm_bodies = [m.body("robot/left_wrist_yaw_link").id, m.body("robot/right_wrist_yaw_link").id]
    hand_geoms = {
        0: [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith(("robot/L_", "robot/left_wrist")) and m.geom_contype[g]],
        1: [g for g in range(m.ngeom) if (m.geom(g).name or "").startswith(("robot/R_", "robot/right_wrist")) and m.geom_contype[g]],
    }

    dt = 1.0 / float(np.asarray(motion["fps"]).reshape(-1)[0])
    vel = motion["object_lin_vel_w"].astype(np.float64)
    acc = np.clip(np.gradient(vel, dt, axis=0), -5.0, 5.0)
    obj_jvel = motion["object_joint_vel"].astype(np.float64) if "object_joint_vel" in motion else None
    obj_jacc = np.clip(np.gradient(obj_jvel, dt, axis=0), -10.0, 10.0) if obj_jvel is not None else None
    grav = np.array([0.0, 0.0, -9.81], dtype=np.float64)
    obj_mass = float(m.body_mass[meta["obj_body"]])
    is_hinged_fixed = bool(meta["obj_qadr"] is None and len(meta["obj_joint_ids"]) == 1)
    if is_hinged_fixed:
        # Fixed-base articulated objects are supported by their structural joint (free_rest);
        # free-rigid gravity/take-up preload pushes fingers off narrow handles or slams doors closed.
        return np.zeros((T, len(names)), dtype=np.float32)

    taper = np.column_stack(
        [
            release_taper_envelope(motion["contact_phase"][:, 0]),
            release_taper_envelope(motion["contact_phase"][:, 1]),
        ]
    )
    has_bimanual_hold = bool(((motion["contact_phase"][:, 0] > 0.5) & (motion["contact_phase"][:, 1] > 0.5)).any())

    spacing = 5
    knots = np.arange(-2 * spacing, T + 2 * spacing, spacing)
    coeff = np.zeros((len(knots), len(names)), dtype=np.float64)
    r_qadr = meta["root_qadr"]

    for i, center in enumerate(knots):
        f = int(np.clip(center, 0, T - 1))
        support = slice(max(0, center - 2 * spacing + 1), min(T, center + 2 * spacing))
        if support.start >= support.stop:
            continue
        d.qpos[:] = m.qpos0
        d.qpos[r_qadr : r_qadr + 3] = motion["root_pos_w"][f]
        d.qpos[r_qadr + 3 : r_qadr + 7] = motion["root_quat_w"][f]
        d.qpos[qadrs] = motion["joint_pos"][f]
        _set_cpu_obj_state(m, d, meta, motion, f, with_vel=False)
        mj.mj_forward(m, d)

        # 1. Coupled finger flexors (purely unilateral clips suppress downward top-lip push & add thumb roll/abad)
        active_h = [h for h in (0, 1) if taper[f, h] > 1e-3]
        unilateral = (len(active_h) == 1) and (not has_bimanual_hold)
        pads = []
        for name, body, geoms, coupled, sign in digits:
            h = int(name.startswith("R_"))
            w_rel = float(taper[f, h])
            if w_rel <= 1e-3:
                continue
            best = 0.06
            normal = point = None
            for hg in geoms:
                cw = d.geom_xpos[hg]
                for og, eqs in hulls.items():
                    R = d.geom_xmat[og].reshape(3, 3)
                    x = (cw - d.geom_xpos[og]) @ R
                    dist = eqs[:, :3] @ x + eqs[:, 3]
                    face = int(dist.argmax())
                    if dist[face] < best:
                        best = float(dist[face])
                        normal = -(R @ eqs[face, :3])
                        point = cw + best * normal
            leverage = 0.0
            lat_w = 1.0
            if normal is not None:
                if unilateral:
                    lat_w = float(np.clip(1.0 + normal[2], 0.15, 1.0))
                    nh = np.array([normal[0], normal[1], max(0.0, normal[2])], dtype=np.float64)
                    n_dir = nh / max(float(np.linalg.norm(nh)), 1e-6)
                else:
                    n_dir = normal
                jac = np.zeros((3, m.nv))
                mj.mj_jac(m, d, jac, None, point, body)
                unit_tau = jac.T @ n_dir
                leverage = sum(mult * unit_tau[m.joint("robot/" + n).dofadr[0]] for n, mult in coupled)
            proximity = float(np.exp(-((max(0.0, best) / 0.018) ** 2)))
            pads.append((name, h, w_rel, coupled, sign, leverage, proximity, lat_w))

        grip_f = (2.333 * target_grip_force_n) if unilateral else target_grip_force_n
        for name, h, w_rel, coupled, sign, leverage, proximity, lat_w in pads:
            if "_thumb_" in name:
                share = proximity / 2.0
            else:
                total = sum(p[6] for p in pads if p[1] == h and "_thumb_" not in p[0])
                share = 0.5 * proximity / max(total, 1.0)
            kp = float(m.actuator_gainprm[act_names.index(name), 0])
            eff_take_up = (take_up * lat_w * proximity) if unilateral else (take_up * lat_w)
            delta = w_rel * (eff_take_up + max(0.0, sign * leverage * grip_f * share / kp))
            delta = min(delta, finger_band)
            for n, mult in coupled:
                lo, hi = soft_limits[n]
                vals = motion["joint_pos"][support, names.index(n)]
                margin = hi - float(vals.max()) if sign * mult > 0 else float(vals.min()) - lo
                delta = min(delta, max(0.0, margin) / abs(mult))
                if not unilateral:
                    delta = min(delta, finger_band / abs(mult))
            for n, mult in coupled:
                coeff[i, names.index(n)] = sign * delta * mult

        # 1b. Unilateral thumb roll/abduction lateral opposition (zero change on bimanual frames)
        if unilateral:
            uh = active_h[0]
            w_rel = float(taper[f, uh])
            for name, body, geoms in thumb_aux:
                if int(name.startswith("R_")) != uh:
                    continue
                best = 0.06
                normal = point = None
                hit_body = body
                for hg in geoms:
                    cw = d.geom_xpos[hg]
                    for og, eqs in hulls.items():
                        R = d.geom_xmat[og].reshape(3, 3)
                        x = (cw - d.geom_xpos[og]) @ R
                        dist = eqs[:, :3] @ x + eqs[:, 3]
                        face = int(dist.argmax())
                        if dist[face] < best:
                            best = float(dist[face])
                            normal = -(R @ eqs[face, :3])
                            point = cw + best * normal
                            hit_body = int(m.geom_bodyid[hg])
                if normal is not None:
                    nh = np.array([normal[0], normal[1], max(0.0, normal[2])], dtype=np.float64)
                    nh /= max(float(np.linalg.norm(nh)), 1e-6)
                    jac = np.zeros((3, m.nv))
                    mj.mj_jac(m, d, jac, None, point, hit_body)
                    dof = int(m.joint("robot/" + name).dofadr[0])
                    prox = float(np.exp(-((max(0.0, best) / 0.018) ** 2)))
                    tau = float((jac.T @ nh)[dof]) * (0.5 * grip_f * prox)
                    kp = float(m.actuator_gainprm[act_names.index(name), 0])
                    lo, hi = soft_limits[name]
                    vals = motion["joint_pos"][support, names.index(name)]
                    max_pos = max(0.0, hi - float(vals.max()))
                    max_neg = max(0.0, float(vals.min()) - lo)
                    coeff[i, names.index(name)] = float(
                        np.clip(w_rel * tau / kp, -min(finger_band, max_neg), min(finger_band, max_pos))
                    )

        # 2. Bilateral / active-hand 7-DoF arm wrench projection
        if arm_band > 0.0 and active_h:
            obj_com = d.xipos[meta["obj_body"]].copy()
            if is_hinged_fixed and obj_jvel is not None and obj_jacc is not None:
                # Fixed-base 1-DOF hinge: structural joint supports gravity; arm applies required tangential torque.
                jid = meta["obj_joint_ids"][0]
                vadr = meta["obj_joint_vadrs"][0]
                anchor = d.xanchor[jid].copy()
                axis = d.xaxis[jid].copy()
                axis /= max(float(np.linalg.norm(axis)), 1e-8)
                r_com = obj_com - anchor
                r_perp = r_com - float(np.dot(r_com, axis)) * axis
                R_i = d.ximat[meta["obj_body"]].reshape(3, 3)
                u_i = R_i.T @ axis
                i_com_u = float(np.dot(u_i, m.body_inertia[meta["obj_body"]] * u_i))
                i_hinge = obj_mass * float(np.dot(r_perp, r_perp)) + i_com_u + float(m.dof_armature[vadr])
                om = float(obj_jvel[f, 0])
                al = float(obj_jacc[f, 0])
                tau_req = (
                    i_hinge * al
                    + float(m.dof_damping[vadr]) * om
                    + float(m.dof_frictionloss[vadr]) * float(np.tanh(om / 0.05))
                )
                for h in active_h:
                    w_rel = float(taper[f, h])
                    p_h = d.xpos[palm_bodies[h]].copy()
                    t_vec = np.cross(axis, p_h - anchor)
                    lever = float(np.linalg.norm(t_vec))
                    if lever > 0.05:
                        f_des = w_rel * (tau_req / (len(active_h) * max(lever, 0.10))) * (t_vec / lever)
                        jacp = np.zeros((3, m.nv))
                        mj.mj_jac(m, d, jacp, None, p_h, palm_bodies[h])
                        tau_arm = jacp.T @ f_des
                        for jname in ARM_JOINTS[h]:
                            dof = int(m.joint("robot/" + jname).dofadr[0])
                            kp = float(m.actuator_gainprm[act_names.index(jname), 0])
                            raw_dq = float(tau_arm[dof]) / (kp + 25.0)
                            lo, hi = soft_limits[jname]
                            vals = motion["joint_pos"][support, names.index(jname)]
                            max_pos = max(0.0, (hi - 0.015) - float(vals.max()))
                            max_neg = max(0.0, float(vals.min()) - (lo + 0.015))
                            coeff[i, names.index(jname)] = float(
                                np.clip(raw_dq, -min(arm_band, max_neg), min(arm_band, max_pos))
                            )
            elif unilateral:
                uh = active_h[0]
                w_rel = float(taper[f, uh])
                f_des = w_rel * obj_mass * (acc[f] - grav) * 2.0
                uni_arm_band = arm_band
                jacp = np.zeros((3, m.nv))
                mj.mj_jac(m, d, jacp, None, obj_com, palm_bodies[uh])
                tau_arm = jacp.T @ f_des
                for jname in ARM_JOINTS[uh]:
                    dof = int(m.joint("robot/" + jname).dofadr[0])
                    kp = float(m.actuator_gainprm[act_names.index(jname), 0])
                    raw_dq = float(tau_arm[dof]) / (kp + 8.0)
                    lo, hi = soft_limits[jname]
                    vals = motion["joint_pos"][support, names.index(jname)]
                    max_pos = max(0.0, (hi - 0.015) - float(vals.max()))
                    max_neg = max(0.0, float(vals.min()) - (lo + 0.015))
                    coeff[i, names.index(jname)] = float(
                        np.clip(raw_dq, -min(uni_arm_band, max_neg), min(uni_arm_band, max_pos))
                    )
            else:
                f_sup_total = obj_mass * (acc[f] - grav) * support_share
                inward_dirs = {}
                best_pts = {}
                for h in active_h:
                    best_d = 0.08
                    best_n = None
                    best_p = d.xpos[palm_bodies[h]].copy()
                    for hg in hand_geoms[h]:
                        cw = d.geom_xpos[hg]
                        for og, eqs in hulls.items():
                            R = d.geom_xmat[og].reshape(3, 3)
                            x = (cw - d.geom_xpos[og]) @ R
                            dist = eqs[:, :3] @ x + eqs[:, 3]
                            face = int(dist.argmax())
                            if dist[face] < best_d:
                                best_d = float(dist[face])
                                best_n = -(R @ eqs[face, :3])
                                best_p = cw + best_d * best_n
                    if best_n is not None and np.linalg.norm(best_n) > 1e-6:
                        inward_dirs[h] = best_n / np.linalg.norm(best_n)
                    else:
                        u_com = obj_com - best_p
                        inward_dirs[h] = u_com / max(np.linalg.norm(u_com), 1e-6)
                    best_pts[h] = best_p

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
                        dof = int(m.joint("robot/" + jname).dofadr[0])
                        kp = float(m.actuator_gainprm[act_names.index(jname), 0])
                        raw_dq = float(tau_arm[dof]) / (kp + 25.0)
                        lo, hi = soft_limits[jname]
                        vals = motion["joint_pos"][support, names.index(jname)]
                        max_pos = max(0.0, (hi - 0.015) - float(vals.max()))
                        max_neg = max(0.0, float(vals.min()) - (lo + 0.015))
                        dq = float(np.clip(raw_dq, -min(arm_band, max_neg), min(arm_band, max_pos)))
                        coeff[i, names.index(jname)] = dq

    weights = cubic_basis((np.arange(T)[:, None] - knots[None, :]) / spacing)
    offset = (weights @ coeff).astype(np.float32)
    assert np.isfinite(offset).all()
    return offset


def certify_coverage_start(
    m: mj.MjModel,
    meta: dict,
    motion: dict,
    preload: np.ndarray,
) -> tuple[int, dict]:
    """Choose the earliest balanced, coverage-preserving start frame on the V2 plant.

    - If pre-contact frame ``t0`` (end of prefix or 0) has a gravity-stable bare object, start at
      the earliest balanced pre-contact frame (preserving 100% of approach & grasp!).
    - Otherwise (leaning mop or resting-error box), start near grasp onset (scanning from
      ``first_contact + 3`` forward up to +25 frames) where the preloaded V2 plant holds the object
      without losing the manipulation task.
    """
    names = [str(x) for x in motion["joint_names"]]
    act_names = meta["act_names"]
    act_cols = [names.index(n) for n in act_names]
    qadrs = np.array([int(m.joint("robot/" + n).qposadr[0]) for n in names], dtype=int)
    r_qadr = meta["root_qadr"]
    obj_body = meta["obj_body"]

    active = motion["contact_phase"].max(axis=1) > 0.5
    T = len(active)
    first_contact = int(np.argmax(active)) if active.any() else 0
    total_grasp = int(active.sum())

    # 1. Check bare object stability at frame 0 (before first contact).
    def bare_stable(frame: int) -> tuple[bool, float, float, float, float]:
        # Disable robot collisions temporarily on a clean copy.
        import copy
        mc = copy.copy(m)
        for g in range(mc.ngeom):
            if (mc.geom(g).name or "").startswith("robot/"):
                mc.geom_contype[g] = 0
                mc.geom_conaffinity[g] = 0
        dc = mj.MjData(mc)
        dc.qpos[:] = mc.qpos0
        p0 = motion["object_pos_w"][frame].astype(float)
        q0 = motion["object_quat_w"][frame].astype(float)
        # Park robot far away so explicit <contact><pair> entries (which bypass geom_contype/conaffinity)
        # cannot interfere with an object resting near the origin.
        dc.qpos[r_qadr : r_qadr + 3] = p0 + np.array([50.0, 50.0, 50.0], dtype=float)
        _set_cpu_obj_state(mc, dc, meta, motion, frame, with_vel=False)
        mj.mj_forward(mc, dc)
        p0_sim = dc.xpos[obj_body].copy()
        q0_sim = dc.xquat[obj_body].copy()
        for _ in range(100):  # 0.5 s at 5 ms
            mj.mj_step(mc, dc)
        p1 = dc.xpos[obj_body]
        q1 = dc.xquat[obj_body]
        pos_d = float(np.linalg.norm(p1 - p0_sim))
        rot_d = float(2.0 * np.arccos(np.clip(abs(float(np.dot(q0_sim, q1))), 0.0, 1.0)))
        vel6 = np.zeros(6)
        mj.mj_objectVelocity(mc, dc, mj.mjtObj.mjOBJ_XBODY, obj_body, vel6, 0)
        w_end = float(np.linalg.norm(vel6[:3]))
        v_end = float(np.linalg.norm(vel6[3:]))
        # Certify genuine static equilibrium on support: small monocular settle (<= 25 mm, <= 4.6 deg)
        # AND settled to rest (linear <= 2 cm/s, angular <= 0.10 rad/s) so falling/tipping objects fail.
        settled = (pos_d <= 0.025 and rot_d <= 0.08 and v_end <= 0.02 and w_end <= 0.10)
        return settled, pos_d, rot_d, v_end, w_end

    # Check prefix boundary (first source frame, or 0 if no prefix)
    src_start = 0
    if "frame_kind" in motion:
        fk = [str(x) for x in motion["frame_kind"]]
        if "source" in fk:
            src_start = fk.index("source")

    if first_contact > src_start or total_grasp == 0:
        chosen = max(0, src_start - 10)
        ok_c, pd_c, rd_c, ve_c, we_c = bare_stable(chosen)
        if not ok_c and chosen != src_start:
            chosen = src_start
            ok_c, pd_c, rd_c, ve_c, we_c = bare_stable(chosen)
        if ok_c:
            return chosen, {
                "mode": "free_rest",
                "start_frame": chosen,
                "first_contact_frame": first_contact,
                "grasp_frames_kept": total_grasp,
                "grasp_frames_total": total_grasp,
                "grasp_coverage_pct": 100.0,
                "probe_ok": True,
                "bare_pos_drift_m": round(pd_c, 5),
                "bare_rot_drift_rad": round(rd_c, 5),
                "bare_v_end_m_s": round(ve_c, 5),
                "bare_w_end_rad_s": round(we_c, 5),
            }
        if total_grasp == 0:
            return chosen, {
                "mode": "free_rest",
                "start_frame": chosen,
                "first_contact_frame": first_contact,
                "grasp_frames_kept": 0,
                "grasp_frames_total": 0,
                "grasp_coverage_pct": 100.0,
                "probe_ok": False,
                "bare_pos_drift_m": round(pd_c, 5),
                "bare_rot_drift_rad": round(rd_c, 5),
                "bare_v_end_m_s": round(ve_c, 5),
                "bare_w_end_rad_s": round(we_c, 5),
            }

    # 2. Preloaded grasp_start fallback: keep >= 85% of grasp frames and pass BOTH frozen hold
    #    and Stage B reset-matched velocity-restored rollout!
    act_l = motion["contact_phase"][:, 0] > 0.5
    act_r = motion["contact_phase"][:, 1] > 0.5
    bimanual = act_l & act_r
    obj_speed = np.linalg.norm(motion["object_lin_vel_w"].astype(float), axis=1)
    active_motion = active & (obj_speed > 0.05)
    vadrs = np.array([int(m.joint("robot/" + n).dofadr[0]) for n in names], dtype=int)
    r_vadr = meta["root_vadr"]

    def preloaded_hold_probe(frame: int) -> tuple[bool, float, float]:
        dp = mj.MjData(m)
        dp.qpos[:] = m.qpos0
        dp.qvel[:] = 0.0
        dp.qpos[r_qadr : r_qadr + 3] = motion["root_pos_w"][frame]
        dp.qpos[r_qadr + 3 : r_qadr + 7] = motion["root_quat_w"][frame]
        dp.qpos[qadrs] = motion["joint_pos"][frame]
        _set_cpu_obj_state(m, dp, meta, motion, frame, with_vel=False)
        dp.ctrl[:] = (motion["joint_pos"][frame] + preload[frame])[act_cols]
        mj.mj_forward(m, dp)
        p0 = dp.xpos[obj_body].copy()
        q0 = dp.xquat[obj_body].copy()
        pos_max = rot_max = 0.0
        for _ in range(40):  # 0.2 s immediate reset survival on full free-base V2 plant
            mj.mj_step(m, dp)
            p1 = dp.xpos[obj_body]
            q1 = dp.xquat[obj_body]
            pos_max = max(pos_max, float(np.linalg.norm(p1 - p0)))
            rot_max = max(rot_max, float(2.0 * np.arccos(np.clip(abs(float(np.dot(q0, q1))), 0.0, 1.0))))
        return (pos_max <= 0.04 and rot_max <= 0.25), pos_max, rot_max

    def stage_b_reset_probe(frame: int) -> tuple[bool, float, float]:
        dp = mj.MjData(m)
        dp.qpos[:] = m.qpos0
        dp.qvel[:] = 0.0
        dp.qpos[r_qadr : r_qadr + 3] = motion["root_pos_w"][frame]
        dp.qpos[r_qadr + 3 : r_qadr + 7] = motion["root_quat_w"][frame]
        dp.qpos[qadrs] = motion["joint_pos"][frame]
        _set_cpu_obj_state(m, dp, meta, motion, frame, with_vel=True)
        if "root_lin_vel_w" in motion:
            dp.qvel[r_vadr : r_vadr + 3] = motion["root_lin_vel_w"][frame]
        if "root_ang_vel_w" in motion:
            qr = motion["root_quat_w"][frame].astype(float)
            R_r = Rotation.from_quat([qr[1], qr[2], qr[3], qr[0]]).as_matrix()
            dp.qvel[r_vadr + 3 : r_vadr + 6] = R_r.T @ motion["root_ang_vel_w"][frame].astype(float)
        if "joint_vel" in motion:
            dp.qvel[vadrs] = motion["joint_vel"][frame]
        mj.mj_forward(m, dp)
        pos_max = rot_max = 0.0
        for step in range(40):  # 0.2 s Stage B reset-matched advancing rollout (50Hz targets, 5ms sim)
            ft_cmd = min(T - 1, frame + step // 4)
            ft_ref = min(T - 1, frame + 1 + step // 4)
            dp.ctrl[:] = (motion["joint_pos"][ft_cmd] + preload[ft_cmd])[act_cols]
            mj.mj_step(m, dp)
            pt = motion["object_pos_w"][ft_ref].astype(float)
            qt = motion["object_quat_w"][ft_ref].astype(float)
            p1 = dp.xpos[obj_body]
            q1 = dp.xquat[obj_body]
            pos_max = max(pos_max, float(np.linalg.norm(p1 - pt)))
            rot_max = max(rot_max, float(2.0 * np.arccos(np.clip(abs(float(np.dot(qt, q1))), 0.0, 1.0))))
        return (pos_max <= 0.045 and rot_max <= 0.25), pos_max, rot_max

    cand_lo = first_contact
    cand_hi = min(first_contact + 30, T - 20)
    best_frame = min(first_contact, max(0, T - 20))
    best_score = (999.0, 999.0)
    best_sb = (999.0, 999.0)
    best_ok = False
    if cand_lo <= cand_hi:
        for f in range(cand_lo, cand_hi + 1):
            if not active[f]:
                continue
            ok_f, pd, rd = preloaded_hold_probe(f)
            ok_sb, pd_sb, rd_sb = stage_b_reset_probe(f)
            if ok_f and ok_sb:
                best_frame, best_score, best_sb, best_ok = f, (pd, rd), (pd_sb, rd_sb), True
                break
            cur_cost = max(pd, pd_sb) + 0.2 * max(rd, rd_sb)
            best_cost = max(best_score[0], best_sb[0]) + 0.2 * max(best_score[1], best_sb[1])
            if cur_cost < best_cost:
                best_frame, best_score, best_sb = f, (pd, rd), (pd_sb, rd_sb)

    kept = int(active[best_frame:].sum())
    bi_tot = int(bimanual.sum())
    bi_kept = int(bimanual[best_frame:].sum())
    mov_tot = int(active_motion.sum())
    mov_kept = int(active_motion[best_frame:].sum())
    return best_frame, {
        "mode": "grasp_start",
        "start_frame": best_frame,
        "first_contact_frame": first_contact,
        "grasp_frames_kept": kept,
        "grasp_frames_total": total_grasp,
        "grasp_coverage_pct": round(100.0 * kept / max(total_grasp, 1), 1),
        "bimanual_coverage_pct": round(100.0 * bi_kept / max(bi_tot, 1), 1) if bi_tot > 0 else 100.0,
        "motion_coverage_pct": round(100.0 * mov_kept / max(mov_tot, 1), 1) if mov_tot > 0 else 100.0,
        "probe_ok": best_ok,
        "probe_pos_drift_m": round(best_score[0], 5),
        "probe_rot_drift_rad": round(best_score[1], 5),
        "stage_b_probe_pos_drift_m": round(best_sb[0], 5),
        "stage_b_probe_rot_drift_rad": round(best_sb[1], 5),
    }


CERT_SCHEMA = "joint-v3-reset-cert/v5"


def _file_sha256(path: Path) -> str:
    import hashlib
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def pack_one(args_tuple):
    ep, stage_a_dir, tasks_dir, out_root, skip_existing, strict_gate = args_tuple
    sa_ep = Path(stage_a_dir) / ep
    sa_motion = sa_ep / "reference_50hz" / "motion_50hz.npz"
    sa_task_json = sa_ep / "input_50hz" / "task.json"
    task_json = sa_task_json if sa_task_json.is_file() else (Path(tasks_dir) / ep / "task.json")
    out_dir = Path(out_root) / ep
    clip_path = out_dir / "clip.json"
    motion_path = out_dir / "motion_objwm.npz"

    try:
        sa_sha = _file_sha256(sa_motion)
        task_sha = _file_sha256(task_json)
    except Exception as exc:
        return ep, 0, 0, {"mode": "error", "grasp_frames_kept": 0, "grasp_frames_total": 0}, False, f"{type(exc).__name__}: {exc}"

    if skip_existing and clip_path.is_file() and motion_path.is_file():
        cached_clip = json.loads(clip_path.read_text())
        cert = cached_clip.get("v3_reset_certificate") or {}
        v_end_c = cert.get("bare_v_end_m_s")
        w_end_c = cert.get("bare_w_end_rad_s")
        vel_fields_ok = (
            cert.get("mode") != "free_rest"
            or (
                isinstance(v_end_c, (int, float))
                and not isinstance(v_end_c, bool)
                and np.isfinite(float(v_end_c))
                and isinstance(w_end_c, (int, float))
                and not isinstance(w_end_c, bool)
                and np.isfinite(float(w_end_c))
            )
        )
        digests_ok = (
            cert.get("cert_schema") == CERT_SCHEMA
            and cert.get("stage_a_motion_sha256") == sa_sha
            and cert.get("task_json_sha256") == task_sha
            and vel_fields_ok
        )
        if digests_ok and (not strict_gate or cert.get("admitted") is True):
            with np.load(motion_path, allow_pickle=True) as z:
                T_cached = len(z["joint_pos"])
            return ep, T_cached, int(cached_clip["start_frame"]), cert, True, None

    try:
        return _pack_one_impl(ep, sa_ep, task_json, out_dir, strict_gate, sa_sha, task_sha)
    except Exception as exc:
        if strict_gate:
            return ep, 0, 0, {"mode": "error", "grasp_frames_kept": 0, "grasp_frames_total": 0}, False, f"{type(exc).__name__}: {exc}"
        raise


def project_post_release_ballistic_tail(
    m: mj.MjModel, meta: dict, motion: dict
) -> dict:
    """Re-roll a genuine ballistic post-release tail in Stage B's exact 5 ms CPU plant.

    Stage A integrates post-release drops at 1 ms; when an object falls >= 8 cm into a
    container or onto the floor and bounces/tumbles, 1 ms vs 5 ms impact contacts can
    diverge by > 1 rad even at zero policy error, making the Stage B reference physically
    untrackable. Re-projecting the strictly post-release, non-contact free-fall tail in
    Stage B's exact 5 ms physics guarantees exact 5 ms trackability with zero effect on
    non-dropping placements (where z_drop == 0).
    """
    o_qadr = meta.get("obj_qadr")
    o_vadr = meta.get("obj_vadr")
    if o_qadr is None or o_vadr is None:
        return {"applied": False, "reason": "not_free_rigid"}
    cp = np.asarray(motion["contact_phase"])
    active = (cp[:, 0] > 0.5) | (cp[:, 1] > 0.5)
    T = len(cp)
    if not active.any():
        return {"applied": False, "reason": "no_contact"}
    last_on = int(np.where(active)[0][-1])
    f0 = last_on + 1
    if f0 + 2 > T:
        return {"applied": False, "reason": "no_tail"}

    obj_pos = motion["object_pos_w"].astype(np.float64)
    obj_quat = motion["object_quat_w"].astype(np.float64)
    z_drop = float(obj_pos[f0, 2] - obj_pos[f0:, 2].min())
    if z_drop < 0.08:
        return {"applied": False, "reason": "no_ballistic_drop", "z_drop_m": round(z_drop, 4)}

    d = mj.MjData(m)
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0.0
    # Park robot out of reach so only exact bare-object + static-scene 5 ms physics runs.
    d.qpos[meta["root_qadr"] : meta["root_qadr"] + 3] = [0.0, 0.0, 100.0]
    _set_cpu_obj_state(m, d, meta, motion, f0, with_vel=True)
    mj.mj_forward(m, d)

    n_tail = T - f0
    sim_pos = np.empty((n_tail, 3), dtype=np.float64)
    sim_quat = np.empty((n_tail, 4), dtype=np.float64)
    sim_lin = np.empty((n_tail, 3), dtype=np.float64)
    sim_ang = np.empty((n_tail, 3), dtype=np.float64)
    sim_pos[0] = d.qpos[o_qadr : o_qadr + 3]
    sim_quat[0] = d.qpos[o_qadr + 3 : o_qadr + 7]
    sim_lin[0] = d.qvel[o_vadr : o_vadr + 3]
    q0 = sim_quat[0]
    R0 = Rotation.from_quat([q0[1], q0[2], q0[3], q0[0]]).as_matrix()
    sim_ang[0] = R0 @ d.qvel[o_vadr + 3 : o_vadr + 6]

    max_dp = max_dr = 0.0
    for k in range(1, n_tail):
        f = f0 + k
        for _ in range(4):  # 4 x 5 ms = 20 ms (50 Hz)
            mj.mj_step(m, d)
        p = d.qpos[o_qadr : o_qadr + 3].copy()
        q = d.qpos[o_qadr + 3 : o_qadr + 7].copy()
        q_norm = float(np.linalg.norm(q))
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q)) and q_norm > 1e-6):
            return {"applied": False, "reason": "nonfinite_sim"}
        q /= q_norm
        # Keep quaternion sign continuous with previous frame.
        if float(np.dot(q, sim_quat[k - 1])) < 0.0:
            q = -q
        R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        sim_pos[k] = p
        sim_quat[k] = q
        sim_lin[k] = d.qvel[o_vadr : o_vadr + 3]
        sim_ang[k] = R @ d.qvel[o_vadr + 3 : o_vadr + 6]
        dp = float(np.linalg.norm(p - obj_pos[f]))
        dr = float(2.0 * np.arccos(np.clip(abs(float(np.dot(q, obj_quat[f]))), 0.0, 1.0)))
        max_dp = max(max_dp, dp)
        max_dr = max(max_dr, dr)

    end_dp = float(np.linalg.norm(sim_pos[-1] - obj_pos[-1]))
    if max_dp <= 0.02 and max_dr <= 0.15:
        return {
            "applied": False,
            "reason": "already_matched",
            "z_drop_m": round(z_drop, 4),
            "orig_max_dp_m": round(max_dp, 4),
            "orig_max_dr_rad": round(max_dr, 4),
        }
    if end_dp > 0.30:
        return {
            "applied": False,
            "reason": "landing_diverged",
            "z_drop_m": round(z_drop, 4),
            "orig_max_dp_m": round(max_dp, 4),
            "orig_max_dr_rad": round(max_dr, 4),
            "end_dp_m": round(end_dp, 4),
        }

    motion["object_pos_w"] = motion["object_pos_w"].copy()
    motion["object_quat_w"] = motion["object_quat_w"].copy()
    motion["object_lin_vel_w"] = motion["object_lin_vel_w"].copy()
    motion["object_ang_vel_w"] = motion["object_ang_vel_w"].copy()
    motion["object_pos_w"][f0:] = sim_pos.astype(motion["object_pos_w"].dtype)
    motion["object_quat_w"][f0:] = sim_quat.astype(motion["object_quat_w"].dtype)
    motion["object_lin_vel_w"][f0:] = sim_lin.astype(motion["object_lin_vel_w"].dtype)
    motion["object_ang_vel_w"][f0:] = sim_ang.astype(motion["object_ang_vel_w"].dtype)
    return {
        "applied": True,
        "start_frame": f0,
        "tail_frames": n_tail,
        "z_drop_m": round(z_drop, 4),
        "orig_max_dp_m": round(max_dp, 4),
        "orig_max_dr_rad": round(max_dr, 4),
        "end_dp_m": round(end_dp, 4),
        "end_z_m": round(float(sim_pos[-1, 2]), 4),
    }


def _pack_one_impl(ep: str, sa_ep: Path, task_json: Path, out_dir: Path, strict_gate: bool, sa_sha: str, task_sha: str):
    clip_path = out_dir / "clip.json"
    motion_path = out_dir / "motion_objwm.npz"
    task = json.loads(task_json.read_text())
    obj_name = str(task["object"]["name"])
    prior = resolve_prior(obj_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Run prepare_objwm_clip.py with exact physics priors.
    cmd = [
        sys.executable,
        str(REPO_ROOT / "supermimic" / "src" / "supermimic" / "scripts" / "prepare_objwm_clip.py"),
        "--episode", ep,
        "--family", obj_name,
        "--stage-a", str(sa_ep),
        "--task", str(task_json),
        "--out", str(out_dir),
        "--materials", prior["materials_abs"],
        "--mass-kg", str(prior["object_mass_kg"]),
        "--object-friction", str(prior["object_support_friction"]), "0.02", "0.002",
        "--start-frame", "0",
    ]
    if prior.get("part_mass_fractions"):
        cmd += ["--part-mass-fractions", *[str(x) for x in prior["part_mass_fractions"]]]
    if prior.get("soft_parts"):
        cmd += ["--soft-parts", *[str(x) for x in prior["soft_parts"]]]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

    # 2. Compute universal wrench preload and certify start_frame on actual V2 plant.
    clip = json.loads(clip_path.read_text())
    motion = dict(np.load(motion_path, allow_pickle=True))

    m, meta = build_v2_cpu_model(clip)
    ballistic_info = project_post_release_ballistic_tail(m, meta, motion)
    preload = compute_universal_wrench_preload(
        m, meta, motion, target_grip_force_n=float(prior.get("target_grip_force_n", 12.0))
    )
    motion["preload_offset"] = preload

    start_frame, cert = certify_coverage_start(m, meta, motion, preload)
    cert["post_release_5ms_projection"] = ballistic_info
    T = len(motion["joint_pos"])
    reasons: list[str] = []
    if not cert.get("probe_ok", False):
        reasons.append(f"reset_probe_failed:{cert}")
    if cert.get("grasp_frames_total", 0) > 0 and float(cert.get("grasp_coverage_pct", 0.0)) < 85.0:
        reasons.append(f"grasp_coverage_below_85pct:{cert.get('grasp_coverage_pct')}%")
    if (T - int(start_frame)) < 15:
        reasons.append(f"effective_frames_too_short:{T - int(start_frame)}")
    for arr_k in ("joint_pos", "root_pos_w", "root_quat_w", "object_pos_w", "object_quat_w", "preload_offset"):
        if not np.all(np.isfinite(motion[arr_k])):
            reasons.append(f"nonfinite_{arr_k}")
    # Fast 10-step native CPU finite check from exact certified start_frame
    d_chk = mj.MjData(m)
    names = [str(x) for x in motion["joint_names"]]
    qadrs = np.array([int(m.joint("robot/" + n).qposadr[0]) for n in names], dtype=int)
    act_cols = np.array([names.index(n) for n in meta["act_names"]], dtype=int)
    d_chk.qpos[:] = m.qpos0
    d_chk.qvel[:] = 0.0
    d_chk.qpos[meta["root_qadr"] : meta["root_qadr"] + 3] = motion["root_pos_w"][start_frame]
    d_chk.qpos[meta["root_qadr"] + 3 : meta["root_qadr"] + 7] = motion["root_quat_w"][start_frame]
    d_chk.qpos[qadrs] = motion["joint_pos"][start_frame]
    _set_cpu_obj_state(m, d_chk, meta, motion, start_frame, with_vel=False)
    d_chk.ctrl[:] = (motion["joint_pos"][start_frame] + preload[start_frame])[act_cols]
    mj.mj_forward(m, d_chk)
    for _ in range(10):
        mj.mj_step(m, d_chk)
    if not (np.all(np.isfinite(d_chk.qpos)) and np.all(np.isfinite(d_chk.qvel))):
        reasons.append("cpu_zero_residual_step_nonfinite")

    admitted = len(reasons) == 0
    cert["cert_schema"] = CERT_SCHEMA
    cert["stage_a_motion_sha256"] = sa_sha
    cert["task_json_sha256"] = task_sha
    cert["admitted"] = admitted
    cert["rejection_reasons"] = reasons

    np.savez_compressed(motion_path, **motion)
    clip["start_frame"] = int(start_frame)
    clip["v3_reset_certificate"] = cert
    clip["motion_file"] = str(motion_path)
    init = clip_initial_state(motion, [str(x) for x in motion["joint_names"]], int(start_frame))
    clip.update(init)

    if strict_gate and not admitted:
        # Write failure certificate beside motion, do NOT publish an admitted clip.json
        (out_dir / "rejected_clip.json").write_text(json.dumps(clip, indent=2) + "\n")
        if clip_path.is_file():
            clip_path.unlink()
        return ep, T, int(start_frame), cert, False, "; ".join(reasons)

    clip_path.write_text(json.dumps(clip, indent=2) + "\n")
    return ep, T, int(start_frame), cert, admitted, (None if admitted else "; ".join(reasons))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage-a-dir", default=REPO_ROOT / "runs" / "stage_a_v3_all20", type=Path)
    p.add_argument("--tasks-dir", default=Path(os.environ.get("A3_TASKS_DIR", str(REPO_ROOT / "work" / "tasks_shared"))), type=Path)
    p.add_argument("--out-dir", default=REPO_ROOT / "clips", type=Path)
    p.add_argument("--episodes", nargs="*", default=None, help="Explicit episode list (defaults to all 20 benchmark suites)")
    p.add_argument("--suite-out", type=Path, default=None, help="Optional single suite JSON output path for --episodes")
    p.add_argument("--suite-name", default=None, help="Suite name when writing --suite-out")
    p.add_argument("--skip-existing", action="store_true", help="Reuse already-packed admitted clips")
    p.add_argument("--strict-gate", action="store_true", help="Quarantine clips failing reset probe / 85%% coverage / CPU step check")
    p.add_argument("--quarantine-dir", type=Path, default=None, help="Write quarantined episode JSONs here")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    target_eps = list(dict.fromkeys(args.episodes)) if args.episodes else [ep for eps in SUITES.values() for ep in eps]
    jobs = [(ep, args.stage_a_dir, args.tasks_dir, args.out_dir, args.skip_existing, args.strict_gate) for ep in target_eps]
    with ProcessPoolExecutor(max_workers=min(args.workers, max(1, len(jobs)))) as ex:
        results = list(ex.map(pack_one, jobs))

    admitted_eps: list[str] = []
    if args.quarantine_dir is not None:
        args.quarantine_dir.mkdir(parents=True, exist_ok=True)
    for ep, T, st, cert, ok, reason in results:
        if ok:
            admitted_eps.append(ep)
        elif args.quarantine_dir is not None:
            (args.quarantine_dir / f"{ep}.json").write_text(
                json.dumps({"episode_id": ep, "stage": "bridge_pack", "reason": reason, "certificate": cert}, indent=2) + "\n"
            )

    if args.suite_out is not None:
        args.suite_out.parent.mkdir(parents=True, exist_ok=True)
        sdoc = {
            "schema": "supermimic-objwm-a3-suite/v1",
            "suite": args.suite_name or args.suite_out.stem,
            "clips": [str((args.out_dir / ep / "clip.json").resolve()) for ep in admitted_eps],
        }
        args.suite_out.write_text(json.dumps(sdoc, indent=2) + "\n")
    elif not args.episodes:
        suites_dir = REPO_ROOT / "configs" / "suites"
        suites_dir.mkdir(parents=True, exist_ok=True)
        for sname, eps in SUITES.items():
            sdoc = {
                "schema": "supermimic-objwm-a3-suite/v1",
                "suite": sname,
                "clips": [os.path.relpath(args.out_dir / ep / "clip.json", suites_dir) for ep in eps],
            }
            (suites_dir / f"{sname}.json").write_text(json.dumps(sdoc, indent=2) + "\n")

    print("\n=== JOINT V3 STAGE A -> STAGE B PACKING SUMMARY ===")
    for ep, T, st, cert, ok, reason in results:
        tag = "PASS" if ok else f"FAIL({reason})"
        print(
            f"  {ep:6s} T={T:3d} start={st:3d} eff={T - st:3d} mode={cert['mode']:11s} "
            f"grasp={cert['grasp_frames_kept']:3d}/{cert['grasp_frames_total']:3d} "
            f"({100.0 * cert['grasp_frames_kept'] / max(1, cert['grasp_frames_total']):5.1f}%) [{tag}]"
        )


if __name__ == "__main__":
    main()
