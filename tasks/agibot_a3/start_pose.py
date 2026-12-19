"""Measure reset support in the unchanged scene before the first manipulation."""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path

import mujoco
import numpy as np

from human2robot.leadin import LeadInConfig, LeadInSignals, earliest_start
from human2robot.metrics.stage_a import signed_distance_to_hull
from human2robot.scene.proximity import nearby_pairs, nearest_surface

from .spec import SIDES

_FLEXION_SUFFIXES = (
    "thumb_mcp_joint",
    "index_pip_joint",
    "middle_pip_joint",
    "ring_pip_joint",
    "pinky_pip_joint",
)
_GRIP_CLOSURE_RAD = 0.24
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_physics_prior(episode) -> dict:
    """Load the production visual physics prior matching Stage B's materials & mass."""
    priors_path = Path(
        os.environ.get("A3_PHYSICS_PRIORS", str(_REPO_ROOT / "configs" / "visual_physics_priors.json"))
    )
    if not priors_path.is_file():
        return {}
    priors = json.loads(priors_path.read_text()).get("families", {})
    task = getattr(episode, "task", None)
    obj = getattr(task, "object", None)
    obj_name = str(obj.name) if obj is not None else ""
    doc = dict(priors.get(obj_name, priors.get("default", {})))
    mat_rel = doc.get("materials_file")
    if mat_rel:
        mat_path = Path(mat_rel)
        if not mat_path.is_absolute():
            mat_path = (_REPO_ROOT if "A3_PHYSICS_PRIORS" not in os.environ else priors_path.parent) / mat_path
        if mat_path.is_file():
            mat_doc = json.loads(mat_path.read_text())
            doc["sliding_friction"] = mat_doc.get("sliding_friction", {})
            doc["hand_pad_solref"] = mat_doc.get("hand_pad_solref", doc.get("hand_pad_solref"))
            doc["hand_pad_solimp"] = mat_doc.get("hand_pad_solimp", doc.get("hand_pad_solimp"))
    return doc


def _apply_production_materials(m: mujoco.MjModel, episode, prior: dict) -> None:
    """Apply Stage B's exact contact friction, compliant hand pads, and object mass prior."""
    if not prior:
        return
    fric = prior.get("sliding_friction") or {}
    hand_solref = prior.get("hand_pad_solref")
    hand_solimp = prior.get("hand_pad_solimp")
    obj_name = str(episode.task.object.name)
    env_names = tuple(str(e.name) for e in getattr(episode.task, "environment", ()))
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        name = m.geom(g).name or ""
        if name.startswith("robot/"):
            local = name.removeprefix("robot/")
            if re.fullmatch(r"(left|right)_foot[0-9]+_collision", local):
                group = "foot_ground"
            elif local.startswith(("L_", "R_", "left_wrist_yaw_link_", "right_wrist_yaw_link_")):
                group = "hand_object"
            else:
                group = "hard_shell_external"
        elif name == "terrain" or name.startswith("terrain/") or name.startswith(
            tuple(n + "/" for n in (obj_name, *env_names))
        ):
            group = "object_support"
        else:
            continue
        if group in fric:
            m.geom_friction[g, 0] = float(fric[group])
        if group == "hand_object":
            if hand_solref is not None:
                m.geom_condim[g] = max(int(m.geom_condim[g]), 4)
                m.geom_solref[g, :2] = hand_solref
            if hand_solimp is not None:
                m.geom_solimp[g, :5] = hand_solimp
    target_mass = prior.get("object_mass_kg")
    if target_mass is not None and obj_name:
        obj_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{obj_name}/{episode.task.object.body}")
        if obj_bid >= 0 and m.body_mass[obj_bid] > 1e-9:
            scale = float(target_mass) / float(m.body_mass[obj_bid])
            if abs(scale - 1.0) > 1e-4:
                m.body_mass[obj_bid] *= scale
                m.body_inertia[obj_bid] *= scale


def free_settle(episode, pose, *, held=False, active_hands=None):
    """Measure free-object settling with exact Stage B materials and finger actuators."""
    m = copy.copy(episode.model)
    m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    prior = _resolve_physics_prior(episode)
    _apply_production_materials(m, episode, prior)
    world = episode.robot.collision
    if not held:
        m.geom_contype[world.robot_geom] = 0
        m.geom_conaffinity[world.robot_geom] = 0
    d = mujoco.MjData(m)
    d.qpos[:] = pose
    adr = episode.index.object_qpos_adr
    obj_q_set: set[int] = set()
    obj_v_set: set[int] = set()
    if adr is not None:
        obj_q_set.update(range(adr, adr + 7))
        joint = int(np.flatnonzero(m.jnt_qposadr == adr)[0])
        vadr = int(m.jnt_dofadr[joint])
        obj_v_set.update(range(vadr, vadr + 6))
    if episode.index.object_joint_qpos_adrs is not None and len(episode.index.object_joint_qpos_adrs) > 0:
        obj_q_set.update(int(i) for i in episode.index.object_joint_qpos_adrs)
        obj_v_set.update(int(i) for i in episode.index.object_joint_dof_adrs)
    obj_body_id = m.body(f"{episode.task.object.name}/{episode.task.object.body}").id
    mujoco.mj_forward(m, d)
    orig_pos = d.xpos[obj_body_id].copy()
    orig_quat = d.xquat[obj_body_id].copy()

    # When active_hands is passed, configure Stage B's exact 5 ms-stable finger
    # actuators (reflected armature, critical damping, implicitfast, stiff mimic
    # equalities) so fingers squeeze cleanly without vendor-MJCF chatter.
    use_actuated_fingers = bool(held and active_hands is not None and m.nu > 0)
    finger_q = set()
    finger_v = set()
    if use_actuated_fingers:
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        for eq_i in range(m.neq):
            if m.eq_type[eq_i] == mujoco.mjtEq.mjEQ_JOINT:
                j1 = int(m.eq_obj1id[eq_i])
                if j1 >= 0 and m.joint(j1).name.startswith("robot/"):
                    m.eq_solref[eq_i, 0] = 0.012
                    m.eq_solref[eq_i, 1] = 1.0
                    m.eq_solimp[eq_i, :5] = [0.97, 0.995, 0.001, 0.5, 2.0]
        dt = float(m.opt.timestep)
        mass = np.zeros((m.nv, m.nv))
        mujoco.mj_forward(m, d)
        try:
            mujoco.mj_fullM(m, d, mass)
        except TypeError:
            mujoco.mj_fullM(m, mass, d.qM)
        inertia = 1.0 / np.maximum(np.diag(np.linalg.inv(mass)), 1e-12)
        limits = episode.manifest["joint_limits"]
        act_jids = m.actuator_trnid[:, 0]
        ctrl = pose[m.jnt_qposadr[act_jids]].copy()
        for ai, jid in enumerate(act_jids):
            jid_i = int(jid)
            jname = m.joint(jid_i).name.split("/")[-1]
            if jname.startswith(("L_", "R_")):
                effort = float(limits[jname]["effort"])
                kp = effort / 0.15
                dof = int(m.jnt_dofadr[jid_i])
                i_eff = float(inertia[dof])
                arm = max(0.0, kp * dt**2 / 0.8**2 - i_eff)
                kd = 2.0 * float(np.sqrt(kp * (i_eff + arm)))
                m.dof_armature[dof] = arm
                m.actuator_gainprm[ai, 0] = kp
                m.actuator_biasprm[ai, 0] = 0.0
                m.actuator_biasprm[ai, 1] = -kp
                m.actuator_biasprm[ai, 2] = -kd
                m.actuator_forcerange[ai] = [-effort, effort]
                m.actuator_forcelimited[ai] = 1
                if jname.endswith(_FLEXION_SUFFIXES):
                    h = int(jname.startswith("R_"))
                    if active_hands[h]:
                        lo, hi = m.jnt_range[jid_i]
                        sgn = 1.0 if abs(hi) >= abs(lo) else -1.0
                        ctrl[ai] = np.clip(ctrl[ai] + sgn * _GRIP_CLOSURE_RAD, lo, hi)
        for jid in range(m.njnt):
            jname = m.joint(jid).name.split("/")[-1]
            if jname.startswith(("L_", "R_")):
                finger_q.add(int(m.jnt_qposadr[jid]))
                finger_v.add(int(m.jnt_dofadr[jid]))
        mujoco.mj_setConst(m, d)
        d.qpos[:] = pose
        d.ctrl[:] = ctrl
    robot_q = np.array(
        [i for i in range(m.nq) if i not in obj_q_set and i not in finger_q], dtype=int
    )
    robot_v = np.array(
        [i for i in range(m.nv) if i not in obj_v_set and i not in finger_v], dtype=int
    )
    linear = angular = 0.
    support_force = 0.0
    hand_normal = 0.0
    for _ in range(int(np.ceil(.5 / m.opt.timestep))):
        if held:
            d.qpos[robot_q] = pose[robot_q]
            d.qvel[robot_v] = 0.
        mujoco.mj_step(m, d)
        loc_pos = d.xpos[obj_body_id]
        loc_quat = d.xquat[obj_body_id]
        linear = max(linear, float(np.linalg.norm(loc_pos - orig_pos)))
        angular = max(angular, float(2 * np.arccos(np.clip(abs(loc_quat @ orig_quat), 0., 1.))))
    mujoco.mj_forward(m, d)
    hand_force = 0.
    for i, c in enumerate(d.contact):
        a, b = c.geom
        if world.object_geom[a] != world.object_geom[b]:
            other = a if world.object_geom[b] else b
            if world.robot_geom[other] and world.hand_of[other] < 0:
                continue
            wrench = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, wrench)
            sign = 1. if world.object_geom[b] else -1.
            force = sign * (c.frame.reshape(3, 3).T @ wrench[:3])[2]
            support_force += force
            if world.robot_geom[other]:
                hand_force += force
                hand_normal += max(0.0, float(wrench[0]))
    vel6 = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, obj_body_id, vel6, 0)
    spin = float(np.linalg.norm(vel6[:3]))
    speed = float(np.linalg.norm(vel6[3:]))
    # Fixed-base articulated objects (e.g., hinged doors) are gravity-supported by their structural joint.
    support = True if adr is None else (support_force > 0.)
    gravity_ok = bool(support and linear <= .008 and angular <= .05 and speed <= .015 and spin <= .05)
    held_ok = bool(
        held
        and hand_normal > 0.2
        and linear <= .016
        and angular <= .15
        and speed <= .02
        and spin <= .10
    )
    return {
        "gravity_supported": gravity_ok,
        "held_supported": held_ok,
        "position_drift_m": linear,
        "rotation_drift_rad": angular,
        "upward_contact": bool(support),
        "vertical_support_force_n": float(support_force),
        "vertical_hand_force_n": float(hand_force),
        "hand_normal_force_n": float(hand_normal),
        "terminal_speed_m_s": float(speed),
        "terminal_angular_speed_rad_s": float(spin),
    }


def choose_start(episode, poses):
    model, robot, targets = copy.copy(episode.model), episode.robot, episode.targets
    model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    world = robot.collision
    data = mujoco.MjData(model)
    objects = np.flatnonzero(world.object_geom)
    supports = np.flatnonzero(~(world.robot_geom | world.object_geom) & ((model.geom_contype | model.geom_conaffinity) != 0))
    feet = robot.body_ids[list(robot.feet)]
    soles = [np.flatnonzero((model.geom_bodyid == b) & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)) for b in feet]
    hand_ids = [np.flatnonzero(world.hand_of == h) for h in range(2)]
    pelvis, torso = robot.body_ids[[robot.pelvis, robot.torso]]
    active = targets.hand_active
    # Stage 1: preserve the full approach by checking pre-interaction resting support first.
    obj = episode.hands["object_qpos"]
    moved = ((np.linalg.norm(obj[:, :3] - obj[0, :3], axis=1) > .002)
             | (np.abs(obj[:, 3:] @ obj[0, 3:]) < np.cos(np.deg2rad(1.) / 2)))
    interaction = np.flatnonzero(moved)
    n_pre = int(interaction[0] + 1) if interaction.size else len(poses)
    speed = np.linalg.norm(np.gradient(poses[:, robot.root_qadr:robot.root_qadr + 3], axis=0), axis=1) * episode.fps
    gaps, held, sole_gaps, tilts, rolls, margins = [], [], [], [], [], []
    segment = np.empty(6)

    def eval_frame(t):
        data.qpos[:] = poses[t]
        mujoco.mj_fwdPosition(model, data)
        best = np.inf
        for s, o in nearby_pairs(model, data, supports, objects, .10):
            dist = mujoco.mj_geomDistance(model, data, s, o, .10, segment)
            if abs(dist) < 1e-10 or (dist < .10 and (segment[5] - segment[2]) / dist > .5):
                if abs(dist) < abs(best):
                    best = dist
        is_held = any(active[t, h] and nearest_surface(model, data, hand_ids[h], objects, .01)[0] <= .002
                      for h in range(2))
        foot_gap = [data.geom_xpos[ids, 2] - model.geom_size[ids, 0] for ids in soles]
        sg = [float(min(v)) for v in foot_gap]
        floor_pts = [data.geom_xpos[ids[dh <= .003], :2] for ids, dh in zip(soles, foot_gap, strict=True) if np.any(dh <= .003)]
        margin = signed_distance_to_hull(data.subtree_com[pelvis, :2], np.vstack(floor_pts)) if floor_pts else -1.0
        tilt = float(np.arccos(np.clip(data.xmat[torso, 8], -1., 1.)))
        roll = float(np.arctan2(data.xmat[pelvis, 7], np.hypot(data.xmat[pelvis, 6], data.xmat[pelvis, 8])))
        return best, is_held, sg, margin, tilt, roll

    for t in range(n_pre):
        best, is_held, sg, margin, tilt, roll = eval_frame(t)
        gaps.append(best)
        held.append(is_held)
        sole_gaps.append(sg)
        margins.append(margin)
        tilts.append(tilt)
        rolls.append(roll)
    n = len(held)
    gravity = np.zeros(n, dtype=bool)
    probes = {}
    is_articulated_fixed = episode.index.object_qpos_adr is None
    for t in range(n):
        if not held[t] and (is_articulated_fixed or (-LeadInConfig().contact_tolerance_m <= gaps[t] < .010)):
            key = obj[t].round(6).tobytes()
            if key not in probes:
                probes[key] = free_settle(episode, poses[t])
            gravity[t] = probes[key]["gravity_supported"]
            if is_articulated_fixed and gravity[t]:
                gaps[t] = 0.0
    held_arr = np.asarray(held, dtype=bool)
    signals = LeadInSignals(np.array(gaps), held_arr.copy(), np.asarray(sole_gaps), np.array(tilts),
                            np.array(rolls), speed[:n], np.array(margins), gravity)
    selection = earliest_start(signals, LeadInConfig())
    contact_probes = {}
    for t in np.flatnonzero(selection.admissible):
        if not held_arr[t] or gravity[t]:
            break
        probe = free_settle(episode, poses[t], held=True, active_hands=active[t])
        contact_probes[str(t)] = probe
        if probe["gravity_supported"] or probe["held_supported"]:
            break
        signals.object_held[t] = False
    selection = earliest_start(signals, LeadInConfig())
    start_frame = selection.start
    start_mode = "free_rest" if (start_frame is not None and gravity[start_frame]) else ("grasp_start" if start_frame is not None else None)
    examined = n

    # Stage 2: honest grasp_start fallback ONLY when no pre-interaction frame can
    # self-support under gravity (e.g. leaning mop or floating/tilted source object).
    # Scans chronologically across the clip for the earliest balanced grasp where the
    # shared Stage B +0.12 rad grip law physically holds the object under gravity.
    if start_frame is None:
        cfg = LeadInConfig()
        max_grasp_tilt = np.deg2rad(55.0)
        for t in range(n, len(poses)):
            best, is_held, sg, margin, tilt, roll = eval_frame(t)
            gaps.append(best)
            held.append(is_held)
            sole_gaps.append(sg)
            margins.append(margin)
            tilts.append(tilt)
            rolls.append(roll)
        examined = len(poses)
        for max_spd in (0.35, 0.90):
            if start_frame is not None:
                break
            for t in range(len(poses)):
                if not active[t].any() or not held[t] or str(t) in contact_probes:
                    continue
                if (max(abs(v) for v in sole_gaps[t]) > 0.003 or abs(tilts[t]) > max_grasp_tilt
                        or abs(rolls[t]) > cfg.max_pelvis_roll_rad or speed[t] > max_spd or margins[t] < 0.0):
                    continue
                if gaps[t] < -cfg.contact_tolerance_m:
                    continue
                probe = free_settle(episode, poses[t], held=True, active_hands=active[t])
                contact_probes[str(t)] = probe
                if probe["held_supported"] or probe["gravity_supported"]:
                    start_frame = int(t)
                    start_mode = "grasp_start"
                    break

    idx = start_frame if start_frame is not None else 0
    if idx >= len(gaps):
        best, is_held, sg, margin, tilt, roll = eval_frame(idx)
        gap_val, held_val, sg_val, tilt_val, roll_val, margin_val = best, is_held, sg, tilt, roll, margin
    else:
        gap_val, held_val, sg_val, tilt_val, roll_val, margin_val = (
            gaps[idx], held[idx], sole_gaps[idx], tilts[idx], rolls[idx], margins[idx]
        )
    skipped_src = int(max(0, (start_frame or 0) - getattr(episode, "prefix", 0))) if start_frame is not None else None
    return {
        "start_frame": start_frame,
        "start_mode": start_mode,
        "skipped_source_frames": skipped_src,
        "skipped_duration_s": round(skipped_src / episode.fps, 3) if skipped_src is not None else None,
        "examined_frames": examined,
        "free_settle_probes": list(probes.values()),
        "object_support_gap_m": float(gap_val) if np.isfinite(gap_val) else None,
        "kinematic_hand_contact": bool(held_val),
        "hand_fixture_probes": contact_probes,
        "sole_gaps_m": sg_val,
        "torso_tilt_deg": float(np.degrees(tilt_val)),
        "pelvis_roll_deg": float(np.degrees(roll_val)),
        "pelvis_speed_m_s": float(speed[idx]),
        "com_margin_m": float(margin_val),
        "failed_frames_by_reason": {k: int(v.sum()) for k, v in selection.blocked_by.items()},
    }


def prepend_stand(robot, targets):
    """Blend a supported robot stance into the first observation, retaining every source frame."""
    from dataclasses import fields, replace

    from scipy.spatial.transform import Rotation, Slerp

    from human2robot.trajopt.robot import KEYPOINTS, LIMBS

    if targets.frames < 2:
        raise ValueError("At least two source samples are required to measure motion")
    speed = np.linalg.norm(targets.pelvis_pos[1] - targets.pelvis_pos[0]) * targets.fps
    feet0 = targets.foot_pos[0].copy()
    center = feet0[:, :2].mean(0)
    if targets.stance[0].all() and speed <= .15 and np.linalg.norm(targets.pelvis_pos[0, :2] - center) <= .035:
        return targets, 0
    m = robot.model
    stand = targets.qpos[0].copy()
    stand[robot.qadr] = m.qpos0[robot.qadr]
    root = robot.root_qadr
    # Align the initial stand heading with grounded feet when source pelvis/foot yaw diverge
    # (prevents 70-100 deg hip_yaw twist right at frame 0 when the feet stay planted).
    grounded0 = np.flatnonzero(targets.stance[0])
    if grounded0.size:
        fy0 = targets.foot_yaw[0, grounded0]
        foot_mean_yaw = float(np.arctan2(np.mean(np.sin(fy0)), np.mean(np.cos(fy0))))
        delta_yaw = float(np.arctan2(np.sin(targets.pelvis_yaw[0] - foot_mean_yaw), np.cos(targets.pelvis_yaw[0] - foot_mean_yaw)))
        stand_yaw = foot_mean_yaw + float(np.clip(delta_yaw, -np.deg2rad(25.0), np.deg2rad(25.0)))
    else:
        stand_yaw = float(targets.pelvis_yaw[0])
    stand[root:root + 7] = np.r_[np.zeros(3), Rotation.from_euler("z", stand_yaw).as_quat(scalar_first=True)]
    for side in SIDES:
        for joint, angle in (("knee", .35), ("hip_pitch", -.175), ("ankle_pitch", -.175)):
            stand[m.joint(f"robot/{side}_{joint}_joint").qposadr[0]] = angle
        roll_sgn = 1.0 if side == "left" else -1.0
        for joint, angle in (("shoulder_pitch", 0.05), ("shoulder_roll", roll_sgn * 0.14), ("elbow", 0.35)):
            stand[m.joint(f"robot/{side}_{joint}_joint").qposadr[0]] = angle
    sw = robot.sweep(stand[None], jacobians=False, contacts=False)
    actual_feet = sw.pos[0, list(robot.feet)]
    stand[root:root + 2] += center - actual_feet[:, :2].mean(0)
    stand[root + 2] += np.mean(targets.ankle_height - actual_feet[:, 2])
    sw = robot.sweep(stand[None], jacobians=False, contacts=False)
    stand_foot_yaw = np.array([
        float(np.arctan2(sw.rot[0, f_slot, 1, 0], sw.rot[0, f_slot, 0, 0])) for f_slot in robot.feet
    ])
    key = robot.keypoints(stand[None])[0]
    limb = np.array([key[KEYPOINTS.index(b)] - key[KEYPOINTS.index(a)] for a, b in LIMBS])
    limb /= np.linalg.norm(limb, axis=1, keepdims=True)
    n = max(8, int(np.ceil(.8 * targets.fps)))
    phase = np.clip((np.arange(n) / n - .20) / .80, 0., 1.)
    u = phase**3 * (10 - 15 * phase + 6 * phase**2)
    def blend(a, b):
        weight = u.reshape((n,) + (1,) * np.ndim(a))
        return (1 - weight) * a + weight * b

    def blend_yaw(a, b):
        diff = np.arctan2(np.sin(b - a), np.cos(b - a))
        return a + u.reshape((n,) + (1,) * np.ndim(a)) * diff

    start_feet = feet0.copy()
    start_feet[:, 2] = targets.ankle_height
    hp, hr = targets.wrist_pos[0].copy(), targets.wrist_rot[0].copy()
    for h, wrist in enumerate(robot.wrists):
        if not targets.hand_active[0, h]:
            hp[h], hr[h] = sw.pos[0, wrist], sw.rot[0, wrist]
    first = {f.name: np.repeat(getattr(targets, f.name)[:1], n, axis=0) for f in fields(targets)
             if f.name not in {"fps", "ankle_height", "neutral", "inferred_support_intervals"}}
    first["qpos"] = np.repeat(stand[None], n, axis=0)
    first["hand_source"][:] = 0
    first["hand_unreliable"][:] = False
    first["wrist_pos"] = blend(hp, targets.wrist_pos[0])
    first["wrist_rot"] = np.stack([Slerp([0, 1], Rotation.from_matrix([hr[h], targets.wrist_rot[0, h]]))(u).as_matrix()
                                   for h in range(2)], axis=1)
    first["stance"] = np.broadcast_to(targets.stance[0], (n, 2)).copy()
    first["stance"][phase < .50] = True
    first["foot_pos"] = blend(start_feet, feet0)
    first["foot_pos"][:, :, 2] = targets.ankle_height + np.maximum(0, feet0[:, 2] - targets.ankle_height) * np.maximum(2*u[:, None]-1, 0)
    # Planted feet stay aligned with their constant stance yaw; non-stance feet blend from stand FK yaw.
    for f in range(2):
        if not targets.stance[0, f]:
            first["foot_yaw"][:, f] = blend_yaw(stand_foot_yaw[f], targets.foot_yaw[0, f])
    first["foot_clearance"] = np.maximum(first["foot_pos"][:, :, 2] - targets.ankle_height, 0.) * .6
    first["pelvis_pos"] = blend(key[KEYPOINTS.index("pelvis")], targets.pelvis_pos[0])
    first["pelvis_yaw"] = blend_yaw(stand_yaw, targets.pelvis_yaw[0])
    first["torso_yaw"] = blend_yaw(stand_yaw, targets.torso_yaw[0])
    first["limb_dir"] = blend(limb, targets.limb_dir[0])
    first["limb_dir"] /= np.maximum(np.linalg.norm(first["limb_dir"], axis=-1, keepdims=True), 1e-8)
    extended = {k: np.concatenate([v, getattr(targets, k)]) for k, v in first.items()}
    extended["hand_source"][n:] += n
    return replace(targets, **extended), n


def append_settle(robot, targets, object_qpos: np.ndarray, settle_s: float = 0.30):
    """Append a short balanced deceleration tail when the object finishes stationary.

    When the object ends moving (> 0.10 m/s, e.g. walking carry), returns ``(targets, 0)`` so
    we never introduce a discontinuous brick-wall shock on the fixed object trajectory.
    """
    from dataclasses import fields, replace

    if targets.frames < 2 or settle_s <= 0.0:
        return targets, 0
    obj_end_spd = float(np.linalg.norm(object_qpos[-1, :3] - object_qpos[-2, :3]) * targets.fps)
    q_dot = float(np.clip(abs(object_qpos[-1, 3:7] @ object_qpos[-2, 3:7]), 0.0, 1.0))
    obj_end_rot_spd = float(2.0 * np.arccos(q_dot) * targets.fps)
    if obj_end_spd > 0.10 or obj_end_rot_spd > 0.15:
        return targets, 0
    pel_end_spd = float(np.linalg.norm(targets.pelvis_pos[-1, :2] - targets.pelvis_pos[-2, :2]) * targets.fps)
    if not bool(targets.stance[-1].all()) and pel_end_spd > 0.15:
        return targets, 0

    n = max(8, int(round(settle_s * targets.fps)))
    phase = np.linspace(1.0 / n, 1.0, n)
    u = phase**3 * (10.0 - 15.0 * phase + 6.0 * phase**2)
    tail = {
        f.name: np.repeat(getattr(targets, f.name)[-1:], n, axis=0)
        for f in fields(targets)
        if f.name not in {"fps", "ankle_height", "neutral", "inferred_support_intervals"}
    }
    tail["hand_source"][:] = targets.frames - 1
    tail["hand_unreliable"][:] = False

    # Land any foot that ends in swing cleanly onto the floor over the first half of settle.
    feet_end = targets.foot_pos[-1].copy()
    landed_feet = feet_end.copy()
    landed_feet[:, 2] = targets.ankle_height
    stance_tail = np.broadcast_to(targets.stance[-1], (n, 2)).copy()
    for f in range(2):
        if not targets.stance[-1, f]:
            # Land smoothly during the first 50%, then stay planted in double support.
            u_land = np.clip(phase / 0.50, 0.0, 1.0)
            s_land = u_land**3 * (10.0 - 15.0 * u_land + 6.0 * u_land**2)
            tail["foot_pos"][:, f, 2] = (1.0 - s_land) * feet_end[f, 2] + s_land * targets.ankle_height[f]
            tail["foot_clearance"][:, f] = np.maximum(tail["foot_pos"][:, f, 2] - targets.ankle_height[f], 0.0) * 0.5
            stance_tail[phase >= 0.50, f] = True
            # Align landing foot yaw close to pelvis yaw so hip_yaw never twists on touchdown.
            py = float(targets.pelvis_yaw[-1])
            fy = float(targets.foot_yaw[-1, f])
            dy = float(np.arctan2(np.sin(fy - py), np.cos(fy - py)))
            target_fy = py + float(np.clip(dy, -np.deg2rad(25.0), np.deg2rad(25.0)))
            tail["foot_yaw"][:, f] = fy + s_land * np.arctan2(np.sin(target_fy - fy), np.cos(target_fy - fy))
        else:
            tail["foot_clearance"][:, f] = 0.0
    tail["stance"] = stance_tail

    # Center pelvis smoothly over the settled double-support midpoint for positive quasi-static CoM margin.
    mid_xy = landed_feet[:, :2].mean(axis=0)
    pel_end = targets.pelvis_pos[-1].copy()
    pel_goal = pel_end.copy()
    pel_goal[:2] = 0.5 * pel_end[:2] + 0.5 * mid_xy
    tail["pelvis_pos"] = (1.0 - u[:, None]) * pel_end[None, :] + u[:, None] * pel_goal[None, :]

    extended = {k: np.concatenate([getattr(targets, k), v]) for k, v in tail.items()}
    return replace(targets, **extended), n
