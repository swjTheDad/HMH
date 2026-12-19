"""Check a floating wrist observation against the native fingers and the fixed object."""

from __future__ import annotations

import copy

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from human2robot.scene.proximity import nearest_surface

from .spec import SIDES
from .wholebody_retarget.kinematics import _hand_layout


def _set_object_qpos(d, obj_adr, obj_pose, obj_joint_adrs=None, obj_joint_pos=None):
    if obj_adr is not None:
        d.qpos[obj_adr : obj_adr + 7] = obj_pose
    if obj_joint_adrs is not None and len(obj_joint_adrs) > 0 and obj_joint_pos is not None:
        d.qpos[obj_joint_adrs] = obj_joint_pos


def grasp_witnesses(model, index, object_bodies, hands, object_joint_pos=None):
    """Signed surface gap and shortest translation to first contact for each observed wrist."""
    m = copy.copy(model)
    m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    d = mujoco.MjData(m)
    collision = (m.geom_contype | m.geom_conaffinity) != 0
    objects = np.flatnonzero(collision & np.isin(m.geom_bodyid, [m.body(n).id for n in object_bodies]))
    root = m.body("robot/pelvis").id
    adr = int(m.jnt_qposadr[m.body_jntadr[root]])
    object_adr = index.object_qpos_adr
    obj_joint_adrs = index.object_joint_qpos_adrs
    obj = hands["object_qpos"]
    gap = np.zeros((len(obj), 2))
    correction = np.zeros((len(obj), 2, 3))
    for h, s in enumerate(SIDES):
        wrist = m.body(f"robot/{s}_wrist_yaw_link").id
        bodies = {wrist}
        for i in range(wrist + 1, m.nbody):
            if m.body_parentid[i] in bodies:
                bodies.add(i)
        geoms = np.flatnonzero(collision & np.isin(m.geom_bodyid, list(bodies)))
        indices = [int(m.joint("robot/" + n).qposadr[0]) for n in hands[f"{s}_joint_names"]]
        for t in np.flatnonzero(hands[f"{s}_active"]):
            obs = hands[f"{s}_qpos"][t]
            d.qpos[:] = m.qpos0
            _set_object_qpos(
                d, object_adr, obj[t], obj_joint_adrs,
                object_joint_pos[t] if object_joint_pos is not None else None,
            )
            d.qpos[indices] = obs[7:]
            mujoco.mj_kinematics(m, d)
            rot = Rotation.from_quat(obs[3:7], scalar_first=True) * Rotation.from_matrix(d.xmat[wrist].reshape(3, 3)).inv()
            p = obs[:3] + rot.apply(d.xpos[root] - d.xpos[wrist])
            q = (rot * Rotation.from_matrix(d.xmat[root].reshape(3, 3))).as_quat(scalar_first=True)
            d.qpos[adr : adr + 7] = np.r_[p, q]
            mujoco.mj_kinematics(m, d)
            best, _, witness = nearest_surface(m, d, geoms, objects)
            if witness is not None:
                correction[t, h] = witness[3:] - witness[:3]
            gap[t, h] = best
    return gap, correction


def _active_finger_bounds(
    layout, joint_limits: dict | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Active finger range & speed limits guaranteeing every mimic-coupled joint stays feasible."""
    n_act = len(layout.active)
    lo = np.full(n_act, -np.inf)
    hi = np.full(n_act, np.inf)
    vmax = np.full(n_act, np.inf) if joint_limits is not None else None
    for col in range(n_act):
        for row in np.flatnonzero(layout.coupling[:, col]):
            scale = float(layout.coupling[row, col])
            r_lo, r_hi = sorted((float(layout.joint_range[row, 0]) / scale, float(layout.joint_range[row, 1]) / scale))
            lo[col] = max(lo[col], r_lo)
            hi[col] = min(hi[col], r_hi)
            if vmax is not None:
                name = layout.names[row]
                if name in joint_limits and "velocity" in joint_limits[name]:
                    vmax[col] = min(vmax[col], float(joint_limits[name]["velocity"]) / abs(scale))
    return lo, hi, vmax


def _place_hand(
    m, d, root, adr, wrist, indices, obj_adr, obj_pose, p_w, w_rot, q_hand,
    obj_joint_adrs=None, obj_joint_pos=None,
):
    d.qpos[:] = m.qpos0
    _set_object_qpos(d, obj_adr, obj_pose, obj_joint_adrs, obj_joint_pos)
    d.qpos[indices] = q_hand
    mujoco.mj_kinematics(m, d)
    rot = w_rot * Rotation.from_matrix(d.xmat[wrist].reshape(3, 3)).inv()
    p = p_w + rot.apply(d.xpos[root] - d.xpos[wrist])
    q = (rot * Rotation.from_matrix(d.xmat[root].reshape(3, 3))).as_quat(scalar_first=True)
    d.qpos[adr : adr + 7] = np.r_[p, q]
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)


def _hand_object_contacts(m, d, hand_set: set[int], obj_set: set[int], threshold: float):
    """Return list of (hand_geom, obj_geom, dist, pos, hand_push_normal) for all contacts with dist < threshold.

    ``hand_push_normal`` is the unit direction to move the hand geom to INCREASE signed distance.
    """
    mujoco.mj_collision(m, d)
    out = []
    for ci in range(d.ncon):
        c = d.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        if c.dist >= threshold:
            continue
        # MuJoCo contact normal points from geom1 -> geom2: moving geom2 along +normal increases dist,
        # moving geom1 along -normal increases dist.
        n = c.frame[:3].copy()
        if g1 in hand_set and g2 in obj_set:
            out.append((g1, g2, float(c.dist), c.pos.copy(), -n))
        elif g2 in hand_set and g1 in obj_set:
            out.append((g2, g1, float(c.dist), c.pos.copy(), n))
    return out


def project_grasp_surface(
    model,
    index,
    object_bodies,
    wrist_pos: np.ndarray,
    wrist_rot: np.ndarray,
    fingers: dict[str, np.ndarray],
    hand_qpos_adrs: dict[str, np.ndarray],
    object_qpos: np.ndarray,
    holding: np.ndarray,
    replaced: np.ndarray,
    *,
    holding_min_dist: float = -0.0005,
    approach_min_dist: float = 0.003,
    observed_pen_trigger: float = -0.0012,
    max_wrist_shift_m: float = 0.025,
    max_iters: int = 20,
    fps: float = 50.0,
    joint_limits: dict | None = None,
    object_joint_pos: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Project penetrating wrist+finger targets onto (or outside) the native object surface.

    Jointly solves over 3D wrist translation and the coupled active finger DOFs using ALL
    simultaneous MuJoCo native-CCD hand-object contacts so pinching grasps open smoothly without
    ping-ponging, and deeply buried bridged poses escape slabs cleanly. Valid observed frames with
    depth shallower than ``observed_pen_trigger`` are left untouched.
    """
    out_pos = np.array(wrist_pos, dtype=float, copy=True)
    out_fingers = {s: np.array(fingers[s], dtype=float, copy=True) for s in SIDES}
    m = copy.copy(model)
    m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    collision = (m.geom_contype | m.geom_conaffinity) != 0
    objects = np.flatnonzero(collision & np.isin(m.geom_bodyid, [m.body(n).id for n in object_bodies]))
    if not len(objects):
        return out_pos, out_fingers
    obj_set = set(map(int, objects))
    root = m.body("robot/pelvis").id
    adr = int(m.jnt_qposadr[m.body_jntadr[root]])
    object_adr = index.object_qpos_adr
    obj_joint_adrs = index.object_joint_qpos_adrs
    obj_body_id = m.body(object_bodies[0]).id

    # Give hand geoms a small detection margin so near-contacts are visible in multi-contact QP.
    hand_geom_sets = {}
    for s in SIDES:
        wrist = m.body(f"robot/{s}_wrist_yaw_link").id
        bodies = {wrist}
        for i in range(wrist + 1, m.nbody):
            if m.body_parentid[i] in bodies:
                bodies.add(i)
        geoms = np.flatnonzero(collision & np.isin(m.geom_bodyid, list(bodies)))
        m.geom_margin[geoms] = np.maximum(m.geom_margin[geoms], 0.004)
        hand_geom_sets[s] = (wrist, geoms, set(map(int, geoms)))
    m.body_margin[:] = np.maximum(m.body_margin, 0.004)
    d = mujoco.MjData(m)
    jp = np.empty((3, m.nv))

    for h, s in enumerate(SIDES):
        wrist, geoms, hand_set = hand_geom_sets[s]
        indices = np.asarray(hand_qpos_adrs[s], dtype=int)
        has_fingers = len(indices) > 0
        if has_fingers:
            layout = _hand_layout(s)
            jids = [int(m.joint("robot/" + n).id) for n in layout.names]
            dof_adrs = np.asarray(m.jnt_dofadr[jids], dtype=int)
            active_cols = np.asarray([layout.names.index(n) for n in layout.active], dtype=int)
            coupling = layout.coupling
            lo_act, hi_act, vmax_act = _active_finger_bounds(layout, joint_limits)
            n_act = len(active_cols)
        else:
            dof_adrs = np.zeros(0, dtype=int)
            active_cols = np.zeros(0, dtype=int)
            coupling = np.zeros((0, 0), dtype=float)
            lo_act = np.zeros(0, dtype=float)
            hi_act = np.zeros(0, dtype=float)
            vmax_act = None
            n_act = 0

        q_act_orig_all = (
            np.clip(out_fingers[s][:, active_cols], lo_act, hi_act) if has_fingers else np.zeros((len(out_pos), 0))
        )
        q_act_proj_all = q_act_orig_all.copy()
        modified_finger = False

        # Only condition holding frames (never teleport non-holding approach targets).
        cand_frames = np.flatnonzero(holding[:, h])
        for t in cand_frames:
            is_replaced = bool(replaced[t, h])
            is_holding = bool(holding[t, h])
            target_dist = holding_min_dist if is_holding else approach_min_dist
            trigger_dist = target_dist - 1e-4 if is_replaced else observed_pen_trigger
            p_w = out_pos[t, h].copy()
            p_anchor = wrist_pos[t, h].copy()
            w_rot = Rotation.from_matrix(wrist_rot[t, h])
            q_act = np.clip(out_fingers[s][t, active_cols].copy(), lo_act, hi_act) if has_fingers else np.zeros(0)
            q_hand = coupling @ q_act if has_fingers else np.zeros(0)
            oj_t = object_joint_pos[t] if object_joint_pos is not None else None

            _place_hand(m, d, root, adr, wrist, indices, object_adr, object_qpos[t], p_w, w_rot, q_hand, obj_joint_adrs, oj_t)
            contacts = _hand_object_contacts(m, d, hand_set, obj_set, target_dist)
            if not contacts:
                continue
            min_dist = min(c[2] for c in contacts)
            if min_dist >= trigger_dist:
                continue

            def _clamp_wrist(p_cand: np.ndarray) -> np.ndarray:
                if max_wrist_shift_m <= 0.0:
                    return p_cand
                dv = p_cand - p_anchor
                dn = float(np.linalg.norm(dv))
                return p_anchor + dv * (max_wrist_shift_m / dn) if dn > max_wrist_shift_m else p_cand

            # Bounded local escape if buried deeper than 10 mm (never exceeding max_wrist_shift_m).
            if min_dist < -0.010:
                worst_c = min(contacts, key=lambda c: c[2])
                n0 = worst_c[4]
                radial = p_w - d.xpos[obj_body_id]
                rnorm = float(np.linalg.norm(radial))
                dirs = [n0, -n0]
                if rnorm > 1e-6:
                    dirs.append(radial / rnorm)
                dirs.extend(
                    [
                        np.array([1.0, 0.0, 0.0]),
                        np.array([-1.0, 0.0, 0.0]),
                        np.array([0.0, 1.0, 0.0]),
                        np.array([0.0, -1.0, 0.0]),
                        np.array([0.0, 0.0, 1.0]),
                        np.array([0.0, 0.0, -1.0]),
                    ]
                )
                has_prev = t > 0 and bool(holding[t - 1, h] == is_holding)
                p_prev = out_pos[t - 1, h] if has_prev else p_w
                best_p = p_w
                best_key = (False, min_dist, min_dist)
                base_shift = min(target_dist - min_dist, max_wrist_shift_m)
                for shift in (base_shift, min(1.35 * base_shift, max_wrist_shift_m)):
                    if shift <= 0.0:
                        continue
                    for u in dirs:
                        cand_p = _clamp_wrist(p_w + shift * u)
                        _place_hand(m, d, root, adr, wrist, indices, object_adr, object_qpos[t], cand_p, w_rot, q_hand, obj_joint_adrs, oj_t)
                        cc = _hand_object_contacts(m, d, hand_set, obj_set, target_dist + 0.002)
                        md = min((c[2] for c in cc), default=target_dist + 0.002)
                        cleared = md >= target_dist - 0.003
                        cont = float(np.linalg.norm(cand_p - p_prev)) if has_prev else 0.0
                        cost = -(shift + 2.5 * cont)
                        key = (cleared, cost if cleared else md, md)
                        if key > best_key:
                            best_key = key
                            best_p = cand_p
                p_w = best_p

            # Multi-contact 9-DOF damped Gauss-Newton over (wrist_pos (3), active_fingers (6)).
            w_pos_reg = 1.0
            w_fin_reg = 0.04
            w_pen = 2e4
            reg_diag = np.r_[np.full(3, w_pos_reg), np.full(n_act, w_fin_reg)]
            p_orig = out_pos[t, h].copy()
            q_act_orig = np.clip(out_fingers[s][t, active_cols].copy(), lo_act, hi_act) if has_fingers else np.zeros(0)
            for _ in range(max_iters):
                q_hand = coupling @ q_act if has_fingers else np.zeros(0)
                _place_hand(m, d, root, adr, wrist, indices, object_adr, object_qpos[t], p_w, w_rot, q_hand, obj_joint_adrs, oj_t)
                contacts = _hand_object_contacts(m, d, hand_set, obj_set, target_dist)
                if not contacts or min(c[2] for c in contacts) >= target_dist - 2e-4:
                    break
                cur_pen = sum((target_dist - c[2]) ** 2 for c in contacts)
                j_rows = []
                rhs = []
                for g_hand, _, dist, pos, push_n in contacts:
                    if has_fingers:
                        mujoco.mj_jac(m, d, jp, None, pos, int(m.geom_bodyid[g_hand]))
                        j_fin = push_n @ jp[:, dof_adrs] @ coupling
                        j_rows.append(np.r_[push_n, j_fin])
                    else:
                        j_rows.append(push_n)
                    rhs.append(target_dist - dist)
                J = np.asarray(j_rows, dtype=float)
                r = np.asarray(rhs, dtype=float)
                A = w_pen * (J.T @ J) + np.diag(reg_diag)
                b = w_pen * (J.T @ r) - 0.05 * np.r_[w_pos_reg * (p_w - p_orig), w_fin_reg * (q_act - q_act_orig)]
                step = np.linalg.solve(A, b)
                dp = step[:3]
                dq = step[3:]
                dp_norm = float(np.linalg.norm(dp))
                if dp_norm > 0.015:
                    dp = dp * (0.015 / dp_norm)
                if has_fingers:
                    dq = np.clip(dq, -0.15, 0.15)
                accepted = False
                for alpha in (1.0, 0.5, 0.25, 0.1):
                    cand_p = _clamp_wrist(p_w + alpha * dp)
                    cand_q = np.clip(q_act + alpha * dq, lo_act, hi_act) if has_fingers else q_act
                    cand_qh = coupling @ cand_q if has_fingers else np.zeros(0)
                    _place_hand(m, d, root, adr, wrist, indices, object_adr, object_qpos[t], cand_p, w_rot, cand_qh, obj_joint_adrs, oj_t)
                    cc = _hand_object_contacts(m, d, hand_set, obj_set, target_dist)
                    new_pen = sum((target_dist - c[2]) ** 2 for c in cc)
                    if not cc or new_pen < cur_pen * (1.0 - 1e-4):
                        p_w, q_act = cand_p, cand_q
                        accepted = True
                        break
                if not accepted:
                    break

            out_pos[t, h] = p_w
            if has_fingers:
                q_act_proj_all[t] = q_act
                out_fingers[s][t] = coupling @ q_act
                if np.max(np.abs(q_act - q_act_orig_all[t])) > 1e-4:
                    modified_finger = True

        # Keep projected wrist shifts temporally continuous across bridged/projected frames so
        # per-frame slab escapes never introduce multi-centimetre cliffs while leaving clean
        # unreplaced observed frames untouched.
        delta_p = out_pos[:, h] - wrist_pos[:, h]
        if len(delta_p) > 1 and float(np.max(np.abs(delta_p))) > 1e-4:
            cap_p = 0.008  # 8 mm/frame max step change in projection offset (0.4 m/s)
            p_pinned = np.linalg.norm(delta_p, axis=1) > 1e-4
            mutable = replaced[:, h] | p_pinned
            same_phase = (holding[:-1, h] == holding[1:, h]) & mutable[:-1] & mutable[1:]
            if np.any(same_phase):
                for _ in range(16):
                    step_dp = np.diff(delta_p, axis=0)
                    norms = np.linalg.norm(step_dp, axis=1)
                    excess = np.where(same_phase, norms - cap_p, 0.0)
                    if float(np.max(excess)) <= 1e-6:
                        break
                    scale = np.where(excess > 0.0, excess / np.maximum(norms, 1e-12), 0.0)[:, None]
                    corr = step_dp * scale
                    w_left = np.where(
                        p_pinned[:-1, None] & ~p_pinned[1:, None],
                        0.2,
                        np.where(~p_pinned[:-1, None] & p_pinned[1:, None], 0.8, 0.5),
                    )
                    delta_p[:-1] += w_left * corr
                    delta_p[1:] -= (1.0 - w_left) * corr
                out_pos[:, h] = wrist_pos[:, h] + delta_p

        # Propagate finger opening smoothly across neighboring frames so ContactProjection's
        # mechanical velocity limits never pull a cleared frame back into penetration.
        if has_fingers and modified_finger and vmax_act is not None and np.all(np.isfinite(vmax_act)):
            cap = 0.95 * vmax_act / max(fps, 1.0)
            q_smooth = q_act_proj_all.copy()
            pinned = np.abs(q_act_proj_all - q_act_orig_all) > 1e-4
            # Two alternating passes of speed-feasible projection + corridor-bounded 9-DOF polish
            # guarantee every cleared frame stays below target_dist AND strictly velocity-feasible.
            w_pos_reg = 1.0
            w_fin_reg = 0.04
            w_pen = 2e4
            reg_diag = np.r_[np.full(3, w_pos_reg), np.full(n_act, w_fin_reg)]
            for _outer in range(2):
                for t in range(1, len(q_smooth)):
                    if not np.any(pinned[t]):
                        q_smooth[t] = np.clip(q_smooth[t], q_smooth[t - 1] - cap, q_smooth[t - 1] + cap)
                for t in range(len(q_smooth) - 2, -1, -1):
                    if not np.any(pinned[t]):
                        q_smooth[t] = np.clip(q_smooth[t], q_smooth[t + 1] - cap, q_smooth[t + 1] + cap)
                for _ in range(12):
                    dq_step = np.diff(q_smooth, axis=0)
                    excess = np.abs(dq_step) - cap[None, :]
                    if float(np.max(excess)) <= 1e-7:
                        break
                    corr = np.sign(dq_step) * np.maximum(excess, 0.0)
                    w_left = np.where(pinned[:-1] & ~pinned[1:], 0.15, np.where(~pinned[:-1] & pinned[1:], 0.85, 0.5))
                    q_smooth[:-1] = np.clip(q_smooth[:-1] + w_left * corr, lo_act, hi_act)
                    q_smooth[1:] = np.clip(q_smooth[1:] - (1.0 - w_left) * corr, lo_act, hi_act)
                for t in range(1, len(q_smooth)):
                    q_smooth[t] = np.clip(q_smooth[t], q_smooth[t - 1] - cap, q_smooth[t - 1] + cap)
                for t in range(len(q_smooth) - 2, -1, -1):
                    q_smooth[t] = np.clip(q_smooth[t], q_smooth[t + 1] - cap, q_smooth[t + 1] + cap)

                for t in cand_frames:
                    is_holding = bool(holding[t, h])
                    target_dist = holding_min_dist if is_holding else approach_min_dist
                    p_w = out_pos[t, h].copy()
                    w_rot = Rotation.from_matrix(wrist_rot[t, h])
                    q_act = q_smooth[t].copy()
                    lo_t = lo_act.copy()
                    hi_t = hi_act.copy()
                    if _outer == 1:
                        if t > 0:
                            lo_t = np.maximum(lo_t, q_smooth[t - 1] - cap)
                            hi_t = np.minimum(hi_t, q_smooth[t - 1] + cap)
                        if t + 1 < len(q_smooth):
                            lo_t = np.maximum(lo_t, q_smooth[t + 1] - cap)
                            hi_t = np.minimum(hi_t, q_smooth[t + 1] + cap)
                        hi_t = np.maximum(hi_t, lo_t)
                    oj_t2 = object_joint_pos[t] if object_joint_pos is not None else None
                    for _ in range(12):
                        q_hand = coupling @ q_act
                        _place_hand(m, d, root, adr, wrist, indices, object_adr, object_qpos[t], p_w, w_rot, q_hand, obj_joint_adrs, oj_t2)
                        cc = _hand_object_contacts(m, d, hand_set, obj_set, target_dist)
                        if not cc or min(c[2] for c in cc) >= target_dist - 2e-4:
                            break
                        cur_pen = sum((target_dist - c[2]) ** 2 for c in cc)
                        j_rows = []
                        rhs = []
                        for g_hand, _, dist, pos, push_n in cc:
                            mujoco.mj_jac(m, d, jp, None, pos, int(m.geom_bodyid[g_hand]))
                            j_fin = push_n @ jp[:, dof_adrs] @ coupling
                            j_rows.append(np.r_[push_n, j_fin])
                            rhs.append(target_dist - dist)
                        J = np.asarray(j_rows, dtype=float)
                        r = np.asarray(rhs, dtype=float)
                        step = np.linalg.solve(w_pen * (J.T @ J) + np.diag(reg_diag), w_pen * (J.T @ r))
                        dp, dq = step[:3], np.clip(step[3:], -0.15, 0.15)
                        dp_norm = float(np.linalg.norm(dp))
                        if dp_norm > 0.015:
                            dp = dp * (0.015 / dp_norm)
                        moved = False
                        for alpha in (1.0, 0.5, 0.25, 0.1):
                            dv_p = (p_w + alpha * dp) - wrist_pos[t, h]
                            dn_p = float(np.linalg.norm(dv_p))
                            cand_p = (
                                wrist_pos[t, h] + dv_p * (max_wrist_shift_m / dn_p)
                                if max_wrist_shift_m > 0.0 and dn_p > max_wrist_shift_m
                                else (p_w + alpha * dp)
                            )
                            cand_q = np.clip(q_act + alpha * dq, lo_t, hi_t)
                            _place_hand(m, d, root, adr, wrist, indices, object_adr, object_qpos[t], cand_p, w_rot, coupling @ cand_q, obj_joint_adrs, oj_t2)
                            cc2 = _hand_object_contacts(m, d, hand_set, obj_set, target_dist)
                            if not cc2 or sum((target_dist - c[2]) ** 2 for c in cc2) < cur_pen * (1.0 - 1e-4):
                                p_w, q_act = cand_p, cand_q
                                moved = True
                                break
                        if not moved:
                            break
                    out_pos[t, h] = p_w
                    if np.max(np.abs(q_act - q_smooth[t])) > 1e-4:
                        pinned[t] |= np.abs(q_act - q_smooth[t]) > 1e-4
                    q_smooth[t] = q_act
                out_fingers[s] = (q_smooth @ coupling.T).astype(float)

    return out_pos, out_fingers
