"""Adaptive keyframe selection, multi-seed Viterbi basin optimization, and PCHIP/SO(3) splines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, RotationSpline

from ..hand_model import HandModel
from .config import HandRetargetConfig
from .objective import BimanualCollisionOracle, SingleHandFrameObjective
from .types import HandSequenceEvidence


@dataclass
class KeyframeCandidate:
    """Single converged local-basin solution at a keyframe."""

    x: np.ndarray
    qpos: np.ndarray
    unary_cost: float
    meta: dict[str, Any]
    nfev: int
    success: bool


def select_adaptive_keyframes(
    evidence_pair: dict[str, HandSequenceEvidence],
    config: HandRetargetConfig,
) -> np.ndarray:
    """Select ~`keyframe_ratio * T` keyframes concentrated at high motion curvature & contact switches."""
    left_ev = evidence_pair["left"]
    n_frames = len(left_ev.frames)
    if n_frames <= 3:
        return np.arange(n_frames, dtype=np.int64)

    must_keep: set[int] = {0, n_frames - 1}
    curvature = np.zeros(n_frames, dtype=np.float64)

    for side in ("left", "right"):
        ev = evidence_pair[side]
        w_max = np.max(ev.patch_weights, axis=1)
        w_palm = np.max(ev.patch_weights[:, :2], axis=1)
        clr = ev.phase_clearances_m

        # Capture contact onset/release and palmar engagement switches with +/-2 frame brackets:
        switches = np.flatnonzero(
            (np.abs(np.diff((w_max >= 0.20).astype(int))) > 0)
            | (np.abs(np.diff((w_palm >= 0.25).astype(int))) > 0)
            | (np.abs(np.diff((clr > 1e-6).astype(int))) > 0)
        )
        for idx in switches:
            for offset in (-2, 0, 1, 3):
                cand = int(np.clip(idx + offset, 0, n_frames - 1))
                must_keep.add(cand)

        # Second-order motion energy `||Delta^2 pos||` across wrist and fingertips in object frame:
        wrist = ev.human_joints_obj[:, 0, :]
        tips_mean = ev.human_tips_obj.mean(axis=1)
        if n_frames >= 3:
            acc_w = np.linalg.norm(np.diff(wrist, n=2, axis=0), axis=1)
            acc_t = np.linalg.norm(np.diff(tips_mean, n=2, axis=0), axis=1)
            dw = np.abs(np.diff(w_max))
            curvature[1:-1] += acc_w + 1.2 * acc_t
            curvature[1:] += 0.025 * dw

    target_k = max(len(must_keep), int(round(config.keyframe_ratio * n_frames)))
    # Enforce `min_keyframe_stride` on non-endpoint mandatory frames first:
    ordered_must = [0]
    for f in sorted(must_keep - {0, n_frames - 1}):
        if f - ordered_must[-1] >= config.min_keyframe_stride and (n_frames - 1 - f) >= config.min_keyframe_stride:
            ordered_must.append(f)
    ordered_must.append(n_frames - 1)
    selected = set(ordered_must)

    # Greedily insert highest-curvature frames respecting `min_keyframe_stride`:
    order = np.argsort(-curvature)
    for idx in order:
        if len(selected) >= target_k:
            break
        f = int(idx)
        if all(abs(f - s) >= config.min_keyframe_stride for s in selected):
            selected.add(f)

    # Guarantee gaps never exceed `max_keyframe_stride`:
    sorted_kf = sorted(selected)
    final_kf = [sorted_kf[0]]
    for nxt in sorted_kf[1:]:
        prev = final_kf[-1]
        gap = nxt - prev
        if gap > config.max_keyframe_stride:
            n_sub = int(np.ceil(gap / config.max_keyframe_stride))
            for s in range(1, n_sub):
                final_kf.append(int(round(prev + (nxt - prev) * s / n_sub)))
        final_kf.append(nxt)

    return np.unique(np.asarray(final_kf, dtype=np.int64))


def run_single_trf_with_continuation(
    obj: SingleHandFrameObjective,
    seed: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    *,
    use_temporal_prior: bool,
    temporal_scale: float = 1.0,
    max_nfev: int = 60,
) -> KeyframeCandidate:
    """Solve bounded nonlinear least-squares with collision-scale continuation when needed."""
    cfg = obj.config
    cache: dict[str, Any] = {}
    col_scale = 1.0
    total_nfev = 0

    def evaluate_cached(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if "x" in cache and np.array_equal(cache["x"], x):
            return cache["r"], cache["j"]
        r_v, j_m, meta = obj.evaluate(
            x,
            collision_scale=col_scale,
            use_temporal_prior=use_temporal_prior,
            temporal_scale=temporal_scale,
        )
        cache.update(x=x.copy(), r=r_v, j=j_m, meta=meta)
        return r_v, j_m

    cur_x = np.clip(seed, low + 1e-7, high - 1e-7)
    sol = None
    for idx_s, scale in enumerate(cfg.continuation_collision_scales):
        col_scale = float(scale)
        cache.clear()
        budget = max_nfev if idx_s == 0 else max(18, max_nfev // 2)
        sol = least_squares(
            lambda z: evaluate_cached(z)[0],
            np.clip(cur_x, low + 1e-7, high - 1e-7),
            jac=lambda z: evaluate_cached(z)[1],
            bounds=(low, high),
            max_nfev=budget,
            ftol=1e-5,
            xtol=1e-6,
            gtol=1e-5,
            x_scale="jac",
        )
        total_nfev += int(sol.nfev)
        cur_x = sol.x
        evaluate_cached(cur_x)
        if cache["meta"]["max_depth"] <= 0.0008 and cache["meta"]["finger_order_viol"] <= 0.0008:
            break

    # Evaluate canonical unscaled objective for clean comparable unary cost:
    col_scale = 1.0
    cache.clear()
    r_clean, _ = evaluate_cached(cur_x)
    meta = dict(cache["meta"])
    qpos = obj.hand.data.qpos.copy()
    pen_excess = max(0.0, meta["max_depth"] - 0.001) + max(0.0, meta["finger_order_viol"] - 0.001)
    unary_cost = 0.5 * float(r_clean @ r_clean) + 5.0e4 * (pen_excess**2)
    return KeyframeCandidate(
        x=cur_x.copy(),
        qpos=qpos,
        unary_cost=unary_cost,
        meta=meta,
        nfev=total_nfev,
        success=bool(sol.success) if sol is not None else False,
    )


def _palm_seated_enveloping_seeds(obj: SingleHandFrameObjective) -> list[np.ndarray]:
    """Generate 2 shaft-aligned palm-seated seeds when enveloping wrap evidence is active (`wrap_factor > 0.12`)."""
    if (
        obj.wrap_factor <= 0.12
        or obj.palm_target_center is None
        or obj.palm_target_normal is None
    ):
        return []
    hand = obj.hand
    side_y = -1.0 if hand.side == "left" else 1.0
    y_col = -side_y * obj.palm_target_normal
    y_col = y_col / max(float(np.linalg.norm(y_col)), 1e-8)
    z_hint = obj.wrap_axis if obj.wrap_axis is not None else obj.basis[:, 2]
    z_col = z_hint - float(z_hint @ y_col) * y_col
    z_norm = float(np.linalg.norm(z_col))
    if z_norm > 1e-6:
        z_col = z_col / z_norm
        x_col = np.cross(y_col, z_col)
        rot_goal = np.column_stack([x_col, y_col, z_col])
    else:
        n_rob0 = obj.basis[:, 1] * side_y
        n_goal = -obj.palm_target_normal
        axis = np.cross(n_rob0, n_goal)
        an = float(np.linalg.norm(axis))
        r_align = (
            Rotation.from_rotvec((axis / an) * float(np.arctan2(an, np.clip(n_rob0 @ n_goal, -1.0, 1.0)))).as_matrix()
            if an > 1e-7
            else np.eye(3)
        )
        rot_goal = r_align @ obj.basis

    rvec = Rotation.from_matrix(rot_goal @ obj.basis.T).as_rotvec()
    rvec = np.clip(rvec, obj.low[3:6] + 1e-4, obj.high[3:6] - 1e-4)
    rot_seed = Rotation.from_rotvec(rvec).as_matrix() @ obj.basis
    local_palm_mid = np.array([0.128, side_y * 0.020, 0.0], dtype=np.float64)
    high_excursion = np.abs(hand.high) > np.abs(hand.low)

    out: list[np.ndarray] = []
    for curl_val, opp_val, d_off in ((0.12, 0.74, 0.006), (0.82, 0.84, 0.003)):
        pos_seed = np.clip(
            obj.palm_target_center + d_off * obj.palm_target_normal - rot_seed @ local_palm_mid,
            obj.low[:3] + 1e-5,
            obj.high[:3] - 1e-5,
        )
        fractions = {
            f"{hand.prefix}thumb_roll_joint": opp_val,
            f"{hand.prefix}thumb_abad_joint": opp_val,
            f"{hand.prefix}thumb_mcp_joint": curl_val * 0.82,
        }
        for fn in ("index", "middle", "ring", "pinky"):
            fractions[f"{hand.prefix}{fn}_pip_joint"] = curl_val
        frac_arr = np.array([fractions.get(name, 0.08) for name in hand.active], dtype=np.float64)
        q_act = hand.low + np.where(high_excursion, frac_arr, 1.0 - frac_arr) * (hand.high - hand.low)
        out.append(np.r_[pos_seed, rvec, np.clip(q_act, hand.low + 1e-5, hand.high - 1e-5)])
    return out


def solve_keyframe_basin_candidates(
    obj: SingleHandFrameObjective,
    prev_candidates: list[KeyframeCandidate] | None = None,
) -> list[KeyframeCandidate]:
    """Explore anatomical seed bank + palm-seated wrap basins + propagated basins at a keyframe."""
    cfg = obj.config
    seeds = list(
        obj.anatomy.anatomical_seed_bank(
            obj.origin,
            human_joints_obj=obj.human_joints,
            human_tips_obj=obj.human_tips,
            pos_bound_m=cfg.wrist_pos_bound_m,
            rot_bound_rad=cfg.palm_rot_bound_rad,
        )
    )
    all_cands: list[KeyframeCandidate] = []
    if prev_candidates:
        warm = run_single_trf_with_continuation(
            obj, obj.qpos_to_x(prev_candidates[0].qpos), obj.low, obj.high,
            use_temporal_prior=False, max_nfev=cfg.keyframe_max_nfev,
        )
        # A propagated basin can be accepted only by the current frame's
        # geometry and contact observations. A contact switch automatically
        # reopens the multi-start search when the previous grasp no longer fits.
        active = obj.w12 >= cfg.upstream_hand_gate_thresh
        distances = np.asarray(warm.meta["patch_surf_dists"])[active]
        if (warm.success and warm.meta["max_depth"] <= .0008 and warm.meta["finger_order_viol"] <= .0008
                and np.max(np.abs(distances), initial=0.) <= cfg.surf_contact_sigma_m):
            return [warm]
        all_cands.append(warm)
    seeds.extend(_palm_seated_enveloping_seeds(obj))
    if prev_candidates and len(prev_candidates) > 1:
        seeds.append(obj.qpos_to_x(prev_candidates[1].qpos))
    for seed in seeds:
        all_cands.append(
            run_single_trf_with_continuation(
                obj,
                seed,
                obj.low,
                obj.high,
                use_temporal_prior=False,
                max_nfev=cfg.keyframe_max_nfev,
            )
        )

    # If all seeds still penetrated (`> 1.2 mm`), try 6 +/-3 cm wrist escape translations:
    best_so_far = min(all_cands, key=lambda c: c.unary_cost)
    if best_so_far.meta["max_depth"] > 0.0012:
        for direction in np.vstack([np.eye(3), -np.eye(3)]):
            esc = best_so_far.x.copy()
            esc[:3] = np.clip(obj.origin + 0.032 * direction, obj.low[:3] + 1e-6, obj.high[:3] - 1e-6)
            all_cands.append(
                run_single_trf_with_continuation(
                    obj,
                    esc,
                    obj.low,
                    obj.high,
                    use_temporal_prior=False,
                    max_nfev=cfg.keyframe_max_nfev,
                )
            )

    all_cands.sort(key=lambda c: c.unary_cost)
    distinct: list[KeyframeCandidate] = []
    for cand in all_cands:
        is_dup = any(
            np.linalg.norm(cand.x[:3] - d.x[:3]) < 0.008
            and np.max(np.abs(cand.x[6:] - d.x[6:])) < 0.08
            for d in distinct
        )
        if not is_dup:
            distinct.append(cand)
            if len(distinct) >= cfg.viterbi_top_k:
                break
    return distinct


def select_viterbi_basin_path(
    hand: HandModel,
    keyframe_indices: np.ndarray,
    candidates_per_kf: list[list[KeyframeCandidate]],
    fps: float,
    config: HandRetargetConfig,
) -> list[KeyframeCandidate]:
    """Find globally optimal smooth basin sequence across all keyframes via dynamic programming."""
    n_kf = len(keyframe_indices)
    if n_kf == 0:
        return []
    if n_kf == 1:
        return [candidates_per_kf[0][0]]

    active_qids = hand.qids[[hand.names.index(n) for n in hand.active]]
    dp_costs: list[np.ndarray] = [
        np.array([c.unary_cost for c in candidates_per_kf[0]], dtype=np.float64)
    ]
    backptrs: list[np.ndarray] = []

    for m in range(1, n_kf):
        dt = max((float(keyframe_indices[m] - keyframe_indices[m - 1])) / fps, 1.0 / fps)
        prev_list = candidates_per_kf[m - 1]
        cur_list = candidates_per_kf[m]
        cur_dp = np.full(len(cur_list), np.inf, dtype=np.float64)
        cur_bp = np.zeros(len(cur_list), dtype=np.int64)

        prev_rots = [Rotation.from_quat(p.qpos[3:7], scalar_first=True) for p in prev_list]
        max_step = hand.speed * dt

        for j, c_cur in enumerate(cur_list):
            r_cur = Rotation.from_quat(c_cur.qpos[3:7], scalar_first=True)
            th_cur = c_cur.qpos[active_qids]
            for i, c_prev in enumerate(prev_list):
                dp_pos = float(np.sum((c_cur.qpos[:3] - c_prev.qpos[:3]) ** 2)) / dt
                d_ang = float(np.sum((r_cur * prev_rots[i].inv()).as_rotvec() ** 2)) / dt
                d_th = np.abs(th_cur - c_prev.qpos[active_qids])
                joint_smooth = float(np.sum(d_th**2)) / dt
                vel_excess = float(np.sum(np.maximum(0.0, d_th - 1.15 * max_step) ** 2)) * 400.0
                trans_cost = (
                    config.viterbi_pos_weight * dp_pos
                    + config.viterbi_rot_weight * d_ang
                    + config.viterbi_joint_weight * joint_smooth
                    + vel_excess
                )
                cand_total = dp_costs[m - 1][i] + trans_cost + c_cur.unary_cost
                if cand_total < cur_dp[j]:
                    cur_dp[j] = cand_total
                    cur_bp[j] = i
        dp_costs.append(cur_dp)
        backptrs.append(cur_bp)

    chosen_idx = int(np.argmin(dp_costs[-1]))
    path = [candidates_per_kf[-1][chosen_idx]]
    for m in range(n_kf - 2, -1, -1):
        chosen_idx = int(backptrs[m][chosen_idx])
        path.append(candidates_per_kf[m][chosen_idx])
    path.reverse()
    return path


def solve_bimanual_frame(
    objs: dict[str, SingleHandFrameObjective],
    bimanual_col: BimanualCollisionOracle,
    x_init_pair: dict[str, np.ndarray],
    low_pair: dict[str, np.ndarray],
    high_pair: dict[str, np.ndarray],
    config: HandRetargetConfig,
    *,
    use_temporal_prior: bool,
    temporal_scale: float = 1.0,
    max_nfev: int = 45,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]], int, bool]:
    """Joint 32-DoF Left+Right solve with exact FCL inter-hand collision barriers."""
    n_l = objs["left"].nx
    low_all = np.r_[low_pair["left"], low_pair["right"]]
    high_all = np.r_[high_pair["left"], high_pair["right"]]
    x_cur = np.clip(np.r_[x_init_pair["left"], x_init_pair["right"]], low_all + 1e-7, high_all - 1e-7)

    cache: dict[str, Any] = {}
    col_scale = 1.0
    total_nfev = 0

    def sys_bi(x_both: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if "x" in cache and np.array_equal(cache["x"], x_both):
            return cache["r"], cache["j"]
        x_l, x_r = x_both[:n_l], x_both[n_l:]
        r_l, j_l, m_l = objs["left"].evaluate(
            x_l,
            collision_scale=col_scale,
            use_temporal_prior=use_temporal_prior and (objs["left"].prior_x is not None),
            temporal_scale=temporal_scale,
        )
        r_r, j_r, m_r = objs["right"].evaluate(
            x_r,
            collision_scale=col_scale,
            use_temporal_prior=use_temporal_prior and (objs["right"].prior_x is not None),
            temporal_scale=temporal_scale,
        )
        hh_d, hh_jl, hh_jr = bimanual_col.depths_and_jacobians(
            objs["left"].hand, objs["right"].hand, clearance=config.inter_hand_clearance_m
        )
        act_hh = hh_d > 0.0
        r_hh = col_scale * np.maximum(hh_d, 0.0) / cfg_hh_sigma
        j_hh = col_scale * np.hstack([hh_jl, hh_jr]) * act_hh[:, None] / cfg_hh_sigma

        z_lr = np.zeros((len(r_l), len(x_r)), dtype=np.float64)
        z_rl = np.zeros((len(r_r), n_l), dtype=np.float64)
        r_tot = np.concatenate([r_l, r_r, r_hh])
        j_tot = np.vstack([np.hstack([j_l, z_lr]), np.hstack([z_rl, j_r]), j_hh])
        cache.update(
            x=x_both.copy(),
            r=r_tot,
            j=j_tot,
            mL=m_l,
            mR=m_r,
            hh_viol=float(hh_d.max(initial=0.0)),
        )
        return r_tot, j_tot

    cfg_hh_sigma = config.collision_sigma_m

    def run_cont(seed_both: np.ndarray) -> tuple[np.ndarray, Any, float, float]:
        nonlocal col_scale, total_nfev
        cur = seed_both.copy()
        sol_last = None
        for idx_s, scale in enumerate(config.continuation_collision_scales):
            col_scale = float(scale)
            cache.clear()
            budget = max_nfev if idx_s == 0 else max(18, max_nfev // 2)
            sol_last = least_squares(
                lambda z: sys_bi(z)[0],
                np.clip(cur, low_all + 1e-7, high_all - 1e-7),
                jac=lambda z: sys_bi(z)[1],
                bounds=(low_all, high_all),
                max_nfev=budget,
                ftol=1e-5,
                xtol=1e-6,
                gtol=1e-5,
                x_scale="jac",
            )
            total_nfev += int(sol_last.nfev)
            cur = sol_last.x
            sys_bi(cur)
            if (
                cache["hh_viol"] <= 0.0008
                and cache["mL"]["max_depth"] <= 0.0008
                and cache["mR"]["max_depth"] <= 0.0008
            ):
                break
        return (
            cur,
            sol_last,
            float(cache["hh_viol"]),
            float(max(cache["mL"]["max_depth"], cache["mR"]["max_depth"])),
        )

    x_cur, sol, best_hh, best_md = run_cont(x_cur)

    # Escape deep initial inter-hand overlap by nudging the lighter-contact hand apart:
    if best_hh > config.inter_hand_clearance_m - 0.0008:
        sep = x_init_pair["left"][:3] - x_init_pair["right"][:3]
        sn = float(np.linalg.norm(sep))
        u_sep = sep / sn if sn > 1e-4 else np.array([0.0, 1.0, 0.0])
        w_l = float(np.max(objs["left"].w12))
        w_r = float(np.max(objs["right"].w12))
        for shift in (0.042, -0.042):
            cand = np.r_[x_init_pair["left"], x_init_pair["right"]].copy()
            if w_l <= w_r:
                cand[:3] = np.clip(cand[:3] + shift * u_sep, low_all[:3] + 1e-6, high_all[:3] - 1e-6)
            else:
                cand[n_l : n_l + 3] = np.clip(
                    cand[n_l : n_l + 3] - shift * u_sep,
                    low_all[n_l : n_l + 3] + 1e-6,
                    high_all[n_l : n_l + 3] - 1e-6,
                )
            x_try, sol_try, hh_try, md_try = run_cont(cand)
            if max(hh_try, md_try) < max(best_hh, best_md) - 0.0002:
                x_cur, sol, best_hh, best_md = x_try, sol_try, hh_try, md_try
                if best_hh <= config.inter_hand_clearance_m - 0.0008 and best_md <= 0.0008:
                    break

    col_scale = 1.0
    cache.clear()
    sys_bi(x_cur)

    out_q: dict[str, np.ndarray] = {}
    out_meta: dict[str, dict[str, Any]] = {}
    for side, x_s, m_s in (("left", x_cur[:n_l], cache["mL"]), ("right", x_cur[n_l:], cache["mR"])):
        obj_s = objs[side]
        obj_s.hand.forward(x_s, obj_s.basis)
        out_q[side] = obj_s.hand.data.qpos.copy()
        m_copy = dict(m_s)
        m_copy["palm_rot_norm_rad"] = float(np.linalg.norm(x_s[3:6]))
        m_copy["inter_hand_viol_m"] = float(cache["hh_viol"])
        m_copy["cost"] = float(sol.cost) if sol is not None else 0.0
        out_meta[side] = m_copy

    return out_q, out_meta, total_nfev, bool(sol.success) if sol is not None else False


def interpolate_qpos_spline(
    hand: HandModel,
    keyframe_indices: np.ndarray,
    keyframe_qpos: np.ndarray,
    total_frames: int,
    fps: float,
) -> np.ndarray:
    """Interpolate `(K, 23)` keyframe poses to `(T, 23)` via PCHIP (pos & active joints) + SO(3) spline."""
    if len(keyframe_indices) == 1 or total_frames == 1:
        return np.repeat(keyframe_qpos[:1], total_frames, axis=0)

    t_kf = keyframe_indices.astype(np.float64) / fps
    t_all = np.arange(total_frames, dtype=np.float64) / fps
    active_qids = hand.qids[[hand.names.index(n) for n in hand.active]]

    pos_interp = PchipInterpolator(t_kf, keyframe_qpos[:, :3], axis=0)(t_all)
    rot_kf = Rotation.from_quat(keyframe_qpos[:, 3:7], scalar_first=True)
    quat_interp = RotationSpline(t_kf, rot_kf)(t_all).as_quat(scalar_first=True)

    theta_kf = keyframe_qpos[:, active_qids]
    theta_interp = PchipInterpolator(t_kf, theta_kf, axis=0)(t_all)
    theta_interp = np.clip(theta_interp, hand.low[None, :], hand.high[None, :])

    dense_qpos = np.zeros((total_frames, hand.model.nq), dtype=np.float64)
    dense_qpos[:, :3] = pos_interp
    dense_qpos[:, 3:7] = quat_interp
    dense_qpos[:, hand.qids] = theta_interp @ hand.coupling.T
    return dense_qpos
