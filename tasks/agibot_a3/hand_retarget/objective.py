"""Single-hand (16-DoF) and joint bimanual (32-DoF) nonlinear least-squares objectives."""

from __future__ import annotations

from typing import Any

import fcl
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from human2robot.hands.kinematics import _mano_palm_frame
from tasks.shared_trajectory.collision import ConvexOracle

from ..hand_model import MANO_MCP, MANO_PIP, HandModel, left_rotation_jacobian, skew
from .anatomy import HandPalmarAnatomy, _human_flexion
from .config import (
    DIST_PATCH_SLICE,
    FINGER_NAMES,
    PALM_PATCH_SLICE,
    PROX_PATCH_SLICE,
    HandRetargetConfig,
)
from .types import HandSequenceEvidence


class BimanualCollisionOracle:
    """Exact FCL signed distances and bilateral Jacobians between Left and Right OmniHands."""

    def __init__(self, hands: dict[str, HandModel]) -> None:
        self.hands = hands
        self.geoms: dict[str, list[int]] = {}
        self.oracles: dict[str, ConvexOracle] = {}
        for side, hand in hands.items():
            gs = [int(g) for g in np.flatnonzero(hand.model.geom_contype | hand.model.geom_conaffinity)]
            self.geoms[side] = gs
            self.oracles[side] = ConvexOracle(hand.model, [(g, g) for g in gs])
        self.request = fcl.DistanceRequest(enable_nearest_points=True, enable_signed_distance=True)
        self.pairs = [(gl, gr) for gl in self.geoms["left"] for gr in self.geoms["right"]]
        self.pair_idx = np.array(
            [(i, j) for i in range(len(self.geoms["left"])) for j in range(len(self.geoms["right"]))],
            dtype=int,
        )

    def sync_qpos(self, side: str, qpos: np.ndarray) -> None:
        hand = self.hands[side]
        hand.data.qpos[:7] = qpos[:7]
        hand.data.qpos[hand.qids] = qpos[hand.qids]
        mujoco.mj_kinematics(hand.model, hand.data)
        self.oracles[side].update(hand.data)

    def _aabb(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        hand = self.hands[side]
        gs = self.geoms[side]
        rot = hand.data.geom_xmat[gs].reshape(-1, 3, 3)
        cen = hand.data.geom_xpos[gs] + np.einsum("gij,gj->gi", rot, hand.model.geom_aabb[gs, :3])
        rad = np.einsum("gij,gj->gi", np.abs(rot), hand.model.geom_aabb[gs, 3:])
        return cen, rad

    def max_violation(
        self, q_left: np.ndarray, q_right: np.ndarray, clearance: float
    ) -> tuple[float, float]:
        """Return `(max(0, clearance - dist), max_penetration)` across all L/R geom pairs."""
        self.sync_qpos("left", q_left)
        self.sync_qpos("right", q_right)
        c_l, r_l = self._aabb("left")
        c_r, r_r = self._aabb("right")
        ia, ib = self.pair_idx[:, 0], self.pair_idx[:, 1]
        near = np.all(np.abs(c_l[ia] - c_r[ib]) <= r_l[ia] + r_r[ib] + clearance, axis=1)
        worst_viol = 0.0
        worst_pen = 0.0
        for idx in np.flatnonzero(near):
            gl, gr = self.pairs[int(idx)]
            res = fcl.DistanceResult()
            dist = float(
                fcl.distance(
                    self.oracles["left"].objects[gl],
                    self.oracles["right"].objects[gr],
                    self.request,
                    res,
                )
            )
            worst_viol = max(worst_viol, float(clearance - dist))
            worst_pen = max(worst_pen, float(-dist))
        return worst_viol, worst_pen

    def depths_and_jacobians(
        self, left_hand: HandModel, right_hand: HandModel, clearance: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate violation depths and analytical Jacobians `(depth, jac_l, jac_r)`."""
        self.oracles["left"].update(left_hand.data)
        self.oracles["right"].update(right_hand.data)
        c_l, r_l = self._aabb("left")
        c_r, r_r = self._aabb("right")
        ia, ib = self.pair_idx[:, 0], self.pair_idx[:, 1]
        near = np.all(np.abs(c_l[ia] - c_r[ib]) <= r_l[ia] + r_r[ib] + clearance, axis=1)

        n_pairs = len(self.pairs)
        depth = np.zeros(n_pairs, dtype=np.float64)
        jac_l = np.zeros((n_pairs, left_hand.mapping.shape[1]), dtype=np.float64)
        jac_r = np.zeros((n_pairs, right_hand.mapping.shape[1]), dtype=np.float64)
        jp_l = np.zeros((3, left_hand.model.nv), dtype=np.float64)
        jp_r = np.zeros((3, right_hand.model.nv), dtype=np.float64)

        for idx in np.flatnonzero(near):
            row = int(idx)
            gl, gr = self.pairs[row]
            res = fcl.DistanceResult()
            dist = float(
                fcl.distance(
                    self.oracles["left"].objects[gl],
                    self.oracles["right"].objects[gr],
                    self.request,
                    res,
                )
            )
            if dist >= clearance:
                continue
            depth[row] = clearance - dist
            pts = np.asarray(res.nearest_points, dtype=np.float64)
            direction = pts[0] - pts[1]
            norm = float(np.linalg.norm(direction))
            if norm > 1e-10:
                normal = (1.0 if dist >= 0.0 else -1.0) * direction / norm
                p_l, p_r = pts[0], pts[1]
            else:
                p_l = left_hand.data.geom_xpos[gl]
                p_r = right_hand.data.geom_xpos[gr]
                sep = p_l - p_r
                sn = float(np.linalg.norm(sep))
                normal = sep / sn if sn > 1e-8 else np.array([0.0, 1.0, 0.0])
            jp_l.fill(0.0)
            jp_r.fill(0.0)
            mujoco.mj_jac(left_hand.model, left_hand.data, jp_l, None, p_l, int(left_hand.model.geom_bodyid[gl]))
            mujoco.mj_jac(right_hand.model, right_hand.data, jp_r, None, p_r, int(right_hand.model.geom_bodyid[gr]))
            jac_l[row] = -normal @ jp_l @ left_hand.mapping
            jac_r[row] = normal @ jp_r @ right_hand.mapping
        return depth, jac_l, jac_r


def _unit_vector_residual_and_jac(
    vec: np.ndarray, jac_vec: np.ndarray, target_dir: np.ndarray, sigma: float
) -> tuple[np.ndarray, np.ndarray]:
    """Residual `(v/||v|| - target_dir) / sigma` and exact Jacobian wrt `x`."""
    lengths = np.maximum(np.linalg.norm(vec, axis=1), 1e-8)
    dirs = vec / lengths[:, None]
    proj = np.eye(3)[None, :, :] - dirs[:, :, None] * dirs[:, None, :]
    d_dirs = np.einsum("nij,njk->nik", proj, jac_vec) / lengths[:, None, None]
    return ((dirs - target_dir) / sigma).ravel(), (d_dirs / sigma).reshape(-1, jac_vec.shape[-1])


class SingleHandFrameObjective:
    """16-DoF contact-topology + synergy-vector + FCL barrier objective for one hand at frame `t`."""

    def __init__(
        self,
        hand: HandModel,
        anatomy: HandPalmarAnatomy,
        oracle: Any,
        evidence: HandSequenceEvidence,
        frame_idx: int,
        config: HandRetargetConfig,
        ref_qpos: np.ndarray | None = None,
    ) -> None:
        self.hand = hand
        self.anatomy = anatomy
        self.oracle = oracle
        self.config = config
        self.frame_idx = int(frame_idx)

        joints = evidence.human_joints_obj[frame_idx]
        self.human_joints = joints
        self.human_tips = evidence.human_tips_obj[frame_idx]
        self.upstream_anchors = evidence.upstream_tip_anchors_obj[frame_idx]
        self.upstream_weights = evidence.upstream_tip_weights[frame_idx]
        self.w12 = np.clip(evidence.patch_weights[frame_idx], 0.0, 1.0)
        self.targets12 = evidence.patch_targets_obj[frame_idx]
        self.normals12 = evidence.patch_normals_obj[frame_idx]
        self.clearance = float(evidence.phase_clearances_m[frame_idx])

        palm = _mano_palm_frame(joints, hand.side == "left")
        self.basis = palm[:3, :3] @ hand.palm_local[:3, :3].T
        self.origin = joints[np.array(MANO_MCP)[1:]].mean(axis=0) - self.basis @ hand.mcp_center

        self.active_qids = hand.qids[[hand.names.index(n) for n in hand.active]]
        self.nx = 6 + len(hand.active)
        self.low = np.r_[
            self.origin - config.wrist_pos_bound_m,
            np.full(3, -config.palm_rot_bound_rad),
            hand.low,
        ]
        self.high = np.r_[
            self.origin + config.wrist_pos_bound_m,
            np.full(3, config.palm_rot_bound_rad),
            hand.high,
        ]

        # Precompute proportion-invariant human finger bone directions & thumb opposition vectors:
        self.target_bone_dirs: list[np.ndarray] = []
        for seg_a, seg_b in (
            (joints[list(MANO_MCP)], joints[list(MANO_PIP)]),
            (joints[list(MANO_PIP)], self.human_tips),
        ):
            v = seg_b - seg_a
            self.target_bone_dirs.append(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8))

        opp_v = self.human_tips[1:] - self.human_tips[0:1]
        self.target_opp_dirs = opp_v / np.maximum(np.linalg.norm(opp_v, axis=1, keepdims=True), 1e-8)

        # Precompute 4-finger (`index..pinky`) normalized flexion targets & active indices:
        human_curls, _ = _human_flexion(joints, self.human_tips)
        self.human_finger_curls = human_curls[1:]  # (4,) in [0, 1]
        self.finger_pip_cols = np.array(
            [6 + hand.active.index(f"{hand.prefix}{fn}_pip_joint") for fn in FINGER_NAMES[1:]],
            dtype=int,
        )
        self.finger_pip_low = hand.low[[c - 6 for c in self.finger_pip_cols]]
        self.finger_pip_span = np.maximum(
            hand.high[[c - 6 for c in self.finger_pip_cols]] - self.finger_pip_low, 1e-6
        )

        # Thumb opposition joints (`thumb_roll`, `thumb_abad`) with left/right sign symmetry:
        t_idx = [hand.active.index(f"{hand.prefix}thumb_roll_joint"), hand.active.index(f"{hand.prefix}thumb_abad_joint")]
        self.thumb_opp_cols = np.array([6 + k for k in t_idx], dtype=int)
        t_low, t_high = hand.low[t_idx], hand.high[t_idx]
        t_high_exc = np.abs(t_high) > np.abs(t_low)
        t_frac = np.array([0.74, 0.76], dtype=np.float64)
        self.thumb_opp_targets = t_low + np.where(t_high_exc, t_frac, 1.0 - t_frac) * (t_high - t_low)
        self.thumb_opp_span = np.maximum(t_high - t_low, 1e-6)

        # Universal geometric enveloping-wrap & shaft-axis detector (opposing palm vs finger normals):
        w_palm = self.w12[PALM_PATCH_SLICE]
        w_palm_max = float(np.max(w_palm))
        self.wrap_factor = 0.0
        self.axis_strength = 0.0
        self.wrap_axis: np.ndarray | None = None
        self.palm_target_center: np.ndarray | None = None
        self.palm_target_normal: np.ndarray | None = None
        if self.clearance <= 1e-6 and w_palm_max > 0.20:
            w_p_sum = float(np.sum(w_palm))
            p_center = (w_palm[:, None] * self.targets12[PALM_PATCH_SLICE]).sum(axis=0) / max(w_p_sum, 1e-8)
            p_norm_raw = (w_palm[:, None] * self.normals12[PALM_PATCH_SLICE]).sum(axis=0)
            p_norm_len = float(np.linalg.norm(p_norm_raw))
            if p_norm_len > 1e-8:
                p_norm = p_norm_raw / p_norm_len
                self.palm_target_center = p_center
                self.palm_target_normal = p_norm
                active_f = self.w12[2:] > 0.15
                if np.any(active_f):
                    dots = self.normals12[2:][active_f] @ p_norm
                    opp_score = float(np.clip((-float(np.min(dots)) - 0.12) / 0.55, 0.0, 1.0))
                    w_dist_opp = float(np.clip(np.max(self.w12[DIST_PATCH_SLICE]) / 0.40, 0.0, 1.0))
                    self.wrap_factor = float(np.clip(w_palm_max * opp_score * w_dist_opp, 0.0, 1.0))
                if self.wrap_factor > 0.10:
                    w_act = self.w12 > 0.12
                    if int(np.sum(w_act)) >= 3:
                        n_mat = np.sqrt(self.w12[w_act])[:, None] * self.normals12[w_act]
                        _, s_vals, vt = np.linalg.svd(n_mat, full_matrices=False)
                        ax = vt[-1].copy()
                        # Project orthogonal to palm target normal for clean orthonormal frame:
                        ax_proj = ax - float(ax @ p_norm) * p_norm
                        ax_len = float(np.linalg.norm(ax_proj))
                        if ax_len > 1e-6:
                            ax = ax_proj / ax_len
                        if float(ax @ self.basis[:, 2]) < 0.0:
                            ax = -ax
                        self.wrap_axis = ax
                        aniso = 1.0 - float(s_vals[-1]) / max(float(s_vals[0]), 1e-6)
                        self.axis_strength = float(
                            self.wrap_factor * np.clip((aniso - 0.35) / 0.45, 0.0, 1.0)
                        )

        # Universal compact-feature precision-pinch detector (opposed thumb + fingers on a feature
        # physically narrower than the rigid 82 mm A3 palm width, OR palm-free opposing precision pinch):
        self.pinch_factor = 0.0
        self.pinch_finger_weights = np.zeros(4, dtype=np.float64)
        self.pinch_feature_center: np.ndarray | None = None
        self.pinch_thumb_normal: np.ndarray | None = None
        if self.clearance <= 1e-6:
            w_th = float(max(self.w12[2], self.w12[7]))
            th_idx = 7 if self.w12[7] >= self.w12[2] else 2
            w_f_dist = self.w12[8:12]
            w_f_max = float(np.max(w_f_dist))
            act_all = self.w12 > 0.15
            anchor_span_m = 1.0
            if int(np.sum(act_all)) >= 2:
                pts_act = self.targets12[act_all]
                dmat = np.linalg.norm(pts_act[:, None, :] - pts_act[None, :, :], axis=-1)
                anchor_span_m = float(dmat.max())
            # Features with max contact span <= 47..62 mm are narrower than the 82 mm rigid robot palm:
            compact_feature = float(np.clip((0.062 - anchor_span_m) / 0.015, 0.0, 1.0))
            if w_th > 0.20 and w_f_max > 0.20:
                act_f = w_f_dist > 0.15
                if np.any(act_f):
                    n_th = self.normals12[th_idx]
                    f_dots = self.normals12[8:12][act_f] @ n_th
                    opp_p = float(np.clip((-float(np.min(f_dots)) - 0.15) / 0.55, 0.0, 1.0))
                    # Suppress full-palm shaft wrap when the grasped feature itself is compact (< 72 mm):
                    if compact_feature > 0.0:
                        self.wrap_factor *= 1.0 - compact_feature
                        self.axis_strength *= 1.0 - compact_feature
                    pinch_evidence = max(
                        compact_feature,
                        opp_p * (1.0 - self.wrap_factor) if w_palm_max <= 0.25 else 0.0,
                    )
                    strength = min(1.0, min(w_th, w_f_max) / 0.35)
                    self.pinch_factor = float(np.clip(strength * pinch_evidence, 0.0, 1.0))
                    if self.pinch_factor > 1e-3:
                        # Focus antipodal tripod closure on the primary opposing fingers (index + middle)
                        # so both seat squarely at the same height as the thumb (not floating above the cap):
                        f_w = np.array([max(float(w_f_dist[0]), 0.50), max(float(w_f_dist[1]), 0.50), 0.15 * float(w_f_dist[2]), 0.0], dtype=np.float64)
                        self.pinch_finger_weights = f_w / max(float(f_w.sum()), 1e-8)
                        # Feature center = weighted centroid of all active anchors on the compact feature
                        # (nudged 4 mm inward along mean negative surface normal to sit inside the neck/cap axis):
                        w_act = np.where(act_all, self.w12, 0.0)
                        ctr = (w_act[:, None] * self.targets12).sum(axis=0) / max(float(w_act.sum()), 1e-8)
                        n_mean = (w_act[:, None] * self.normals12).sum(axis=0)
                        n_len = float(np.linalg.norm(n_mean))
                        if n_len > 1e-4:
                            ctr = ctr - (0.008 * min(1.0, n_len / max(float(w_act.sum()), 1e-8))) * (n_mean / n_len)
                        self.pinch_feature_center = ctr
                        self.pinch_thumb_normal = n_th

        # Widen palm orientation & wrist translation bounds during wraps & compact precision pinches:
        wf = self.wrap_factor
        pf = self.pinch_factor
        grasp_adapt = max(wf, pf)
        if grasp_adapt > 1e-3:
            rot_lim = config.palm_rot_bound_rad + 0.34 * wf + 0.65 * pf
            self.low[3:6] = -rot_lim
            self.high[3:6] = rot_lim
        if pf > 1e-3:
            pos_lim = config.wrist_pos_bound_m + 0.04 * pf
            self.low[:3] = self.origin - pos_lim
            self.high[:3] = self.origin + pos_lim

        # Effective contact weights: attenuate palm-box seating on compact features (< 72 mm) so the
        # rigid 82 mm palm doesn't collide with or shove away small caps/necks/knobs:
        self.w12_eff = self.w12.copy()
        if pf > 1e-3:
            self.w12_eff[PALM_PATCH_SLICE] *= 1.0 - 0.95 * pf
            self.w12_eff[PROX_PATCH_SLICE] *= 1.0 - 0.80 * pf
            # Ensure thumb + index + middle distal pads actively engage in tripod precision pinch:
            self.w12_eff[7] = max(float(self.w12_eff[7]), 0.85 * pf)
            self.w12_eff[8] = max(float(self.w12_eff[8]), 0.85 * pf)
            self.w12_eff[9] = max(float(self.w12_eff[9]), 0.70 * pf)

        # Per-patch regional & surface sigmas (allowing robot fingers to seat cleanly on compact features):
        tip_sigma = config.tip_pinch_sigma_m + (config.tip_wrap_sigma_m - config.tip_pinch_sigma_m) * w_palm_max
        self.patch_anchor_sigmas = np.empty(12, dtype=np.float64)
        self.patch_anchor_sigmas[PALM_PATCH_SLICE] = config.palm_anchor_sigma_m * (1.0 - 0.35 * wf)
        self.patch_anchor_sigmas[PROX_PATCH_SLICE] = config.prox_anchor_sigma_m * (1.0 + 2.00 * wf)
        self.patch_anchor_sigmas[DIST_PATCH_SLICE] = tip_sigma * (1.0 + 2.60 * wf + 2.40 * pf)
        self.surf_sigmas = np.full(12, config.surf_contact_sigma_m, dtype=np.float64)
        self.surf_sigmas[PALM_PATCH_SLICE] *= 1.0 - 0.55 * wf
        self.surf_sigmas[2:] *= 1.0 - 0.45 * wf
        self.surf_sigmas[DIST_PATCH_SLICE] *= 1.0 - 0.45 * pf
        self.min_opp_cos = np.array([p.min_opp_cos for p in anatomy.contact_pads], dtype=np.float64)
        if wf > 1e-3:
            self.min_opp_cos[2] = max(self.min_opp_cos[2], 0.10 * wf)
            self.min_opp_cos[7] = max(self.min_opp_cos[7], 0.15 * wf)
        if pf > 1e-3:
            self.min_opp_cos[7] = max(self.min_opp_cos[7], 0.30 * pf)
            self.min_opp_cos[8:12] = np.maximum(self.min_opp_cos[8:12], 0.30 * pf)

        self.prior_x: np.ndarray | None = None
        self.rot_prev: np.ndarray | None = None
        if ref_qpos is not None:
            self.set_reference_qpos(ref_qpos)

    def set_reference_qpos(self, ref_qpos: np.ndarray | None) -> None:
        if ref_qpos is None:
            self.prior_x = None
            self.rot_prev = None
            return
        self.rot_prev = Rotation.from_quat(ref_qpos[3:7], scalar_first=True).as_matrix()
        theta_ref = ref_qpos[self.active_qids]
        self.prior_x = np.r_[
            ref_qpos[:3],
            Rotation.from_matrix(self.rot_prev @ self.basis.T).as_rotvec(),
            theta_ref,
        ]

    def qpos_to_x(self, qpos: np.ndarray) -> np.ndarray:
        rot = Rotation.from_quat(qpos[3:7], scalar_first=True).as_matrix()
        return np.r_[
            qpos[:3],
            Rotation.from_matrix(rot @ self.basis.T).as_rotvec(),
            qpos[self.active_qids],
        ]

    def evaluate(
        self,
        x: np.ndarray,
        *,
        collision_scale: float = 1.0,
        use_temporal_prior: bool = True,
        temporal_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        cfg = self.config
        self.hand.forward(x, self.basis)

        pad_pos, pad_jac, pad_norm, pad_norm_jac = self.anatomy.pads_kinematics()
        cpad_pos, cpad_jac, cpad_norm, cpad_norm_jac = self.anatomy.contact_pads_kinematics()
        tips = pad_pos[DIST_PATCH_SLICE]
        tips_jac = pad_jac[DIST_PATCH_SLICE]
        mcps, mcps_jac = self.hand.points(self.hand.mcps)
        pips, pips_jac = self.hand.points(self.hand.pips)

        residuals: list[np.ndarray] = []
        rows: list[np.ndarray] = []

        # 1. 12-Patch Palmar Contact Topology (Physical Collision Surface Seating + Region + Palmar Normal):
        wf = self.wrap_factor
        pf = self.pinch_factor
        surf_dists = np.zeros(12, dtype=np.float64)
        if self.clearance <= 1e-6 and np.any(self.w12_eff > 1e-3):
            d_surf, _, n_surf = self.oracle.query_points(cpad_pos)
            surf_dists = d_surf
            sqrt_w = np.sqrt(self.w12_eff)

            # Gate direct surface seating by hemisphere agreement with human contact normal,
            # while allowing robot fingers in enveloping wraps (`wf > 0`) or compact precision
            # pinches (`pf > 0`) to seat cleanly onto opposing sides of narrow object features:
            cos_hemi = np.einsum("ni,ni->n", n_surf, self.normals12)
            hemi_gate = np.clip((cos_hemi + 0.15) / 0.55, 0.0, 1.0)
            if wf > 1e-3 and self.palm_target_normal is not None:
                opp_palm_gate = np.clip((0.40 - (n_surf @ self.palm_target_normal)) / 0.65, 0.0, 1.0)
                hemi_gate[2:] = np.maximum(hemi_gate[2:], np.maximum(wf * opp_palm_gate[2:], 0.45 * wf))
            if pf > 1e-3:
                # On compact features, allow thumb & active fingers to seat on whichever opposing side
                # wall achieves antipodal force closure (not locked to a noisy top-lid human normal):
                hemi_gate[7:10] = np.maximum(hemi_gate[7:10], pf)
                hemi_gate[10:12] = np.maximum(hemi_gate[10:12], 0.50 * pf)
            w_surf = sqrt_w * hemi_gate / self.surf_sigmas
            residuals.append(w_surf * d_surf)
            rows.append(w_surf[:, None] * np.einsum("ni,nij->nj", n_surf, cpad_jac))

            # Scale-aware 3D regional anchor on the object surface:
            w_reg = (sqrt_w / self.patch_anchor_sigmas)[:, None]
            residuals.append((w_reg * (cpad_pos - self.targets12)).ravel())
            rows.append((w_reg[:, :, None] * cpad_jac).reshape(-1, self.nx))

            # One-sided palmar inward normal opposition (`cpad_norm · eff_normals <= -min_opp_cos`),
            # blending toward the local surface normal `n_surf` during wraps & compact pinches:
            blend_n = max(wf, 0.90 * pf)
            if blend_n > 1e-3:
                eff_raw = (1.0 - blend_n) * self.normals12 + blend_n * n_surf
                eff_normals = eff_raw / np.maximum(np.linalg.norm(eff_raw, axis=1, keepdims=True), 1e-8)
            else:
                eff_normals = self.normals12
            opp_val = np.einsum("ni,ni->n", cpad_norm, eff_normals) + self.min_opp_cos
            opp_act = (self.w12_eff > 1e-3) & (opp_val > 0.0)
            w_opp = sqrt_w / cfg.palmar_normal_sigma
            residuals.append(w_opp * np.maximum(opp_val, 0.0))
            rows.append(
                (w_opp * opp_act)[:, None] * np.einsum("ni,nij->nj", eff_normals, cpad_norm_jac)
            )

            # Universal Nguyen (1988) 3D antipodal force-closure & feature-centering residual
            # for compact precision pinches (`pf > 0.10`):
            #   1. Midpoint `0.5 * (p_th + p_f)` tracks the grasped compact feature center (`sigma = 8 mm`).
            #   2. Pinch chord `u = (p_f - p_th) / ||p_f - p_th||` passes straight INTO both contact
            #      friction cones: `u · n_surf[thumb] <= -0.82` AND `u · n_surf[fingers] >= +0.82`,
            #      automatically placing thumb and opposing fingers diametrically opposite (150-180 deg)
            #      at the same height on vertical/underhang walls instead of open-arc or sloping surfaces.
            if pf > 0.10 and self.pinch_feature_center is not None and float(self.pinch_finger_weights.sum()) > 0.5:
                fw = self.pinch_finger_weights
                p_th = cpad_pos[7]
                jp_th = cpad_jac[7]
                p_f = (fw[:, None] * cpad_pos[8:12]).sum(axis=0)
                jp_f = np.einsum("k,kij->ij", fw, cpad_jac[8:12])
                # 1) Feature centering (3 rows)
                sig_ctr = 0.008 / np.sqrt(pf)
                p_mid = 0.5 * (p_th + p_f)
                residuals.append((p_mid - self.pinch_feature_center) / sig_ctr)
                rows.append((0.5 * (jp_th + jp_f)) / sig_ctr)
                # 2) Nguyen antipodal chord-vs-surface-normal force closure (2 rows, fixed shape)
                d_vec = p_f - p_th
                d_len = float(np.linalg.norm(d_vec))
                sig_fc = 0.14 / np.sqrt(pf)
                r_fc = np.zeros(2, dtype=np.float64)
                j_fc = np.zeros((2, self.nx), dtype=np.float64)
                if d_len > 1e-4:
                    u = d_vec / d_len
                    du_dx = ((np.eye(3) - np.outer(u, u)) / d_len) @ (jp_f - jp_th)
                    n_th_s = n_surf[7]
                    n_f_raw = (fw[:, None] * n_surf[8:12]).sum(axis=0)
                    n_f_len = float(np.linalg.norm(n_f_raw))
                    n_f_s = n_f_raw / n_f_len if n_f_len > 1e-6 else -n_th_s
                    v_th = float(u @ n_th_s) + 0.85
                    v_f = 0.85 - float(u @ n_f_s)
                    if v_th > 0.0:
                        r_fc[0] = v_th / sig_fc
                        j_fc[0] = (n_th_s @ du_dx) / sig_fc
                    if v_f > 0.0:
                        r_fc[1] = v_f / sig_fc
                        j_fc[1] = -(n_f_s @ du_dx) / sig_fc
                residuals.append(r_fc)
                rows.append(j_fc)

        # 2. Free-space human fingertip tracking (attenuated smoothly when patch is seated on object):
        free_tip_sig = cfg.free_tip_sigma_m * (1.0 + 1.80 * wf + 2.50 * pf)
        free_scale = (1.0 - (0.80 + 0.16 * max(wf, pf)) * self.w12_eff[DIST_PATCH_SLICE])[:, None] / free_tip_sig
        residuals.append((free_scale * (tips - self.human_tips)).ravel())
        rows.append((free_scale[:, :, None] * tips_jac).reshape(-1, self.nx))

        # 3. Proportion-invariant finger bone direction & thumb-opposition synergy priors:
        bone_sig = cfg.bone_dir_sigma * (1.0 + 3.80 * wf + 3.20 * pf)
        for k, (pa, pb, ja, jb) in enumerate(
            ((mcps, pips, mcps_jac, pips_jac), (pips, tips, pips_jac, tips_jac))
        ):
            r_dir, j_dir = _unit_vector_residual_and_jac(
                pb - pa, jb - ja, self.target_bone_dirs[k], bone_sig
            )
            residuals.append(r_dir)
            rows.append(j_dir)

        r_opp, j_opp = _unit_vector_residual_and_jac(
            tips[1:] - tips[0:1],
            tips_jac[1:] - tips_jac[0:1],
            self.target_opp_dirs,
            cfg.opposition_dir_sigma * (1.0 + 2.50 * wf + 2.80 * pf),
        )
        residuals.append(r_opp)
        rows.append(j_opp)

        # 3b. 4-finger flexion synergy + enveloping closure + thumb opposition + shaft knuckle alignment:
        rob_curls = (x[self.finger_pip_cols] - self.finger_pip_low) / self.finger_pip_span
        curl_target = np.clip(np.maximum(self.human_finger_curls + 0.28 * wf, 0.84 * wf), 0.0, 0.92)
        curl_sig = cfg.joint_curl_sigma * (1.0 - 0.28 * wf + 0.80 * pf)
        residuals.append((rob_curls - curl_target) / curl_sig)
        j_curl = np.zeros((4, self.nx), dtype=np.float64)
        for row_c, col_c in enumerate(self.finger_pip_cols):
            j_curl[row_c, col_c] = 1.0 / (self.finger_pip_span[row_c] * curl_sig)
        rows.append(j_curl)

        w_thumb_opp = max(wf, pf) * float(max(self.w12_eff[2], self.w12_eff[7]))
        if w_thumb_opp > 0.10:
            sig_tw = 0.22 / np.sqrt(w_thumb_opp)
            r_tw = (x[self.thumb_opp_cols] - self.thumb_opp_targets) / (self.thumb_opp_span * sig_tw)
            j_tw = np.zeros((2, self.nx), dtype=np.float64)
            for row_t, col_t in enumerate(self.thumb_opp_cols):
                j_tw[row_t, col_t] = 1.0 / (self.thumb_opp_span[row_t] * sig_tw)
            residuals.append(r_tw)
            rows.append(j_tw)

        if self.axis_strength > 0.10 and self.wrap_axis is not None:
            w_bid = self.anatomy.wrist_body_id
            wrist_z = self.hand.data.xmat[w_bid].reshape(3, 3)[:, 2]
            _, wrist_jr = self.anatomy._body_jacobians(w_bid)
            sig_ax = 0.22 / np.sqrt(self.axis_strength)
            residuals.append((wrist_z - self.wrap_axis) / sig_ax)
            rows.append((-skew(wrist_z) @ wrist_jr) / sig_ax)

        # 4. Non-crossing lateral finger ordering barrier:
        ord_viol, ord_jac = self.anatomy.finger_order_barrier(
            pad_pos, pad_jac, margin_m=cfg.finger_order_margin_m
        )
        residuals.append(collision_scale * ord_viol / cfg.finger_order_sigma_m)
        rows.append(collision_scale * ord_jac / cfg.finger_order_sigma_m)

        # 5. Exact FCL convex hand-object & hand-self non-penetration barriers:
        obj_depth, obj_jac = self.oracle.hand_depths(self.hand, self.clearance)
        act_obj = obj_depth > cfg.collision_pen_tol_m
        residuals.append(collision_scale * np.maximum(obj_depth - cfg.collision_pen_tol_m, 0.0) / cfg.collision_sigma_m)
        rows.append(collision_scale * obj_jac * act_obj[:, None] / cfg.collision_sigma_m)

        self_depth, self_jac = self.hand.self_collision.depths(self.hand)
        act_self = self_depth > cfg.collision_pen_tol_m
        residuals.append(collision_scale * np.maximum(self_depth - cfg.collision_pen_tol_m, 0.0) / cfg.collision_sigma_m)
        rows.append(collision_scale * self_jac * act_self[:, None] / cfg.collision_sigma_m)

        # 6. Human palm frame orientation & MCP-anchored wrist origin tracking:
        palm_rot_sig = cfg.palm_rot_sigma_rad * (1.0 + 2.20 * wf + 3.00 * pf)
        wrist_pos_sig = cfg.wrist_pos_sigma_m * (1.0 + 1.50 * pf)
        residuals.extend([(x[:3] - self.origin) / wrist_pos_sig, x[3:6] / palm_rot_sig])
        rows.extend([np.eye(self.nx)[:3] / wrist_pos_sig, np.eye(self.nx)[3:6] / palm_rot_sig])

        # 7. Optional smooth temporal / spline anchor prior:
        if use_temporal_prior and self.prior_x is not None and self.rot_prev is not None:
            rot_cur = Rotation.from_rotvec(x[3:6]).as_matrix() @ self.basis
            d_rot = Rotation.from_matrix(rot_cur @ self.rot_prev.T).as_rotvec()
            j_drot = np.linalg.solve(left_rotation_jacobian(d_rot), left_rotation_jacobian(x[3:6]))
            n_act = len(self.hand.active)
            s_t = float(temporal_scale)
            r_pr = s_t * np.r_[
                (x[:3] - self.prior_x[:3]) / cfg.temporal_pos_sigma_m,
                d_rot / cfg.temporal_rot_sigma_rad,
                (x[6:] - self.prior_x[6:]) / cfg.temporal_joint_sigma_rad,
            ]
            j_pr = np.zeros((6 + n_act, self.nx), dtype=np.float64)
            j_pr[:3, :3] = (s_t / cfg.temporal_pos_sigma_m) * np.eye(3)
            j_pr[3:6, 3:6] = (s_t / cfg.temporal_rot_sigma_rad) * j_drot
            j_pr[6:, 6:] = (s_t / cfg.temporal_joint_sigma_rad) * np.eye(n_act)
            residuals.append(r_pr)
            rows.append(j_pr)

        r_vec = np.concatenate(residuals)
        j_mat = np.vstack(rows)
        meta = {
            "max_depth": float(max(obj_depth.max(initial=0.0), self_depth.max(initial=0.0))),
            "object_depth": float(obj_depth.max(initial=0.0)),
            "self_depth": float(self_depth.max(initial=0.0)),
            "finger_order_viol": float(ord_viol.max(initial=0.0)),
            "tip_error": np.linalg.norm(tips - self.targets12[DIST_PATCH_SLICE], axis=1),
            "upstream_tip_error": np.linalg.norm(tips - self.upstream_anchors, axis=1),
            "patch_surf_dists": surf_dists,
        }
        return r_vec, j_mat, meta
