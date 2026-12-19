"""General 1-DOF articulated (hinge) object kinematics, cluster fitting, and MJCF export.

All geometry derives strictly from reconstructed 3D object poses and generic physical priors
(zero clip-specific or object-name heuristics). The moving leaf body retains the canonical
mesh frame so ``xpos``/``xquat`` of the leaf body equal the 7D rigid leaf pose at every angle.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

SPONGE_SOLREF = (0.03, 1.0)
SPONGE_SOLIMP = (0.5, 0.9, 0.02, 0.5, 2.0)


def _rot_to_wxyz(rot: np.ndarray) -> np.ndarray:
    xyzw = Rotation.from_matrix(rot).as_quat()
    q = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)
    if q[0] < 0.0:
        q = -q
    return q / np.linalg.norm(q)


def _wxyz_to_rot(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    q = q / np.linalg.norm(q)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _axis_angle_rot(axis: np.ndarray, theta: float) -> np.ndarray:
    return Rotation.from_rotvec(np.asarray(axis, dtype=np.float64) * float(theta)).as_matrix()


def _orthonormal_basis(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = np.asarray(u, dtype=np.float64)
    u = u / np.linalg.norm(u)
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(u, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    e2 /= np.linalg.norm(e2)
    return e1, e2


@dataclass(frozen=True)
class HingeKinematics:
    """World/room-frame kinematics of a 1-DOF revolute object leaf."""

    joint_name: str
    body_name: str
    anchor_w: tuple[float, float, float]
    axis_w: tuple[float, float, float]
    p0_w: tuple[float, float, float]
    q0_wxyz: tuple[float, float, float, float]
    q_min: float
    q_max: float
    damping: float = 0.80
    frictionloss: float = 0.35
    armature: float = 0.02

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, doc: dict) -> HingeKinematics:
        return cls(
            joint_name=str(doc["joint_name"]),
            body_name=str(doc["body_name"]),
            anchor_w=tuple(float(x) for x in doc["anchor_w"]),
            axis_w=tuple(float(x) for x in doc["axis_w"]),
            p0_w=tuple(float(x) for x in doc["p0_w"]),
            q0_wxyz=tuple(float(x) for x in doc["q0_wxyz"]),
            q_min=float(doc["q_min"]),
            q_max=float(doc["q_max"]),
            damping=float(doc.get("damping", 0.80)),
            frictionloss=float(doc.get("frictionloss", 0.35)),
            armature=float(doc.get("armature", 0.02)),
        )


def hinge_fk_pose(kin: HingeKinematics, theta: np.ndarray | float) -> np.ndarray:
    """Exact 1-DOF hinge FK returning 7D ``[x, y, z, qw, qx, qy, qz]`` leaf world pose(s)."""
    scalar = np.ndim(theta) == 0
    th = np.atleast_1d(np.asarray(theta, dtype=np.float64)).reshape(-1)
    anchor = np.asarray(kin.anchor_w, dtype=np.float64)
    axis = np.asarray(kin.axis_w, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    p0 = np.asarray(kin.p0_w, dtype=np.float64)
    R0 = _wxyz_to_rot(np.asarray(kin.q0_wxyz, dtype=np.float64))
    r0 = p0 - anchor

    rots = Rotation.from_rotvec(th[:, None] * axis[None, :]).as_matrix()  # (T, 3, 3)
    pos = anchor[None, :] + np.einsum("tij,j->ti", rots, r0)
    R_leaf = rots @ R0[None, :, :]
    xyzw = Rotation.from_matrix(R_leaf).as_quat()  # (T, 4)
    quat = np.concatenate([xyzw[:, 3:4], xyzw[:, :3]], axis=-1)
    # Keep quaternion sign continuous along sequence (starting with positive w)
    if len(quat) > 0 and quat[0, 0] < 0.0:
        quat[0] = -quat[0]
    for i in range(1, len(quat)):
        if float(np.dot(quat[i], quat[i - 1])) < 0.0:
            quat[i] = -quat[i]
    out = np.concatenate([pos, quat], axis=-1)
    return out[0] if scalar else out


def hinge_fk_state(
    kin: HingeKinematics,
    theta: np.ndarray | float,
    omega: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 1-DOF hinge FK returning ``(pos_w, quat_wxyz, lin_vel_w, ang_vel_w)``."""
    scalar = np.ndim(theta) == 0
    qpos = hinge_fk_pose(kin, theta)
    qpos_2d = np.atleast_2d(qpos)
    om = np.atleast_1d(np.asarray(omega, dtype=np.float64)).reshape(-1)
    anchor = np.asarray(kin.anchor_w, dtype=np.float64)
    axis = np.asarray(kin.axis_w, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)

    pos = qpos_2d[:, :3]
    quat = qpos_2d[:, 3:7]
    ang_vel = om[:, None] * axis[None, :]
    lin_vel = np.cross(ang_vel, pos - anchor[None, :])
    if scalar:
        return pos[0], quat[0], lin_vel[0], ang_vel[0]
    return pos, quat, lin_vel, ang_vel


def _optimal_hinge_angles_closed_form(
    R_obs: np.ndarray,
    p_obs: np.ndarray,
    anchor: np.ndarray,
    axis: np.ndarray,
    R0: np.ndarray,
    p0: np.ndarray,
    sample_verts: np.ndarray,
) -> np.ndarray:
    """Closed-form globally optimal vertex-space L2 hinge angle ``theta*(t)`` for each pose."""
    u = axis / np.linalg.norm(axis)
    # Zero-angle vertices relative to anchor: (V, 3)
    P0 = sample_verts @ R0.T + (p0 - anchor)[None, :]
    P0_par = (P0 @ u)[:, None] * u[None, :]
    P0_perp = P0 - P0_par
    U_cross_P0 = np.cross(u[None, :], P0_perp)

    # Observed vertices relative to anchor: (T, V, 3)
    Y = np.einsum("vk,tik->tvi", sample_verts, R_obs) + (p_obs - anchor[None, :])[:, None, :]
    Y_par = np.einsum("tvi,i->tv", Y, u)[:, :, None] * u[None, None, :]
    Y_perp = Y - Y_par

    C = np.einsum("vi,tvi->t", P0_perp, Y_perp)
    S = np.einsum("vi,tvi->t", U_cross_P0, Y_perp)
    return np.arctan2(S, C)


def hinge_ik_angle(
    kin: HingeKinematics,
    qpos_7d: np.ndarray,
    sample_verts: np.ndarray | None = None,
) -> np.ndarray:
    """Project 7D world poses ``(T, 7)`` onto continuous optimal 1-DOF hinge angles ``(T,)``."""
    q = np.atleast_2d(np.asarray(qpos_7d, dtype=np.float64))
    p_obs = q[:, :3]
    xyzw = np.concatenate([q[:, 4:7], q[:, 3:4]], axis=-1)
    R_obs = Rotation.from_quat(xyzw).as_matrix()
    anchor = np.asarray(kin.anchor_w, dtype=np.float64)
    axis = np.asarray(kin.axis_w, dtype=np.float64)
    R0 = _wxyz_to_rot(np.asarray(kin.q0_wxyz, dtype=np.float64))
    p0 = np.asarray(kin.p0_w, dtype=np.float64)
    if sample_verts is None:
        # Use a unit-scale orthogonal frame around the leaf center when no mesh vertices provided
        sample_verts = np.array(
            [[0, 0, 0], [0.25, 0, 0], [-0.25, 0, 0], [0, 0.25, 0], [0, -0.25, 0], [0, 0, 0.25], [0, 0, -0.25]],
            dtype=np.float64,
        )
    theta = _optimal_hinge_angles_closed_form(R_obs, p_obs, anchor, axis, R0, p0, sample_verts)
    return np.unwrap(theta)


def _sample_mesh_points(mesh_vertices: np.ndarray, max_points: int = 128) -> np.ndarray:
    verts = np.asarray(mesh_vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0:
        raise ValueError("mesh_vertices must have shape (N, 3) with N >= 1")
    # Include the 8 AABB corners + evenly strided mesh vertices for uniform spatial weighting
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    corners = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
        dtype=np.float64,
    )
    if len(verts) <= max_points:
        return np.vstack([corners, verts])
    idx = np.linspace(0, len(verts) - 1, max_points, dtype=int)
    return np.vstack([corners, verts[idx]])


def _estimate_axis_from_rotations(R_all: np.ndarray, R_ref: np.ndarray) -> np.ndarray:
    """Estimate principal unit rotation axis from relative rotations exceeding 10 deg."""
    rel = R_all @ R_ref.T
    rotvecs = Rotation.from_matrix(rel).as_rotvec()
    norms = np.linalg.norm(rotvecs, axis=-1)
    mask = norms > np.radians(10.0)
    if not np.any(mask):
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    vecs = rotvecs[mask]
    # Align signs before SVD
    ref_v = vecs[int(np.argmax(norms[mask]))]
    signs = np.where((vecs @ ref_v) >= 0.0, 1.0, -1.0)
    _, _, vh = np.linalg.svd(vecs * signs[:, None], full_matrices=False)
    u = vh[0]
    return u / np.linalg.norm(u)


def _mean_rotation(R_list: np.ndarray) -> np.ndarray:
    """Intrinsic Karcher/chordal mean rotation on SO(3)."""
    M = np.mean(R_list, axis=0)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def fit_cluster_hinge_joint(
    poses_by_ep: dict[str, np.ndarray],
    mesh_vertices: np.ndarray,
    *,
    axis_mode: str = "vertical",
    damping: float = 0.80,
    frictionloss: float = 0.35,
    armature: float = 0.02,
    range_margin_rad: float = 0.35,
    closed_margin_rad: float = 0.035,
    body_name: str = "object",
    joint_name: str = "object_hinge",
) -> tuple[HingeKinematics, dict[str, np.ndarray], dict]:
    """Fit ONE shared room-frame 1-DOF hinge across all episodes in a task group.

    Args:
        poses_by_ep: ``{ep_id: (T, 7)}`` metric world poses ``[x, y, z, qw, qx, qy, qz]``.
        mesh_vertices: ``(N, 3)`` canonical metric object mesh vertices.
        axis_mode: ``"vertical"`` fixes axis to ``[0, 0, 1]``; ``"free"`` estimates from rotations.
    Returns:
        ``(kinematics, angles_by_ep, fit_report)``
    """
    if not poses_by_ep:
        raise ValueError("poses_by_ep cannot be empty")
    sample_verts = _sample_mesh_points(mesh_vertices, max_points=96)

    ep_ids = sorted(poses_by_ep.keys())
    ep_R: dict[str, np.ndarray] = {}
    ep_p: dict[str, np.ndarray] = {}
    ep_sub_R: dict[str, np.ndarray] = {}
    ep_sub_p: dict[str, np.ndarray] = {}
    for ep in ep_ids:
        q = np.asarray(poses_by_ep[ep], dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != 7 or len(q) < 2:
            raise ValueError(f"{ep}: expected (T>=2, 7) poses, got {q.shape}")
        p = q[:, :3]
        xyzw = np.concatenate([q[:, 4:7], q[:, 3:4]], axis=-1)
        R = Rotation.from_quat(xyzw).as_matrix()
        ep_R[ep] = R
        ep_p[ep] = p
        # Subsample up to 24 evenly spaced frames per episode for balanced cluster optimization
        stride_idx = np.linspace(0, len(q) - 1, min(len(q), 24), dtype=int)
        ep_sub_R[ep] = R[stride_idx]
        ep_sub_p[ep] = p[stride_idx]

    if axis_mode == "vertical":
        u_room = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    elif axis_mode == "free":
        # Estimate initial axis from per-episode relative rotations (invariant to base flip)
        rel_vecs = []
        for ep in ep_ids:
            rel = ep_sub_R[ep] @ ep_sub_R[ep][0].T
            rv = Rotation.from_matrix(rel).as_rotvec()
            norms = np.linalg.norm(rv, axis=-1)
            m = norms > np.radians(10.0)
            if np.any(m):
                rel_vecs.append(rv[m])
        if rel_vecs:
            vecs = np.concatenate(rel_vecs, axis=0)
            ref_v = vecs[int(np.argmax(np.linalg.norm(vecs, axis=-1)))]
            signs = np.where((vecs @ ref_v) >= 0.0, 1.0, -1.0)
            _, _, vh = np.linalg.svd(vecs * signs[:, None], full_matrices=False)
            u_room = vh[0] / np.linalg.norm(vh[0])
        else:
            u_room = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported axis_mode={axis_mode!r}; expected 'vertical' or 'free'")

    # Consensus check on local hinge axis u_local = R(t)^T u_room (invariant to hinge angle theta).
    # Rejects upside-down / inverted upstream mesh poses before fitting the shared hinge.
    u_local_by_ep: dict[str, np.ndarray] = {}
    for ep in ep_ids:
        ul = np.mean(np.einsum("tji,j->ti", ep_sub_R[ep], u_room), axis=0)
        ul_norm = float(np.linalg.norm(ul))
        u_local_by_ep[ep] = (ul / ul_norm) if ul_norm > 1e-9 else np.array([0.0, 0.0, 1.0])
    if len(ep_ids) >= 3:
        ul_mat = np.stack([u_local_by_ep[ep] for ep in ep_ids], axis=0)
        dots = np.clip(ul_mat @ ul_mat.T, -1.0, 1.0)
        medoid_idx = int(np.argmax(np.median(dots, axis=1)))
        u_local_ref = ul_mat[medoid_idx]
    else:
        u_local_ref = u_local_by_ep[ep_ids[0]]

    rejected_episodes: dict[str, dict] = {}
    inlier_eps: list[str] = []
    for ep in ep_ids:
        off_axis_deg = float(np.degrees(np.arccos(np.clip(float(u_local_by_ep[ep] @ u_local_ref), -1.0, 1.0))))
        if off_axis_deg > 45.0:
            rejected_episodes[ep] = {
                "reason": "inverted_hinge_axis_orientation",
                "off_axis_deg": off_axis_deg,
            }
        else:
            inlier_eps.append(ep)
    if not inlier_eps:
        inlier_eps = list(ep_ids)
        rejected_episodes.clear()

    start_Rs = [ep_R[ep][0] for ep in inlier_eps]
    start_ps = [ep_p[ep][0] for ep in inlier_eps]
    R0_init = _mean_rotation(np.stack(start_Rs, axis=0))
    p0_init = np.median(np.stack(start_ps, axis=0), axis=0)
    R_sub = np.concatenate([ep_sub_R[ep] for ep in inlier_eps], axis=0)
    p_sub = np.concatenate([ep_sub_p[ep] for ep in inlier_eps], axis=0)

    e1, e2 = _orthonormal_basis(u_room)

    # Linear least squares initialization of the 2D hinge axis location perpendicular to u_room
    A_rows = []
    b_rows = []
    for t in range(len(R_sub)):
        dR = R_sub[t] @ R0_init.T
        # Extract rotation component about u_room
        rv = Rotation.from_matrix(dR).as_rotvec()
        alpha = float(rv @ u_room)
        if abs(alpha) < np.radians(10.0):
            continue
        Ru = _axis_angle_rot(u_room, alpha)
        M = np.eye(3) - Ru
        rhs = p_sub[t] - Ru @ p0_init
        # Project onto (e1, e2) plane
        B = np.vstack([e1, e2])  # (2, 3)
        A_rows.append(B @ M @ B.T)  # (2, 2)
        b_rows.append(B @ (rhs - M @ ((p0_init @ u_room) * u_room)))  # (2,)

    if A_rows:
        A_ls = np.vstack(A_rows)
        b_ls = np.concatenate(b_rows)
        a_2d, *_ = np.linalg.lstsq(A_ls, b_ls, rcond=None)
        anchor_init = a_2d[0] * e1 + a_2d[1] * e2 + (p0_init @ u_room) * u_room
    else:
        # Fallback if trajectories have negligible motion: hinge on mesh boundary
        anchor_init = p0_init.copy()

    # Joint nonlinear Huber refinement over (da1, da2, dp0[3], dphi_perp[2]) — 7 DOF minimal gauge
    def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        anchor = anchor_init + x[0] * e1 + x[1] * e2
        p0 = p0_init + x[2:5]
        # Only rotate R0 perpendicular to u_room (rotation about u_room is absorbed into theta)
        dphi = x[5] * e1 + x[6] * e2
        R0 = Rotation.from_rotvec(dphi).as_matrix() @ R0_init
        return anchor, p0, R0

    Y_obs_sub = np.einsum("vk,tik->tvi", sample_verts, R_sub) + p_sub[:, None, :]

    def residuals(x: np.ndarray) -> np.ndarray:
        anchor, p0, R0 = unpack(x)
        th = _optimal_hinge_angles_closed_form(R_sub, p_sub, anchor, u_room, R0, p0, sample_verts)
        rots = Rotation.from_rotvec(th[:, None] * u_room[None, :]).as_matrix()
        P0 = sample_verts @ R0.T + (p0 - anchor)[None, :]
        P_pred = anchor[None, None, :] + np.einsum("tij,vj->tvi", rots, P0)
        return (P_pred - Y_obs_sub).reshape(-1)

    res = least_squares(residuals, np.zeros(7, dtype=np.float64), loss="soft_l1", f_scale=0.02, max_nfev=200)
    anchor_opt, p0_opt, R0_opt = unpack(res.x)

    # Project every episode onto the shared hinge and unwrap continuously
    raw_angles: dict[str, np.ndarray] = {}
    for ep in ep_ids:
        th = _optimal_hinge_angles_closed_form(
            ep_R[ep], ep_p[ep], anchor_opt, u_room, R0_opt, p0_opt, sample_verts
        )
        raw_angles[ep] = np.unwrap(th)

    # Shift zero-angle reference so theta=0 is median frame-0 (closed) pose across inliers
    theta_zero = float(np.median([raw_angles[ep][0] for ep in inlier_eps]))
    R_shift = _axis_angle_rot(u_room, theta_zero)
    p0_final = anchor_opt + R_shift @ (p0_opt - anchor_opt)
    R0_final = R_shift @ R0_opt
    angles_by_ep = {ep: raw_angles[ep] - theta_zero for ep in ep_ids}

    # Orient axis sign so primary opening excursion from start is positive
    excursions_pos = [float(np.max(angles_by_ep[ep]) - angles_by_ep[ep][0]) for ep in inlier_eps]
    excursions_neg = [float(angles_by_ep[ep][0] - np.min(angles_by_ep[ep])) for ep in inlier_eps]
    if float(np.median(excursions_neg)) > float(np.median(excursions_pos)):
        u_room = -u_room
        angles_by_ep = {ep: -a for ep, a in angles_by_ep.items()}

    all_angles = np.concatenate([angles_by_ep[ep] for ep in inlier_eps])
    q_obs_min = float(np.min(all_angles))
    q_obs_max = float(np.max(all_angles))
    # Opening-from-closed hinges (doors, lids, cabinets) rest against a physical frame/doorstop
    # at q_obs_min; keep a tight closed-stop margin so contact cannot slam the door backwards.
    start_med = float(np.median([angles_by_ep[ep][0] for ep in inlier_eps]))
    low_margin = float(closed_margin_rad) if (start_med - q_obs_min) < 0.15 else float(range_margin_rad)
    q_min = q_obs_min - low_margin
    q_max = q_obs_max + float(range_margin_rad)
    if q_max - q_min > 2.0 * np.pi - 0.1:
        mid = 0.5 * (q_obs_min + q_obs_max)
        half = min(np.pi - 0.05, 0.5 * (q_obs_max - q_obs_min) + float(range_margin_rad))
        q_min, q_max = mid - half, mid + half

    kin = HingeKinematics(
        joint_name=joint_name,
        body_name=body_name,
        anchor_w=tuple(float(v) for v in anchor_opt),
        axis_w=tuple(float(v) for v in u_room),
        p0_w=tuple(float(v) for v in p0_final),
        q0_wxyz=tuple(float(v) for v in _rot_to_wxyz(R0_final)),
        q_min=float(q_min),
        q_max=float(q_max),
        damping=float(damping),
        frictionloss=float(frictionloss),
        armature=float(armature),
    )

    # Audit exact per-episode vertex, translation, and orientation residuals
    per_ep_report: dict[str, dict] = {}
    all_v_errs = []
    for ep in ep_ids:
        q_proj = hinge_fk_pose(kin, angles_by_ep[ep])
        R_proj = Rotation.from_quat(np.concatenate([q_proj[:, 4:7], q_proj[:, 3:4]], axis=-1)).as_matrix()
        p_proj = q_proj[:, :3]
        Y_obs = np.einsum("vk,tik->tvi", sample_verts, ep_R[ep]) + ep_p[ep][:, None, :]
        Y_proj = np.einsum("vk,tik->tvi", sample_verts, R_proj) + p_proj[:, None, :]
        v_err_m = np.linalg.norm(Y_proj - Y_obs, axis=-1)  # (T, V)
        pos_err_m = np.linalg.norm(p_proj - ep_p[ep], axis=-1)
        rot_err_deg = np.degrees(Rotation.from_matrix(R_proj @ ep_R[ep].transpose(0, 2, 1)).magnitude())
        if ep not in rejected_episodes:
            all_v_errs.append(v_err_m.reshape(-1))
        per_ep_report[ep] = {
            "frames": int(len(angles_by_ep[ep])),
            "theta_start_deg": float(np.degrees(angles_by_ep[ep][0])),
            "theta_end_deg": float(np.degrees(angles_by_ep[ep][-1])),
            "theta_min_deg": float(np.degrees(np.min(angles_by_ep[ep]))),
            "theta_max_deg": float(np.degrees(np.max(angles_by_ep[ep]))),
            "vertex_rms_mm": float(np.sqrt(np.mean(v_err_m**2)) * 1000.0),
            "vertex_p95_mm": float(np.percentile(v_err_m, 95) * 1000.0),
            "vertex_max_mm": float(np.max(v_err_m) * 1000.0),
            "pos_rms_mm": float(np.sqrt(np.mean(pos_err_m**2)) * 1000.0),
            "rot_rms_deg": float(np.sqrt(np.mean(rot_err_deg**2))),
            "rot_max_deg": float(np.max(rot_err_deg)),
            "inlier": ep not in rejected_episodes,
        }

    all_v = np.concatenate(all_v_errs)
    report = {
        "schema": "human2robot-hinge-fit/v1",
        "axis_mode": axis_mode,
        "episode_count": len(ep_ids),
        "inlier_count": len(inlier_eps),
        "rejected_episodes": rejected_episodes,
        "kinematics": kin.to_dict(),
        "observed_range_deg": [float(np.degrees(q_obs_min)), float(np.degrees(q_obs_max))],
        "joint_range_deg": [float(np.degrees(q_min)), float(np.degrees(q_max))],
        "cluster_vertex_rms_mm": float(np.sqrt(np.mean(all_v**2)) * 1000.0),
        "cluster_vertex_p95_mm": float(np.percentile(all_v, 95) * 1000.0),
        "cluster_vertex_max_mm": float(np.max(all_v) * 1000.0),
        "optimizer_success": bool(res.success),
        "episodes": per_ep_report,
    }
    return kin, angles_by_ep, report


def _hull_volume(path: Path) -> float:
    spec = mujoco.MjSpec()
    spec.assets = {str(path): path.read_bytes()}
    spec.add_mesh(name="m", file=str(path), maxhullvert=64)
    body = spec.worldbody.add_body(name="b")
    body.add_freejoint()
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m", density=1.0)
    return float(spec.compile().body_mass[1])


def _compute_mesh_inertia(
    collision_meshes: list[Path],
    mass_kg: float,
    part_mass_fractions: tuple[float, ...] = (),
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact total mass, COM, inertia diagonal, and inertia quaternion in mesh frame."""
    spec = mujoco.MjSpec()
    spec.assets = {str(p): Path(p).read_bytes() for p in collision_meshes}
    body = spec.worldbody.add_body(name="b")
    body.add_freejoint()
    if part_mass_fractions and len(part_mass_fractions) != len(collision_meshes):
        raise ValueError("part_mass_fractions must match collision_meshes length")
    for i, path in enumerate(collision_meshes):
        p = Path(path)
        mname = f"hull_{i:03d}"
        spec.add_mesh(name=mname, file=str(p), maxhullvert=64)
        density = (
            float(part_mass_fractions[i]) * float(mass_kg) / _hull_volume(p)
            if part_mass_fractions
            else 1.0
        )
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname, density=density)
    if not part_mass_fractions:
        spec.compiler.settotalmass = float(mass_kg)
    model = spec.compile()
    if not np.isclose(model.body_mass[1], mass_kg, rtol=1e-4):
        raise ValueError(f"Computed object mass {model.body_mass[1]} != {mass_kg}")
    return (
        float(model.body_mass[1]),
        np.asarray(model.body_ipos[1], dtype=np.float64),
        np.asarray(model.body_iquat[1], dtype=np.float64),
        np.asarray(model.body_inertia[1], dtype=np.float64),
    )


def _fmt_vec(vals) -> str:
    return " ".join(f"{float(v):.8f}" for v in vals)


def write_hinged_object_xml(
    xml_path: Path,
    *,
    name: str,
    body: str,
    visual_mesh: Path,
    collision_meshes: list[Path],
    mass_kg: float,
    friction: tuple[float, float, float],
    kin: HingeKinematics,
    part_mass_fractions: tuple[float, ...] = (),
    soft_parts: tuple[int, ...] = (),
    visual_rgba: tuple[float, float, float, float] = (0.90, 0.90, 0.88, 1.0),
) -> Path:
    """Write a self-contained 1-DOF hinged MJCF XML and verify exact MuJoCo FK + mass parity."""
    xml_path = Path(xml_path).resolve()
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    vis_path = Path(visual_mesh).resolve()
    col_paths = [Path(p).resolve() for p in collision_meshes]
    if not col_paths:
        raise ValueError("collision_meshes cannot be empty")

    mass, ipos, iquat, diaginertia = _compute_mesh_inertia(col_paths, mass_kg, part_mass_fractions)

    # Convert room-frame hinge anchor & axis into the leaf body's local (canonical mesh) frame
    R0 = _wxyz_to_rot(np.asarray(kin.q0_wxyz, dtype=np.float64))
    p0 = np.asarray(kin.p0_w, dtype=np.float64)
    a_room = np.asarray(kin.anchor_w, dtype=np.float64)
    u_room = np.asarray(kin.axis_w, dtype=np.float64)
    u_room = u_room / np.linalg.norm(u_room)
    a_mesh = R0.T @ (a_room - p0)
    u_mesh = R0.T @ u_room
    u_mesh = u_mesh / np.linalg.norm(u_mesh)

    root = ET.Element("mujoco", model=name)
    ET.SubElement(root, "compiler", angle="radian")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "mesh",
        name=f"{name}_visual_mesh",
        file=str(vis_path),
        maxhullvert="128",
    )
    for i, cp in enumerate(col_paths):
        ET.SubElement(
            asset,
            "mesh",
            name=f"{name}_hull_{i:03d}",
            file=str(cp),
            maxhullvert="64",
        )

    worldbody = ET.SubElement(root, "worldbody")
    body_el = ET.SubElement(
        worldbody,
        "body",
        name=body,
        pos=_fmt_vec(p0),
        quat=_fmt_vec(kin.q0_wxyz),
    )
    ET.SubElement(
        body_el,
        "joint",
        name=kin.joint_name,
        type="hinge",
        pos=_fmt_vec(a_mesh),
        axis=_fmt_vec(u_mesh),
        limited="true",
        range=f"{kin.q_min:.8f} {kin.q_max:.8f}",
        damping=f"{kin.damping:.6f}",
        frictionloss=f"{kin.frictionloss:.6f}",
        armature=f"{kin.armature:.6f}",
    )
    ET.SubElement(
        body_el,
        "inertial",
        pos=_fmt_vec(ipos),
        quat=_fmt_vec(iquat),
        mass=f"{mass:.8f}",
        diaginertia=_fmt_vec(diaginertia),
    )
    ET.SubElement(
        body_el,
        "geom",
        name=f"{name}_visual",
        type="mesh",
        mesh=f"{name}_visual_mesh",
        density="0",
        contype="0",
        conaffinity="0",
        group="2",
        rgba=_fmt_vec(visual_rgba),
    )
    soft_set = set(soft_parts)
    for i in range(len(col_paths)):
        g_attrs = {
            "name": f"{name}_collision_{i:03d}",
            "type": "mesh",
            "mesh": f"{name}_hull_{i:03d}",
            "density": "0",
            "contype": "1",
            "conaffinity": "3",
            "condim": "4",
            "friction": _fmt_vec(friction),
            "group": "3",
            "rgba": "0.7 0.75 0.8 0",
        }
        if i in soft_set:
            g_attrs["solref"] = _fmt_vec(SPONGE_SOLREF)
            g_attrs["solimp"] = _fmt_vec(SPONGE_SOLIMP)
        ET.SubElement(body_el, "geom", **g_attrs)

    ET.indent(root, space="  ")
    xml_path.write_text(ET.tostring(root, encoding="unicode") + "\n")

    # Self-verify compiled mass and exact FK parity against MuJoCo
    spec = mujoco.MjSpec.from_file(str(xml_path))
    model = spec.compile()
    if not np.isclose(model.body_mass.sum(), mass_kg, rtol=1e-4):
        raise ValueError(f"Written hinged XML mass {model.body_mass.sum()} != {mass_kg}")
    data = mujoco.MjData(model)
    bid = model.body(body).id
    jid = model.joint(kin.joint_name).id
    qadr = int(model.jnt_qposadr[jid])
    test_angle = float(np.clip(0.5, kin.q_min, kin.q_max))
    data.qpos[qadr] = test_angle
    mujoco.mj_forward(model, data)
    expected = hinge_fk_pose(kin, test_angle)
    pos_err = float(np.max(np.abs(data.xpos[bid] - expected[:3])))
    q_sim = data.xquat[bid]
    q_exp = expected[3:7]
    if float(np.dot(q_sim, q_exp)) < 0.0:
        q_exp = -q_exp
    quat_err = float(np.max(np.abs(q_sim - q_exp)))
    if pos_err > 1e-5 or quat_err > 1e-5:
        raise RuntimeError(f"Hinged XML FK parity check failed: pos_err={pos_err}, quat_err={quat_err}")
    return xml_path


def extract_hinge_kinematics_from_model(
    model: mujoco.MjModel,
    object_name: str,
    body_name: str,
    joint_name: str,
) -> HingeKinematics:
    """Read exact world/room-frame ``HingeKinematics`` directly from any compiled MuJoCo model."""
    full_body = f"{object_name}/{body_name}"
    full_joint = f"{object_name}/{joint_name}"
    try:
        bid = model.body(full_body).id
    except KeyError:
        bid = model.body(body_name).id
    try:
        jid = model.joint(full_joint).id
    except KeyError:
        jid = model.joint(joint_name).id
    if int(model.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_HINGE):
        raise ValueError(f"Joint {full_joint!r} is not mjJNT_HINGE")

    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    qadr = int(model.jnt_qposadr[jid])
    vadr = int(model.jnt_dofadr[jid])
    data.qpos[qadr] = 0.0
    mujoco.mj_forward(model, data)

    axis = np.asarray(data.xaxis[jid], dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    q0 = np.asarray(data.xquat[bid], dtype=np.float64)
    if q0[0] < 0.0:
        q0 = -q0
    q0 = q0 / np.linalg.norm(q0)
    if bool(model.jnt_limited[jid]):
        q_min, q_max = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
    else:
        q_min, q_max = -np.pi, np.pi

    return HingeKinematics(
        joint_name=joint_name,
        body_name=body_name,
        anchor_w=tuple(float(v) for v in data.xanchor[jid]),
        axis_w=tuple(float(v) for v in axis),
        p0_w=tuple(float(v) for v in data.xpos[bid]),
        q0_wxyz=tuple(float(v) for v in q0),
        q_min=q_min,
        q_max=q_max,
        damping=float(model.dof_damping[vadr]),
        frictionloss=float(model.dof_frictionloss[vadr]),
        armature=float(model.dof_armature[vadr]),
    )


@dataclass(frozen=True)
class SlideKinematics:
    """World/room-frame kinematics of a 1-DOF prismatic sliding single rigid object."""

    joint_name: str
    body_name: str
    axis_w: tuple[float, float, float]
    p0_w: tuple[float, float, float]
    q0_wxyz: tuple[float, float, float, float]
    q_min: float
    q_max: float
    damping: float = 2.0
    frictionloss: float = 0.5
    armature: float = 0.02

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, doc: dict) -> SlideKinematics:
        return cls(
            joint_name=str(doc["joint_name"]),
            body_name=str(doc["body_name"]),
            axis_w=tuple(float(x) for x in doc["axis_w"]),
            p0_w=tuple(float(x) for x in doc["p0_w"]),
            q0_wxyz=tuple(float(x) for x in doc["q0_wxyz"]),
            q_min=float(doc["q_min"]),
            q_max=float(doc["q_max"]),
            damping=float(doc.get("damping", 2.0)),
            frictionloss=float(doc.get("frictionloss", 0.5)),
            armature=float(doc.get("armature", 0.02)),
        )


def slide_fk_pose(kin: SlideKinematics, s: np.ndarray | float) -> np.ndarray:
    """Exact 1-DOF prismatic FK returning 7D ``[x, y, z, qw, qx, qy, qz]`` world pose(s)."""
    scalar = np.ndim(s) == 0
    sv = np.atleast_1d(np.asarray(s, dtype=np.float64)).reshape(-1)
    u = np.asarray(kin.axis_w, dtype=np.float64)
    u = u / np.linalg.norm(u)
    p0 = np.asarray(kin.p0_w, dtype=np.float64)
    q0 = np.asarray(kin.q0_wxyz, dtype=np.float64)
    q0 = q0 / np.linalg.norm(q0)
    if q0[0] < 0.0:
        q0 = -q0
    pos = p0[None, :] + sv[:, None] * u[None, :]
    quat = np.broadcast_to(q0[None, :], (len(sv), 4)).copy()
    out = np.concatenate([pos, quat], axis=-1)
    return out[0] if scalar else out


def slide_fk_state(
    kin: SlideKinematics, s: np.ndarray | float, v: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 1-DOF prismatic FK returning ``(pos_w, quat_wxyz, lin_vel_w, ang_vel_w)``."""
    scalar = np.ndim(s) == 0
    qpos = np.atleast_2d(slide_fk_pose(kin, s))
    vv = np.atleast_1d(np.asarray(v, dtype=np.float64)).reshape(-1)
    u = np.asarray(kin.axis_w, dtype=np.float64)
    u = u / np.linalg.norm(u)
    lin_vel = vv[:, None] * u[None, :]
    ang_vel = np.zeros_like(lin_vel)
    if scalar:
        return qpos[0, :3], qpos[0, 3:7], lin_vel[0], ang_vel[0]
    return qpos[:, :3], qpos[:, 3:7], lin_vel, ang_vel


def slide_ik_pos(kin: SlideKinematics, qpos_7d: np.ndarray) -> np.ndarray:
    """Project 7D world poses ``(T, 7)`` onto optimal 1-DOF slide displacement ``(T,)``."""
    q = np.atleast_2d(np.asarray(qpos_7d, dtype=np.float64))
    u = np.asarray(kin.axis_w, dtype=np.float64)
    u = u / np.linalg.norm(u)
    p0 = np.asarray(kin.p0_w, dtype=np.float64)
    return (q[:, :3] - p0[None, :]) @ u


def write_slid_object_xml(
    xml_path: str | Path,
    *,
    name: str,
    body: str,
    visual_mesh: str | Path,
    collision_meshes: list[str | Path],
    mass_kg: float,
    friction: tuple[float, float, float],
    kin: SlideKinematics,
    visual_rgba: tuple[float, float, float, float] = (0.78, 0.78, 0.80, 1.0),
    part_mass_fractions: tuple[float, ...] = (),
    soft_parts: tuple[int, ...] = (),
) -> Path:
    """Write a MuJoCo MJCF model for a 1-DOF prismatic sliding single rigid object with FK parity check."""
    xml_path = Path(xml_path).resolve()
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    vis_path = Path(visual_mesh).resolve()
    col_paths = [Path(p).resolve() for p in collision_meshes]
    if not col_paths:
        raise ValueError("collision_meshes cannot be empty")
    mass, ipos, iquat, diaginertia = _compute_mesh_inertia(col_paths, mass_kg, part_mass_fractions)
    R0 = _wxyz_to_rot(np.asarray(kin.q0_wxyz, dtype=np.float64))
    p0 = np.asarray(kin.p0_w, dtype=np.float64)
    u_room = np.asarray(kin.axis_w, dtype=np.float64)
    u_room = u_room / np.linalg.norm(u_room)
    u_mesh = R0.T @ u_room
    u_mesh = u_mesh / np.linalg.norm(u_mesh)

    root = ET.Element("mujoco", model=name)
    ET.SubElement(root, "compiler", angle="radian")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "mesh", name=f"{name}_visual_mesh", file=str(vis_path), maxhullvert="128")
    for i, cp in enumerate(col_paths):
        ET.SubElement(asset, "mesh", name=f"{name}_hull_{i:03d}", file=str(cp), maxhullvert="64")

    worldbody = ET.SubElement(root, "worldbody")
    body_el = ET.SubElement(worldbody, "body", name=body, pos=_fmt_vec(p0), quat=_fmt_vec(kin.q0_wxyz))
    ET.SubElement(
        body_el,
        "joint",
        name=kin.joint_name,
        type="slide",
        axis=_fmt_vec(u_mesh),
        limited="true",
        range=f"{kin.q_min:.8f} {kin.q_max:.8f}",
        damping=f"{kin.damping:.6f}",
        frictionloss=f"{kin.frictionloss:.6f}",
        armature=f"{kin.armature:.6f}",
    )
    ET.SubElement(body_el, "inertial", pos=_fmt_vec(ipos), quat=_fmt_vec(iquat), mass=f"{mass:.8f}", diaginertia=_fmt_vec(diaginertia))
    ET.SubElement(
        body_el, "geom", name=f"{name}_visual", type="mesh", mesh=f"{name}_visual_mesh",
        density="0", contype="0", conaffinity="0", group="2", rgba=_fmt_vec(visual_rgba),
    )
    soft_set = set(soft_parts)
    for i in range(len(col_paths)):
        g_attrs = {
            "name": f"{name}_collision_{i:03d}", "type": "mesh", "mesh": f"{name}_hull_{i:03d}",
            "density": "0", "contype": "1", "conaffinity": "3", "condim": "4",
            "friction": _fmt_vec(friction), "group": "3", "rgba": "0.7 0.75 0.8 0",
        }
        if i in soft_set:
            g_attrs["solref"] = _fmt_vec(SPONGE_SOLREF)
            g_attrs["solimp"] = _fmt_vec(SPONGE_SOLIMP)
        ET.SubElement(body_el, "geom", **g_attrs)

    ET.indent(root, space="  ")
    xml_path.write_text(ET.tostring(root, encoding="unicode") + "\n")

    spec = mujoco.MjSpec.from_file(str(xml_path))
    model = spec.compile()
    if not np.isclose(model.body_mass.sum(), mass_kg, rtol=1e-4):
        raise ValueError(f"Written slide XML mass {model.body_mass.sum()} != {mass_kg}")
    data = mujoco.MjData(model)
    bid = model.body(body).id
    jid = model.joint(kin.joint_name).id
    qadr = int(model.jnt_qposadr[jid])
    test_s = float(np.clip(0.5 * (kin.q_min + kin.q_max), kin.q_min, kin.q_max))
    data.qpos[qadr] = test_s
    mujoco.mj_forward(model, data)
    expected = slide_fk_pose(kin, test_s)
    pos_err = float(np.max(np.abs(data.xpos[bid] - expected[:3])))
    q_sim, q_exp = data.xquat[bid], expected[3:7]
    if float(np.dot(q_sim, q_exp)) < 0.0:
        q_exp = -q_exp
    quat_err = float(np.max(np.abs(q_sim - q_exp)))
    if pos_err > 1e-5 or quat_err > 1e-5:
        raise RuntimeError(f"Slide XML FK parity check failed: pos_err={pos_err}, quat_err={quat_err}")
    return xml_path


def kinematics_from_stage0a_handoff(
    stage0a_kin: dict,
    *,
    s_room: float,
    R_room: np.ndarray,
    t_room: np.ndarray,
    body_name: str,
    joint_name: str,
    damping: float = 0.80,
    frictionloss: float = 0.35,
    armature: float = 0.02,
) -> HingeKinematics | SlideKinematics | None:
    """Transform Stage 0a `object-kinematics/v1` (`shared_scene_world`) into metric room coordinates.

    Uses exact similarity `x_room = s_room * (R_room @ x_shared) + t_room`.
    Returns None if `dof_type == 'free'` or not hard-enforced.
    """
    if not isinstance(stage0a_kin, dict):
        return None
    dof = str(stage0a_kin.get("dof_type") or "free").strip().lower()
    if dof not in ("hinge", "slide") or str(stage0a_kin.get("enforcement") or "hard") != "hard":
        return None
    bp = stage0a_kin.get("base_pose_w") or {}
    R_room = np.asarray(R_room, dtype=np.float64)
    t_room = np.asarray(t_room, dtype=np.float64)
    s_room = float(s_room)

    axis_sh = np.asarray(stage0a_kin["axis_w"], dtype=np.float64)
    axis_m = R_room @ (axis_sh / np.linalg.norm(axis_sh))
    axis_m = axis_m / np.linalg.norm(axis_m)

    p0_sh = np.asarray(bp["pos"], dtype=np.float64)
    R0_sh = _wxyz_to_rot(np.asarray(bp["quat_wxyz"], dtype=np.float64))
    p0_m = s_room * (R_room @ p0_sh) + t_room
    q0_m = _rot_to_wxyz(R_room @ R0_sh)

    qr = stage0a_kin.get("q_range")
    if dof == "hinge":
        piv_sh = np.asarray(stage0a_kin["pivot_w"], dtype=np.float64)
        piv_m = s_room * (R_room @ piv_sh) + t_room
        q_min, q_max = (float(qr[0]), float(qr[1])) if qr is not None else (-np.pi * 0.75, np.pi * 0.75)
        return HingeKinematics(
            joint_name=joint_name,
            body_name=body_name,
            anchor_w=tuple(float(x) for x in piv_m),
            axis_w=tuple(float(x) for x in axis_m),
            p0_w=tuple(float(x) for x in p0_m),
            q0_wxyz=tuple(float(x) for x in q0_m),
            q_min=q_min,
            q_max=q_max,
            damping=float(damping),
            frictionloss=float(frictionloss),
            armature=float(armature),
        )
    q_min, q_max = (float(qr[0]) * s_room, float(qr[1]) * s_room) if qr is not None else (-1.0, 1.0)
    return SlideKinematics(
        joint_name=joint_name,
        body_name=body_name,
        axis_w=tuple(float(x) for x in axis_m),
        p0_w=tuple(float(x) for x in p0_m),
        q0_wxyz=tuple(float(x) for x in q0_m),
        q_min=q_min,
        q_max=q_max,
        damping=float(damping),
        frictionloss=float(frictionloss),
        armature=float(armature),
    )
