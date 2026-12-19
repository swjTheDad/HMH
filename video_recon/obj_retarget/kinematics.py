"""General single-rigid-body kinematic manifolds (free, 1-DoF hinge, 1-DoF slide).

Category-agnostic representation, batch multi-video discovery, 1-DoF silhouette+depth seed
projection/recovery, differentiable PyTorch FK, and exact 5D bilateral constraint reaction
wrench basis for single rigid bodies.

Canonical JSON schema (`object-kinematics/v1`):
  {
    "schema": "object-kinematics/v1",
    "dof_type": "free" | "hinge" | "slide",
    "frame": "shared_scene_world" | "episode_source_world",
    "pivot_w": [x, y, z] | null,
    "axis_w": [ux, uy, uz] | null,
    "base_pose_w": {"pos": [x, y, z], "quat_wxyz": [w, x, y, z]} | null,
    "q_range": [q_min, q_max] | null,
    "enforcement": "hard" | "none",
    "source": "batch_auto" | "hint_guided" | "agent_override" | "default_free",
    "hint": {...} | null,
    "fit_report": {...}
  }
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

SCHEMA = "object-kinematics/v1"
DOF_TYPES = ("free", "hinge", "slide")
AXIS_HINTS = ("free", "vertical", "horizontal")


def _unit(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-12:
        if fallback is not None:
            return np.asarray(fallback, dtype=np.float64).reshape(3)
        raise ValueError(f"Zero or non-finite vector: {v.tolist()}")
    return v / n


def _orthonormal_basis(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unit (e1, e2) perpendicular to unit vector u with e1 x e2 = u."""
    u = _unit(u)
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    e1 = _unit(np.cross(u, ref))
    e2 = _unit(np.cross(u, e1))
    return e1, e2


def _rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    xyzw = Rotation.from_matrix(np.asarray(R, dtype=np.float64)).as_quat()
    q = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)
    if q[0] < 0.0:
        q = -q
    return q / max(float(np.linalg.norm(q)), 1e-12)


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _rodrigues(axis: np.ndarray, angle: float | np.ndarray) -> np.ndarray:
    """Exact Rodrigues rotation matrix for scalar or (N,) angles about unit `axis`."""
    u = _unit(axis)
    K = np.array(
        [[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]],
        dtype=np.float64,
    )
    K2 = K @ K
    if np.ndim(angle) == 0:
        th = float(angle)
        return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * K2
    th = np.asarray(angle, dtype=np.float64)
    s = np.sin(th)[:, None, None]
    c = (1.0 - np.cos(th))[:, None, None]
    return np.eye(3)[None] + s * K[None] + c * K2[None]


def _rot_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = float(np.trace(np.asarray(R1, float).T @ np.asarray(R2, float)))
    return float(np.degrees(np.arccos(np.clip(0.5 * (tr - 1.0), -1.0, 1.0))))


def _chordal_mean_rotation(rotations: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    R = np.asarray(rotations, dtype=np.float64)
    if len(R) == 0:
        return np.eye(3)
    if weights is None:
        M = R.mean(axis=0)
    else:
        w = np.asarray(weights, dtype=np.float64)
        M = np.einsum("n,nij->ij", w, R) / max(float(w.sum()), 1e-12)
    U, _, Vt = np.linalg.svd(M)
    R_mean = U @ Vt
    if np.linalg.det(R_mean) < 0:
        U[:, -1] *= -1.0
        R_mean = U @ Vt
    return R_mean


@dataclass(frozen=True)
class RigidKinematics:
    """Single-rigid-body kinematic manifold (`free`, `hinge`, or `slide`)."""

    dof_type: str = "free"
    frame: str = "shared_scene_world"
    pivot_w: tuple[float, float, float] | None = None
    axis_w: tuple[float, float, float] | None = None
    base_pos_w: tuple[float, float, float] | None = None
    base_quat_wxyz: tuple[float, float, float, float] | None = None
    q_range: tuple[float, float] | None = None
    enforcement: str = "none"
    source: str = "default_free"
    hint: dict[str, Any] | None = None
    fit_report: dict[str, Any] = field(default_factory=dict)

    @property
    def is_constrained(self) -> bool:
        return self.dof_type in ("hinge", "slide") and self.enforcement == "hard"

    @property
    def base_rotmat(self) -> np.ndarray:
        if self.base_quat_wxyz is None:
            return np.eye(3)
        return _quat_wxyz_to_rotmat(np.asarray(self.base_quat_wxyz, float))

    @property
    def base_pos(self) -> np.ndarray:
        if self.base_pos_w is None:
            return np.zeros(3)
        return np.asarray(self.base_pos_w, dtype=np.float64)

    @property
    def axis(self) -> np.ndarray:
        if self.axis_w is None:
            raise ValueError(f"Kinematics {self.dof_type} has no axis_w")
        return _unit(np.asarray(self.axis_w, dtype=np.float64))

    @property
    def pivot(self) -> np.ndarray:
        if self.pivot_w is None:
            raise ValueError(f"Kinematics {self.dof_type} has no pivot_w")
        return np.asarray(self.pivot_w, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "dof_type": str(self.dof_type),
            "frame": str(self.frame),
            "pivot_w": [float(x) for x in self.pivot_w] if self.pivot_w is not None else None,
            "axis_w": [float(x) for x in self.axis_w] if self.axis_w is not None else None,
            "base_pose_w": (
                {
                    "pos": [float(x) for x in self.base_pos_w],
                    "quat_wxyz": [float(x) for x in self.base_quat_wxyz],
                }
                if (self.base_pos_w is not None and self.base_quat_wxyz is not None)
                else None
            ),
            "q_range": [float(self.q_range[0]), float(self.q_range[1])] if self.q_range is not None else None,
            "enforcement": str(self.enforcement),
            "source": str(self.source),
            "hint": self.hint,
            "fit_report": self.fit_report,
        }

    @classmethod
    def free(
        cls,
        *,
        frame: str = "shared_scene_world",
        source: str = "default_free",
        hint: dict[str, Any] | None = None,
        fit_report: dict[str, Any] | None = None,
    ) -> "RigidKinematics":
        return cls(
            dof_type="free",
            frame=frame,
            enforcement="none",
            source=source,
            hint=hint,
            fit_report=dict(fit_report or {}),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "RigidKinematics":
        if not data:
            return cls.free()
        dof = str(data.get("dof_type") or "free").strip().lower()
        if dof not in DOF_TYPES:
            raise ValueError(f"Unsupported dof_type {dof!r}; expected one of {DOF_TYPES}")
        frame = str(data.get("frame") or "shared_scene_world")
        if dof == "free":
            return cls.free(
                frame=frame,
                source=str(data.get("source") or "default_free"),
                hint=data.get("hint"),
                fit_report=data.get("fit_report"),
            )
        bp = data.get("base_pose_w") or {}
        if "pos" not in bp or "quat_wxyz" not in bp:
            raise ValueError(f"Constrained kinematics ({dof}) requires base_pose_w.pos and quat_wxyz")
        axis = _unit(np.asarray(data["axis_w"], dtype=np.float64))
        pivot = tuple(float(x) for x in np.asarray(data["pivot_w"], dtype=np.float64).reshape(3)) if dof == "hinge" else None
        q_raw = data.get("q_range")
        q_range = (float(q_raw[0]), float(q_raw[1])) if q_raw is not None else None
        if q_range is not None and q_range[0] > q_range[1]:
            q_range = (q_range[1], q_range[0])
        enf = str(data.get("enforcement") or "hard")
        return cls(
            dof_type=dof,
            frame=frame,
            pivot_w=pivot,
            axis_w=tuple(float(x) for x in axis),
            base_pos_w=tuple(float(x) for x in np.asarray(bp["pos"], float).reshape(3)),
            base_quat_wxyz=tuple(float(x) for x in _rotmat_to_quat_wxyz(_quat_wxyz_to_rotmat(bp["quat_wxyz"]))),
            q_range=q_range,
            enforcement=enf,
            source=str(data.get("source") or "batch_auto"),
            hint=data.get("hint"),
            fit_report=dict(data.get("fit_report") or {}),
        )

    def pose_from_q(self, q: float) -> np.ndarray:
        """Exact 4x4 homogeneous pose in `self.frame` for scalar joint coordinate `q`."""
        return self.poses_from_q(np.array([float(q)], dtype=np.float64))[0]

    def poses_from_q(self, q: np.ndarray) -> np.ndarray:
        """Exact (N, 4, 4) homogeneous poses in `self.frame` for joint trajectory `q (N,)`."""
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        n = len(q)
        if not self.is_constrained and self.dof_type == "free":
            raise ValueError("Cannot evaluate 1-DoF FK for free rigid body")
        out = np.broadcast_to(np.eye(4, dtype=np.float64), (n, 4, 4)).copy()
        R0 = self.base_rotmat
        p0 = self.base_pos
        u = self.axis
        if self.dof_type == "hinge":
            c = self.pivot
            R_dq = _rodrigues(u, q)
            out[:, :3, :3] = np.einsum("nij,jk->nik", R_dq, R0)
            out[:, :3, 3] = c[None, :] + np.einsum("nij,j->ni", R_dq, p0 - c)
        elif self.dof_type == "slide":
            out[:, :3, :3] = R0[None, :, :]
            out[:, :3, 3] = p0[None, :] + q[:, None] * u[None, :]
        else:
            raise ValueError(f"Unsupported dof_type {self.dof_type!r}")
        return out

    def q_from_pose(self, T: np.ndarray, *, clamp: bool = False) -> float:
        """Project one 4x4 pose onto the closest 1-DoF coordinate `q`."""
        return float(self.q_from_poses(np.asarray(T, float).reshape(1, 4, 4), unwrap=False, clamp=clamp)[0])

    def q_from_poses(self, poses: np.ndarray, *, unwrap: bool = True, clamp: bool = False) -> np.ndarray:
        """Project (N, 4, 4) poses in `self.frame` onto 1-DoF coordinates `q (N,)`."""
        poses = np.asarray(poses, dtype=np.float64)
        if poses.ndim == 2:
            poses = poses[None]
        R0 = self.base_rotmat
        p0 = self.base_pos
        u = self.axis
        if self.dof_type == "hinge":
            e1, e2 = _orthonormal_basis(u)
            R_rel = np.einsum("nij,kj->nik", poses[:, :3, :3], R0)  # R @ R0.T
            c_th = 0.5 * (
                np.einsum("i,nij,j->n", e1, R_rel, e1) + np.einsum("i,nij,j->n", e2, R_rel, e2)
            )
            s_th = 0.5 * (
                np.einsum("i,nij,j->n", e2, R_rel, e1) - np.einsum("i,nij,j->n", e1, R_rel, e2)
            )
            q = np.arctan2(s_th, c_th)
            if unwrap and len(q) > 1:
                q = np.unwrap(q)
                if self.q_range is not None:
                    mid = 0.5 * (self.q_range[0] + self.q_range[1])
                    shift = round((mid - float(np.median(q))) / (2.0 * np.pi)) * (2.0 * np.pi)
                    q = q + shift
        elif self.dof_type == "slide":
            q = (poses[:, :3, 3] - p0[None, :]) @ u
        else:
            raise ValueError(f"Cannot project poses for dof_type={self.dof_type!r}")
        if clamp and self.q_range is not None:
            q = np.clip(q, self.q_range[0], self.q_range[1])
        return q

    def project_poses(self, poses: np.ndarray, *, unwrap: bool = True, clamp: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Project (N, 4, 4) poses onto exact 1-DoF manifold -> (projected_poses, q)."""
        q = self.q_from_poses(poses, unwrap=unwrap, clamp=clamp)
        return self.poses_from_q(q), q

    def to_source_world(self, registration: dict[str, Any]) -> "RigidKinematics":
        """Transform kinematics from `shared_scene_world` to `episode_source_world`.

        Uses video_recon's exact registration convention:
          x_shared = s * R @ x_source + t   <=>   x_source = R.T @ (x_shared - t) / s.
        """
        if self.frame == "episode_source_world":
            return self
        if self.dof_type == "free":
            return RigidKinematics.free(
                frame="episode_source_world",
                source=self.source,
                hint=self.hint,
                fit_report=self.fit_report,
            )
        s = float(registration["source_to_task_scale"])
        T = np.asarray(registration["source_to_task_rigid"], dtype=np.float64)
        R, t = T[:3, :3], T[:3, 3]
        axis_src = _unit(R.T @ self.axis)
        R0_src = R.T @ self.base_rotmat
        p0_src = (R.T @ (self.base_pos - t)) / s
        pivot_src = tuple(float(x) for x in ((R.T @ (self.pivot - t)) / s)) if self.pivot_w is not None else None
        q_range_src = self.q_range
        if self.dof_type == "slide" and q_range_src is not None:
            q_range_src = (q_range_src[0] / s, q_range_src[1] / s)
        return RigidKinematics(
            dof_type=self.dof_type,
            frame="episode_source_world",
            pivot_w=pivot_src,
            axis_w=tuple(float(x) for x in axis_src),
            base_pos_w=tuple(float(x) for x in p0_src),
            base_quat_wxyz=tuple(float(x) for x in _rotmat_to_quat_wxyz(R0_src)),
            q_range=q_range_src,
            enforcement=self.enforcement,
            source=self.source,
            hint=self.hint,
            fit_report=self.fit_report,
        )

    def to_shared_world(self, registration: dict[str, Any]) -> "RigidKinematics":
        """Inverse of `to_source_world`: `episode_source_world` -> `shared_scene_world`."""
        if self.frame == "shared_scene_world":
            return self
        if self.dof_type == "free":
            return RigidKinematics.free(
                frame="shared_scene_world",
                source=self.source,
                hint=self.hint,
                fit_report=self.fit_report,
            )
        s = float(registration["source_to_task_scale"])
        T = np.asarray(registration["source_to_task_rigid"], dtype=np.float64)
        R, t = T[:3, :3], T[:3, 3]
        axis_sh = _unit(R @ self.axis)
        R0_sh = R @ self.base_rotmat
        p0_sh = s * (R @ self.base_pos) + t
        pivot_sh = tuple(float(x) for x in (s * (R @ self.pivot) + t)) if self.pivot_w is not None else None
        q_range_sh = self.q_range
        if self.dof_type == "slide" and q_range_sh is not None:
            q_range_sh = (q_range_sh[0] * s, q_range_sh[1] * s)
        return RigidKinematics(
            dof_type=self.dof_type,
            frame="shared_scene_world",
            pivot_w=pivot_sh,
            axis_w=tuple(float(x) for x in axis_sh),
            base_pos_w=tuple(float(x) for x in p0_sh),
            base_quat_wxyz=tuple(float(x) for x in _rotmat_to_quat_wxyz(R0_sh)),
            q_range=q_range_sh,
            enforcement=self.enforcement,
            source=self.source,
            hint=self.hint,
            fit_report=self.fit_report,
        )

    def spatial_twist_obj(self, centre_obj: np.ndarray, length_obj: float) -> np.ndarray:
        """Normalized 6D spatial twist `S_tilde = [v_obj, L * omega_obj]` in object frame.

        Matches normalized wrench `w_tilde = [F, tau / L]` about `centre_obj` used in
        `stability.py`, `handseq/mechanics.py`, and `video_task/dynamics.py`:
            w_tilde @ S_tilde = F . v_obj + tau . omega_obj = generalized joint force/torque.
        Constant across all q for a 1-DoF joint attached to a rigid body.
        """
        if not self.is_constrained:
            raise ValueError("Spatial twist is only defined for constrained 1-DoF kinematics")
        c_obj = np.asarray(centre_obj, dtype=np.float64).reshape(3)
        L = max(float(length_obj), 1e-6)
        R0 = self.base_rotmat
        u_obj = _unit(R0.T @ self.axis)
        if self.dof_type == "hinge":
            pivot_obj = R0.T @ (self.pivot - self.base_pos)
            v_obj = np.cross(u_obj, c_obj - pivot_obj)
            return np.concatenate([v_obj, L * u_obj])
        if self.dof_type == "slide":
            return np.concatenate([u_obj, np.zeros(3, dtype=np.float64)])
        raise ValueError(f"Unsupported dof_type {self.dof_type!r}")

    def reaction_wrench_basis(self, centre_obj: np.ndarray, length_obj: float) -> np.ndarray:
        """5x6 orthonormal basis of ideal bilateral constraint reaction wrenches in object frame.

        Every row `r` satisfies `r @ S_tilde == 0` (zero virtual work along the 1-DoF joint).
        """
        s_vec = self.spatial_twist_obj(centre_obj, length_obj)
        s_hat = s_vec / max(float(np.linalg.norm(s_vec)), 1e-12)
        _, _, Vt = np.linalg.svd(s_hat[None, :], full_matrices=True)
        return np.asarray(Vt[1:6], dtype=np.float64)  # (5, 6)

    def bilateral_reaction_wrenches(
        self, centre_obj: np.ndarray, length_obj: float, scale: float = 1.0
    ) -> np.ndarray:
        """10x6 positive/negative bilateral reaction wrench rays spanning S_tilde^perp."""
        basis = self.reaction_wrench_basis(centre_obj, length_obj) * float(scale)
        return np.vstack([basis, -basis])

    def poses_from_q_torch(self, q_torch, w2c_torch=None):
        """Differentiable PyTorch FK for `q_torch (N,)` -> `(R, t)` in `self.frame` or camera frame."""
        import torch

        device, dtype = q_torch.device, q_torch.dtype
        q = q_torch.reshape(-1)
        R0 = torch.as_tensor(self.base_rotmat, device=device, dtype=dtype)
        p0 = torch.as_tensor(self.base_pos, device=device, dtype=dtype)
        u = torch.as_tensor(self.axis, device=device, dtype=dtype)
        if self.dof_type == "hinge":
            c = torch.as_tensor(self.pivot, device=device, dtype=dtype)
            zero = torch.zeros((), device=device, dtype=dtype)
            K = torch.stack(
                [
                    torch.stack([zero, -u[2], u[1]]),
                    torch.stack([u[2], zero, -u[0]]),
                    torch.stack([-u[1], u[0], zero]),
                ]
            )
            K2 = K @ K
            eye = torch.eye(3, device=device, dtype=dtype).unsqueeze(0)
            s = torch.sin(q).view(-1, 1, 1)
            omc = (1.0 - torch.cos(q)).view(-1, 1, 1)
            R_dq = eye + s * K.unsqueeze(0) + omc * K2.unsqueeze(0)
            Rw = torch.matmul(R_dq, R0.unsqueeze(0))
            tw = c.unsqueeze(0) + torch.matmul(R_dq, (p0 - c).view(1, 3, 1)).squeeze(-1)
        elif self.dof_type == "slide":
            Rw = R0.unsqueeze(0).expand(len(q), 3, 3)
            tw = p0.unsqueeze(0) + q.unsqueeze(-1) * u.unsqueeze(0)
        else:
            raise ValueError(f"Unsupported dof_type {self.dof_type!r}")
        if w2c_torch is None:
            return Rw, tw
        R_cam = torch.matmul(w2c_torch[:, :3, :3], Rw)
        t_cam = torch.matmul(w2c_torch[:, :3, :3], tw.unsqueeze(-1)).squeeze(-1) + w2c_torch[:, :3, 3]
        return R_cam, t_cam


# --------------------------------------------------------------------------------------
# Helpers to load kinematics from handoff / asset / shared_scale JSONs cleanly
# --------------------------------------------------------------------------------------


def load_kinematics(doc: dict[str, Any] | str | Path | None) -> RigidKinematics | None:
    """Read `RigidKinematics` from a dict, JSON path, handoff, asset.json, or shared_scale.json."""
    if doc is None:
        return None
    if isinstance(doc, (str, Path)):
        p = Path(doc)
        if not p.is_file():
            return None
        doc = json.loads(p.read_text())
    if not isinstance(doc, dict):
        return None
    if doc.get("schema") == SCHEMA:
        return RigidKinematics.from_dict(doc)
    kin = doc.get("kinematics")
    if isinstance(kin, dict):
        return RigidKinematics.from_dict(kin)
    if isinstance(kin, (str, Path)) and Path(kin).is_file():
        return RigidKinematics.from_dict(json.loads(Path(kin).read_text()))
    return None


def load_episode_kinematics(handoff: dict[str, Any] | str | Path | None) -> RigidKinematics | None:
    """Resolve episode-local (`episode_source_world`) kinematics from a handoff dict or path."""
    if handoff is None:
        return None
    if isinstance(handoff, (str, Path)):
        p = Path(handoff)
        if not p.is_file():
            return None
        handoff = json.loads(p.read_text())
    if not isinstance(handoff, dict):
        return None
    # Prefer pre-converted episode_source_world kinematics when present
    kin_src = load_kinematics(handoff.get("kinematics_source_world"))
    if kin_src is not None:
        return kin_src if kin_src.is_constrained else None
    kin = load_kinematics(handoff)
    if kin is None:
        # Check kinematics.json or asset.json beside mesh as fallback
        mesh_p = (handoff.get("asset") or {}).get("mesh")
        if mesh_p:
            kin = load_kinematics(Path(mesh_p).resolve().parent / "kinematics.json")
            if kin is None:
                kin = load_kinematics(Path(mesh_p).resolve().parent / "asset.json")
    if kin is None or not kin.is_constrained:
        return None
    if kin.frame == "episode_source_world":
        return kin
    reg_p = (handoff.get("registration") or {}).get("path")
    if reg_p and Path(reg_p).is_file():
        return kin.to_source_world(json.loads(Path(reg_p).read_text()))
    env_reg = (handoff.get("environment") or {}).get("source_to_shared")
    if env_reg and "scale" in env_reg and "rigid" in env_reg:
        return kin.to_source_world(
            {"source_to_task_scale": env_reg["scale"], "source_to_task_rigid": env_reg["rigid"]}
        )
    return None


# --------------------------------------------------------------------------------------
# Batch multi-video kinematic discovery (free vs 1-DoF hinge vs 1-DoF slide)
# --------------------------------------------------------------------------------------


def _sample_local_corners(mesh_vertices: np.ndarray | None, extent: float) -> np.ndarray:
    """8 representative object-frame points (bounding box corners) for vertex-RMS evaluation."""
    if mesh_vertices is not None and len(mesh_vertices) >= 4:
        lo = np.asarray(mesh_vertices, float).min(axis=0)
        hi = np.asarray(mesh_vertices, float).max(axis=0)
    else:
        h = 0.5 * float(extent)
        lo, hi = np.array([-h, -h, -h]), np.array([h, h, h])
    return np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
        dtype=np.float64,
    )


def _trajectory_vertex_rms(
    poses_a: np.ndarray, poses_b: np.ndarray, local_pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame RMS vertex displacement and rotation error (deg) between two (N, 4, 4) pose arrays."""
    pa = np.einsum("nij,mj->nmi", poses_a[:, :3, :3], local_pts) + poses_a[:, None, :3, 3]
    pb = np.einsum("nij,mj->nmi", poses_b[:, :3, :3], local_pts) + poses_b[:, None, :3, 3]
    v_rms = np.sqrt(np.mean(np.sum((pa - pb) ** 2, axis=-1), axis=-1))
    dR = np.einsum("nji,njk->nik", poses_a[:, :3, :3], poses_b[:, :3, :3])
    tr = np.clip(0.5 * (np.trace(dR, axis1=1, axis2=2) - 1.0), -1.0, 1.0)
    rot_deg = np.degrees(np.arccos(tr))
    return v_rms, rot_deg


def _estimate_video_rotation_axis(poses: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Estimate dominant rotation axis and angular span (rad) of one video from pairwise rotations."""
    good = np.flatnonzero(weights > 0.2)
    if len(good) < 4:
        good = np.arange(len(poses))
    if len(good) < 2:
        return None, 0.0
    stride = max(1, len(good) // 36)
    idx = good[::stride]
    R = poses[idx, :3, :3]
    axes = []
    max_ang = 0.0
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            rv = Rotation.from_matrix(R[j] @ R[i].T).as_rotvec()
            ang = float(np.linalg.norm(rv))
            if ang > max_ang:
                max_ang = ang
            if 0.12 <= ang <= 2.6:  # >= ~7 deg and not 180 deg flip ambiguity
                axes.append(rv / ang)
    if not axes:
        return None, max_ang
    A = np.asarray(axes, dtype=np.float64)
    # Orient signs consistently with dominant singular vector
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    u = _unit(Vt[0])
    return u, max_ang


_KLEIN_TURNS: tuple[tuple[str, np.ndarray], ...] = (
    ("I", np.diag([1.0, 1.0, 1.0])),
    ("Rx", np.diag([1.0, -1.0, -1.0])),
    ("Ry", np.diag([-1.0, 1.0, -1.0])),
    ("Rz", np.diag([-1.0, -1.0, 1.0])),
)
_KLEIN_MAP: dict[str, np.ndarray] = dict(_KLEIN_TURNS)


def _fit_hinge_from_poses(
    poses_by_video: dict[str, np.ndarray],
    weights_by_video: dict[str, np.ndarray],
    local_pts: np.ndarray,
    extent: float,
    up_world: np.ndarray | None = None,
    axis_hint: str = "free",
    *,
    allow_symmetry_ransac: bool = True,
) -> dict[str, Any]:
    """Robustly fit a shared 1-DoF hinge in `shared_scene_world` across all videos.

    When `len(poses_by_video) >= 2` and `allow_symmetry_ransac=True`, runs symmetry-aware
    single-video RANSAC seeding so batches whose raw 6-DoF seeds split across multiple
    180-deg Klein box-symmetry branches (`I`, `Rx`, `Ry`, `Rz`) fold cleanly onto one shared
    hinge pivot instead of pulling the nonlinear fit between opposite branches.
    """
    vids = sorted(poses_by_video)
    up = _unit(up_world) if up_world is not None else np.array([0.0, 0.0, 1.0])

    # 1. Per-video axis estimation & medoid consensus (rejects flipped/drifting videos)
    vid_axes: dict[str, np.ndarray] = {}
    vid_spans: dict[str, float] = {}
    for v in vids:
        u_v, span_v = _estimate_video_rotation_axis(poses_by_video[v], weights_by_video[v])
        vid_spans[v] = span_v
        if u_v is not None and span_v >= np.deg2rad(10.0):
            # Canonical sign: positive projection along up_world (else largest component)
            if abs(float(u_v @ up)) > 0.2:
                if float(u_v @ up) < 0:
                    u_v = -u_v
            elif u_v[int(np.argmax(np.abs(u_v)))] < 0:
                u_v = -u_v
            vid_axes[v] = u_v

    # 1b. Arc-consistent symmetry-aware single-video RANSAC consensus (multi-video only)
    # Separates Klein 180-deg body flips (which share the exact same world hinge arc!) from
    # Necker-cube mirror-perspective arcs (which have disjoint angle ranges / inverted tilt!),
    # returning up to 3 distinct polished candidate hinge clusters for visual+depth selection.
    if allow_symmetry_ransac and len(vids) >= 2:
        cand_vids = sorted(
            [v for v in vids if vid_spans.get(v, 0.0) >= np.deg2rad(12.0)],
            key=lambda v: vid_spans.get(v, 0.0),
            reverse=True,
        )[:16]

        raw_candidates: list[tuple[tuple[int, float], list[str], dict[str, str]]] = []
        for vc in cand_vids:
            res1 = _fit_hinge_from_poses(
                {vc: poses_by_video[vc]},
                {vc: weights_by_video[vc]},
                local_pts,
                extent,
                up_world=up_world,
                axis_hint=axis_hint,
                allow_symmetry_ransac=False,
            )
            if not res1.get("ok") or float(res1.get("vertex_rms_ratio", 9.0)) > 0.12:
                continue
            k1 = res1["kinematics"]
            R0_1 = k1.pose_from_q(0.0)[:3, :3]
            w_vc = weights_by_video[vc]
            m_vc = w_vc > 0.1
            if not m_vc.any():
                m_vc = np.ones(len(poses_by_video[vc]), bool)
            _, q_vc_all = k1.project_poses(poses_by_video[vc], unwrap=True, clamp=False)
            q_vc = q_vc_all[m_vc]
            q_vc_med = float(np.median(q_vc))
            q_vc_lo, q_vc_hi = float(np.percentile(q_vc, 5)), float(np.percentile(q_vc, 95))
            vc_span = max(q_vc_hi - q_vc_lo, np.deg2rad(10.0))

            k_turns = [
                (
                    sn,
                    RigidKinematics(
                        dof_type="hinge",
                        frame="shared_scene_world",
                        pivot_w=k1.pivot_w,
                        axis_w=k1.axis_w,
                        base_pos_w=k1.base_pos_w,
                        base_quat_wxyz=tuple(float(x) for x in _rotmat_to_quat_wxyz(R0_1 @ S)),
                        enforcement="hard",
                    ),
                )
                for sn, S in _KLEIN_TURNS
            ]
            turns_map: dict[str, str] = {}
            inl_v: list[str] = []
            inl_rms: list[float] = []
            for wv in vids:
                Pw = poses_by_video[wv]
                ww = weights_by_video[wv]
                m_w = ww > 0.1
                if not m_w.any():
                    m_w = np.ones(len(Pw), bool)
                b_sn, b_rms, b_deg, b_qw = "I", 999.0, 999.0, np.zeros(len(Pw))
                for sn, ks in k_turns:
                    proj_w, qw_all = ks.project_poses(Pw, unwrap=True, clamp=False)
                    vr, rd = _trajectory_vertex_rms(Pw[m_w], proj_w[m_w], local_pts)
                    mr = float(np.median(vr) / max(extent, 1e-6))
                    md = float(np.median(rd))
                    if mr < b_rms:
                        b_sn, b_rms, b_deg, b_qw = sn, mr, md, qw_all
                turns_map[wv] = b_sn
                # Arc-consistency check (prevents merging Necker-cube mirror arcs shifted by 50-90 deg!)
                qw = b_qw[m_w]
                shift = round((q_vc_med - float(np.median(qw))) / (2.0 * np.pi)) * (2.0 * np.pi)
                qw_al = qw + shift
                med_diff_deg = abs(float(np.degrees(np.median(qw_al) - q_vc_med)))
                qw_lo, qw_hi = float(np.percentile(qw_al, 5)), float(np.percentile(qw_al, 95))
                ov = max(0.0, min(q_vc_hi, qw_hi) - max(q_vc_lo, qw_lo))
                ov_frac = ov / max(min(vc_span, max(qw_hi - qw_lo, np.deg2rad(10.0))), 1e-6)
                if b_rms <= 0.10 and b_deg <= 12.0 and med_diff_deg <= 40.0 and ov_frac >= 0.45:
                    inl_v.append(wv)
                    inl_rms.append(b_rms)
            if len(inl_v) >= 2:
                raw_candidates.append(((len(inl_v), -float(np.median(inl_rms))), inl_v, turns_map))

        # Deduplicate into up to 3 distinct arc-consistent hinge clusters
        raw_candidates.sort(key=lambda item: item[0], reverse=True)
        distinct_specs: list[tuple[list[str], dict[str, str]]] = []
        for _, inl_v, tmap in raw_candidates:
            s_cur = set(inl_v)
            if any(len(s_cur & set(prev_i)) / max(len(s_cur | set(prev_i)), 1) >= 0.50 for prev_i, _ in distinct_specs):
                continue
            distinct_specs.append((inl_v, tmap))
            if len(distinct_specs) >= 5:
                break

        def _polish_cluster(inl_list: list[str], tmap: dict[str, str]) -> dict[str, Any] | None:
            folded_inliers: dict[str, np.ndarray] = {}
            fit_weights: dict[str, np.ndarray] = {}
            for wv in inl_list:
                Pw = poses_by_video[wv].copy()
                S = _KLEIN_MAP[tmap[wv]]
                if tmap[wv] != "I":
                    Pw[:, :3, :3] = np.einsum("nij,jk->nik", Pw[:, :3, :3], S.T)
                folded_inliers[wv] = Pw
                fit_weights[wv] = weights_by_video[wv]
            polished = _fit_hinge_from_poses(
                folded_inliers,
                fit_weights,
                local_pts,
                extent,
                up_world=up_world,
                axis_hint=axis_hint,
                allow_symmetry_ransac=False,
            )
            if not polished.get("ok"):
                return None
            kin_p = polished["kinematics"]
            R0_p = kin_p.pose_from_q(0.0)[:3, :3]
            # Anchor reference arc from the polished inlier set itself
            seed_qs = []
            for wv in inl_list:
                ww = weights_by_video[wv]
                m_w = ww > 0.1
                if not m_w.any():
                    m_w = np.ones(len(folded_inliers[wv]), bool)
                _, q_f = kin_p.project_poses(folded_inliers[wv], unwrap=True, clamp=False)
                seed_qs.append(q_f[m_w])
            ref0 = float(np.median(seed_qs[0]))
            cat_seed = np.concatenate([
                qa + round((ref0 - float(np.median(qa))) / (2.0 * np.pi)) * (2.0 * np.pi)
                for qa in seed_qs
            ])
            arc_med = float(np.median(cat_seed))
            arc_lo, arc_hi = float(np.percentile(cat_seed, 5)), float(np.percentile(cat_seed, 95))
            arc_span = max(arc_hi - arc_lo, np.deg2rad(10.0))

            per_video_all: dict[str, dict[str, Any]] = {}
            inlier_vids_all: list[str] = []
            inlier_qs_all: list[np.ndarray] = []
            raw_turns_all: dict[str, str] = {}
            k_turns_p = [
                (
                    sn,
                    RigidKinematics(
                        dof_type="hinge",
                        frame="shared_scene_world",
                        pivot_w=kin_p.pivot_w,
                        axis_w=kin_p.axis_w,
                        base_pos_w=kin_p.base_pos_w,
                        base_quat_wxyz=tuple(float(x) for x in _rotmat_to_quat_wxyz(R0_p @ S)),
                        enforcement="hard",
                    ),
                )
                for sn, S in _KLEIN_TURNS
            ]
            for wv in vids:
                Pw = poses_by_video[wv]
                ww = weights_by_video[wv]
                m_w = ww > 0.1
                if not m_w.any():
                    m_w = np.ones(len(Pw), bool)
                b_sn, b_rms, b_deg, b_qv = "I", 999.0, 999.0, np.zeros(len(Pw))
                for sn, ks in k_turns_p:
                    proj_w, qv_w = ks.project_poses(Pw, unwrap=True, clamp=False)
                    vr, rd = _trajectory_vertex_rms(Pw[m_w], proj_w[m_w], local_pts)
                    mr = float(np.median(vr) / max(extent, 1e-6))
                    md = float(np.median(rd))
                    if mr < b_rms:
                        b_sn, b_rms, b_deg, b_qv = sn, mr, md, qv_w
                qw = b_qv[m_w]
                shift = round((arc_med - float(np.median(qw))) / (2.0 * np.pi)) * (2.0 * np.pi)
                qw_al = qw + shift
                med_diff_deg = abs(float(np.degrees(np.median(qw_al) - arc_med)))
                qw_lo, qw_hi = float(np.percentile(qw_al, 5)), float(np.percentile(qw_al, 95))
                ov = max(0.0, min(arc_hi, qw_hi) - max(arc_lo, qw_lo))
                ov_frac = ov / max(min(arc_span, max(qw_hi - qw_lo, np.deg2rad(10.0))), 1e-6)
                is_in = (b_rms <= 0.10) and (b_deg <= 12.0) and (med_diff_deg <= 40.0) and (ov_frac >= 0.45)
                raw_turns_all[wv] = b_sn
                per_video_all[wv] = {
                    "vertex_rms_ratio": round(b_rms, 4),
                    "rot_off_axis_deg": round(b_deg, 2),
                    "q_min_deg": round(float(np.degrees(qw_al.min())), 2),
                    "q_max_deg": round(float(np.degrees(qw_al.max())), 2),
                    "travel_deg": round(float(np.degrees(np.ptp(qw_al))), 2),
                    "symmetry_turn_raw": b_sn,
                    "inlier": bool(is_in),
                }
                if is_in:
                    inlier_vids_all.append(wv)
                    inlier_qs_all.append(qw_al)
            if not inlier_qs_all:
                return None
            cat_q = np.concatenate(inlier_qs_all)
            q_zero = float(np.percentile(cat_q, 5))
            T_zero = kin_p.pose_from_q(q_zero)
            q_lo = float(np.percentile(cat_q - q_zero, 1))
            q_hi = float(np.percentile(cat_q - q_zero, 99))
            travel_deg_all = float(np.degrees(max(q_hi - q_lo, 0.0)))
            pad = max(np.deg2rad(25.0), 0.25 * (q_hi - q_lo))
            q_min = max(q_lo - pad, -np.pi + 0.15)
            q_max = min(q_hi + pad, np.pi - 0.15)
            if q_max - q_min > 2.0 * np.pi - 0.35:
                q_min, q_max = q_lo - np.deg2rad(15.0), q_hi + np.deg2rad(15.0)
            kin_final = RigidKinematics(
                dof_type="hinge",
                frame="shared_scene_world",
                pivot_w=kin_p.pivot_w,
                axis_w=kin_p.axis_w,
                base_pos_w=tuple(float(x) for x in T_zero[:3, 3]),
                base_quat_wxyz=tuple(float(x) for x in _rotmat_to_quat_wxyz(T_zero[:3, :3])),
                q_range=(float(q_min), float(q_max)),
                enforcement="hard",
            )
            med_rms_all = float(np.median([per_video_all[v]["vertex_rms_ratio"] for v in inlier_vids_all]))
            med_rot_all = float(np.median([per_video_all[v]["rot_off_axis_deg"] for v in inlier_vids_all]))
            return dict(
                ok=True,
                dof_type="hinge",
                kinematics=kin_final,
                snapped_vertical=polished.get("snapped_vertical", False),
                symmetry_ransac=True,
                raw_turns=raw_turns_all,
                inliers=inlier_vids_all,
                outliers=[v for v in vids if v not in inlier_vids_all],
                inlier_fraction=round(len(inlier_vids_all) / max(len(vids), 1), 4),
                vertex_rms_ratio=round(med_rms_all, 4),
                rot_off_axis_deg=round(med_rot_all, 2),
                travel_deg=round(travel_deg_all, 2),
                q_observed_deg=[round(float(np.degrees(q_lo)), 2), round(float(np.degrees(q_hi)), 2)],
                q_range_deg=[round(float(np.degrees(q_min)), 2), round(float(np.degrees(q_max)), 2)],
                per_video=per_video_all,
            )

        polished_clusters = [c for inl_v, tmap in distinct_specs if (c := _polish_cluster(inl_v, tmap)) is not None]
        if polished_clusters:
            polished_clusters.sort(key=lambda c: (len(c["inliers"]), -c["vertex_rms_ratio"]), reverse=True)
            primary = dict(polished_clusters[0])
            primary["candidate_clusters"] = [
                {
                    "kinematics_dict": c["kinematics"].to_dict(),
                    "inliers": c["inliers"],
                    "raw_turns": c["raw_turns"],
                    "vertex_rms_ratio": c["vertex_rms_ratio"],
                    "rot_off_axis_deg": c["rot_off_axis_deg"],
                    "travel_deg": c["travel_deg"],
                    "q_range_deg": c["q_range_deg"],
                }
                for c in polished_clusters
            ]
            return primary

    if axis_hint == "vertical":
        init_axis = up.copy()
    elif vid_axes:
        ax_list = list(vid_axes.values())
        # Medoid axis maximizing sum of |u_i . u_j|
        best_i = max(range(len(ax_list)), key=lambda i: sum(abs(float(ax_list[i] @ ax_list[j])) for j in range(len(ax_list))))
        u_med = ax_list[best_i]
        aligned = [u if float(u @ u_med) >= 0 else -u for u in ax_list if abs(float(u @ u_med)) >= math.cos(np.deg2rad(25.0))]
        init_axis = _unit(np.mean(aligned, axis=0)) if aligned else u_med
    else:
        init_axis = up.copy()

    # Snap near-vertical axes to scene up_world (physical hinges on vertical walls/cabinets)
    snapped_vertical = False
    angle_to_up = float(np.degrees(np.arccos(np.clip(abs(float(init_axis @ up)), 0.0, 1.0))))
    if axis_hint == "vertical" or angle_to_up <= 12.0:
        init_axis = up.copy()
        snapped_vertical = True

    # 2. Select initial consensus video set (rejecting 180-deg flipped videos via orientation compatibility)
    # For a hinge around `init_axis`, the axis component of every object body axis (e.g., R.T @ init_axis)
    # MUST be identical across all frames and all videos!
    # A 180-deg flipped door flips R.T @ u (or flips the radial arm from pivot)!
    vid_u_obj = {}
    for v in vids:
        w = weights_by_video[v]
        P = poses_by_video[v]
        mask = w > 0.2
        if not mask.any():
            mask = np.ones(len(P), bool)
        u_obj_frames = np.einsum("nji,j->ni", P[mask, :3, :3], init_axis)
        vid_u_obj[v] = _unit(np.median(u_obj_frames, axis=0))

    # Find largest cluster of videos sharing the same `u_obj` (within 20 deg)
    best_cluster: list[str] = []
    for v0 in vids:
        u0 = vid_u_obj[v0]
        cl = [v for v in vids if float(vid_u_obj[v] @ u0) >= math.cos(np.deg2rad(20.0))]
        if len(cl) > len(best_cluster):
            best_cluster = cl
    if not best_cluster:
        best_cluster = list(vids)

    # Subsample frames from consensus cluster for fast robust optimization
    sample_poses = []
    sample_weights = []
    sample_vids = []
    for v in best_cluster:
        P = poses_by_video[v]
        w = weights_by_video[v]
        keep = np.flatnonzero(w > 0.1)
        if not len(keep):
            keep = np.arange(len(P))
        stride = max(1, len(keep) // 24)
        idx = keep[::stride]
        sample_poses.append(P[idx])
        sample_weights.append(np.maximum(w[idx], 0.1))
        sample_vids.extend([v] * len(idx))

    all_P = np.concatenate(sample_poses, axis=0)
    all_w = np.concatenate(sample_weights, axis=0)
    M = len(all_P)
    if M < 3:
        return dict(ok=False, reason="insufficient frames")

    # 3. Robust initial base pose (R0, p0) and circle-center pivot `c`
    # Pick anchor frame from consensus video with widest rotation span (first well-tracked frame)
    anchor_v = max(best_cluster, key=lambda v: vid_spans.get(v, 0.0))
    anchor_idx = int(np.argmax(weights_by_video[anchor_v]))
    R0_init = poses_by_video[anchor_v][anchor_idx, :3, :3].copy()
    p0_init = poses_by_video[anchor_v][anchor_idx, :3, 3].copy()

    def _angles_for(axis_u: np.ndarray, R_base: np.ndarray, P_arr: np.ndarray) -> np.ndarray:
        e1, e2 = _orthonormal_basis(axis_u)
        R_rel = np.einsum("nij,kj->nik", P_arr[:, :3, :3], R_base)
        c_th = 0.5 * (np.einsum("i,nij,j->n", e1, R_rel, e1) + np.einsum("i,nij,j->n", e2, R_rel, e2))
        s_th = 0.5 * (np.einsum("i,nij,j->n", e2, R_rel, e1) - np.einsum("i,nij,j->n", e1, R_rel, e2))
        return np.arctan2(s_th, c_th)

    # Analytical circle-pivot initialization via (I - R_q) c = p_i - R_q p_0 (solve in plane perp to axis)
    q_init = _angles_for(init_axis, R0_init, all_P)
    e1, e2 = _orthonormal_basis(init_axis)
    B_plane = np.column_stack([e1, e2])  # (3, 2)
    A_rows = []
    b_rows = []
    R_qs = _rodrigues(init_axis, q_init)
    for i in range(M):
        if abs(q_init[i]) < 0.08:
            continue
        A_i = (np.eye(3) - R_qs[i]) @ B_plane
        b_i = all_P[i, :3, 3] - R_qs[i] @ p0_init
        # Also remove axis component from b_i
        b_i = b_i - float(b_i @ init_axis) * init_axis
        w_i = math.sqrt(float(all_w[i]))
        A_rows.append(w_i * A_i)
        b_rows.append(w_i * b_i)

    if len(A_rows) >= 2:
        A_mat = np.vstack(A_rows)
        b_vec = np.concatenate(b_rows)
        uv_c, _, _, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
        # Clamp wild initial pivot to reasonable distance (<= 3 * extent from p0)
        c_plane = B_plane @ uv_c
        p0_plane = p0_init - float(p0_init @ init_axis) * init_axis
        offset = c_plane - p0_plane
        if np.linalg.norm(offset) > 3.0 * extent:
            offset = offset / np.linalg.norm(offset) * (0.5 * extent)
        c_init = p0_init + offset
    else:
        c_init = p0_init.copy()

    # 4. Joint robust Huber refinement over (axis_delta[2] if not vertical, pivot_plane[2], p0[3], rot0_delta[3])
    # Wait: gauge freedom! Pivot along axis_u is arbitrary (fix c . u = p0 . u), and R0 rotation around u
    # shifts q by a constant (fine; re-zero q at median closed pose after fit!).
    def _unpack_and_predict(params: np.ndarray, fix_axis: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx_p = 0
        if fix_axis:
            u = init_axis
        else:
            d_ax = params[0:2]
            idx_p = 2
            u = _unit(init_axis + d_ax[0] * e1 + d_ax[1] * e2)
        e1_u, e2_u = _orthonormal_basis(u)
        c_uv = params[idx_p : idx_p + 2]
        p0_v = params[idx_p + 2 : idx_p + 5]
        rv0 = params[idx_p + 5 : idx_p + 8]
        R0_v = Rotation.from_rotvec(rv0).as_matrix() @ R0_init
        c_v = float(p0_v @ u) * u + c_uv[0] * e1_u + c_uv[1] * e2_u
        q_v = _angles_for(u, R0_v, all_P)
        R_dq = _rodrigues(u, q_v)
        R_pred = np.einsum("nij,jk->nik", R_dq, R0_v)
        t_pred = c_v[None, :] + np.einsum("nij,j->ni", R_dq, p0_v - c_v)
        return u, c_v, R0_v, p0_v, (R_pred, t_pred)

    # Precompute observed corner positions
    obs_pts = np.einsum("nij,mj->nmi", all_P[:, :3, :3], local_pts) + all_P[:, None, :3, 3]
    sw = np.sqrt(all_w)[:, None, None]

    def _fit_pass(fix_axis: bool, start_c: np.ndarray, start_p0: np.ndarray, start_R0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        nonlocal R0_init
        R0_init = start_R0.copy()
        c_uv0 = np.array([float(start_c @ e1), float(start_c @ e2)], dtype=np.float64)
        x0 = np.r_[c_uv0, start_p0, np.zeros(3)] if fix_axis else np.r_[np.zeros(2), c_uv0, start_p0, np.zeros(3)]

        def res(params: np.ndarray) -> np.ndarray:
            _, _, _, _, (Rp, tp) = _unpack_and_predict(params, fix_axis)
            pred_pts = np.einsum("nij,mj->nmi", Rp, local_pts) + tp[:, None, :]
            return ((pred_pts - obs_pts) * sw / max(extent, 1e-6)).ravel()

        sol = least_squares(res, x0, loss="soft_l1", f_scale=0.05, max_nfev=250)
        u_f, c_f, R0_f, p0_f, _ = _unpack_and_predict(sol.x, fix_axis)
        return u_f, c_f, R0_f, p0_f

    u_fit, c_fit, R0_fit, p0_fit = _fit_pass(snapped_vertical, c_init, p0_init, R0_init)

    # Check if freeing axis significantly improves fit when not forced vertical
    if snapped_vertical and axis_hint != "vertical":
        u_free, c_free, R0_free, p0_free = _fit_pass(False, c_fit, p0_fit, R0_fit)
        # Keep vertical snap unless free axis reduces error dramatically (>30%) and tilts > 8 deg
        kin_v = RigidKinematics("hinge", "shared_scene_world", tuple(c_fit), tuple(u_fit), tuple(p0_fit), tuple(_rotmat_to_quat_wxyz(R0_fit)), enforcement="hard")
        kin_f = RigidKinematics("hinge", "shared_scene_world", tuple(c_free), tuple(u_free), tuple(p0_free), tuple(_rotmat_to_quat_wxyz(R0_free)), enforcement="hard")
        rms_v = float(np.median(_trajectory_vertex_rms(all_P, kin_v.project_poses(all_P, unwrap=False)[0], local_pts)[0]))
        rms_f = float(np.median(_trajectory_vertex_rms(all_P, kin_f.project_poses(all_P, unwrap=False)[0], local_pts)[0]))
        if rms_f < 0.70 * rms_v and _rot_angle_deg(np.column_stack([u_fit, *_orthonormal_basis(u_fit)]), np.column_stack([u_free, *_orthonormal_basis(u_free)])) > 8.0:
            u_fit, c_fit, R0_fit, p0_fit = u_free, c_free, R0_free, p0_free
            snapped_vertical = False

    # Re-zero q=0 at the 5th percentile of inlier q (so q starts near 0 at the resting/closed end)
    kin_tmp = RigidKinematics(
        dof_type="hinge",
        frame="shared_scene_world",
        pivot_w=tuple(float(x) for x in c_fit),
        axis_w=tuple(float(x) for x in u_fit),
        base_pos_w=tuple(float(x) for x in p0_fit),
        base_quat_wxyz=tuple(float(x) for x in _rotmat_to_quat_wxyz(R0_fit)),
        enforcement="hard",
    )

    per_video: dict[str, dict[str, Any]] = {}
    inlier_qs: list[np.ndarray] = []
    inlier_vids: list[str] = []
    for v in vids:
        P = poses_by_video[v]
        w = weights_by_video[v]
        mask = w > 0.1
        if not mask.any():
            mask = np.ones(len(P), bool)
        proj, q_v = kin_tmp.project_poses(P, unwrap=True, clamp=False)
        v_rms, r_deg = _trajectory_vertex_rms(P[mask], proj[mask], local_pts)
        med_rms_ratio = float(np.median(v_rms) / max(extent, 1e-6))
        med_rot_deg = float(np.median(r_deg))
        is_inlier = (med_rms_ratio <= 0.10) and (med_rot_deg <= 12.0)
        per_video[v] = {
            "vertex_rms_ratio": round(med_rms_ratio, 4),
            "rot_off_axis_deg": round(med_rot_deg, 2),
            "q_min_deg": round(float(np.degrees(q_v[mask].min())), 2),
            "q_max_deg": round(float(np.degrees(q_v[mask].max())), 2),
            "travel_deg": round(float(np.degrees(np.ptp(q_v[mask]))), 2),
            "inlier": bool(is_inlier),
        }
        if is_inlier:
            inlier_vids.append(v)
            inlier_qs.append(q_v[mask])

    if not inlier_qs:
        return dict(
            ok=False,
            dof_type="hinge",
            inliers=[],
            inlier_fraction=0.0,
            per_video=per_video,
            vertex_rms_ratio=float(np.median([r["vertex_rms_ratio"] for r in per_video.values()])),
            rot_off_axis_deg=float(np.median([r["rot_off_axis_deg"] for r in per_video.values()])),
            travel_deg=0.0,
        )

    # Align q across inlier videos modulo 2*pi, then re-zero at 5th percentile
    ref_med = float(np.median(inlier_qs[0]))
    aligned_qs = []
    for q_arr in inlier_qs:
        shift = round((ref_med - float(np.median(q_arr))) / (2.0 * np.pi)) * (2.0 * np.pi)
        aligned_qs.append(q_arr + shift)
    cat_q = np.concatenate(aligned_qs)
    q_zero = float(np.percentile(cat_q, 5))
    T_zero = kin_tmp.pose_from_q(q_zero)
    q_lo = float(np.percentile(cat_q - q_zero, 1))
    q_hi = float(np.percentile(cat_q - q_zero, 99))
    travel_deg = float(np.degrees(max(q_hi - q_lo, 0.0)))

    # Pad q_range generously for P11 tracking freedom while blocking 180-deg flips
    pad = max(np.deg2rad(25.0), 0.25 * (q_hi - q_lo))
    q_min = max(q_lo - pad, -np.pi + 0.15)
    q_max = min(q_hi + pad, np.pi - 0.15)
    if q_max - q_min > 2.0 * np.pi - 0.35:
        q_min, q_max = q_lo - np.deg2rad(15.0), q_hi + np.deg2rad(15.0)

    kin = RigidKinematics(
        dof_type="hinge",
        frame="shared_scene_world",
        pivot_w=tuple(float(x) for x in c_fit),
        axis_w=tuple(float(x) for x in u_fit),
        base_pos_w=tuple(float(x) for x in T_zero[:3, 3]),
        base_quat_wxyz=tuple(float(x) for x in _rotmat_to_quat_wxyz(T_zero[:3, :3])),
        q_range=(float(q_min), float(q_max)),
        enforcement="hard",
    )
    med_rms = float(np.median([per_video[v]["vertex_rms_ratio"] for v in inlier_vids]))
    med_rot = float(np.median([per_video[v]["rot_off_axis_deg"] for v in inlier_vids]))
    return dict(
        ok=True,
        dof_type="hinge",
        kinematics=kin,
        snapped_vertical=snapped_vertical,
        inliers=inlier_vids,
        outliers=[v for v in vids if v not in inlier_vids],
        raw_turns={v: "I" for v in vids},
        inlier_fraction=round(len(inlier_vids) / max(len(vids), 1), 4),
        vertex_rms_ratio=round(med_rms, 4),
        rot_off_axis_deg=round(med_rot, 2),
        travel_deg=round(travel_deg, 2),
        q_observed_deg=[round(float(np.degrees(q_lo)), 2), round(float(np.degrees(q_hi)), 2)],
        q_range_deg=[round(float(np.degrees(q_min)), 2), round(float(np.degrees(q_max)), 2)],
        per_video=per_video,
    )


def _fit_slide_from_poses(
    poses_by_video: dict[str, np.ndarray],
    weights_by_video: dict[str, np.ndarray],
    local_pts: np.ndarray,
    extent: float,
    up_world: np.ndarray | None = None,
    axis_hint: str = "free",
) -> dict[str, Any]:
    """Robustly fit a shared 1-DoF prismatic slide in `shared_scene_world` across all videos."""
    vids = sorted(poses_by_video)
    up = _unit(up_world) if up_world is not None else np.array([0.0, 0.0, 1.0])

    # 1. Find consensus constant orientation R0 modulo 180-deg Klein box symmetries
    vid_R = {}
    for v in vids:
        w = weights_by_video[v]
        P = poses_by_video[v]
        mask = w > 0.1
        if not mask.any():
            mask = np.ones(len(P), bool)
        vid_R[v] = _chordal_mean_rotation(P[mask, :3, :3], w[mask])

    best_cluster: list[str] = []
    best_turns_s: dict[str, str] = {}
    for v0 in vids:
        cl: list[str] = []
        tmap: dict[str, str] = {}
        for v in vids:
            b_sn, b_ang = "I", 999.0
            for sn, S in _KLEIN_TURNS:
                ang = _rot_angle_deg(vid_R[v] @ S.T, vid_R[v0])
                if ang < b_ang:
                    b_sn, b_ang = sn, ang
            tmap[v] = b_sn
            if b_ang <= 15.0:
                cl.append(v)
        if len(cl) > len(best_cluster):
            best_cluster = cl
            best_turns_s = tmap
    if not best_cluster:
        best_cluster = list(vids)
        best_turns_s = {v: "I" for v in vids}

    R0 = _chordal_mean_rotation(
        np.stack([vid_R[v] @ _KLEIN_MAP[best_turns_s[v]].T for v in best_cluster], axis=0)
    )

    # Collect translations of consensus cluster
    pts = []
    wts = []
    for v in best_cluster:
        P = poses_by_video[v]
        w = weights_by_video[v]
        mask = w > 0.1
        if not mask.any():
            mask = np.ones(len(P), bool)
        pts.append(P[mask, :3, 3])
        wts.append(np.maximum(w[mask], 0.1))
    all_t = np.concatenate(pts, axis=0)
    all_w = np.concatenate(wts, axis=0)
    if len(all_t) < 3:
        return dict(ok=False, dof_type="slide", reason="insufficient frames")

    p_mean = np.average(all_t, axis=0, weights=all_w)
    centered = (all_t - p_mean) * np.sqrt(all_w)[:, None]
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    axis = _unit(Vt[0])
    if axis_hint == "horizontal":
        horiz = axis - float(axis @ up) * up
        if np.linalg.norm(horiz) > 0.5:
            axis = _unit(horiz)
    elif axis_hint == "vertical":
        axis = up.copy()
    if axis[int(np.argmax(np.abs(axis)))] < 0:
        axis = -axis

    # Re-zero at 5th percentile along axis
    s_vals = (all_t - p_mean) @ axis
    s_zero = float(np.percentile(s_vals, 5))
    p0 = p_mean + s_zero * axis

    kin_tmp = RigidKinematics(
        dof_type="slide",
        frame="shared_scene_world",
        axis_w=tuple(float(x) for x in axis),
        base_pos_w=tuple(float(x) for x in p0),
        base_quat_wxyz=tuple(float(x) for x in _rotmat_to_quat_wxyz(R0)),
        enforcement="hard",
    )

    per_video: dict[str, dict[str, Any]] = {}
    inlier_qs: list[np.ndarray] = []
    inlier_vids: list[str] = []
    raw_turns_s: dict[str, str] = {}
    for v in vids:
        P = poses_by_video[v]
        w = weights_by_video[v]
        mask = w > 0.1
        if not mask.any():
            mask = np.ones(len(P), bool)
        b_sn, b_rms, b_deg, b_qv = "I", 999.0, 999.0, np.zeros(len(P))
        for sn, S in _KLEIN_TURNS:
            ks = RigidKinematics(
                dof_type="slide",
                frame="shared_scene_world",
                axis_w=kin_tmp.axis_w,
                base_pos_w=kin_tmp.base_pos_w,
                base_quat_wxyz=tuple(float(x) for x in _rotmat_to_quat_wxyz(R0 @ S)),
                enforcement="hard",
            )
            proj_s, q_s = ks.project_poses(P, unwrap=False, clamp=False)
            v_rms, r_deg = _trajectory_vertex_rms(P[mask], proj_s[mask], local_pts)
            mr = float(np.median(v_rms) / max(extent, 1e-6))
            md = float(np.median(r_deg))
            if mr < b_rms:
                b_sn, b_rms, b_deg, b_qv = sn, mr, md, q_s
        is_inlier = (b_rms <= 0.08) and (b_deg <= 10.0)
        raw_turns_s[v] = b_sn
        per_video[v] = {
            "vertex_rms_ratio": round(b_rms, 4),
            "rot_spread_deg": round(b_deg, 2),
            "travel_ratio": round(float(np.ptp(b_qv[mask]) / max(extent, 1e-6)), 4),
            "symmetry_turn_raw": b_sn,
            "inlier": bool(is_inlier),
        }
        if is_inlier:
            inlier_vids.append(v)
            inlier_qs.append(b_qv[mask])

    if not inlier_qs:
        return dict(
            ok=False,
            dof_type="slide",
            inliers=[],
            inlier_fraction=0.0,
            per_video=per_video,
            vertex_rms_ratio=float(np.median([r["vertex_rms_ratio"] for r in per_video.values()])),
            rot_spread_deg=float(np.median([r["rot_spread_deg"] for r in per_video.values()])),
            travel_ratio=0.0,
        )

    cat_q = np.concatenate(inlier_qs)
    q_lo, q_hi = float(np.percentile(cat_q, 1)), float(np.percentile(cat_q, 99))
    travel_ratio = float(max(q_hi - q_lo, 0.0) / max(extent, 1e-6))
    pad = max(0.15 * extent, 0.25 * (q_hi - q_lo))
    kin = RigidKinematics(
        dof_type="slide",
        frame="shared_scene_world",
        axis_w=tuple(float(x) for x in axis),
        base_pos_w=tuple(float(x) for x in p0),
        base_quat_wxyz=tuple(float(x) for x in _rotmat_to_quat_wxyz(R0)),
        q_range=(float(q_lo - pad), float(q_hi + pad)),
        enforcement="hard",
    )
    med_rms = float(np.median([per_video[v]["vertex_rms_ratio"] for v in inlier_vids]))
    med_rot = float(np.median([per_video[v]["rot_spread_deg"] for v in inlier_vids]))
    return dict(
        ok=True,
        dof_type="slide",
        kinematics=kin,
        inliers=inlier_vids,
        outliers=[v for v in vids if v not in inlier_vids],
        raw_turns=raw_turns_s,
        inlier_fraction=round(len(inlier_vids) / max(len(vids), 1), 4),
        vertex_rms_ratio=round(med_rms, 4),
        rot_spread_deg=round(med_rot, 2),
        travel_ratio=round(travel_ratio, 4),
        q_range=[round(float(q_lo - pad), 4), round(float(q_hi + pad), 4)],
        per_video=per_video,
    )


def fit_batch_kinematics(
    poses_by_video: dict[str, np.ndarray],
    mesh_extent: float,
    *,
    weights_by_video: dict[str, np.ndarray] | None = None,
    mesh_vertices: np.ndarray | None = None,
    up_world: np.ndarray | None = None,
    hint: dict[str, Any] | None = None,
) -> RigidKinematics:
    """Fit and select single-rigid-body kinematic manifold (`free` | `hinge` | `slide`) in `shared_scene_world`.

    100% general geometric model selection optionally guided (and quantitatively validated!)
    by a P1 visual `kinematics_hint`:
      hint = {"dof_type": "free"|"hinge"|"slide", "axis_hint": "vertical"|"horizontal"|"free", ...}
    """
    if not poses_by_video:
        return RigidKinematics.free(source="default_free", hint=hint, fit_report={"reason": "no videos"})
    weights = {
        v: (
            np.asarray(weights_by_video[v], dtype=np.float64)
            if (weights_by_video and v in weights_by_video)
            else np.ones(len(P), dtype=np.float64)
        )
        for v, P in poses_by_video.items()
    }
    local_pts = _sample_local_corners(mesh_vertices, mesh_extent)
    hint_clean = dict(hint) if isinstance(hint, dict) else None
    hint_dof = str((hint_clean or {}).get("dof_type") or "").strip().lower()
    hint_axis = str((hint_clean or {}).get("axis_hint") or "free").strip().lower()
    if hint_axis not in AXIS_HINTS:
        hint_axis = "free"

    hinge = _fit_hinge_from_poses(
        poses_by_video, weights, local_pts, mesh_extent, up_world=up_world,
        axis_hint=hint_axis if hint_dof == "hinge" else "free",
    )
    slide = _fit_slide_from_poses(
        poses_by_video, weights, local_pts, mesh_extent, up_world=up_world,
        axis_hint=hint_axis if hint_dof == "slide" else "free",
    )

    def _compact(res: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in res.items() if k != "kinematics"}

    report: dict[str, Any] = {
        "hint": hint_clean,
        "hinge_fit": _compact(hinge),
        "slide_fit": _compact(slide),
    }

    # Explicit strong geometric checks (zero category names)
    hinge_strong = bool(
        hinge.get("ok")
        and hinge["travel_deg"] >= 18.0
        and hinge["rot_off_axis_deg"] <= 6.0
        and hinge["vertex_rms_ratio"] <= 0.06
        and hinge["inlier_fraction"] >= 0.45
    )
    hinge_hinted = bool(
        hint_dof == "hinge"
        and hinge.get("ok")
        and hinge["travel_deg"] >= 12.0
        and hinge["rot_off_axis_deg"] <= 10.0
        and hinge["vertex_rms_ratio"] <= 0.10
        and (
            hinge["inlier_fraction"] >= 0.30
            or (len(hinge.get("inliers") or []) >= 4 and hinge["vertex_rms_ratio"] <= 0.08)
        )
    )
    slide_strong = bool(
        slide.get("ok")
        and slide["travel_ratio"] >= 0.15
        and slide["rot_spread_deg"] <= 5.0
        and slide["vertex_rms_ratio"] <= 0.05
        and slide["inlier_fraction"] >= 0.45
    )
    slide_hinted = bool(
        hint_dof == "slide"
        and slide.get("ok")
        and slide["travel_ratio"] >= 0.10
        and slide["rot_spread_deg"] <= 8.0
        and slide["vertex_rms_ratio"] <= 0.08
        and slide["inlier_fraction"] >= 0.30
    )

    chosen = "free"
    source = "batch_auto"
    if hinge_hinted and not slide_strong:
        chosen, source = "hinge", "hint_guided"
    elif slide_hinted and not hinge_strong:
        chosen, source = "slide", "hint_guided"
    elif hinge_strong and not slide_strong:
        chosen, source = "hinge", "batch_auto"
    elif slide_strong and not hinge_strong:
        chosen, source = "slide", "batch_auto"
    elif hinge_strong and slide_strong:
        if hinge["vertex_rms_ratio"] <= slide["vertex_rms_ratio"]:
            chosen, source = "hinge", "batch_auto"
        else:
            chosen, source = "slide", "batch_auto"

    report["selected"] = chosen
    report["selection_source"] = source

    if chosen == "hinge":
        k = hinge["kinematics"]
        return RigidKinematics(
            dof_type="hinge",
            frame=k.frame,
            pivot_w=k.pivot_w,
            axis_w=k.axis_w,
            base_pos_w=k.base_pos_w,
            base_quat_wxyz=k.base_quat_wxyz,
            q_range=k.q_range,
            enforcement="hard",
            source=source,
            hint=hint_clean,
            fit_report=report,
        )
    if chosen == "slide":
        k = slide["kinematics"]
        return RigidKinematics(
            dof_type="slide",
            frame=k.frame,
            pivot_w=None,
            axis_w=k.axis_w,
            base_pos_w=k.base_pos_w,
            base_quat_wxyz=k.base_quat_wxyz,
            q_range=k.q_range,
            enforcement="hard",
            source=source,
            hint=hint_clean,
            fit_report=report,
        )
    return RigidKinematics.free(frame="shared_scene_world", source=source, hint=hint_clean, fit_report=report)


# --------------------------------------------------------------------------------------
# 1-DoF Silhouette + Depth Seed Recovery (eliminates 180-deg flips & drift before P11!)
# --------------------------------------------------------------------------------------


def _score_1dof_frame(
    renderer,
    pose_cam: np.ndarray,
    K: np.ndarray,
    mask: np.ndarray,
    people: np.ndarray,
    depth: np.ndarray | None,
    extent: float,
) -> tuple[float, float]:
    """Return (combined_score, mask_iou) for one candidate camera-frame pose."""
    rendered_depth = renderer.render(pose_cam, K)[0]
    rend = rendered_depth > 0
    vis = ~people
    m_vis = mask & vis
    r_vis = rend & vis
    inter = int((m_vis & r_vis).sum())
    union = int((m_vis | r_vis).sum())
    iou = float(inter / union) if union > 0 else 0.0
    score = iou
    if depth is not None and inter >= 16:
        both = m_vis & r_vis & (depth > 0) & np.isfinite(depth)
        if int(both.sum()) >= 16:
            d_err = float(np.median(np.abs(rendered_depth[both] - depth[both])))
            depth_term = math.exp(-d_err / max(0.25 * extent, 1e-4))
            score = 0.80 * iou + 0.20 * depth_term
    return score, iou


def recover_seed_trajectory_1dof(
    kin_src: RigidKinematics,
    poses_world_raw: np.ndarray,
    c2w: np.ndarray,
    K: np.ndarray,
    masks: np.ndarray,
    people: np.ndarray,
    mesh_vertices: np.ndarray,
    mesh_faces: np.ndarray,
    scale: float,
    *,
    depth: np.ndarray | None = None,
    force_global_sweep: bool = False,
    n_grid: int = 49,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Project (and globally re-seed if flipped/lost) a video's seed onto the exact 1-DoF manifold.

    Returns (poses_world_1dof (N, 4, 4), q_1dof (N,), diagnostics_dict).
    """
    from .asset_fit.fit import RayRenderer

    if not kin_src.is_constrained:
        raise ValueError("recover_seed_trajectory_1dof requires constrained 1-DoF kinematics")
    n = len(poses_world_raw)
    w2c = np.linalg.inv(c2w)
    h, w = masks.shape[1], masks.shape[2]
    extent = float(np.ptp(mesh_vertices, axis=0).max()) * float(scale)
    renderer = RayRenderer(mesh_vertices, mesh_faces, float(scale), (w, h))

    # Determine search bounds
    if kin_src.q_range is not None:
        q_lo, q_hi = kin_src.q_range
    elif kin_src.dof_type == "hinge":
        q_lo, q_hi = -np.pi * 0.75, np.pi * 0.75
    else:
        q_lo, q_hi = -2.0 * extent, 2.0 * extent

    # Evaluate naive 1-DoF projection first on sampled visible frames
    proj_naive, q_naive = kin_src.project_poses(poses_world_raw, unwrap=True, clamp=True)
    mask_areas = masks.reshape(n, -1).sum(axis=1)
    visible = np.flatnonzero(mask_areas >= 32)
    if len(visible) == 0:
        return proj_naive, q_naive, {"mode": "no_visible_mask", "median_iou_before": 0.0, "median_iou_after": 0.0}

    sample_stride = max(1, len(visible) // 18)
    keyframes = visible[::sample_stride]
    if visible[-1] not in keyframes:
        keyframes = np.append(keyframes, visible[-1])

    naive_scores = []
    naive_ious = []
    for f in keyframes:
        d_f = depth[f] if depth is not None else None
        s_val, iou = _score_1dof_frame(renderer, w2c[f] @ proj_naive[f], K[f], masks[f] > 0, people[f] > 0, d_f, extent)
        naive_scores.append(s_val)
        naive_ious.append(iou)
    med_naive_score = float(np.median(naive_scores))
    med_naive_iou = float(np.median(naive_ious))

    # Run dense 1-DoF global sweep on keyframes if naive projection is poor OR forced
    need_sweep = bool(force_global_sweep or med_naive_iou < 0.72)
    q_grid = np.linspace(q_lo, q_hi, max(17, int(n_grid)))
    poses_grid = kin_src.poses_from_q(q_grid)  # (G, 4, 4)

    if need_sweep:
        # Dynamic programming over keyframes for smooth + globally optimal 1-DoF path
        G = len(q_grid)
        scores = np.zeros((len(keyframes), G), dtype=np.float64)
        for ki, f in enumerate(keyframes):
            m_f = masks[f] > 0
            p_f = people[f] > 0
            d_f = depth[f] if depth is not None else None
            w2c_f = w2c[f]
            K_f = K[f]
            for gi in range(G):
                s_val, _ = _score_1dof_frame(renderer, w2c_f @ poses_grid[gi], K_f, m_f, p_f, d_f, extent)
                scores[ki, gi] = s_val

        # Viterbi / DP with mild smoothness preference (prevents jumping between symmetric silhouettes)
        step_scale = max(float(q_hi - q_lo) / 6.0, 1e-4)
        dp = np.full((len(keyframes), G), -1e9, dtype=np.float64)
        back = np.zeros((len(keyframes), G), dtype=np.int64)
        dp[0] = scores[0]
        dq_mat = np.abs(q_grid[:, None] - q_grid[None, :])
        for ki in range(1, len(keyframes)):
            dt_scale = max(1.0, float(keyframes[ki] - keyframes[ki - 1]) / 10.0)
            pen = 0.06 * (dq_mat / (step_scale * dt_scale)) ** 2
            cand = dp[ki - 1][:, None] - pen
            best_prev = np.argmax(cand, axis=0)
            dp[ki] = scores[ki] + cand[best_prev, np.arange(G)]
            back[ki] = best_prev

        path_idx = np.zeros(len(keyframes), dtype=np.int64)
        path_idx[-1] = int(np.argmax(dp[-1]))
        for ki in range(len(keyframes) - 2, -1, -1):
            path_idx[ki] = back[ki + 1, path_idx[ki + 1]]

        # Local golden/ternary refinement around each chosen keyframe q
        dq_step = float(q_grid[1] - q_grid[0])
        q_kf = np.empty(len(keyframes), dtype=np.float64)
        for ki, f in enumerate(keyframes):
            q_best = float(q_grid[path_idx[ki]])
            m_f = masks[f] > 0
            p_f = people[f] > 0
            d_f = depth[f] if depth is not None else None
            lo_k, hi_k = max(q_lo, q_best - dq_step), min(q_hi, q_best + dq_step)
            sub_q = np.linspace(lo_k, hi_k, 9)
            best_s = -1.0
            for sq in sub_q:
                s_val, _ = _score_1dof_frame(
                    renderer, w2c[f] @ kin_src.pose_from_q(float(sq)), K[f], m_f, p_f, d_f, extent
                )
                if s_val > best_s:
                    best_s = s_val
                    q_best = float(sq)
            q_kf[ki] = q_best

        # Smooth PCHIP / linear interpolation across all frames
        q_swept = np.interp(np.arange(n, dtype=np.float64), keyframes.astype(np.float64), q_kf)
        # Light local refinement every frame? Fast: evaluate every frame on small 5-point window around q_swept
        step_fine = max(dq_step * 0.35, np.deg2rad(1.0) if kin_src.dof_type == "hinge" else 0.008 * extent)
        q_refined = q_swept.copy()
        for f in visible:
            m_f = masks[f] > 0
            p_f = people[f] > 0
            d_f = depth[f] if depth is not None else None
            cands = np.clip(q_swept[f] + np.linspace(-step_fine, step_fine, 5), q_lo, q_hi)
            best_s, best_q = -1.0, float(q_swept[f])
            for cq in cands:
                s_val, _ = _score_1dof_frame(
                    renderer, w2c[f] @ kin_src.pose_from_q(float(cq)), K[f], m_f, p_f, d_f, extent
                )
                if s_val > best_s:
                    best_s, best_q = s_val, float(cq)
            q_refined[f] = best_q
        if len(visible) < n:
            q_refined = np.interp(np.arange(n, dtype=np.float64), visible.astype(np.float64), q_refined[visible])
        # Mild temporal median+box smoothing in 1D q
        if n >= 5:
            from scipy.ndimage import median_filter
            q_refined = median_filter(q_refined, size=3, mode="nearest")

        swept_poses = kin_src.poses_from_q(q_refined)
        swept_pairs = [
            _score_1dof_frame(renderer, w2c[f] @ swept_poses[f], K[f], masks[f] > 0, people[f] > 0, depth[f] if depth is not None else None, extent)
            for f in keyframes
        ]
        med_swept_score = float(np.median([p[0] for p in swept_pairs]))
        med_swept_iou = float(np.median([p[1] for p in swept_pairs]))
        if med_swept_score >= med_naive_score - 0.01 or med_swept_iou >= med_naive_iou - 0.01:
            return swept_poses, q_refined, {
                "mode": "1dof_global_sweep",
                "median_iou_before": round(med_naive_iou, 4),
                "median_iou_after": round(med_swept_iou, 4),
                "q_min": round(float(q_refined.min()), 4),
                "q_max": round(float(q_refined.max()), 4),
            }

    return proj_naive, q_naive, {
        "mode": "1dof_direct_project",
        "median_iou_before": round(med_naive_iou, 4),
        "median_iou_after": round(med_naive_iou, 4),
        "q_min": round(float(q_naive.min()), 4),
        "q_max": round(float(q_naive.max()), 4),
    }


# --------------------------------------------------------------------------------------
# Universal 180-deg Klein Symmetry-Branch Disambiguation for Nearly-Symmetric 1-DoF Bodies
# --------------------------------------------------------------------------------------


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Compute weighted quantile `q` in [0, 1] for 1D arrays."""
    order = np.argsort(values)
    v = values[order]
    w = np.maximum(weights[order], 0.0)
    cw = np.cumsum(w)
    tot = float(cw[-1]) if len(cw) else 0.0
    if tot <= 1e-12:
        return float(np.quantile(values, q))
    return float(np.interp(q * tot, cw, v))


def _detect_asymmetric_protrusion(
    mesh_verts: np.ndarray,
    mesh_faces: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Detect a localized 3D relief/protrusion outside the area-weighted [p5, p95] core box of any mesh.

    Category-agnostic and tessellation-invariant: finds handles, knobs, latches, levers, spouts,
    etc. purely from 3D geometry. Returns None if the mesh has no significant localized asymmetric relief.
    """
    V = np.asarray(mesh_verts, dtype=np.float64)
    if V.ndim != 2 or V.shape[1] != 3 or len(V) < 16:
        return None
    ext = float(np.ptp(V, axis=0).max())
    if ext <= 1e-8:
        return None
    if mesh_faces is not None and len(mesh_faces) >= 4:
        F = np.asarray(mesh_faces, dtype=np.int64)
        tri = V[F]
        areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        pts = tri.reshape(-1, 3)
        wts = np.repeat(areas / 3.0, 3)
        q05 = np.array([_weighted_quantile(pts[:, d], wts, 0.05) for d in range(3)], dtype=np.float64)
        q15 = np.array([_weighted_quantile(pts[:, d], wts, 0.15) for d in range(3)], dtype=np.float64)
        q85 = np.array([_weighted_quantile(pts[:, d], wts, 0.85) for d in range(3)], dtype=np.float64)
        q95 = np.array([_weighted_quantile(pts[:, d], wts, 0.95) for d in range(3)], dtype=np.float64)
    else:
        q05, q15, q85, q95 = np.percentile(V, [5.0, 15.0, 85.0, 95.0], axis=0)
    # Linear tail extrapolation eliminates false edge overhang on uniform box/slab faces
    # while tightly hugging flat/curved body walls next to protruding handles/knobs/spouts!
    core_lo = np.maximum(V.min(axis=0), q05 - 0.6 * np.maximum(q15 - q05, 0.0))
    core_hi = np.minimum(V.max(axis=0), q95 + 0.6 * np.maximum(q95 - q85, 0.0))
    c_core = 0.5 * (core_lo + core_hi)
    out_vecs = np.where(V < core_lo[None, :], V - core_lo[None, :], np.where(V > core_hi[None, :], V - core_hi[None, :], 0.0))
    prot = np.linalg.norm(out_vecs, axis=1)
    prot_mask = prot > 0.004 * ext
    if int(prot_mask.sum()) < 8 or float(prot.max()) <= 0.005 * ext:
        return None
    thr = float(np.percentile(prot[prot_mask], 65.0))
    top_idx = np.flatnonzero(prot >= thr)
    if len(top_idx) < 4:
        return None
    top_out = out_vecs[top_idx]
    mean_out = top_out.mean(axis=0)
    mean_out_norm = float(np.linalg.norm(mean_out))
    avg_len = float(np.linalg.norm(top_out, axis=1).mean())
    coherence = mean_out_norm / max(avg_len, 1e-9)
    feat_center = V[top_idx].mean(axis=0)
    feat_offset = feat_center - c_core
    if coherence < 0.45 or float(np.linalg.norm(feat_offset)) < 0.02 * ext:
        return None
    return dict(
        c_core=c_core,
        extent=ext,
        top_idx=top_idx,
        feat_center=feat_center,
        feat_dir=mean_out / max(mean_out_norm, 1e-9),
        coherence=coherence,
        max_prot_ratio=float(prot.max() / ext),
    )


def _pivot_outside_mesh_ratio(kin: RigidKinematics, mesh_verts_shared: np.ndarray) -> float:
    """Minimum distance from a hinge axis line to the object's 3D AABB at q=0, divided by mesh extent.

    Physical hinges attach to or near the body (ratio ~ 0.0-0.08); phantom Necker-cube mirror pivots
    floating in empty air far outside the mesh have large ratios (0.3-0.6+).
    """
    if kin.dof_type != "hinge" or kin.pivot_w is None:
        return 0.0
    V = np.asarray(mesh_verts_shared, dtype=np.float64)
    ext = float(np.ptp(V, axis=0).max())
    if ext <= 1e-8:
        return 0.0
    bmin, bmax = V.min(axis=0), V.max(axis=0)
    T0 = kin.pose_from_q(0.0)
    piv_loc = T0[:3, :3].T @ (kin.pivot - T0[:3, 3])
    ax_loc = T0[:3, :3].T @ kin.axis
    ts = np.linspace(-ext, ext, 81)
    pts = piv_loc[None, :] + ts[:, None] * ax_loc[None, :]
    out = np.maximum(0.0, np.maximum(bmin[None, :] - pts, pts - bmax[None, :]))
    return float(np.linalg.norm(out, axis=1).min() / ext)


def _refine_kinematics_multiview_2d(
    kin: RigidKinematics,
    fixed_frames: list[dict[str, Any]],
    mesh_verts_raw: np.ndarray,
    mesh_faces: np.ndarray,
    shared_scale: float,
) -> tuple[RigidKinematics, dict[str, Any]]:
    """Direct multi-view 2D silhouette + boundary refinement of a locked 1-DoF manifold (`hinge` or `slide`).

    Eliminates monocular depth-stretch pivot bias from noisy raw 6-DoF seeds (e.g. edge-on closed frames
    pulling a hinge pin several cm outside the mesh boundary):
      - Step A (`hinge`): projects an out-of-body pivot back onto the mesh AABB `[bmin, bmax]` while holding
        the best-conditioned (largest visible area) pose exact, keeping whichever improves multi-view 2D loss.
      - Step B (`hinge` / `slide`): 3-round coupled Nelder-Mead refinement over shared manifold geometry with
        fast 3-point local `q` adaptation per frame (breaking the frozen-`q` coupling valley) against
        `1 - IoU + 6 * boundary_distance_error + 0.5 * pivot_outside_ratio`.
    """
    import cv2
    from scipy.optimize import minimize
    from .asset_fit.fit import RayRenderer

    if not kin.is_constrained or len(fixed_frames) < 3:
        return kin, {"refined": False, "reason": "unconstrained_or_too_few_frames"}

    V_sh = np.asarray(mesh_verts_raw, dtype=np.float64) * float(shared_scale)
    ext_sh = float(np.ptp(V_sh, axis=0).max())
    bmin, bmax = V_sh.min(axis=0), V_sh.max(axis=0)
    q_lo, q_hi = kin.q_range if kin.q_range is not None else (-1.5, 1.5)

    # Precompute distance transforms & RayRenderers once
    rr_cache: dict[tuple[float, int, int], RayRenderer] = {}
    prep: list[dict[str, Any]] = []
    for ff in fixed_frames:
        mf = ff["mask"] > 0
        pf = ff["people"] > 0
        vis = ~pf
        m_vis = mf & vis
        m_area = int(m_vis.sum())
        if m_area < 64:
            continue
        H, W = mf.shape
        sc = float(ff["scale_src"])
        rkey = (round(sc, 6), W, H)
        rr = rr_cache.get(rkey)
        if rr is None:
            rr = RayRenderer(mesh_verts_raw, mesh_faces, sc, (W, H))
            rr_cache[rkey] = rr
        dt_out = cv2.distanceTransform((~mf).astype(np.uint8), cv2.DIST_L2, 3)
        dt_in = cv2.distanceTransform(mf.astype(np.uint8), cv2.DIST_L2, 3)
        ys, xs = np.nonzero(mf)
        diag = max(float(np.hypot(np.ptp(xs), np.ptp(ys))), 10.0)
        prep.append(dict(
            vid=ff["vid"], reg=ff["reg"], w2c=ff["w2c"], K=ff["K"], sc=sc, rr=rr,
            vis=vis, m_vis=m_vis, m_area=m_area, dt_out=dt_out, dt_in=dt_in, diag=diag,
            q=float(ff["q"]),
        ))
    if len(prep) < 3:
        return kin, {"refined": False, "reason": "insufficient_visible_frames"}

    def _frame_loss(fr: dict[str, Any], ks: RigidKinematics, qv: float) -> tuple[float, float]:
        Tc = fr["w2c"] @ ks.pose_from_q(qv)
        rd = fr["rr"].render(Tc, fr["K"])[0]
        r_vis = (rd > 0) & fr["vis"]
        m_vis = fr["m_vis"]
        inter = int((m_vis & r_vis).sum())
        union = int((m_vis | r_vis).sum())
        iou = float(inter / max(union, 1))
        b_err = (
            float(fr["dt_out"][r_vis & ~m_vis].sum()) + float(fr["dt_in"][m_vis & ~r_vis].sum())
        ) / (fr["m_area"] * fr["diag"])
        return (1.0 - iou) + 6.0 * b_err, iou

    def _solve_qs(kk: RigidKinematics, qs_in: np.ndarray, dq_span: float, n_pts: int = 13) -> tuple[np.ndarray, float, float]:
        k_by_v: dict[str, RigidKinematics] = {}
        qs_out = qs_in.copy()
        losses, ious = [], []
        for i, fr in enumerate(prep):
            ks = k_by_v.get(fr["vid"])
            if ks is None:
                ks = kk.to_source_world(fr["reg"])
                k_by_v[fr["vid"]] = ks
            grid = np.clip(qs_in[i] + np.linspace(-dq_span, dq_span, n_pts), q_lo, q_hi)
            best_l, best_q, best_i = 1e9, float(qs_in[i]), 0.0
            for qv in grid:
                lv, iv = _frame_loss(fr, ks, float(qv))
                if lv < best_l:
                    best_l, best_q, best_i = lv, float(qv), iv
            qs_out[i] = best_q
            losses.append(best_l)
            ious.append(best_i)
        piv_pen = 0.50 * _pivot_outside_mesh_ratio(kk, V_sh) if kk.dof_type == "hinge" else 0.0
        return qs_out, float(np.mean(losses)) + piv_pen, float(np.mean(ious))

    qs_cur = np.array([fr["q"] for fr in prep], dtype=np.float64)
    qs_cur, loss_init, iou_init = _solve_qs(kin, qs_cur, dq_span=0.12 if kin.dof_type == "hinge" else 0.08 * ext_sh, n_pts=11)
    piv_out_init = _pivot_outside_mesh_ratio(kin, V_sh) if kin.dof_type == "hinge" else 0.0
    kin_cur = kin

    # Step A (hinge): physical mesh-boundary pivot projection anchored at largest-visible-area angle
    snapped = False
    if kin.dof_type == "hinge" and piv_out_init > 0.005:
        areas = np.array([fr["m_area"] for fr in prep], dtype=np.float64)
        top_idx = np.argsort(areas)[max(0, int(0.65 * len(areas))) :]
        q_anc = float(np.median(qs_cur[top_idx]))
        T_anc = kin.pose_from_q(q_anc)
        c_loc = T_anc[:3, :3].T @ (kin.pivot - T_anc[:3, 3])
        c_loc_clamped = np.clip(c_loc, bmin, bmax)
        piv_snap = T_anc[:3, 3] + T_anc[:3, :3] @ c_loc_clamped
        R_m_anc = _rodrigues(kin.axis, -q_anc)
        p0_snap = piv_snap + R_m_anc @ (T_anc[:3, 3] - piv_snap)
        R0_snap = R_m_anc @ T_anc[:3, :3]
        kin_snap = RigidKinematics(
            dof_type="hinge",
            frame=kin.frame,
            pivot_w=tuple(float(v) for v in piv_snap),
            axis_w=kin.axis_w,
            base_pos_w=tuple(float(v) for v in p0_snap),
            base_quat_wxyz=tuple(float(v) for v in _rotmat_to_quat_wxyz(R0_snap)),
            q_range=kin.q_range,
            enforcement=kin.enforcement,
            source=kin.source,
            hint=kin.hint,
            fit_report=dict(kin.fit_report),
        )
        qs_snap, loss_snap, _ = _solve_qs(kin_snap, qs_cur, dq_span=0.25, n_pts=15)
        if loss_snap <= loss_init + 0.015:
            kin_cur = kin_snap
            qs_cur = qs_snap
            snapped = True

    # Step B: Multi-round coupled 2D silhouette + boundary Nelder-Mead refinement
    u = kin_cur.axis
    e1, e2 = _orthonormal_basis(u)
    if kin_cur.dof_type == "hinge":
        rounds = [(0.22, 0.05, 0.055, 80), (0.12, 0.03, 0.035, 80), (0.06, 0.015, 0.018, 70)]
        for dq_span, step_f, dq_in, maxfev in rounds:
            qs_cur, _, _ = _solve_qs(kin_cur, qs_cur, dq_span=dq_span, n_pts=13)
            piv_b = kin_cur.pivot.copy()
            p0_b = kin_cur.base_pos.copy()
            q_wxyz = kin_cur.base_quat_wxyz

            def _make_h(x: np.ndarray) -> RigidKinematics:
                piv = piv_b + x[0] * e1 + x[1] * e2 + x[4] * u
                p0 = p0_b + (x[0] + x[2]) * e1 + (x[1] + x[3]) * e2 + x[4] * u
                return RigidKinematics(
                    dof_type="hinge",
                    frame=kin_cur.frame,
                    pivot_w=tuple(float(v) for v in piv),
                    axis_w=kin_cur.axis_w,
                    base_pos_w=tuple(float(v) for v in p0),
                    base_quat_wxyz=q_wxyz,
                    q_range=kin_cur.q_range,
                    enforcement=kin_cur.enforcement,
                    source=kin_cur.source,
                    hint=kin_cur.hint,
                    fit_report=dict(kin_cur.fit_report),
                )

            def _obj_h(x: np.ndarray) -> float:
                kk = _make_h(x)
                piv_out = _pivot_outside_mesh_ratio(kk, V_sh)
                k_by_v: dict[str, RigidKinematics] = {}
                tot = 0.0
                for i, fr in enumerate(prep):
                    ks = k_by_v.get(fr["vid"])
                    if ks is None:
                        ks = kk.to_source_world(fr["reg"])
                        k_by_v[fr["vid"]] = ks
                    q0 = float(qs_cur[i])
                    tot += min(
                        _frame_loss(fr, ks, float(np.clip(q0 + dq, q_lo, q_hi)))[0]
                        for dq in (-dq_in, 0.0, dq_in)
                    )
                return tot / len(prep) + 0.50 * piv_out + 8.0 * max(0.0, float(np.linalg.norm(x)) - 0.14 * ext_sh)

            s = step_f * ext_sh
            res = minimize(
                _obj_h,
                np.zeros(5),
                method="Nelder-Mead",
                options={"initial_simplex": np.vstack([np.zeros(5), np.eye(5) * s]), "maxfev": maxfev, "xatol": 1e-3, "fatol": 1e-4},
            )
            kin_cand = _make_h(res.x)
            qs_cand, loss_cand, _ = _solve_qs(kin_cand, qs_cur, dq_span=dq_span * 0.6, n_pts=11)
            _, loss_prev, _ = _solve_qs(kin_cur, qs_cur, dq_span=dq_span * 0.25, n_pts=5)
            if loss_cand < loss_prev:
                kin_cur = kin_cand
                qs_cur = qs_cand
    else:
        # Prismatic slide: 2D refinement over perpendicular base position offset (2 DOF)
        for dq_span, step_f, dq_in, maxfev in [(0.12 * ext_sh, 0.04, 0.04 * ext_sh, 55), (0.06 * ext_sh, 0.02, 0.02 * ext_sh, 55)]:
            qs_cur, _, _ = _solve_qs(kin_cur, qs_cur, dq_span=dq_span, n_pts=11)
            p0_b = kin_cur.base_pos.copy()
            q_wxyz = kin_cur.base_quat_wxyz

            def _make_s(x: np.ndarray) -> RigidKinematics:
                p0 = p0_b + x[0] * e1 + x[1] * e2
                return RigidKinematics(
                    dof_type="slide",
                    frame=kin_cur.frame,
                    pivot_w=None,
                    axis_w=kin_cur.axis_w,
                    base_pos_w=tuple(float(v) for v in p0),
                    base_quat_wxyz=q_wxyz,
                    q_range=kin_cur.q_range,
                    enforcement=kin_cur.enforcement,
                    source=kin_cur.source,
                    hint=kin_cur.hint,
                    fit_report=dict(kin_cur.fit_report),
                )

            def _obj_s(x: np.ndarray) -> float:
                kk = _make_s(x)
                k_by_v: dict[str, RigidKinematics] = {}
                tot = 0.0
                for i, fr in enumerate(prep):
                    ks = k_by_v.get(fr["vid"])
                    if ks is None:
                        ks = kk.to_source_world(fr["reg"])
                        k_by_v[fr["vid"]] = ks
                    q0 = float(qs_cur[i])
                    tot += min(
                        _frame_loss(fr, ks, float(np.clip(q0 + dq, q_lo, q_hi)))[0]
                        for dq in (-dq_in, 0.0, dq_in)
                    )
                return tot / len(prep) + 8.0 * max(0.0, float(np.linalg.norm(x)) - 0.14 * ext_sh)

            s = step_f * ext_sh
            res = minimize(
                _obj_s,
                np.zeros(2),
                method="Nelder-Mead",
                options={"initial_simplex": np.vstack([np.zeros(2), np.eye(2) * s]), "maxfev": maxfev, "xatol": 1e-3, "fatol": 1e-4},
            )
            kin_cand = _make_s(res.x)
            qs_cand, loss_cand, _ = _solve_qs(kin_cand, qs_cur, dq_span=dq_span * 0.6, n_pts=9)
            _, loss_prev, _ = _solve_qs(kin_cur, qs_cur, dq_span=dq_span * 0.25, n_pts=5)
            if loss_cand < loss_prev:
                kin_cur = kin_cand
                qs_cur = qs_cand

    _, loss_final, iou_final = _solve_qs(kin_cur, qs_cur, dq_span=0.05 if kin_cur.dof_type == "hinge" else 0.03 * ext_sh, n_pts=9)
    piv_out_final = _pivot_outside_mesh_ratio(kin_cur, V_sh) if kin_cur.dof_type == "hinge" else 0.0
    if loss_final > loss_init + 1e-4:
        return kin, dict(
            refined=False,
            reason="no_improvement",
            loss_before=round(loss_init, 4),
            loss_after=round(loss_final, 4),
        )
    rep = dict(
        refined=True,
        boundary_snapped=snapped,
        n_frames=len(prep),
        loss_before=round(loss_init, 4),
        loss_after=round(loss_final, 4),
        mean_iou_before=round(iou_init, 4),
        mean_iou_after=round(iou_final, 4),
        pivot_outside_before=round(piv_out_init, 4),
        pivot_outside_after=round(piv_out_final, 4),
    )
    kin_cur.fit_report["multiview_2d_refinement"] = rep
    return kin_cur, rep


def _select_best_symmetry_branch(
    kin: RigidKinematics,
    poses_shared: dict[str, np.ndarray],
    mesh_verts_raw: np.ndarray,
    mesh_faces: np.ndarray,
    shared_scale: float,
    samples: list[dict[str, Any]],
) -> tuple[RigidKinematics, dict[str, Any]]:
    """Disambiguate 180-deg Klein-group box-symmetry flips (`I`, `Rx`, `Ry`, `Rz`) on a 1-DoF manifold.

    For each discrete turn `S_k`, keeps the core slab on the EXACT same 3D trajectory via
    `R0_k = R0 @ S_k`, `p0_k = p0 + R0 @ (c_core - S_k @ c_core)` (algebraically invariant
    for every `q`), and scores candidates using:
      1. Silhouette IoU preservation (rejects flips on asymmetric silhouettes)
      2. Camera-facing visibility of the protruding 3D feature (`feat_dir` toward camera)
      3. Appearance contrast at projected feature pixels vs visible object mask median (when RGB available)
      4. Hinge lever arm from pivot to protruding feature (for `hinge` only: handles sit on the free edge)

    Each entry in `samples` is a dict:
      `{"q": float, "reg": dict, "w2c": (4,4), "K": (3,3), "scale_src": float,
        "mask": (H,W) bool, "people": (H,W) bool, "rgb": (H,W,3) uint8 | None}`
    """
    from .asset_fit.fit import RayRenderer

    if not kin.is_constrained or not samples:
        return kin, {"checked": False, "reason": "unconstrained_or_no_samples", "selected_turn": "I"}

    V_sh = np.asarray(mesh_verts_raw, dtype=np.float64) * float(shared_scale)
    feat = _detect_asymmetric_protrusion(V_sh, mesh_faces=mesh_faces)
    if feat is None:
        return kin, {"checked": False, "reason": "no_asymmetric_protrusion", "selected_turn": "I"}

    c_core = feat["c_core"]
    ext = feat["extent"]
    top_idx = feat["top_idx"]
    feat_c_sh = feat["feat_center"]
    feat_c_raw = feat_c_sh / float(shared_scale)
    V_top_raw = np.asarray(mesh_verts_raw, dtype=np.float64)[top_idx]
    feat_dir = feat["feat_dir"]

    R0 = kin.pose_from_q(0.0)[:3, :3]
    p0 = kin.base_pos.copy()

    # Cache RayRenderers by (scale_src, W, H)
    renderers: dict[tuple[float, int, int], RayRenderer] = {}
    cand_kin: dict[str, RigidKinematics] = {}
    raw_metrics: dict[str, dict[str, float]] = {}

    for name, S in _KLEIN_TURNS:
        R0_k = R0 @ S
        p0_k = p0 + R0 @ (c_core - S @ c_core)
        kk = RigidKinematics(
            dof_type=kin.dof_type,
            frame=kin.frame,
            pivot_w=kin.pivot_w,
            axis_w=kin.axis_w,
            base_pos_w=tuple(float(x) for x in p0_k),
            base_quat_wxyz=tuple(float(x) for x in _rotmat_to_quat_wxyz(R0_k)),
            q_range=kin.q_range,
            enforcement=kin.enforcement,
            source=kin.source,
            hint=kin.hint,
            fit_report=dict(kin.fit_report),
        )
        cand_kin[name] = kk

        lever = 0.0
        if kin.dof_type == "hinge" and kin.pivot_w is not None:
            fw = p0_k + R0_k @ feat_c_sh
            rel = fw - kin.pivot
            lever = float(np.linalg.norm(rel - float(rel @ kin.axis) * kin.axis))

        ious, depth_terms, faces_list, contrasts = [], [], [], []
        for smp in samples:
            kk_src = kk.to_source_world(smp["reg"])
            T_cam = smp["w2c"] @ kk_src.pose_from_q(float(smp["q"]))
            scale_src = float(smp["scale_src"])
            mask = smp["mask"]
            ppl = smp["people"]
            depth = smp.get("depth")
            K_mat = smp["K"]
            H, W = mask.shape

            rkey = (round(scale_src, 6), W, H)
            rr = renderers.get(rkey)
            if rr is None:
                rr = RayRenderer(mesh_verts_raw, mesh_faces, scale_src, (W, H))
                renderers[rkey] = rr
            r_depth = rr.render(T_cam, K_mat)[0]
            rend = r_depth > 0
            vis = ~ppl
            m_vis = mask & vis
            r_vis = rend & vis
            inter = int((m_vis & r_vis).sum())
            union = int((m_vis | r_vis).sum())
            ious.append(float(inter / union) if union > 0 else 0.0)
            if depth is not None and inter >= 16:
                both = m_vis & r_vis & (depth > 0) & np.isfinite(depth)
                if int(both.sum()) >= 16:
                    d_err = float(np.median(np.abs(r_depth[both] - depth[both])))
                    d_ext = max(0.25 * ext / float(shared_scale) * scale_src, 1e-4)
                    depth_terms.append(math.exp(-d_err / d_ext))

            fc = T_cam[:3, :3] @ (feat_c_raw * scale_src) + T_cam[:3, 3]
            faces = float((T_cam[:3, :3] @ feat_dir) @ _unit(-fc))
            faces_list.append(faces)

            rgb = smp.get("rgb")
            if rgb is not None and int(m_vis.sum()) >= 32:
                pts_c = (T_cam[:3, :3] @ (V_top_raw * scale_src).T).T + T_cam[:3, 3]
                valid_z = pts_c[:, 2] > 1e-4
                if valid_z.any():
                    uvs = (K_mat @ pts_c[valid_z].T).T
                    uvs = uvs[:, :2] / uvs[:, 2:3]
                    u_i = np.round(uvs[:, 0]).astype(int)
                    v_i = np.round(uvs[:, 1]).astype(int)
                    in_img = (u_i >= 0) & (u_i < W) & (v_i >= 0) & (v_i < H)
                    if in_img.any():
                        u_i, v_i = u_i[in_img], v_i[in_img]
                        not_ppl = ~ppl[v_i, u_i]
                        if not_ppl.any():
                            u_i, v_i = u_i[not_ppl], v_i[not_ppl]
                        im_f = rgb.astype(np.float64)
                        bg_med = np.median(im_f[m_vis], axis=0)
                        c_val = float(np.linalg.norm(im_f[v_i, u_i] - bg_med[None, :], axis=1).mean())
                        contrasts.append(c_val)

        raw_metrics[name] = dict(
            iou=float(np.mean(ious)) if ious else 0.0,
            depth_score=float(np.mean(depth_terms)) if depth_terms else 0.0,
            has_depth=bool(depth_terms),
            faces_cam=float(np.mean(faces_list)) if faces_list else 0.0,
            rgb_contrast=float(np.mean(contrasts)) if contrasts else 0.0,
            has_rgb=bool(contrasts),
            lever_arm=lever,
        )

    has_rgb = any(m["has_rgb"] for m in raw_metrics.values())
    has_depth = any(m["has_depth"] for m in raw_metrics.values())
    c_vals = [m["rgb_contrast"] for m in raw_metrics.values()]
    c_min, c_max = min(c_vals), max(c_vals)
    l_vals = [m["lever_arm"] for m in raw_metrics.values()]
    l_min, l_max = min(l_vals), max(l_vals)

    scored: dict[str, dict[str, Any]] = {}
    best_name = "I"
    best_total = -1e9
    for name, _ in _KLEIN_TURNS:
        m = raw_metrics[name]
        iou_term = 2.0 * m["iou"]
        depth_term = 1.5 * m["depth_score"] if has_depth else 0.0
        vis_term = float(np.clip(m["faces_cam"], -1.0, 1.0))
        if m["faces_cam"] < -0.15:
            vis_term -= 1.0
        contrast_term = ((m["rgb_contrast"] - c_min) / max(c_max - c_min, 5.0)) if has_rgb else 0.0
        lever_term = (
            0.8 * ((m["lever_arm"] - l_min) / max(l_max - l_min, 0.05 * ext))
            if kin.dof_type == "hinge"
            else 0.0
        )
        id_bonus = 0.03 if name == "I" else 0.0
        total = iou_term + depth_term + vis_term + contrast_term + lever_term + id_bonus
        scored[name] = dict(
            total=round(float(total), 4),
            iou=round(m["iou"], 4),
            depth_score=round(m["depth_score"], 4),
            faces_cam=round(m["faces_cam"], 4),
            rgb_contrast=round(m["rgb_contrast"], 2),
            lever_arm=round(m["lever_arm"], 4),
        )
        if total > best_total:
            best_total = total
            best_name = name

    # Never flip away from I if the silhouette fit drops noticeably (> 0.05 IoU loss)
    if best_name != "I" and raw_metrics[best_name]["iou"] < raw_metrics["I"]["iou"] - 0.05:
        best_name = "I"

    chosen_kin = cand_kin[best_name]
    sym_report = dict(
        checked=True,
        selected_turn=best_name,
        n_samples=len(samples),
        feat_center_shared=[round(float(x), 4) for x in feat_c_sh],
        feat_dir_local=[round(float(x), 4) for x in feat_dir],
        coherence=round(float(feat["coherence"]), 4),
        max_prot_ratio=round(float(feat["max_prot_ratio"]), 4),
        candidates=scored,
    )
    chosen_kin.fit_report["symmetry_disambiguation"] = sym_report
    return chosen_kin, sym_report


# --------------------------------------------------------------------------------------
# Diagnostic board for P9 seeds_review
# --------------------------------------------------------------------------------------


def render_kinematics_board(
    kin: RigidKinematics,
    poses_by_video: dict[str, np.ndarray],
    out_path: str | Path,
    *,
    seed_recovery: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Render a clean diagnostic image summarizing discovered kinematics for P9 `seeds_review`."""
    import cv2

    W, H = 1280, 620
    canvas = np.full((H, W, 3), 248, dtype=np.uint8)
    # Header bar
    cv2.rectangle(canvas, (0, 0), (W, 56), (34, 40, 48), -1)
    hdr = f"Object Kinematics Discovery | dof_type={kin.dof_type} | source={kin.source} | enforcement={kin.enforcement}"
    cv2.putText(canvas, hdr, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

    # Left panel: top-down / axis-perpendicular centroid projection
    lx0, ly0, lw, lh = 20, 74, 580, 520
    cv2.rectangle(canvas, (lx0, ly0), (lx0 + lw, ly0 + lh), (255, 255, 255), -1)
    cv2.rectangle(canvas, (lx0, ly0), (lx0 + lw, ly0 + lh), (190, 195, 200), 1)

    if kin.is_constrained:
        u = kin.axis
        e1, e2 = _orthonormal_basis(u)
        origin = kin.pivot if kin.dof_type == "hinge" else kin.base_pos
    else:
        e1, e2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
        all_p = np.concatenate([P[:, :3, 3] for P in poses_by_video.values()], axis=0) if poses_by_video else np.zeros((1, 3))
        origin = np.median(all_p, axis=0)

    proj_2d = {}
    all_xy = []
    for v, P in sorted(poses_by_video.items()):
        d = P[:, :3, 3] - origin[None, :]
        xy = np.column_stack([d @ e1, d @ e2])
        proj_2d[v] = xy
        all_xy.append(xy)
    if kin.is_constrained and kin.q_range is not None:
        qs = np.linspace(kin.q_range[0], kin.q_range[1], 80)
        m_poses = kin.poses_from_q(qs)
        md = m_poses[:, :3, 3] - origin[None, :]
        m_xy = np.column_stack([md @ e1, md @ e2])
        all_xy.append(m_xy)
        all_xy.append(np.zeros((1, 2)))
    else:
        m_xy = None

    cat_xy = np.concatenate(all_xy, axis=0) if all_xy else np.zeros((1, 2))
    lo, hi = cat_xy.min(axis=0), cat_xy.max(axis=0)
    span = max(float(np.max(hi - lo)), 1e-4)
    center_xy = 0.5 * (lo + hi)
    scale_px = (min(lw, lh) - 90) / span

    def to_px(xy_arr: np.ndarray) -> np.ndarray:
        u_px = lx0 + lw * 0.5 + (xy_arr[:, 0] - center_xy[0]) * scale_px
        v_px = ly0 + lh * 0.5 - (xy_arr[:, 1] - center_xy[1]) * scale_px
        return np.column_stack([u_px, v_px]).astype(np.int32)

    fit_key = "hinge_fit" if kin.dof_type == "hinge" else "slide_fit"
    inliers = set((kin.fit_report.get(fit_key) or {}).get("inliers") or [])
    for v, xy in proj_2d.items():
        pts_px = to_px(xy)
        color = (70, 165, 90) if (not inliers or v in inliers) else (70, 70, 220)
        if len(pts_px) >= 2:
            cv2.polylines(canvas, [pts_px], False, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(pts_px[0]), 3, color, -1)

    if m_xy is not None:
        cv2.polylines(canvas, [to_px(m_xy)], False, (220, 110, 20), 3, cv2.LINE_AA)
    if kin.dof_type == "hinge":
        piv_px = tuple(to_px(np.zeros((1, 2)))[0])
        cv2.drawMarker(canvas, piv_px, (180, 30, 180), cv2.MARKER_STAR, 18, 2)
        cv2.putText(canvas, "hinge pivot", (piv_px[0] + 8, piv_px[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 20, 150), 1, cv2.LINE_AA)

    cv2.putText(canvas, "Shared-scene plane perp to axis (green=inlier, red=outlier, blue=manifold)",
                (lx0 + 10, ly0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (40, 40, 40), 1, cv2.LINE_AA)

    # Right panel: fit summary & per-video table
    rx0, ry0, rw, rh = 620, 74, 640, 520
    cv2.rectangle(canvas, (rx0, ry0), (rx0 + rw, ry0 + rh), (255, 255, 255), -1)
    cv2.rectangle(canvas, (rx0, ry0), (rx0 + rw, ry0 + rh), (190, 195, 200), 1)
    lines = []
    if kin.hint:
        lines.append(f"P1 visual hint: dof={kin.hint.get('dof_type')} axis={kin.hint.get('axis_hint')} hollow_grasp={kin.hint.get('hollow_grasp')}")
    hf = kin.fit_report.get("hinge_fit") or {}
    sf = kin.fit_report.get("slide_fit") or {}
    lines.append(
        f"Hinge fit: ok={hf.get('ok')} rms={hf.get('vertex_rms_ratio')} rot={hf.get('rot_off_axis_deg')}deg "
        f"travel={hf.get('travel_deg')}deg inliers={len(hf.get('inliers') or [])}/{len(poses_by_video)}"
    )
    lines.append(
        f"Slide fit: ok={sf.get('ok')} rms={sf.get('vertex_rms_ratio')} rot={sf.get('rot_spread_deg')}deg "
        f"travel={sf.get('travel_ratio')} inliers={len(sf.get('inliers') or [])}/{len(poses_by_video)}"
    )
    if kin.is_constrained:
        lines.append(f"Locked axis_w: {[round(x, 4) for x in kin.axis_w]}")
        if kin.pivot_w is not None:
            lines.append(f"Locked pivot_w: {[round(x, 4) for x in kin.pivot_w]}")
        if kin.q_range is not None:
            if kin.dof_type == "hinge":
                lines.append(f"q_range: [{math.degrees(kin.q_range[0]):.1f}, {math.degrees(kin.q_range[1]):.1f}] deg")
            else:
                lines.append(f"q_range: [{kin.q_range[0]:.4f}, {kin.q_range[1]:.4f}] shared units")
        sym = kin.fit_report.get("symmetry_disambiguation") or {}
        if sym.get("checked"):
            sc = (sym.get("candidates") or {}).get(sym.get("selected_turn", "I")) or {}
            lines.append(
                f"Symmetry branch: {sym.get('selected_turn')} (faces={sc.get('faces_cam')} "
                f"rgb_c={sc.get('rgb_contrast')} lever={sc.get('lever_arm')} iou={sc.get('iou')})"
            )
        mv2 = kin.fit_report.get("multiview_2d_refinement") or {}
        if mv2.get("refined"):
            lines.append(
                f"2D multi-view refine: IoU {mv2.get('mean_iou_before')}->{mv2.get('mean_iou_after')} "
                f"piv_out {mv2.get('pivot_outside_before')}->{mv2.get('pivot_outside_after')} (snap={mv2.get('boundary_snapped')})"
            )
    lines.append("-" * 68)
    pv = (kin.fit_report.get(fit_key) or {}).get("per_video") or {}
    rec_map = seed_recovery or {}
    for v in sorted(poses_by_video)[:20]:
        row = pv.get(v) or {}
        rec = rec_map.get(v) or {}
        tag = "IN " if row.get("inlier") else "OUT"
        if rec:
            if kin.dof_type == "hinge":
                q0d = math.degrees(float(rec.get("q_min", 0.0)))
                q1d = math.degrees(float(rec.get("q_max", 0.0)))
                lines.append(
                    f"{v:8s} [{tag}] IoU {rec.get('median_iou_before','-')}->{rec.get('median_iou_after','-')} "
                    f"q=[{q0d:.0f},{q1d:.0f}]d ({rec.get('mode','')})"
                )
            else:
                lines.append(
                    f"{v:8s} [{tag}] IoU {rec.get('median_iou_before','-')}->{rec.get('median_iou_after','-')} "
                    f"q=[{rec.get('q_min','-')},{rec.get('q_max','-')}] ({rec.get('mode','')})"
                )
        elif kin.dof_type == "slide":
            lines.append(f"{v:10s} [{tag}] rms={row.get('vertex_rms_ratio','-')} rot={row.get('rot_spread_deg','-')}d travel={row.get('travel_ratio','-')}")
        else:
            lines.append(
                f"{v:10s} [{tag}] rms={row.get('vertex_rms_ratio','-')} rot={row.get('rot_off_axis_deg','-')}d "
                f"q=[{row.get('q_min_deg','-')},{row.get('q_max_deg','-')}]d"
            )

    y_cur = ry0 + 26
    for line in lines:
        if y_cur > ry0 + rh - 12:
            break
        cv2.putText(canvas, line[:86], (rx0 + 12, y_cur), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (30, 30, 30), 1, cv2.LINE_AA)
        y_cur += 19

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return str(out_p)


# --------------------------------------------------------------------------------------
# Batch-level discovery + per-video 1-DoF seed projection & handoff binding (called in P9)
# --------------------------------------------------------------------------------------


def discover_and_apply_batch_kinematics(
    batch_root: str | Path,
    handoffs: dict[str, str | Path],
    asset_dir: str | Path,
    shared_scale_path: str | Path,
    scene_path: str | Path,
    out_dir: str | Path,
    *,
    hint: dict[str, Any] | None = None,
    override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run batch kinematics discovery across all active videos, render board, and project seeds if constrained.

    Writes `kinematics.json` and `kinematics_board.jpg` into `out_dir`, updates `asset.json`,
    `shared_scale.json`, and every video's `handoff.json` (+ 1-DoF seed npz & seed_board when constrained).
    """
    import trimesh
    from .common import sha256 as _sha256
    from .workflow.io import read, write
    from .workflow.scene import canonical_scene
    from .workflow.seed_board import handoff_board

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    asset_dir = Path(asset_dir).resolve()
    shared_scale_path = Path(shared_scale_path).resolve()
    scene_path = Path(scene_path).resolve()

    scene_doc = read(scene_path)
    canon = canonical_scene(scene_doc, world_frame=scene_doc.get("coordinates", {}).get("world_frame"))
    up_world = canon.get("up_world")
    if up_world is None and canon.get("ground"):
        up_world = canon["ground"]["normal_world"]
    up_world = _unit(np.asarray(up_world, float)) if up_world is not None else np.array([0.0, 0.0, 1.0])

    ss_doc = read(shared_scale_path)
    shared_scale = float(ss_doc["shared_scale"])
    mesh_path = Path(asset_dir) / "object" / "mesh_centered.obj"
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    mesh_verts_raw = np.asarray(mesh.vertices, dtype=np.float64)
    mesh_faces = np.asarray(mesh.faces, dtype=np.int64)
    mesh_verts_shared = mesh_verts_raw * shared_scale
    mesh_extent_shared = float(np.ptp(mesh_verts_shared, axis=0).max())

    poses_shared: dict[str, np.ndarray] = {}
    weights_by_video: dict[str, np.ndarray] = {}
    handoff_docs: dict[str, dict[str, Any]] = {}
    regs_by_video: dict[str, dict[str, Any]] = {}

    for vid, h_path in sorted(handoffs.items()):
        h = read(h_path)
        handoff_docs[vid] = h
        reg = read(h["registration"]["path"])
        regs_by_video[vid] = reg
        s_reg = float(reg["source_to_task_scale"])
        T_reg = np.asarray(reg["source_to_task_rigid"], dtype=np.float64)
        R_reg, t_reg = T_reg[:3, :3], T_reg[:3, 3]
        raw_seed_p = (h.get("object_seed") or {}).get("raw_6dof_path") or h["object_seed"]["path"]
        with np.load(raw_seed_p, allow_pickle=False) as z:
            pw_src = z["camera_to_world"] @ z["poses_camera"]
        pw_sh = np.broadcast_to(np.eye(4, dtype=np.float64), pw_src.shape).copy()
        pw_sh[:, :3, :3] = np.einsum("ij,njk->nik", R_reg, pw_src[:, :3, :3])
        pw_sh[:, :3, 3] = s_reg * np.einsum("ij,nj->ni", R_reg, pw_src[:, :3, 3]) + t_reg[None, :]
        poses_shared[vid] = pw_sh

        # Weight frames by FP tracking diagnostics (tracked & high IoU get highest weight)
        w = np.ones(len(pw_sh), dtype=np.float64)
        td_path = (h.get("object_seed") or {}).get("tracking_diagnostics")
        if td_path and Path(td_path).is_file():
            rows = (read(td_path) or {}).get("frames") or []
            if len(rows) == len(w):
                for i, r in enumerate(rows):
                    st = r.get("status")
                    iou = float(r.get("iou_after") or 0.0)
                    if st == "tracked":
                        w[i] = max(0.3, iou)
                    elif st == "weak_observation":
                        w[i] = 0.2 * max(0.1, iou)
                    else:
                        w[i] = 0.02
        weights_by_video[vid] = w

    # Override support (from agent review) or automatic discovery
    if override and str(override.get("dof_type") or "").lower() == "free":
        kin = RigidKinematics.free(
            frame="shared_scene_world",
            source="agent_override",
            hint=hint,
            fit_report={"override": override},
        )
    else:
        eff_hint = dict(hint or {})
        if override:
            eff_hint.update({k: v for k, v in override.items() if k in ("dof_type", "axis_hint", "hollow_grasp", "reason")})
        kin = fit_batch_kinematics(
            poses_shared,
            mesh_extent_shared,
            weights_by_video=weights_by_video,
            mesh_vertices=mesh_verts_shared,
            up_world=up_world,
            hint=eff_hint or None,
        )
        if override and kin.is_constrained:
            upd = dict(kin.__dict__)
            changed = False
            if override.get("q_range") is not None:
                qr = override["q_range"]
                upd["q_range"] = (float(qr[0]), float(qr[1]))
                changed = True
            if override.get("pivot_w") is not None and kin.dof_type == "hinge":
                upd["pivot_w"] = tuple(float(x) for x in override["pivot_w"])
                changed = True
            if override.get("base_pos_w") is not None:
                upd["base_pos_w"] = tuple(float(x) for x in override["base_pos_w"])
                changed = True
            if override.get("base_quat_wxyz") is not None:
                upd["base_quat_wxyz"] = tuple(float(x) for x in override["base_quat_wxyz"])
                changed = True
            if changed:
                upd["source"] = "agent_override"
                kin = RigidKinematics(**upd)

    # Universal multi-cluster (Necker-cube) + 180-deg Klein symmetry-branch visual+depth disambiguation
    # Evaluates every distinct candidate hinge cluster (and all 4 Klein turns per cluster) on the EXACT
    # SAME fixed set of real frames (closed + mid + open across videos) using silhouette IoU, MoGe depth,
    # 3D-protrusion camera visibility, RGB appearance contrast, and hinge lever arm!
    sym_turn = "I"
    fit_key = "hinge_fit" if kin.dof_type == "hinge" else "slide_fit"
    fit_block = kin.fit_report.get(fit_key) or {}
    inliers_list = list(fit_block.get("inliers") or [])
    raw_turns_map: dict[str, str] = dict(fit_block.get("raw_turns") or {})
    if kin.is_constrained and not (override and override.get("symmetry_turn") == "I"):
        import cv2
        from .asset_fit.fit import RayRenderer

        all_vids_sorted = sorted(handoffs)
        stride_v = max(1, len(all_vids_sorted) // 6)
        chosen_vids = all_vids_sorted[::stride_v][:6]

        # Build shared fixed frame pool (closed/early + mid + open/peak-area frames across chosen videos)
        fixed_frames: list[dict[str, Any]] = []
        for vid in chosen_vids:
            h = handoff_docs[vid]
            reg = regs_by_video[vid]
            raw_seed_p = str(Path((h.get("object_seed") or {}).get("raw_6dof_path") or h["object_seed"]["path"]).resolve())
            with np.load(raw_seed_p, allow_pickle=False) as z:
                c2w = z["camera_to_world"].astype(np.float64)
                w2c = np.linalg.inv(c2w)
                scale_src = float(z["scale"])
            with np.load(h["observations"]["path"], allow_pickle=False) as obs:
                masks = obs["masks"] > 0
                people = obs["people"] > 0
                depth_arr = obs["depth"] if "depth" in obs.files else None
                K_obs = obs["K"].astype(np.float64)
                fids = obs["frame_ids"].astype(np.int64)
            vis_area = (masks & ~people).reshape(len(masks), -1).sum(axis=1)
            good = np.flatnonzero(vis_area >= 128)
            if not len(good):
                continue
            order = good[np.argsort(vis_area[good])]
            pick_fs = sorted({
                int(good[0]),
                int(order[int(0.30 * (len(order) - 1))]),
                int(order[int(0.70 * (len(order) - 1))]),
                int(order[-1]),
            })
            vid_path = (h.get("video") or {}).get("path")
            rgb_map: dict[int, np.ndarray] = {}
            if vid_path and Path(vid_path).is_file():
                cap = cv2.VideoCapture(str(vid_path))
                for fidx in pick_fs:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fids[fidx]))
                    ok, im = cap.read()
                    if ok and im is not None:
                        rgb_map[fidx] = cv2.resize(
                            im, (masks.shape[2], masks.shape[1]), interpolation=cv2.INTER_AREA
                        )
                cap.release()
            for fidx in pick_fs:
                fixed_frames.append(
                    dict(
                        vid=vid,
                        fidx=fidx,
                        reg=reg,
                        w2c=w2c[fidx],
                        K=K_obs[fidx],
                        scale_src=scale_src,
                        mask=masks[fidx],
                        people=people[fidx],
                        depth=(depth_arr[fidx] if depth_arr is not None else None),
                        rgb=rgb_map.get(fidx),
                    )
                )

        # Build candidate cluster list (for hinge with multiple distinct arc clusters, evaluate ALL!)
        cand_specs = fit_block.get("candidate_clusters") if kin.dof_type == "hinge" else None
        if cand_specs and len(cand_specs) >= 1:
            cluster_objs = [
                (
                    ci,
                    RigidKinematics.from_dict(cs["kinematics_dict"]),
                    list(cs.get("inliers") or []),
                    dict(cs.get("raw_turns") or {}),
                )
                for ci, cs in enumerate(cand_specs)
            ]
        else:
            cluster_objs = [(0, kin, inliers_list, raw_turns_map)]

        rr_cache: dict[tuple[float, int, int], RayRenderer] = {}
        cluster_evals: list[dict[str, Any]] = []
        best_cluster_score = -1e9
        best_result: tuple[RigidKinematics, dict[str, Any], list[str], dict[str, str]] | None = None

        for ci, k_cand, c_inliers, c_raw_turns in cluster_objs:
            # Find optimal 1-DoF angle q_best(f) on each fixed frame for THIS candidate cluster (fast 25-pt grid)
            q_lo, q_hi = k_cand.q_range if k_cand.q_range is not None else (-1.5, 1.5)
            q_grid = np.linspace(q_lo, q_hi, 25)
            c_samples: list[dict[str, Any]] = []
            for ff in fixed_frames:
                k_src = k_cand.to_source_world(ff["reg"])
                poses_g = k_src.poses_from_q(q_grid)
                H, W = ff["mask"].shape
                rkey = (round(float(ff["scale_src"]), 6), W, H)
                rr = rr_cache.get(rkey)
                if rr is None:
                    rr = RayRenderer(mesh_verts_raw, mesh_faces, float(ff["scale_src"]), (W, H))
                    rr_cache[rkey] = rr
                ext_src = float(np.ptp(mesh_verts_raw, axis=0).max()) * float(ff["scale_src"])
                best_q, best_s = float(q_grid[0]), -1.0
                for gi in range(len(q_grid)):
                    sv, _ = _score_1dof_frame(
                        rr, ff["w2c"] @ poses_g[gi], ff["K"], ff["mask"], ff["people"], ff["depth"], ext_src
                    )
                    if sv > best_s:
                        best_s = sv
                        best_q = float(q_grid[gi])
                c_samples.append({**ff, "q": best_q})

            # Preserve full parent metadata on k_cand before symmetry branch selection
            k_cand_full = RigidKinematics(
                dof_type=k_cand.dof_type,
                frame=k_cand.frame,
                pivot_w=k_cand.pivot_w,
                axis_w=k_cand.axis_w,
                base_pos_w=k_cand.base_pos_w,
                base_quat_wxyz=k_cand.base_quat_wxyz,
                q_range=k_cand.q_range,
                enforcement=kin.enforcement,
                source=kin.source,
                hint=kin.hint,
                fit_report=dict(kin.fit_report),
            )
            k_sym, sym_rep = _select_best_symmetry_branch(
                k_cand_full, poses_shared, mesh_verts_raw, mesh_faces, shared_scale, c_samples
            )
            sel_t = str(sym_rep.get("selected_turn") or "I")
            piv_out = _pivot_outside_mesh_ratio(k_sym, mesh_verts_shared)
            if sym_rep.get("checked") and sel_t in (sym_rep.get("candidates") or {}):
                cand_m = sym_rep["candidates"][sel_t]
                # Compare across clusters using absolute physical + visual score:
                # Never reward raw lever_arm across different pivots (that rewards floating corridor pivots!);
                # instead penalize hinge pivots floating outside the mesh AABB!
                c_score = (
                    2.0 * float(cand_m["iou"])
                    + 1.5 * float(cand_m.get("depth_score", 0.0))
                    + float(np.clip(cand_m["faces_cam"], -1.0, 1.0))
                    + min(2.0, float(cand_m["rgb_contrast"]) / 75.0)
                    - 3.5 * piv_out
                )
            else:
                # No asymmetric protrusion: silhouette + depth + physical hinge attachment
                mean_iou = float(np.mean([
                    _score_1dof_frame(
                        rr_cache[(round(float(s["scale_src"]), 6), s["mask"].shape[1], s["mask"].shape[0])],
                        s["w2c"] @ k_cand.to_source_world(s["reg"]).pose_from_q(s["q"]),
                        s["K"], s["mask"], s["people"], s["depth"],
                        float(np.ptp(mesh_verts_raw, axis=0).max()) * float(s["scale_src"]),
                    )[0]
                    for s in c_samples
                ])) if c_samples else 0.0
                c_score = 3.5 * mean_iou - 3.5 * piv_out

            cluster_evals.append(dict(
                cluster_idx=ci,
                n_inliers=len(c_inliers),
                selected_turn=sel_t,
                pivot_outside_ratio=round(piv_out, 4),
                cluster_score=round(c_score, 4),
                turn_metrics=(sym_rep.get("candidates") or {}).get(sel_t),
            ))
            if c_score > best_cluster_score:
                best_cluster_score = c_score
                best_result = (k_sym, sym_rep, c_inliers, c_raw_turns, ci)

        if best_result is not None:
            kin, sym_report, inliers_list, raw_turns_map, win_ci = best_result
            sym_turn = str(sym_report.get("selected_turn") or "I")
            kin.fit_report["cluster_visual_selection"] = cluster_evals
            if cand_specs and 0 <= win_ci < len(cand_specs):
                win_cs = cand_specs[win_ci]
                hf_upd = dict(kin.fit_report.get(fit_key) or {})
                hf_upd.update(
                    selected_cluster_idx=win_ci,
                    inliers=list(win_cs.get("inliers") or inliers_list),
                    raw_turns=dict(win_cs.get("raw_turns") or raw_turns_map),
                    vertex_rms_ratio=win_cs.get("vertex_rms_ratio", hf_upd.get("vertex_rms_ratio")),
                    rot_off_axis_deg=win_cs.get("rot_off_axis_deg", hf_upd.get("rot_off_axis_deg")),
                    travel_deg=win_cs.get("travel_deg", hf_upd.get("travel_deg")),
                    q_range_deg=win_cs.get("q_range_deg", hf_upd.get("q_range_deg")),
                )
                kin.fit_report[fit_key] = hf_upd
            if len(cluster_objs) > 1:
                # Force global 1-DoF sweep across all videos when switching/verifying across clusters
                sym_turn = sym_turn if sym_turn != "I" else "cluster_verified"

            # Direct multi-view 2D silhouette + boundary refinement of the locked 1-DoF manifold
            # (eliminates monocular edge-on depth bias on the hinge pivot / slide line!)
            if not (override and override.get("pivot_w") is not None):
                # Re-score initial q on fixed_frames for the winning cluster
                q_lo_w, q_hi_w = kin.q_range if kin.q_range is not None else (-1.5, 1.5)
                q_grid_w = np.linspace(q_lo_w, q_hi_w, 33)
                ref_frames: list[dict[str, Any]] = []
                for ff in fixed_frames:
                    k_src = kin.to_source_world(ff["reg"])
                    poses_g = k_src.poses_from_q(q_grid_w)
                    H, W = ff["mask"].shape
                    rkey = (round(float(ff["scale_src"]), 6), W, H)
                    rr = rr_cache.get(rkey)
                    if rr is None:
                        rr = RayRenderer(mesh_verts_raw, mesh_faces, float(ff["scale_src"]), (W, H))
                        rr_cache[rkey] = rr
                    ext_src = float(np.ptp(mesh_verts_raw, axis=0).max()) * float(ff["scale_src"])
                    best_q, best_s = float(q_grid_w[0]), -1.0
                    for gi in range(len(q_grid_w)):
                        sv, _ = _score_1dof_frame(
                            rr, ff["w2c"] @ poses_g[gi], ff["K"], ff["mask"], ff["people"], ff["depth"], ext_src
                        )
                        if sv > best_s:
                            best_s, best_q = sv, float(q_grid_w[gi])
                    ref_frames.append({**ff, "q": best_q})
                kin_ref, ref_rep = _refine_kinematics_multiview_2d(
                    kin, ref_frames, mesh_verts_raw, mesh_faces, shared_scale
                )
                if ref_rep.get("refined"):
                    kin = kin_ref
                    sym_turn = sym_turn if sym_turn != "I" else "multiview_2d_refined"

    kin_dict = kin.to_dict()
    kin_path = out_dir / "kinematics.json"
    write(kin_path, kin_dict)

    # Write non-intrusive sidecar beside asset.json (never mutate frozen P7 shared_scale.json / asset.json hashes!)
    asset_kin_p = asset_dir / "object" / "kinematics.json"
    if (asset_dir / "object").is_dir():
        write(asset_kin_p, kin_dict)

    # Update every video's handoff (and project/recover 1-DoF seeds in parallel when constrained!)
    seed_recovery_report: dict[str, Any] = {}
    inliers_set = set(inliers_list)
    poses_for_board: dict[str, np.ndarray] = dict(poses_shared)

    def _process_one_video(vid: str) -> tuple[str, dict[str, Any] | None, np.ndarray | None]:
        h_path = Path(handoffs[vid]).resolve()
        h = handoff_docs[vid]
        reg = regs_by_video[vid]
        kin_src = kin.to_source_world(reg)
        h["kinematics"] = kin_dict
        h["kinematics_source_world"] = kin_src.to_dict()

        if not kin.is_constrained:
            write(h_path, h)
            return vid, None, None

        raw_seed_p = str(Path((h.get("object_seed") or {}).get("raw_6dof_path") or h["object_seed"]["path"]).resolve())
        with np.load(raw_seed_p, allow_pickle=False) as z:
            seed_data = {k: z[k] for k in z.files}
        with np.load(h["observations"]["path"], allow_pickle=False) as obs:
            masks = obs["masks"] > 0
            people = obs["people"] > 0
            depth_arr = obs["depth"] if "depth" in obs.files else None
            K_obs = obs["K"].astype(np.float64)
        c2w = seed_data["camera_to_world"].astype(np.float64)
        w2c = np.linalg.inv(c2w)
        pw_raw = c2w @ seed_data["poses_camera"].astype(np.float64)
        scale_src = float(seed_data["scale"])
        is_outlier = (vid not in inliers_set) or (sym_turn != "I") or (raw_turns_map.get(vid, "I") != "I")
        pw_1dof, q_1dof, rec_info = recover_seed_trajectory_1dof(
            kin_src,
            pw_raw,
            c2w,
            K_obs,
            masks,
            people,
            mesh_verts_raw,
            mesh_faces,
            scale_src,
            depth=depth_arr,
            force_global_sweep=is_outlier,
        )
        pc_1dof = w2c @ pw_1dof
        s_reg = float(reg["source_to_task_scale"])
        T_reg = np.asarray(reg["source_to_task_rigid"], dtype=np.float64)
        pw_sh_rec = np.broadcast_to(np.eye(4, dtype=np.float64), pw_1dof.shape).copy()
        pw_sh_rec[:, :3, :3] = np.einsum("ij,njk->nik", T_reg[:3, :3], pw_1dof[:, :3, :3])
        pw_sh_rec[:, :3, 3] = s_reg * np.einsum("ij,nj->ni", T_reg[:3, :3], pw_1dof[:, :3, 3]) + T_reg[:3, 3][None, :]

        seed_out = h_path.parent / "fp_sam_1dof"
        seed_out.mkdir(parents=True, exist_ok=True)
        seed_npz = seed_out / "poses.npz"
        np.savez_compressed(
            seed_npz,
            **{
                **seed_data,
                "poses_camera": pc_1dof,
                "poses_world": pw_1dof,
                "joint_q": q_1dof,
                "joint_type": np.array(kin_src.dof_type),
                "version": np.array(f"fp_sam_1dof_{kin_src.dof_type}_v1"),
            },
        )
        h["object_seed"]["path"] = str(seed_npz.resolve())
        h["object_seed"]["method"] = f"fp_sam_1dof_{kin_src.dof_type}"
        h["object_seed"]["raw_6dof_path"] = raw_seed_p
        h["frozen"]["object_seed"] = {"path": str(seed_npz.resolve()), "sha256": _sha256(seed_npz)}

        # Recompute honest per-frame tracking diagnostics from post-projection 1-DoF silhouette IoU
        from .asset_fit.fit import RayRenderer
        rr = RayRenderer(mesh_verts_raw, mesh_faces, scale_src, (masks.shape[2], masks.shape[1]))
        diag_rows = []
        for f in range(len(pc_1dof)):
            m_f = masks[f]
            p_f = people[f]
            vis_m = m_f & ~p_f
            area = int(vis_m.sum())
            if int(m_f.sum()) < 16:
                diag_rows.append(dict(frame=f, status="unobserved", observation_confidence=0.0, iou_after=0.0, recovery=bool(is_outlier)))
                continue
            rend = rr.render(pc_1dof[f], K_obs[f])[0] > 0
            vis_r = rend & ~p_f
            union = int((vis_m | vis_r).sum())
            iou = float((vis_m & vis_r).sum() / union) if union > 0 else 0.0
            if area < 64:
                st = "weak_observation"
            elif iou >= 0.45:
                st = "tracked"
            else:
                st = "poor_fit"
            diag_rows.append(dict(frame=f, status=st, observation_confidence=round(min(1.0, area / 400.0), 3),
                                  iou_after=round(iou, 4), recovery=bool(is_outlier)))
        diag_path = h_path.parent / "fp_tracking_diagnostics_1dof.json"
        write(diag_path, dict(frames=diag_rows, automatic=True, chat_pose_edits=False, dof_type=kin_src.dof_type))
        h["object_seed"]["tracking_diagnostics"] = str(diag_path.resolve())
        h["frozen"]["tracking_diagnostics"] = {"path": str(diag_path.resolve()), "sha256": _sha256(diag_path)}
        write(h_path, h)
        return vid, rec_info, pw_sh_rec

    from concurrent.futures import ThreadPoolExecutor
    sorted_vids = sorted(handoffs)
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(sorted_vids)))) as pool:
        for vid, rec_info, pw_sh_rec in pool.map(_process_one_video, sorted_vids):
            if rec_info is not None:
                seed_recovery_report[vid] = rec_info
            if pw_sh_rec is not None:
                poses_for_board[vid] = pw_sh_rec

    # Re-render seed_board for all constrained videos using each video's GPU card Blender instance!
    if kin.is_constrained:
        import fcntl
        import shutil
        import subprocess
        import sys

        batch_json_p = Path(batch_root) / "batch.json"
        if batch_json_p.is_file():
            from .batch.gpus import LOCKS, ensure_blender, environment
            from .batch.layout import Batch

            b_obj = Batch(batch_root)
            by_gpu: dict[str, list[str]] = {}
            for vid in sorted_vids:
                by_gpu.setdefault(str(b_obj.video(vid)["gpu"]), []).append(vid)

            def _render_card(vids_on_card: list[str]) -> None:
                for vid in vids_on_card:
                    h_path = Path(handoffs[vid]).resolve()
                    sb_dir = h_path.parent / "seed_board"
                    sb_1dof = h_path.parent / "seed_board_1dof"
                    if sb_1dof.exists():
                        shutil.rmtree(sb_1dof)
                    try:
                        env, c = environment(b_obj, vid)
                        LOCKS.mkdir(parents=True, exist_ok=True)
                        with open(LOCKS / (c["uuid"] + ".lock"), "a") as lk:
                            fcntl.flock(lk, fcntl.LOCK_EX)
                            ensure_blender(c)
                            code_str = (
                                "import sys; from obj_retarget.workflow.seed_board import handoff_board; "
                                "handoff_board(sys.argv[1], sys.argv[2])"
                            )
                            done = subprocess.run(
                                [b_obj.python, "-B", "-c", code_str, str(h_path), str(sb_1dof)],
                                env=env,
                                capture_output=True,
                                text=True,
                                timeout=120,
                            )
                        if done.returncode == 0 and (sb_1dof / "board.jpg").is_file():
                            sb_dir.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(sb_1dof / "board.jpg", sb_dir / "board.jpg")
                            if (sb_1dof / "packet.json").is_file():
                                shutil.copyfile(sb_1dof / "packet.json", sb_dir / "packet.json")
                            seed_recovery_report[vid]["seed_board"] = str(sb_dir / "board.jpg")
                        else:
                            seed_recovery_report[vid]["seed_board_error"] = (
                                f"rc={done.returncode}: {(done.stderr or done.stdout)[-300:]}"
                            )
                    except Exception as exc:  # noqa: BLE001
                        seed_recovery_report[vid]["seed_board_error"] = str(exc)

            with ThreadPoolExecutor(max_workers=max(1, len(by_gpu))) as pool:
                list(pool.map(_render_card, by_gpu.values()))
        else:
            for vid in sorted_vids:
                h_path = Path(handoffs[vid]).resolve()
                sb_dir = h_path.parent / "seed_board"
                sb_1dof = h_path.parent / "seed_board_1dof"
                if sb_1dof.exists():
                    shutil.rmtree(sb_1dof)
                try:
                    handoff_board(h_path, sb_1dof)
                    if (sb_1dof / "board.jpg").is_file():
                        sb_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(sb_1dof / "board.jpg", sb_dir / "board.jpg")
                    seed_recovery_report[vid]["seed_board"] = str(sb_dir / "board.jpg")
                except Exception as exc:  # noqa: BLE001
                    seed_recovery_report[vid]["seed_board_error"] = str(exc)

    board_path = render_kinematics_board(
        kin,
        poses_shared,
        out_dir / "kinematics_board.jpg",
        seed_recovery=seed_recovery_report or None,
    )

    return dict(
        kinematics=str(kin_path),
        board=str(board_path),
        dof_type=kin.dof_type,
        source=kin.source,
        is_constrained=kin.is_constrained,
        fit_report=kin.fit_report,
        seed_recovery=seed_recovery_report,
    )
