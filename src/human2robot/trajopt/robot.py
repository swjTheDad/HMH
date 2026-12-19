"""Robot description and the per-trajectory kinematics sweep used by every term.

The solver optimises the floating base and a set of hinge joints of a robot that lives inside a full
scene model (object, environment and passive joints such as fingers follow prescribed columns of the
scene trajectory). Tangent coordinates follow MuJoCo's ``qvel`` convention: base translation in the
world frame, base rotation in the body frame, hinge angles.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import mujoco
import numpy as np

KEYPOINTS = (
    "pelvis", "chest",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_foot", "right_foot",
)  # fmt: skip
"""Semantic keypoints shared with the human source (same order as the human keypoint map)."""

RETRACT_ARM_M = 0.1
"""Lever arm that makes an orientation error comparable to a position error in ``Robot.retract``."""
RETRACT_DAMPING = 1e-2
"""Relative damping of the correction: directions a limb can barely move in (a straight knee) are left alone."""
RETRACT_FRACTION = 1.0
"""Largest joint correction of ``Robot.retract`` relative to the largest coordinate step of its frame."""
RETRACT_TOLERANCE_M = 2e-5
"""Pose error below which a pinned end effector counts as restored."""

LIMBS = (
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
)  # fmt: skip


@dataclass(frozen=True)
class RobotSpec:
    """Names inside the scene model. Everything the solver knows about a robot is listed here."""

    prefix: str
    pelvis: str
    torso: str
    feet: tuple[str, str]
    wrists: tuple[str, str]
    leg_joints: tuple[str, ...]
    waist_joints: tuple[str, ...]
    arm_joints: tuple[str, ...]
    keypoints: dict[str, tuple[str, tuple[float, float, float]]]  # keypoint -> (body, local offset)
    sole_points: tuple[np.ndarray, np.ndarray]  # per foot (n, 3) sphere centres in the foot frame
    sole_radii: tuple[np.ndarray, np.ndarray]
    joint_lower: dict[str, float]
    joint_upper: dict[str, float]
    joint_speed: dict[str, float]

    @property
    def joints(self) -> tuple[str, ...]:
        return self.waist_joints + self.arm_joints + self.leg_joints


def _exp(w: np.ndarray) -> np.ndarray:
    """Rotation matrices ``(n, 3, 3)`` of rotation vectors ``(n, 3)`` (Rodrigues)."""
    angle = np.linalg.norm(w, axis=1)
    k = skew(w)
    small = angle < 1e-8
    safe = np.where(small, 1.0, angle)
    a = np.where(small, 1.0, np.sin(safe) / safe)[:, None, None]
    b = np.where(small, 0.5, (1.0 - np.cos(safe)) / safe**2)[:, None, None]
    return np.eye(3) + a * k + b * (k @ k)


def _small_log(r: np.ndarray) -> np.ndarray:
    """Rotation vector of a rotation matrix near identity (exact to third order in the angle)."""
    return 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])


def skew(v: np.ndarray) -> np.ndarray:
    """Cross-product matrices for vectors of shape ``(..., 3)``."""
    out = np.zeros(v.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2] = -v[..., 2], v[..., 1]
    out[..., 1, 0], out[..., 1, 2] = v[..., 2], -v[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -v[..., 1], v[..., 0]
    return out


@dataclass
class Sweep:
    """Kinematic quantities of a whole trajectory, restricted to the optimised coordinates."""

    pos: np.ndarray  # (T, B, 3) tracked body origins
    rot: np.ndarray  # (T, B, 3, 3) tracked body rotations
    jacp: np.ndarray | None  # (T, B, 3, d)
    jacr: np.ndarray | None  # (T, B, 3, d)
    com: np.ndarray  # (T, 3) robot centre of mass
    jcom: np.ndarray | None  # (T, 3, d)
    velocity: np.ndarray  # (T-1, d) tangent difference between consecutive frames
    contact_frame: np.ndarray  # (M,) frame of each near-contact row
    contact_distance: np.ndarray  # (M,) exact signed distance
    contact_margin: np.ndarray  # (M,) required distance
    contact_jac: np.ndarray | None  # (M, d)
    contact_geoms: np.ndarray  # (M, 2)


class Robot:
    """Index tables for one robot in one scene model, plus FK/Jacobian/collision sweeps."""

    def __init__(self, model: mujoco.MjModel, spec: RobotSpec):
        self.spec = spec
        # Private copy: exact GJK/EPA narrow phase regardless of how the scene file was configured.
        self.model = copy.copy(model)
        self.model.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        m, p = self.model, spec.prefix
        self.data = mujoco.MjData(m)
        root = m.body(p + spec.pelvis)
        joint = int(m.body_jntadr[root.id])
        if m.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("The robot root must be a free joint")
        self.root_qadr, self.root_dadr = int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint])
        ids = [m.joint(p + n).id for n in spec.joints]
        if any(m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE for j in ids):
            raise ValueError("Optimised joints must be hinges")
        self.qadr = m.jnt_qposadr[ids].astype(int)
        self.dofs = np.r_[self.root_dadr + np.arange(6), m.jnt_dofadr[ids]].astype(int)
        self.dim = len(self.dofs)
        self.lower = np.array([spec.joint_lower[n] for n in spec.joints])
        self.upper = np.array([spec.joint_upper[n] for n in spec.joints])
        self.speed = np.array([spec.joint_speed[n] for n in spec.joints])
        nw, na = len(spec.waist_joints), len(spec.arm_joints)
        self.columns = {
            "root_lin": np.arange(0, 3),
            "root_ang": np.arange(3, 6),
            "waist": 6 + np.arange(nw),
            "arms": 6 + nw + np.arange(na),
            "legs": 6 + nw + na + np.arange(len(spec.leg_joints)),
        }
        names = [spec.pelvis, spec.torso, *spec.feet, *spec.wrists]
        for body, _ in spec.keypoints.values():
            if body not in names:
                names.append(body)
        self.body_names = tuple(names)
        self.body_ids = np.array([m.body(p + n).id for n in names])
        self.slot = {n: i for i, n in enumerate(names)}
        self.pelvis, self.torso = 0, 1
        self.feet, self.wrists = (2, 3), (4, 5)
        self.keypoint_slot = np.array([self.slot[spec.keypoints[k][0]] for k in KEYPOINTS])
        self.keypoint_offset = np.array([spec.keypoints[k][1] for k in KEYPOINTS], dtype=float)
        self.root_body = int(root.id)
        self.collision = None  # set by ``trajopt.collision.attach``
        # Tangent columns of the joints that carry each end effector and nothing else: the leg
        # joints above a foot, the arm joints above a wrist (the waist is shared and stays out).
        self.limb = {}
        for slots, group in ((self.feet, "legs"), (self.wrists, "arms")):
            for slot in slots:
                above = self._ancestors(int(self.body_ids[slot]))
                self.limb[slot] = np.array(
                    [c for c in self.columns[group] if int(m.jnt_bodyid[ids[c - 6]]) in above], dtype=int
                )

    def _ancestors(self, body: int) -> set[int]:
        out = set()
        while body > 0:
            out.add(body)
            body = int(self.model.body_parentid[body])
        return out

    # ----- configuration space -------------------------------------------------------------------
    def integrate(self, qpos: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """Retract tangent steps ``(T, d)`` onto scene configurations ``(T, nq)``; hinges are clipped."""
        out = qpos.copy()
        qvel = np.zeros(self.model.nv)
        for t in range(len(out)):
            qvel[self.dofs] = delta[t]
            mujoco.mj_integratePos(self.model, out[t], qvel, 1.0)
        out[:, self.qadr] = np.clip(out[:, self.qadr], self.lower, self.upper)
        return out

    def retract(self, qpos: np.ndarray, delta: np.ndarray, sweep: Sweep, pins, passes: int = 4) -> np.ndarray:
        """``integrate`` followed by a second-order correction of pinned end effectors.

        A tangent step moves an end effector to its first-order prediction plus an error that is
        quadratic in the step. For the stiffest rows of the problem (stance feet, holding wrists)
        that error decides whether a step is accepted, so it would limit every step to a few
        hundredths of a radian. Each pin ``(slot, mask)`` is therefore put back on its first-order
        pose in the masked frames, with damped Newton steps on the joints of its own limb only.
        """
        out = self.integrate(qpos, delta)
        pins = [(slot, np.asarray(mask, dtype=bool)) for slot, mask in pins if np.any(mask)]
        if not pins:
            return out
        m, d = self.model, self.data
        jp, jr = np.empty((3, m.nv)), np.empty((3, m.nv))
        plain = out.copy()
        bound = RETRACT_FRACTION * np.abs(delta).max(axis=1)
        for slot, mask in pins:
            columns, body = self.limb[slot], int(self.body_ids[slot])
            dofs, adr = self.dofs[columns], self.qadr[columns - 6]
            # A limb with fewer than six joints cannot realise a pose: only its position is restored.
            weight = RETRACT_ARM_M if len(columns) >= 6 else 0.0
            frames = np.flatnonzero(mask)
            position = sweep.pos[frames, slot] + np.einsum("nij,nj->ni", sweep.jacp[frames, slot], delta[frames])
            turn = np.einsum("nij,nj->ni", sweep.jacr[frames, slot], delta[frames])
            rotation = _exp(turn) @ sweep.rot[frames, slot]
            for _ in range(passes):
                if len(frames) == 0:
                    break
                error = np.empty((len(frames), 6))
                jac = np.empty((len(frames), 6, len(columns)))
                for i, t in enumerate(frames):
                    d.qpos[:] = out[t]
                    mujoco.mj_kinematics(m, d)
                    mujoco.mj_comPos(m, d)
                    mujoco.mj_jacBody(m, d, jp, jr, body)
                    error[i, :3] = position[i] - d.xpos[body]
                    error[i, 3:] = _small_log(rotation[i] @ d.xmat[body].reshape(3, 3).T)
                    jac[i, :3], jac[i, 3:] = jp[:, dofs], jr[:, dofs]
                error[:, 3:] *= weight
                jac[:, 3:] *= weight
                pending = np.abs(error).max(axis=1) >= RETRACT_TOLERANCE_M
                frames, position, rotation = frames[pending], position[pending], rotation[pending]
                error, jac = error[pending], jac[pending]
                if len(frames) == 0:
                    break
                gram = jac @ jac.transpose(0, 2, 1)
                gram += (RETRACT_DAMPING / 6.0) * np.trace(gram, axis1=1, axis2=2)[:, None, None] * np.eye(6)
                step = np.einsum("nji,nj->ni", jac, np.linalg.solve(gram, error[:, :, None])[:, :, 0])
                # A correction is second order in the step; it never exceeds the step it corrects.
                moved = out[frames[:, None], adr] + step - plain[frames[:, None], adr]
                scale = np.minimum(1.0, bound[frames] / np.maximum(np.abs(moved).max(axis=1), 1e-12))
                out[frames[:, None], adr] = plain[frames[:, None], adr] + moved * scale[:, None]
        out[:, self.qadr] = np.clip(out[:, self.qadr], self.lower, self.upper)
        return out

    def blocked(self, qpos: np.ndarray, gradient: np.ndarray) -> np.ndarray:
        """Coordinates ``(T, d)`` that sit on a joint limit while the cost gradient pushes them further out.

        ``integrate`` clips there, so a step in these coordinates would not happen; the solver leaves
        them out of the step instead of predicting a motion the retraction then discards.
        """
        q = qpos[:, self.qadr]
        out = np.zeros(gradient.shape, dtype=bool)
        out[:, 6:] = ((q <= self.lower) & (gradient[:, 6:] > 0.0)) | ((q >= self.upper) & (gradient[:, 6:] < 0.0))
        return out

    def offset(self, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """Tangent vector ``(T, d)`` that takes each frame of ``start`` to the same frame of ``end``."""
        out = np.empty((len(start), self.dim))
        qvel = np.zeros(self.model.nv)
        for t in range(len(start)):
            mujoco.mj_differentiatePos(self.model, qvel, 1.0, start[t], end[t])
            out[t] = qvel[self.dofs]
        return out

    def difference(self, qpos: np.ndarray) -> np.ndarray:
        """Tangent velocity per frame step, ``(T-1, d)`` (not divided by the time step)."""
        out = np.empty((len(qpos) - 1, self.dim))
        qvel = np.zeros(self.model.nv)
        for t in range(len(qpos) - 1):
            mujoco.mj_differentiatePos(self.model, qvel, 1.0, qpos[t], qpos[t + 1])
            out[t] = qvel[self.dofs]
        return out

    # ----- kinematics ----------------------------------------------------------------------------
    def sweep(self, qpos: np.ndarray, jacobians: bool = True, contacts: bool = True) -> Sweep:
        m, d, frames, nb = self.model, self.data, len(qpos), len(self.body_ids)
        pos = np.empty((frames, nb, 3))
        rot = np.empty((frames, nb, 3, 3))
        com = np.empty((frames, 3))
        jacp = np.empty((frames, nb, 3, self.dim)) if jacobians else None
        jacr = np.empty((frames, nb, 3, self.dim)) if jacobians else None
        jcom = np.empty((frames, 3, self.dim)) if jacobians else None
        jp, jr = np.empty((3, m.nv)), np.empty((3, m.nv))
        rows: list[tuple] = []
        use_contacts = contacts and self.collision is not None
        for t in range(frames):
            d.qpos[:] = qpos[t]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            pos[t] = d.xpos[self.body_ids]
            rot[t] = d.xmat[self.body_ids].reshape(nb, 3, 3)
            com[t] = d.subtree_com[self.root_body]
            if jacobians:
                for i, b in enumerate(self.body_ids):
                    mujoco.mj_jacBody(m, d, jp, jr, int(b))
                    jacp[t, i], jacr[t, i] = jp[:, self.dofs], jr[:, self.dofs]
                mujoco.mj_jacSubtreeCom(m, d, jp, self.root_body)
                jcom[t] = jp[:, self.dofs]
            if use_contacts:
                self.collision.rows(self, t, jacobians, rows)
        n = len(rows)
        return Sweep(
            pos, rot, jacp, jacr, com, jcom, self.difference(qpos),
            np.array([r[0] for r in rows], dtype=int),
            np.array([r[1] for r in rows], dtype=float),
            np.array([r[2] for r in rows], dtype=float),
            (np.array([r[3] for r in rows]).reshape(n, self.dim) if jacobians else None),
            np.array([r[4] for r in rows], dtype=int).reshape(n, 2),
        )  # fmt: skip

    def point(self, sweep: Sweep, slot: int | np.ndarray, offset: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """World position and Jacobian of a point fixed in a tracked body: ``(T, ..., 3)`` and ``(T, ..., 3, d)``."""
        arm = np.einsum("t...ij,...j->t...i", sweep.rot[:, slot], offset)
        position = sweep.pos[:, slot] + arm
        if sweep.jacp is None:
            return position, None
        return position, sweep.jacp[:, slot] - np.einsum("t...ij,t...jd->t...id", skew(arm), sweep.jacr[:, slot])

    def keypoints(self, qpos: np.ndarray) -> np.ndarray:
        """Semantic keypoints ``(T, 16, 3)`` of scene configurations (used for morphology and seeding)."""
        sweep = self.sweep(np.atleast_2d(qpos), jacobians=False, contacts=False)
        return self.point(sweep, self.keypoint_slot, self.keypoint_offset)[0]

    def axis_jacobian(self, sweep: Sweep, slot: int, axis: int) -> np.ndarray:
        """Jacobian ``(T, 3, d)`` of a body axis (a column of its rotation matrix)."""
        return -np.einsum("tij,tjd->tid", skew(sweep.rot[:, slot, :, axis]), sweep.jacr[:, slot])


def difference_jacobians(velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Derivatives of the tangent difference ``v_t = diff(q_t, q_{t+1})``.

    Returns ``(B, A)`` with ``B_t = dv_t/d delta_t`` and ``A_t = dv_t/d delta_{t+1}``, each
    ``(T-1, d, d)``. Only the base rotation differs from ``-I`` and ``+I`` (first-order in the step).
    """
    steps, dim = velocity.shape
    half = 0.5 * skew(velocity[:, 3:6])
    a = np.tile(np.eye(dim), (steps, 1, 1))
    b = -a.copy()
    a[:, 3:6, 3:6] += half
    b[:, 3:6, 3:6] += half
    return b, a
