"""A3 joint coordinates, coupled finger projection, and signed-distance derivatives."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

from human2robot.scene.constraints import ScenePolicy, descendants

from ...shared_trajectory.collision import CollisionLinearizationError, ConvexOracle, ConvexScenePolicy
from ..hand_model import HandModel, skew
from .config import WholeBodyRetargetConfig
from .types import WholeBodyIndexMap

SIDES = ("left", "right")
XYZ = slice(0, 3)
QUAT = slice(3, 7)
FREE_NQ = 7
FREE_NV = 6


@dataclass(frozen=True)
class _HandLayout:
    names: tuple[str, ...]
    active: tuple[str, ...]
    coupling: np.ndarray
    joint_range: np.ndarray


@lru_cache(maxsize=len(SIDES))
def _hand_layout(side: str) -> _HandLayout:
    # Cache only immutable layout data, never the mutable FK model or its scene.
    hand = HandModel(side)
    return _HandLayout(
        tuple(hand.names),
        tuple(hand.active),
        hand.coupling.copy(),
        np.array([hand.model.joint(name).range for name in hand.names]),
    )


def build_wholebody_index_map(
    model: mujoco.MjModel, manifest: dict, config: WholeBodyRetargetConfig = WholeBodyRetargetConfig()
) -> WholeBodyIndexMap:
    """Resolve all addresses from the scene and mechanical limits from the A3 manifest."""
    pelvis = model.body("robot/pelvis").id
    root = int(model.body_jntadr[pelvis])
    if not (
        model.body_jntnum[pelvis] == 1
        and model.jnt_type[root] == mujoco.mjtJoint.mjJNT_FREE
        and model.jnt_qposadr[root] == model.jnt_dofadr[root] == 0
    ):
        raise ValueError("Expected a free robot/pelvis at the qpos and dof origins")
    objects = [
        j
        for j in np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if not model.joint(j).name.startswith("robot/")
    ]
    obj_art_joints = [
        j
        for j in range(model.njnt)
        if model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
        and not model.joint(j).name.startswith("robot/")
    ]
    if len(objects) > 1 or (len(objects) == 0 and not obj_art_joints):
        raise ValueError(
            f"Expected one non-robot object freejoint or articulated joint(s), found free={len(objects)}, art={len(obj_art_joints)}"
        )
    hinges = {
        model.joint(j).name.removeprefix("robot/"): j
        for j in np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
        if model.joint(j).name.startswith("robot/")
    }

    def group(prefixes: tuple[str, ...], count: int) -> list[str]:
        names = [n for n in hinges if n.startswith(prefixes)]
        if len(names) != count:
            raise ValueError(f"Expected {count} A3 hinges for {prefixes}, found {names}")
        return names

    waist = group(("waist_",), 3)
    arms = [group(tuple(f"{s}_{p}_" for p in ("shoulder", "elbow", "wrist")), 7) for s in SIDES]
    legs = group(tuple(f"{s}_{p}_" for s in SIDES for p in ("hip", "knee", "ankle")), 12)
    neck = ("head_yaw_joint", "ultra_head_pitch_joint")
    upper = waist + arms[0] + arms[1]
    names = tuple(upper + legs)
    hand_qpos, active_cols = {}, {}
    accounted = set(names + neck)
    for side in SIDES:
        hand = _hand_layout(side)
        hand_qpos[side] = model.jnt_qposadr[[hinges[n] for n in hand.names]]
        active_cols[side] = np.array([hand.names.index(n) for n in hand.active])
        accounted.update(hand.names)
    if accounted != hinges.keys():
        raise ValueError(f"Unclassified robot hinges: {hinges.keys() - accounted}")
    ids = [hinges[n] for n in names]
    limits = manifest["joint_limits"]
    lo = np.array([limits[n]["lower"] for n in names]) + config.joint_limit_margin_rad
    hi = np.array([limits[n]["upper"] for n in names]) - config.joint_limit_margin_rad
    vmax = np.array([limits[n]["velocity"] for n in names], dtype=float)
    if np.any(lo >= hi) or not np.all(vmax > 0):
        raise ValueError("Empty mechanical joint interval or invalid hinge speed")
    hinge_dofs = model.jnt_dofadr[ids]
    opt = np.r_[np.arange(FREE_NV), hinge_dofs]
    return WholeBodyIndexMap(
        pelvis_body_id=pelvis,
        foot_body_ids={s: model.body(f"robot/{s}_ankle_roll_link").id for s in SIDES},
        wrist_body_ids={s: model.body(f"robot/{s}_wrist_yaw_link").id for s in SIDES},
        object_qpos_adr=int(model.jnt_qposadr[objects[0]]) if objects else None,
        object_dof_adr=int(model.jnt_dofadr[objects[0]]) if objects else None,
        opt_dofs=opt,
        upper_opt_cols=np.arange(FREE_NV, FREE_NV + len(upper)),
        leg_opt_cols=np.arange(FREE_NV + len(upper), len(opt)),
        hinge_opt_dofs=hinge_dofs,
        hinge_qpos_adrs=model.jnt_qposadr[ids],
        hinge_names=names,
        hinge_lower=lo,
        hinge_upper=hi,
        hinge_vmax=vmax,
        neck_qpos_adrs=model.jnt_qposadr[[hinges[n] for n in neck]],
        hand_qpos_adrs=hand_qpos,
        hand_active_cols=active_cols,
        object_joint_qpos_adrs=np.asarray([int(model.jnt_qposadr[j]) for j in obj_art_joints], dtype=int),
        object_joint_dof_adrs=np.asarray([int(model.jnt_dofadr[j]) for j in obj_art_joints], dtype=int),
    )


def quat_error_rotvec_wxyz(q_target: np.ndarray, q_current: np.ndarray) -> np.ndarray:
    """Shortest rotation from current to target, expressed in world coordinates (wxyz)."""
    local, world = np.empty(3), np.empty(3)
    mujoco.mju_subQuat(local, q_target if q_target @ q_current >= 0 else -q_target, q_current)
    mujoco.mju_rotVecQuat(world, local, q_current)
    return world


def body_pose_and_palm_jacobians(
    model: mujoco.MjModel, data: mujoco.MjData, body_id: int, local_offset: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """World body and optional material-point kinematics in MuJoCo velocity coordinates.

    The caller supplies current body transforms from mj_kinematics or mj_fwdPosition.
    """
    # mj_kinematics alone does not update the motion axes that mj_jacBody uses.
    mujoco.mj_comPos(model, data)
    pos, quat = data.xpos[body_id].copy(), data.xquat[body_id].copy()
    jp, jr = np.empty((3, model.nv)), np.empty((3, model.nv))
    mujoco.mj_jacBody(model, data, jp, jr, body_id)
    if local_offset is None:
        return pos, quat, jp, jr, None, None
    offset = data.xmat[body_id].reshape(3, 3) @ local_offset
    return pos, quat, jp, jr, pos + offset, jp - skew(offset) @ jr


def _project_finger_steps(active: np.ndarray, step: np.ndarray) -> None:
    """Keep both endpoints when reachable. Each new sample can still reach the last."""
    count = len(active) - 1
    end = np.clip(active[-1], active[0] - count * step, active[0] + count * step)
    for i in range(1, len(active)):
        remaining = (count - i) * step
        lo = np.maximum(active[i - 1] - step, end - remaining)
        hi = np.minimum(active[i - 1] + step, end + remaining)
        active[i] = np.clip(active[i], lo, hi)


def project_coupled_hand_trajectories(
    hands_npz: dict,
    index_map: WholeBodyIndexMap,
    manifest: dict,
    fps: float,
    config: WholeBodyRetargetConfig,
) -> dict[str, np.ndarray]:
    """Project the active coordinates onto every physical joint's tightened interval and speed."""
    if not np.isfinite(fps) or fps <= 0 or not 0 < config.velocity_limit_scale <= 1:
        raise ValueError("Expected positive fps and a velocity limit scale in (0, 1]")
    result = {}
    for side in SIDES:
        hand = _hand_layout(side)
        q = np.asarray(hands_npz[f"{side}_qpos"], dtype=float)
        if q.ndim != 2 or q.shape[1] != FREE_NQ + len(hand.names) or not len(q) or not np.isfinite(q).all():
            raise ValueError(f"Invalid {side} free-wrist and finger trajectory")
        cols = index_map.hand_active_cols[side]
        if f"{side}_joint_names" in hands_npz:
            order = tuple(hands_npz[f"{side}_joint_names"])
            if len(order) != len(hand.names) or set(order) != set(hand.names):
                raise ValueError(f"Invalid {side} physical joint names")
            cols = np.array([order.index(name) for name in hand.active])
        active = q[:, FREE_NQ + cols].copy()
        coupling = hand.coupling.copy()
        offset = np.zeros(len(hand.names))
        low = np.full(len(cols), -np.inf)
        high, speed = -low.copy(), -low.copy()
        for row, name in enumerate(hand.names):
            rule = manifest["mimic"].get(name, {})
            parent = rule.get("joint", name)
            col = hand.active.index(parent)
            ratio = float(rule.get("multiplier", 1.0))
            offset[row] = float(rule.get("offset", 0.0))
            lim = manifest["joint_limits"][name]
            a = max(lim["lower"], hand.joint_range[row, 0]) + config.joint_limit_margin_rad
            b = min(lim["upper"], hand.joint_range[row, 1]) - config.joint_limit_margin_rad
            if a >= b:
                raise ValueError(f"Empty tightened range for {name}")
            if rule:
                coupling[row] = 0.0
                coupling[row, col] = ratio
            if ratio == 0:
                if not a <= offset[row] <= b:
                    raise ValueError(f"Fixed mimic {name} is outside its range")
                continue
            x, y = sorted(((a - offset[row]) / ratio, (b - offset[row]) / ratio))
            low[col], high[col] = max(low[col], x), min(high[col], y)
            speed[col] = min(speed[col], lim["velocity"] / abs(ratio))
        low, high = np.nextafter(low, np.inf), np.nextafter(high, -np.inf)
        if not np.all(low <= high) or not np.all(speed > 0):
            raise ValueError(f"Inconsistent {side} coupled joint limits")
        step = config.velocity_limit_scale * speed / fps
        fast = np.any(np.abs(np.diff(active, axis=0)) > step, axis=0)
        if np.any(fast):
            smooth = gaussian_filter1d(active[:, fast], 0.5, axis=0, mode="nearest")
            active[1:-1, fast] = smooth[1:-1]
        np.clip(active, low, high, out=active)
        if np.any(fast):
            _project_finger_steps(active, step)
        result[side] = active @ coupling.T + offset
    return result


@dataclass
class CollisionEvaluation:
    """Unweighted positive penetrations and their derivatives, plus raw audit maxima."""

    residual: np.ndarray
    jacobian: np.ndarray
    scene_violation: float
    self_penetration: float


class _SeparationCache:
    """Reuse separating planes in material coordinates without reusing stale distances."""

    def __init__(self, oracle: ConvexOracle, pairs: np.ndarray) -> None:
        self.oracle = oracle
        m = oracle.model
        self.index = np.zeros((m.ngeom, m.ngeom), dtype=int)
        self.index[tuple(pairs.T)] = np.arange(len(pairs))
        self.axis_a = np.zeros((len(pairs), 3))
        self.axis_b = np.zeros_like(self.axis_a)
        self.gap = np.full(len(pairs), -np.inf)
        self.bounded = m.geom_type != mujoco.mjtGeom.mjGEOM_PLANE
        self.radius = m.geom_rbound.copy()
        for geom, vertices in oracle.vertices.items():
            self.radius[geom] = max(self.radius[geom], np.linalg.norm(vertices, axis=1).max())

    def update(self, data: mujoco.MjData) -> None:
        self.data = data
        self.rotation = data.geom_xmat.reshape(-1, 3, 3)

    def _support(self, geom: int, axis: np.ndarray) -> float:
        """Furthest local projection of the actual convex collision shape."""
        vertices = self.oracle.vertices.get(geom)
        if vertices is not None:
            return float(np.max(np.einsum("ij,j->i", vertices, axis)))
        m = self.oracle.model
        kind, size = m.geom_type[geom], m.geom_size[geom]
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            return float(size @ np.abs(axis))
        if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            return float(size[0] + size[1] * abs(axis[2]))
        if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            return float(np.linalg.norm(size * axis))
        return float(self.radius[geom])

    def distance(self, a: int, b: int) -> tuple[float, np.ndarray]:
        distance, points = self.oracle.distance(a, b)
        if distance > 0 and self.bounded[a] and self.bounded[b]:
            axis = points[3:] - points[:3]
            norm = np.linalg.norm(axis)
            if norm > 1e-10:
                i = self.index[a, b]
                normal = axis / norm
                self.axis_a[i] = self.rotation[a].T @ normal
                self.axis_b[i] = self.rotation[b].T @ normal
                self.gap[i] = -self._support(a, self.axis_a[i]) - self._support(b, -self.axis_b[i])
        return distance, points

    def candidates(self, pairs: np.ndarray, indices: np.ndarray, margin: np.ndarray) -> np.ndarray:
        a, b = pairs[indices].T
        na = np.einsum("nij,nj->ni", self.rotation[a], self.axis_a[indices])
        nb = np.einsum("nij,nj->ni", self.rotation[b], self.axis_b[indices])
        delta = self.data.geom_xpos[b] - self.data.geom_xpos[a]
        # The support function is radius-Lipschitz in direction. Either transported
        # axis certifies separation, even after both geoms have translated and rotated.
        turn = np.linalg.norm(na - nb, axis=1)
        along_a = np.einsum("ij,ij->i", na, delta) - self.radius[b] * turn
        along_b = np.einsum("ij,ij->i", nb, delta) - self.radius[a] * turn
        lower_bound = self.gap[indices] + np.maximum(along_a, along_b)
        return indices[lower_bound <= margin[indices] + 1e-8]


class WholeBodySceneCollisionBarrier:
    """Linearize convex scene clearances and native contacts in optimized velocity columns."""

    def __init__(
        self,
        model: mujoco.MjModel,
        index_map: WholeBodyIndexMap,
        scene_policy_cfg: dict[str, Any],
        config: WholeBodyRetargetConfig = WholeBodyRetargetConfig(),
    ) -> None:
        original = ScenePolicy(scene_policy_cfg["task"], scene_policy_cfg["program"])
        if original.model.names != model.names or original.model.nq != model.nq:
            raise ValueError("Policy scene and solver model have different names or coordinate layouts")
        original.model, original.data = model, mujoco.MjData(model)
        self.policy = ConvexScenePolicy(original)
        self.model, self.idx, self.config = model, index_map, config
        self.data = self.policy.data
        self.cache = _SeparationCache(self.policy.oracle, self.policy.pair_array)
        self.policy.oracle = self.cache
        self.pairs, self.pair_array = self.policy.pairs, self.policy.pair_array
        self.geom_body = model.geom_bodyid
        self.robot = np.array([(model.geom(g).name or "").startswith("robot/") for g in range(model.ngeom)])
        hands = set().union(*(descendants(model, b) for b in index_map.wrist_body_ids.values()))
        feet = set().union(*(descendants(model, b) for b in index_map.foot_body_ids.values()))
        self.hand_or_foot = np.isin(self.geom_body, list(hands | feet))
        foot = np.isin(self.geom_body, list(feet))
        rules = self.policy.program["contacts"]
        self.allowed = {r["id"] for r in rules if r["mode"] == "allow"}
        self.detection = max(0.012, config.scene_collision_margin_m + 0.005)
        # Geoms below the same last optimized joint move as one rigid body during frame IK.
        moving_joints = np.isin(model.jnt_dofadr, index_map.opt_dofs)
        owners = np.zeros(model.nbody, dtype=int)
        owners[model.jnt_bodyid[moving_joints]] = model.jnt_bodyid[moving_joints]
        for body in range(1, model.nbody):
            if not owners[body]:
                owners[body] = owners[model.body_parentid[body]]
        self.owner = owners[self.geom_body]
        a, b = self.pair_array.T
        plane = model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
        foot_plane = (foot[a] & plane[b]) | (plane[a] & foot[b])
        support = {r["id"] for r in rules if r["mode"] == "allow" and r["load_bearing"]}
        terrain = np.zeros(len(self.pairs), dtype=bool)
        for i in np.flatnonzero(foot_plane):
            terrain[i] = any(r["id"] in support for r, _, _ in self.policy.rules.get(self.pairs[i], ()))
        self._foot_ground = {self.pairs[i] for i in np.flatnonzero(terrain)}
        self.movable = (self.owner[a] != self.owner[b]) & ~terrain
        self.max_margin = np.array(
            [
                max(
                    [self.policy.program["default_clearance_m"]]
                    + [r["clearance_m"] for r, _, _ in self.policy.rules.get(pair, ())]
                )
                + max(0.0004, config.scene_collision_margin_m)
                for pair in self.pairs
            ]
        )
        # A plane has unbounded radius. Cull it only with its current world normal.
        self.plane_pairs = np.flatnonzero(plane[a] | plane[b])
        self.planes = np.where(plane[a], a, b)[self.plane_pairs]
        self.shapes = np.where(plane[a], b, a)[self.plane_pairs]
        self.bounding_distance = (self.cache.radius[a] + self.cache.radius[b] + self.max_margin + 1e-8) ** 2
        self._ja, self._jb = np.empty((3, model.nv)), np.empty((3, model.nv))

    def _samples(self, audit: bool) -> list[dict[str, Any]]:
        a, b = self.pair_array.T
        cache, d = self.cache, self.data
        delta = d.geom_xpos[a] - d.geom_xpos[b]
        near = np.einsum("ij,ij->i", delta, delta) <= self.bounding_distance
        pp, plane, shape = self.plane_pairs, self.planes, self.shapes
        normal = d.geom_xmat[plane].reshape(-1, 3, 3)[:, :, 2]
        height = np.einsum("ij,ij->i", normal, d.geom_xpos[shape] - d.geom_xpos[plane])
        near[pp] = height - cache.radius[shape] <= self.max_margin[pp] + 1e-8
        if not audit:
            near &= self.movable
        indices = cache.candidates(self.pair_array, np.flatnonzero(near), self.max_margin)
        self.policy.pairs = [self.pairs[i] for i in indices]
        self.policy.pair_array = self.pair_array[indices]
        cache.oracle.update(d, np.unique(self.policy.pair_array))
        return self.policy.samples(detection=self.detection)

    def _gradient(
        self, a: int, b: int, p_a: np.ndarray, p_b: np.ndarray, normal_b_to_a: np.ndarray
    ) -> np.ndarray:
        mujoco.mj_jac(self.model, self.data, self._ja, None, p_a, self.geom_body[a])
        mujoco.mj_jac(self.model, self.data, self._jb, None, p_b, self.geom_body[b])
        return (normal_b_to_a @ (self._jb - self._ja))[self.idx.opt_dofs]

    def evaluate(self, qpos: np.ndarray, frame: int, *, audit: bool = True) -> CollisionEvaluation:
        """Include fixed-pair violations in audit maxima even when their Jacobian is zero."""
        self.policy.set_state(qpos, float(frame))
        samples = self._samples(audit)
        pens, rows = [], []
        scene_max, native_max = 0.0, 0.0
        for s in samples:
            a, b = s["a"], s["b"]
            scene_max = max(scene_max, s["violation"])
            allowed = (
                s["margin"] <= 0
                and (self.hand_or_foot[a] or self.hand_or_foot[b])
                and not self.allowed.isdisjoint(s["rules"])
            )
            pen = s["margin"] + (0.0004 if allowed else self.config.scene_collision_margin_m) - s["distance"]
            if pen <= 0 or self.owner[a] == self.owner[b]:
                continue
            if (a, b) in self._foot_ground:
                continue
            p_a, p_b = s["points"][:3], s["points"][3:]
            direction = p_a - p_b
            norm = np.linalg.norm(direction)
            if norm < 1e-10:
                direction = self.data.geom_xpos[a] - self.data.geom_xpos[b]
                norm = np.linalg.norm(direction)
                if norm < 1e-10:
                    raise CollisionLinearizationError(
                        "Coincident witnesses and geom centers have no unique normal"
                    )
            elif s["distance"] < 0:
                direction = -direction
            row = self._gradient(a, b, p_a, p_b, direction / norm)
            if np.any(np.abs(row) > 1e-12):
                pens.append(pen)
                rows.append(row)
        mujoco.mj_fwdPosition(self.model, self.data)
        for contact in self.data.contact:
            a, b = contact.geom
            if not (self.robot[a] and self.robot[b]):
                continue
            native_max = max(native_max, -contact.dist)
            pen = self.config.self_collision_margin_m - contact.dist
            if pen > 0 and self.owner[a] != self.owner[b]:
                # MuJoCo's contact normal points from geom 0 to geom 1.
                row = self._gradient(a, b, contact.pos, contact.pos, -contact.frame[:3])
                if np.any(np.abs(row) > 1e-12):
                    pens.append(pen)
                    rows.append(row)
        return CollisionEvaluation(
            np.asarray(pens), np.asarray(rows).reshape(-1, len(self.idx.opt_dofs)), scene_max, native_max
        )
