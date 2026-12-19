"""Stage A reference metrics on exact MuJoCo geometry.

This is the single implementation behind the Stage A acceptance gate. The definitions follow the
evaluator used for the 20-clip three-way comparison (ours / EMR / HOI-Retarget), so numbers stay
comparable with that baseline, with two additions that do not trust the solver's own stance labels:

* ``slip_grounded_cm_s`` and ``foot_tilt_grounded_p95_deg`` use a geometric grounded-foot test
  (lowest sole point within ``ground_tolerance_m`` of the floor) instead of the declared stance;
* the grounded slip is measured on the sole points, so pivoting on the spot counts as slip.

All penetrations come from MuJoCo's own narrow phase on the scene model, i.e. on the same geoms the
physics stage simulates. Two depth estimates are reported:

* the unsuffixed ``*_pen_*`` keys use the scene's configured narrow phase (the Stage A scenes select
  libccd, whose MPR depth is taken along its portal direction and can exceed the true depth severalfold
  on elongated convex parts such as a mop pole); they match the historical comparison table;
* the ``*_exact_*`` keys use MuJoCo's native GJK/EPA narrow phase, i.e. the minimum translation depth.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError

GRAVITY = 9.81


@dataclass(frozen=True)
class RobotMetricSpec:
    """Names that identify the robot's parts inside a scene model (no substring matching)."""

    pelvis: str
    torso: str
    feet: tuple[str, str]
    hands: tuple[str, str]
    leg_roots: tuple[str, str]
    leg_joints: tuple[str, ...]
    palm_offsets: tuple[tuple[float, float, float], tuple[float, float, float]]
    prefix: str = "robot/"


@dataclass(frozen=True)
class StageAClip:
    """One reference trajectory together with the labels the metrics need."""

    model: mujoco.MjModel
    qpos: np.ndarray  # (T, nq)
    fps: float
    stance: np.ndarray  # (T, 2) declared stance per foot, >0.5 means support
    hand_active: np.ndarray  # (T, 2) bool, hand-object contact frames
    object_bodies: tuple[str, ...]
    palm_targets: np.ndarray | None = None  # (T, 2, 3) world palm centres of the source hands
    ground_tolerance_m: float = 0.003
    support_height_m: float = 0.025
    extra: dict = field(default_factory=dict)


def signed_distance_to_hull(point: np.ndarray, points: np.ndarray) -> float:
    """Signed distance (positive inside) from a 2-D point to the convex hull of 2-D points."""
    if len(points) == 0:
        return -1.0
    if len(points) < 3:
        return -float(np.min(np.linalg.norm(points - point, axis=1)))
    try:
        hull = ConvexHull(points)
    except QhullError:
        return -float(np.min(np.linalg.norm(points - point, axis=1)))
    values = hull.equations[:, :2] @ point + hull.equations[:, 2]
    if np.max(values) <= 0.0:
        return float(-np.max(values))
    vertices = points[hull.vertices]
    nxt = np.roll(vertices, -1, axis=0)
    edge = nxt - vertices
    u = np.clip(np.einsum("ij,ij->i", point - vertices, edge) / np.maximum((edge**2).sum(1), 1e-12), 0, 1)
    return -float(np.min(np.linalg.norm(point - (vertices + u[:, None] * edge), axis=1)))


def _subtree(model: mujoco.MjModel, root: int) -> set[int]:
    result = set()
    for body in range(model.nbody):
        current = body
        while current and current != root:
            current = int(model.body_parentid[current])
        if current == root:
            result.add(body)
    return result


class _Index:
    """Geom and body sets resolved once from names."""

    def __init__(self, model: mujoco.MjModel, spec: RobotMetricSpec, object_bodies: tuple[str, ...]):
        def body(name: str) -> int:
            return model.body(spec.prefix + name).id

        self.pelvis, self.torso = body(spec.pelvis), body(spec.torso)
        self.feet = [body(n) for n in spec.feet]
        self.hands = [body(n) for n in spec.hands]
        robot_bodies = _subtree(model, self.pelvis)
        self.robot_bodies = np.array(sorted(robot_bodies))
        collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        geom_body = model.geom_bodyid
        object_ids = {model.body(n).id for n in object_bodies}
        self.robot_geom = collidable & np.isin(geom_body, list(robot_bodies))
        self.object_geom = collidable & np.isin(geom_body, list(object_ids))
        self.static_scene_geom = collidable & (model.body_weldid[geom_body] == 0) & ~self.object_geom & ~self.robot_geom
        self.env_geom = (
            collidable
            & ~self.robot_geom
            & ~self.object_geom
            & (model.geom_type != mujoco.mjtGeom.mjGEOM_PLANE)
        )
        lower = {self.pelvis}
        for name in spec.leg_roots:
            lower |= _subtree(model, body(name))
        self.lower_geom = self.robot_geom & np.isin(geom_body, list(lower))
        self.hand_geom = [self.robot_geom & np.isin(geom_body, list(_subtree(model, h))) for h in self.hands]
        self.palm_geom = [self.robot_geom & (geom_body == h) for h in self.hands]
        self.sole_geoms = [
            np.flatnonzero((geom_body == f) & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE))
            for f in self.feet
        ]
        if any(len(g) == 0 for g in self.sole_geoms):
            raise ValueError("Each foot body needs sphere sole geoms")
        self.leg_qadr = np.array([model.joint(spec.prefix + n).qposadr[0] for n in spec.leg_joints])
        self.object_geom_ids = np.flatnonzero(self.object_geom)
        self.masses = model.body_mass[self.robot_bodies]


def _native_ccd_copy(model: mujoco.MjModel) -> mujoco.MjModel:
    exact = copy.copy(model)
    exact.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    return exact


def _accumulate_penetrations(
    model: mujoco.MjModel, data: mujoco.MjData, index: _Index, active: np.ndarray, worst: dict[str, float]
) -> None:
    """Update the worst penetration depth per category from the contacts currently in ``data``."""
    for k in range(data.ncon):
        c = data.contact[k]
        if c.dist >= 0.0:
            continue
        depth, g1, g2 = -float(c.dist), int(c.geom1), int(c.geom2)
        r1, r2 = index.robot_geom[g1], index.robot_geom[g2]
        if (index.object_geom[g1] and index.static_scene_geom[g2]) or (
            index.object_geom[g2] and index.static_scene_geom[g1]
        ):
            worst["object_static"] = max(worst["object_static"], depth)
        elif r1 and r2:
            worst["self"] = max(worst["self"], depth)
        elif (r1 and index.env_geom[g2]) or (r2 and index.env_geom[g1]):
            worst["env"] = max(worst["env"], depth)
        elif (index.lower_geom[g1] and index.object_geom[g2]) or (
            index.lower_geom[g2] and index.object_geom[g1]
        ):
            worst["lower_object"] = max(worst["lower_object"], depth)
        if (index.object_geom[g1] and r2) or (index.object_geom[g2] and r1):
            rg = g2 if index.object_geom[g1] else g1
            for h in range(2):
                if active[h] and index.palm_geom[h][rg]:
                    worst["palm"] = max(worst["palm"], depth)
                if active[h] and index.hand_geom[h][rg]:
                    worst["hand"] = max(worst["hand"], depth)


def evaluate(clip: StageAClip, spec: RobotMetricSpec) -> dict[str, float]:
    """Compute all Stage A metrics for one clip. Lengths are millimetres unless the key says otherwise."""
    model, qpos, fps = clip.model, np.asarray(clip.qpos, dtype=np.float64), float(clip.fps)
    frames = len(qpos)
    stance = np.asarray(clip.stance) > 0.5
    active = np.asarray(clip.hand_active, dtype=bool)
    if stance.shape != (frames, 2) or active.shape != (frames, 2):
        raise ValueError("stance and hand_active must have shape (frames, 2)")
    index = _Index(model, spec, clip.object_bodies)
    data = mujoco.MjData(model)
    exact_model = _native_ccd_copy(model)
    exact_data = mujoco.MjData(exact_model)
    offsets = np.asarray(spec.palm_offsets, dtype=np.float64)

    foot_pos = np.empty((frames, 2, 3))
    foot_up = np.empty((frames, 2))
    sole_xy: list[list[np.ndarray]] = [[], []]
    sole_low = np.empty((frames, 2))
    pelvis_left = np.empty((frames, 2))
    pelvis_r21 = np.empty(frames)
    torso_up = np.empty(frames)
    com = np.empty((frames, 3))
    palm_error, palm_gap, hand_gap = [], [], []
    worst = {"palm": 0.0, "hand": 0.0, "lower_object": 0.0, "env": 0.0, "self": 0.0, "object_static": 0.0}
    exact = dict(worst)
    segment = np.zeros(6)

    for t in range(frames):
        for m, d in ((model, data), (exact_model, exact_data)):
            d.qpos[:] = qpos[t]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_collision(m, d)
        for f in range(2):
            b = index.feet[f]
            foot_pos[t, f] = data.xpos[b]
            foot_up[t, f] = data.xmat[b, 8]
            g = index.sole_geoms[f]
            low = data.geom_xpos[g].copy()
            low[:, 2] -= model.geom_size[g, 0]
            sole_low[t, f] = low[:, 2].min()
            sole_xy[f].append(low[:, :2])
        pelvis_left[t] = data.xmat[index.pelvis, [1, 4]]
        pelvis_r21[t] = data.xmat[index.pelvis, 7]
        torso_up[t] = data.xmat[index.torso, 8]
        com[t] = index.masses @ data.xipos[index.robot_bodies] / index.masses.sum()

        for h in range(2):
            if not active[t, h]:
                continue
            b = index.hands[h]
            if clip.palm_targets is not None:
                palm = data.xpos[b] + data.xmat[b].reshape(3, 3) @ offsets[h]
                palm_error.append(np.linalg.norm(palm - clip.palm_targets[t, h]))
            if len(index.object_geom_ids):
                for mask, sink in ((index.palm_geom[h], palm_gap), (index.hand_geom[h], hand_gap)):
                    ids = np.flatnonzero(mask)
                    if len(ids):
                        distance = min(
                            mujoco.mj_geomDistance(exact_model, exact_data, int(a), int(o), 1.0, segment)
                            for a in ids
                            for o in index.object_geom_ids
                        )
                        sink.append(max(0.0, distance))

        _accumulate_penetrations(model, data, index, active[t], worst)
        _accumulate_penetrations(exact_model, exact_data, index, active[t], exact)

    # Balance: dynamic ZMP and static CoM against the hull of the grounded sole points.
    acc = np.zeros_like(com)
    if frames >= 3:
        acc[1:-1] = (com[2:] - 2.0 * com[1:-1] + com[:-2]) * fps**2
        acc[0], acc[-1] = acc[1], acc[-2]
    effective_g = np.maximum(GRAVITY + acc[:, 2:3], 1.0)
    zmp = com[:, :2] - np.maximum(com[:, 2:3], 0.1) / effective_g * acc[:, :2]
    radius = float(model.geom_size[index.sole_geoms[0][0], 0])
    supported = stance | (sole_low <= clip.support_height_m)
    zmp_margin, com_margin = np.empty(frames), np.empty(frames)
    for t in range(frames):
        points = [sole_xy[f][t] for f in range(2) if supported[t, f]]
        points = np.vstack(points) if points else np.zeros((0, 2))
        zmp_margin[t] = signed_distance_to_hull(zmp[t], points) + radius
        com_margin[t] = signed_distance_to_hull(com[t, :2], points) + radius

    # Feet: declared-stance metrics (comparable with the baseline) and geometric grounded metrics.
    speed = np.linalg.norm(np.diff(foot_pos[:, :, :2], axis=0), axis=2) * fps  # (T-1, 2)
    declared_pair = stance[:-1] & stance[1:]
    tilt = np.rad2deg(np.arccos(np.clip(foot_up, -1.0, 1.0)))
    grounded = sole_low <= clip.ground_tolerance_m
    grounded_pair = grounded[:-1] & grounded[1:]
    sole_speed = np.empty((frames - 1, 2))
    for f in range(2):
        points = np.stack(sole_xy[f])  # (T, n, 2)
        sole_speed[:, f] = np.linalg.norm(np.diff(points, axis=0), axis=2).mean(axis=1) * fps

    def stat(values: np.ndarray, fn) -> float:
        return float(fn(values)) if values.size else 0.0

    left = pelvis_left / np.maximum(np.linalg.norm(pelvis_left, axis=1, keepdims=True), 1e-8)
    width = np.einsum("ij,ij->i", foot_pos[:, 0, :2] - foot_pos[:, 1, :2], left)
    leg = qpos[:, index.leg_qadr]
    jerk = np.diff(leg, n=3, axis=0) * fps**3 if frames >= 4 else np.zeros((1, leg.shape[1]))

    def mm(value: float) -> float:
        return round(1000.0 * float(value), 2)

    return {
        "frames": frames,
        "palm_tgt_med_mm": mm(np.median(palm_error)) if palm_error else 0.0,
        "palm_tgt_max_mm": mm(np.max(palm_error)) if palm_error else 0.0,
        "palm_gap_med_mm": mm(np.median(palm_gap)) if palm_gap else 0.0,
        "palm_pen_max_mm": mm(worst["palm"]),
        "hand_gap_med_mm": mm(np.median(hand_gap)) if hand_gap else 0.0,
        "hand_pen_max_mm": mm(worst["hand"]),
        "hand_pen_exact_max_mm": mm(exact["hand"]),
        "env_pen_max_mm": mm(worst["env"]),
        "env_pen_exact_max_mm": mm(exact["env"]),
        "object_static_pen_exact_max_mm": mm(exact["object_static"]),
        "floor_pen_max_mm": mm(max(0.0, -float(sole_low.min()))),
        "foot_float_med_mm": mm(stat(np.maximum(0.0, sole_low[stance]), np.median)),
        "self_pen_max_mm": mm(worst["self"]),
        "self_pen_exact_max_mm": mm(exact["self"]),
        "lb_obj_pen_mm": mm(worst["lower_object"]),
        "lb_obj_pen_exact_mm": mm(exact["lower_object"]),
        "zmp_med_mm": round(1000.0 * float(np.median(zmp_margin)), 1),
        "zmp_min_mm": round(1000.0 * float(zmp_margin.min()), 1),
        "zmp_viol_pct": round(100.0 * float((zmp_margin < 0.0).mean()), 1),
        "com_viol_pct": round(100.0 * float((com_margin < 0.0).mean()), 1),
        "slip_cm_s": round(100.0 * stat(speed[declared_pair], np.mean), 2),
        "slip_grounded_cm_s": round(100.0 * stat(sole_speed[grounded_pair], np.mean), 2),
        "slip_grounded_p95_cm_s": round(100.0 * stat(sole_speed[grounded_pair], lambda v: np.percentile(v, 95)), 2),
        "foot_tilt_p95_deg": round(stat(tilt[stance], lambda v: np.percentile(v, 95)), 2),
        "foot_tilt_grounded_p95_deg": round(stat(tilt[grounded], lambda v: np.percentile(v, 95)), 2),
        "grounded_frame_pct": round(100.0 * float(grounded.any(axis=1).mean()), 1),
        "sw_min_m": round(float(width.min()), 3),
        "sw_med_m": round(float(np.median(width)), 3),
        "pel_roll_max_deg": round(float(np.rad2deg(np.abs(np.arcsin(np.clip(pelvis_r21, -1, 1))).max())), 1),
        "tor_max_deg": round(float(np.rad2deg(np.arccos(np.clip(torso_up, -1, 1))).max()), 1),
        "leg_jerk_rms": round(float(np.sqrt(np.mean(jerk**2))), 1),
        "leg_jerk_peak": round(float(np.sqrt((jerk**2).mean(axis=1)).max()), 1),
        "bimanual": bool((active[:, 0] & active[:, 1]).any()),
    }
