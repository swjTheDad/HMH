"""XHand retarget + contact optimisation.

    MANO pregrasp frame + object mesh  ─►  xhand qpos (per hand)

One bounded LS minimises fingertip-to-MANO-tip residuals plus
fingertip-to-object-surface residuals, with a penetration barrier. Self-
contained (numpy + scipy + trimesh, small URDF FK inline).
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

from human2robot.assets.hand import (
    LEGACY_TO_OFFICIAL_FRAME,
    OFFICIAL_XHAND_LEFT_URDF,
    OFFICIAL_XHAND_RIGHT_URDF,
    require_official_assets,
)

from .collision_proxy import collision_meshes_from_object
from .geom import (
    JOINTS,
    WRIST_ROT,
    WRIST_XYZ,
    deepest_convex_union_penetration,
    sample_points,
    signed_union_inside_depths,
)

URDF_LEFT = OFFICIAL_XHAND_LEFT_URDF
URDF_RIGHT = OFFICIAL_XHAND_RIGHT_URDF
LEFT_ACTIVE = [
    "left_hand_thumb_bend_joint",
    "left_hand_thumb_rota_joint1",
    "left_hand_thumb_rota_joint2",
    "left_hand_index_bend_joint",
    "left_hand_index_joint1",
    "left_hand_index_joint2",
    "left_hand_mid_joint1",
    "left_hand_mid_joint2",
    "left_hand_ring_joint1",
    "left_hand_ring_joint2",
    "left_hand_pinky_joint1",
    "left_hand_pinky_joint2",
]
RIGHT_ACTIVE = [n.replace("left_", "right_") for n in LEFT_ACTIVE]
LEFT_TIP_LINKS = [
    "left_hand_thumb_rota_tip",
    "left_hand_index_rota_tip",
    "left_hand_mid_tip",
    "left_hand_ring_tip",
    "left_hand_pinky_tip",
]
RIGHT_TIP_LINKS = [n.replace("left_", "right_") for n in LEFT_TIP_LINKS]
LEFT_PALM_LINKS = [
    "left_hand_index_bend_link",
    "left_hand_mid_link1",
    "left_hand_ring_link1",
    "left_hand_pinky_link1",
]
RIGHT_PALM_LINKS = [n.replace("left_", "right_") for n in LEFT_PALM_LINKS]
MANO_TIP_VIDS = [745, 317, 444, 673, 556]
CONTACT_TARGET_M = 0.006
CONTACT_BAND_WEIGHT = 3.0
DENSE_CONTACT_WEIGHT = 0.75
DENSE_CONTACT_SAMPLE_POINTS = 96
SOFT_ACTIVATION_EPS = 0.1
SOFT_CONTACT_ENGAGE_WEIGHT = 0.25
SOFT_WARMSTART_BLEND = 0.55
SOFT_PRIOR_PULL_WEIGHT = 0.18
WRIST_ROT_PRIOR_WEIGHT = 5.0
WRIST_ROT_TEMPORAL_WEIGHT = 10.0
WRIST_ROT_SOFT_PULL_WEIGHT = 3.0
JOINT_POSE_PRIOR_WEIGHT = 1.1
JOINT_POSE_TEMPORAL_WEIGHT = 3.0
JOINT_POSE_SOFT_PULL_WEIGHT = 0.8
PALM_ORIENT_RETARGET_WEIGHT = 0.25
PALM_ORIENT_PRIOR_WEIGHT = 3.0
PALM_MCP_IDS = [1, 4, 10, 7]
_LEGACY_OPERATOR2HAND = {
    "right": np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], dtype=np.float64),
    "left": np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float64),
}
OPERATOR2HAND_RIGHT = _LEGACY_OPERATOR2HAND["right"] @ LEGACY_TO_OFFICIAL_FRAME["right"].T
OPERATOR2HAND_LEFT = _LEGACY_OPERATOR2HAND["left"] @ LEGACY_TO_OFFICIAL_FRAME["left"].T


def _parse_vec(attr, default):
    if attr is None:
        return np.asarray(default, dtype=np.float64)
    vals = np.fromstring(attr, sep=" ", dtype=np.float64)
    if vals.size != 3:
        return np.asarray(default, dtype=np.float64)
    return vals


def _origin_to_mat(elem) -> np.ndarray:
    origin = elem.find("origin")
    xyz = _parse_vec(origin.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0))
    rpy = _parse_vec(origin.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0))
    T = np.eye(4)
    T[:3, :3] = R.from_euler("xyz", rpy).as_matrix()
    T[:3, 3] = xyz
    return T


class _URDFTree:
    """Minimal URDF FK: revolute/continuous/prismatic joints only."""

    def __init__(self, urdf_path: Path):
        self.path = Path(urdf_path).resolve()
        root = ET.parse(str(urdf_path)).getroot()
        self.children_by_parent: Dict[str, List[dict]] = {}
        self.joint_limits: Dict[str, Tuple[float, float]] = {}
        for j in root.findall("joint"):
            (pe, ce) = (j.find("parent"), j.find("child"))
            if pe is None or ce is None:
                continue
            jd = {
                "name": j.get("name"),
                "type": j.get("type"),
                "parent": pe.get("link"),
                "child": ce.get("link"),
                "origin": _origin_to_mat(j),
                "axis": _parse_vec(
                    j.find("axis").get("xyz") if j.find("axis") is not None else None, (1.0, 0.0, 0.0)
                ),
            }
            lim = j.find("limit")
            if lim is not None and lim.get("lower") is not None and (lim.get("upper") is not None):
                self.joint_limits[jd["name"]] = (float(lim.get("lower")), float(lim.get("upper")))
            self.children_by_parent.setdefault(jd["parent"], []).append(jd)

    def fk(self, root_link: str, root_pose: np.ndarray, q_map: Dict[str, float]) -> Dict[str, np.ndarray]:
        T_world = {root_link: root_pose.copy()}
        stack = [root_link]
        while stack:
            parent = stack.pop()
            T_parent = T_world[parent]
            for j in self.children_by_parent.get(parent, []):
                T_joint = j["origin"].copy()
                if j["type"] in ("revolute", "continuous"):
                    theta = float(q_map.get(j["name"], 0.0))
                    axis = j["axis"] / (np.linalg.norm(j["axis"]) + 1e-09)
                    T_rot = np.eye(4)
                    T_rot[:3, :3] = R.from_rotvec(axis * theta).as_matrix()
                    T_joint = T_joint @ T_rot
                elif j["type"] == "prismatic":
                    d = float(q_map.get(j["name"], 0.0))
                    axis = j["axis"] / (np.linalg.norm(j["axis"]) + 1e-09)
                    T_lin = np.eye(4)
                    T_lin[:3, 3] = axis * d
                    T_joint = T_joint @ T_lin
                child = j["child"]
                T_world[child] = T_parent @ T_joint
                stack.append(child)
        return T_world


def _safe_unit(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-08:
        return np.asarray(fallback, dtype=np.float64)
    return vec / norm


def _palm_frame_from_landmarks(
    wrist: np.ndarray,
    index: np.ndarray,
    middle: np.ndarray,
    ring: np.ndarray,
    pinky: np.ndarray,
    *,
    is_left: bool,
) -> np.ndarray:
    """Stable palm frame from wrist + four MCP-like landmarks.

    The previous frame construction used distal/PIP landmarks and a thumb-index
    direction, which becomes unstable during pinch/contact. The MCP plane keeps
    the palm normal tied to the actual hand surface, so a palm flip is visible
    to the optimizer instead of hiding inside wrist rotvec ambiguity.
    """
    origin = np.asarray(wrist, dtype=np.float64)
    fingers = np.asarray([index, middle, ring, pinky], dtype=np.float64)
    x = _safe_unit(fingers.mean(axis=0) - origin, np.array([1.0, 0.0, 0.0]))
    across = _safe_unit(fingers[0] - fingers[-1], np.array([0.0, 1.0, 0.0]))
    z = _safe_unit(np.cross(x, across), np.array([0.0, 0.0, 1.0]))
    if is_left:
        z = -z
    y = _safe_unit(np.cross(z, x), np.array([0.0, 1.0, 0.0]))
    z = _safe_unit(np.cross(x, y), z)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = origin
    return T


def _mano_palm_frame(joints: np.ndarray, is_left: bool) -> np.ndarray:
    joints = np.asarray(joints, dtype=np.float64)
    (index, middle, ring, pinky) = joints[PALM_MCP_IDS]
    return _palm_frame_from_landmarks(joints[0], index, middle, ring, pinky, is_left=is_left)


def _xhand_palm_init(palm_mano: np.ndarray, is_left: bool) -> np.ndarray:
    M = OPERATOR2HAND_LEFT if is_left else OPERATOR2HAND_RIGHT
    T = np.eye(4)
    T[:3, :3] = M
    return palm_mano @ T


def _extract_tips(T_world: Dict[str, np.ndarray], tip_links: List[str]) -> np.ndarray:
    return np.stack([T_world[tl][:3, 3] if tl in T_world else np.zeros(3) for tl in tip_links])


def _fk_tips(urdf: _URDFTree, side: str, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    (T_world, T_pose) = _fk_world(urdf, side, theta)
    tip_links = LEFT_TIP_LINKS if side == "left" else RIGHT_TIP_LINKS
    return (_extract_tips(T_world, tip_links), T_pose)


def _joint_bounds(urdf: _URDFTree, active: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    (lo, hi) = ([], [])
    for n in active:
        lim = urdf.joint_limits.get(n)
        if lim is None:
            lo.append(-1.5)
            hi.append(1.5)
        else:
            lo.append(lim[0])
            hi.append(lim[1])
    return (np.asarray(lo), np.asarray(hi))


def _jitter_theta(
    theta: np.ndarray,
    rng: Optional[np.random.Generator],
    *,
    wrist_xyz_jitter_m: float,
    wrist_rot_jitter_rad: float,
    joint_jitter_rad: float,
) -> np.ndarray:
    if rng is None:
        return theta.copy()
    out = theta.astype(np.float64).copy()
    if wrist_xyz_jitter_m > 0.0:
        out[WRIST_XYZ] += rng.normal(scale=wrist_xyz_jitter_m, size=3)
    if wrist_rot_jitter_rad > 0.0:
        out[WRIST_ROT] += rng.normal(scale=wrist_rot_jitter_rad, size=3)
    if joint_jitter_rad > 0.0:
        out[JOINTS] += rng.normal(scale=joint_jitter_rad, size=out.shape[0] - 6)
    return out


def _rotation_error(current_rotvec: np.ndarray, target_rotvec: np.ndarray) -> np.ndarray:
    """SO(3) residual from target to current, avoiding rotvec wrap jumps."""
    try:
        return (
            R.from_rotvec(np.asarray(current_rotvec, dtype=np.float64))
            * R.from_rotvec(np.asarray(target_rotvec, dtype=np.float64)).inv()
        ).as_rotvec()
    except ValueError:
        return np.asarray(current_rotvec, dtype=np.float64) - np.asarray(target_rotvec, dtype=np.float64)


def _rotation_matrix_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    try:
        return (
            R.from_matrix(np.asarray(current, dtype=np.float64))
            * R.from_matrix(np.asarray(target, dtype=np.float64)).inv()
        ).as_rotvec()
    except ValueError:
        return np.zeros(3, dtype=np.float64)


def _blend_rotvec(start_rotvec: np.ndarray, target_rotvec: np.ndarray, blend: float) -> np.ndarray:
    blend = float(np.clip(blend, 0.0, 1.0))
    if blend <= 0.0:
        return np.asarray(start_rotvec, dtype=np.float64).copy()
    if blend >= 1.0:
        return np.asarray(target_rotvec, dtype=np.float64).copy()
    try:
        start = R.from_rotvec(np.asarray(start_rotvec, dtype=np.float64))
        target = R.from_rotvec(np.asarray(target_rotvec, dtype=np.float64))
        delta = target * start.inv()
        return (R.from_rotvec(delta.as_rotvec() * blend) * start).as_rotvec()
    except ValueError:
        return (1.0 - blend) * np.asarray(start_rotvec, dtype=np.float64) + blend * np.asarray(
            target_rotvec, dtype=np.float64
        )


def _blend_theta(start: np.ndarray, target: np.ndarray, blend: float) -> np.ndarray:
    out = (1.0 - blend) * np.asarray(start, dtype=np.float64) + blend * np.asarray(target, dtype=np.float64)
    out[WRIST_ROT] = _blend_rotvec(start[WRIST_ROT], target[WRIST_ROT], blend)
    return out


def _smoothstep01(value: float) -> float:
    x = float(np.clip(value, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def _limit_wrist_rotation_step(
    theta: np.ndarray, previous: Optional[np.ndarray], *, max_step_deg: float
) -> tuple[np.ndarray, float, bool]:
    """Limit SO(3) motion while leaving current-frame wrist XYZ untouched."""
    out = np.asarray(theta, dtype=np.float64).copy()
    if previous is None:
        return (out, 0.0, False)
    previous = np.asarray(previous, dtype=np.float64)
    previous_rotation = R.from_rotvec(previous[WRIST_ROT])
    current_rotation = R.from_rotvec(out[WRIST_ROT])
    delta = current_rotation * previous_rotation.inv()
    step_rad = float(delta.magnitude())
    max_step_rad = float(np.deg2rad(max_step_deg))
    if step_rad <= max_step_rad + 1e-12:
        return (out, float(np.rad2deg(step_rad)), False)
    limited_delta = R.from_rotvec(delta.as_rotvec() * (max_step_rad / step_rad))
    out[WRIST_ROT] = (limited_delta * previous_rotation).as_rotvec()
    return (out, float(max_step_deg), True)


@dataclass
class HandResult:
    side: str
    active: bool
    qpos: np.ndarray
    hand_link_pose: np.ndarray
    tip_world: np.ndarray
    mano_tip_target: np.ndarray
    contact_distance: np.ndarray
    retarget_tip_err_m: float
    contact_mean_dist_m: float
    mesh_verts: np.ndarray
    mesh_faces: np.ndarray


@lru_cache(maxsize=4)
def _load_hand_visuals(urdf_path_str: str) -> Dict[str, List[dict]]:
    """Per-link visual meshes, already baked into link-local frames."""
    urdf_path = Path(urdf_path_str)
    urdf_dir = urdf_path.parent
    root = ET.parse(str(urdf_path)).getroot()
    link_visuals: Dict[str, List[dict]] = {}
    for link in root.findall("link"):
        name = link.get("name")
        vis_list = []
        for v in link.findall("visual"):
            mesh_elem = v.find("geometry/mesh")
            if mesh_elem is None:
                continue
            fname = mesh_elem.get("filename")
            if not fname:
                continue
            scale = _parse_vec(mesh_elem.get("scale"), (1.0, 1.0, 1.0))
            origin = _origin_to_mat(v)
            mesh_path = fname.replace("\\", "/")
            if mesh_path.startswith("package://"):
                rel = mesh_path[len("package://") :]
                if "/" in rel:
                    rel = rel.split("/", 1)[1]
                candidates = [urdf_dir / rel, urdf_dir.parent / rel, urdf_dir.parent.parent / rel]
            else:
                candidates = [
                    urdf_dir / mesh_path,
                    urdf_dir.parent / mesh_path,
                    urdf_dir.parent.parent / mesh_path,
                ]
            mp = next((c for c in candidates if c.exists()), None)
            if mp is None:
                continue
            try:
                m = trimesh.load(str(mp), force="mesh", process=False)
            except Exception:
                continue
            v_local = np.asarray(m.vertices, dtype=np.float64).copy() * scale[None, :]
            vh = np.concatenate([v_local, np.ones((v_local.shape[0], 1))], axis=1)
            v_local = (origin @ vh.T).T[:, :3]
            vis_list.append({"vertices_local": v_local, "faces": np.asarray(m.faces, dtype=np.int32).copy()})
        link_visuals[name] = vis_list
    return link_visuals


def _fk_world(urdf: _URDFTree, side: str, theta: np.ndarray) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    active = LEFT_ACTIVE if side == "left" else RIGHT_ACTIVE
    T_pose = np.eye(4)
    T_pose[:3, :3] = R.from_rotvec(theta[WRIST_ROT]).as_matrix()
    T_pose[:3, 3] = theta[WRIST_XYZ]
    q_map = dict(zip(active, theta[JOINTS]))
    T_world = urdf.fk(f"{side}_hand_link", T_pose, q_map)
    return (T_world, T_pose)


def _xhand_palm_frame(
    T_world: Dict[str, np.ndarray], T_pose: np.ndarray, side: str, tips: Optional[np.ndarray] = None
) -> np.ndarray:
    is_left = side == "left"
    palm_links = LEFT_PALM_LINKS if is_left else RIGHT_PALM_LINKS
    if all((link in T_world for link in palm_links)):
        (index, middle, ring, pinky) = [T_world[link][:3, 3] for link in palm_links]
    elif tips is not None and len(tips) >= 5:
        (index, middle, ring, pinky) = (tips[1], tips[2], tips[3], tips[4])
    else:
        R_pose = T_pose[:3, :3]
        origin = T_pose[:3, 3]
        index = origin + R_pose[:, 0] * 0.05 + R_pose[:, 1] * 0.03
        middle = origin + R_pose[:, 0] * 0.06
        ring = origin + R_pose[:, 0] * 0.05 - R_pose[:, 1] * 0.02
        pinky = origin + R_pose[:, 0] * 0.045 - R_pose[:, 1] * 0.04
    return _palm_frame_from_landmarks(T_pose[:3, 3], index, middle, ring, pinky, is_left=is_left)


def _palm_orientation_error(
    T_world: Dict[str, np.ndarray],
    T_pose: np.ndarray,
    side: str,
    target_palm_frame: np.ndarray,
    tips: Optional[np.ndarray] = None,
) -> np.ndarray:
    palm_frame = _xhand_palm_frame(T_world, T_pose, side, tips)
    return _rotation_matrix_error(palm_frame[:3, :3], target_palm_frame[:3, :3])


def _palm_alignment_metrics(
    urdf: _URDFTree, side: str, theta: np.ndarray, mano_joints: np.ndarray
) -> dict[str, float]:
    (T_world, T_pose) = _fk_world(urdf, side, theta)
    tip_links = LEFT_TIP_LINKS if side == "left" else RIGHT_TIP_LINKS
    tips = _extract_tips(T_world, tip_links)
    target = _mano_palm_frame(mano_joints, side == "left")
    current = _xhand_palm_frame(T_world, T_pose, side, tips)
    err = _rotation_matrix_error(current[:3, :3], target[:3, :3])
    return {
        "palm_orient_err_deg": float(np.rad2deg(np.linalg.norm(err))),
        "palm_normal_dot": float(np.dot(current[:3, 2], target[:3, 2])),
    }


def _mesh_from_fk(urdf_path: Path, T_world: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Reconstruct the hand mesh from cached link-local visuals + current FK."""
    link_visuals = _load_hand_visuals(str(urdf_path))
    verts_all: List[np.ndarray] = []
    faces_all: List[np.ndarray] = []
    offset = 0
    for link_name, T_link in T_world.items():
        for vis in link_visuals.get(link_name, []):
            v_local = vis["vertices_local"]
            f = vis["faces"]
            vh = np.concatenate([v_local, np.ones((v_local.shape[0], 1))], axis=1)
            vw = (T_link @ vh.T).T[:, :3]
            verts_all.append(vw)
            faces_all.append(f + offset)
            offset += vw.shape[0]
    if not verts_all:
        return (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32))
    return (np.concatenate(verts_all, axis=0), np.concatenate(faces_all, axis=0))


@lru_cache(maxsize=32)
def _load_hand_visual_samples(urdf_path_str: str, max_points: int) -> Dict[str, List[np.ndarray]]:
    """Area-balanced link-local probes with explicit visual-mesh extrema."""
    link_visuals = _load_hand_visuals(urdf_path_str)
    entries: list[tuple[str, int, dict, trimesh.Trimesh, float]] = []
    for link_name, visuals in link_visuals.items():
        for visual_index, vis in enumerate(visuals):
            mesh = trimesh.Trimesh(vertices=vis["vertices_local"], faces=vis["faces"], process=False)
            entries.append((link_name, visual_index, vis, mesh, max(float(mesh.area), 1e-12)))
    if not entries or max_points <= 0:
        return {}
    minimum_per_visual = 64
    budget = max(int(max_points), minimum_per_visual * len(entries))
    remaining = budget - minimum_per_visual * len(entries)
    areas = np.asarray([entry[4] for entry in entries], dtype=np.float64)
    raw_extra = remaining * areas / areas.sum()
    counts = np.full(len(entries), minimum_per_visual, dtype=np.int32) + np.floor(raw_extra).astype(np.int32)
    for index in np.argsort(-(raw_extra - np.floor(raw_extra)))[: budget - int(counts.sum())]:
        counts[index] += 1
    out: Dict[str, List[np.ndarray]] = {}
    for count, (link_name, visual_index, vis, mesh, _) in zip(counts, entries):
        vertices = np.asarray(vis["vertices_local"], dtype=np.float64)
        extrema_index = np.unique(np.concatenate([np.argmin(vertices, axis=0), np.argmax(vertices, axis=0)]))
        extrema = vertices[extrema_index]
        surface_count = max(0, int(count) - len(extrema))
        seed = zlib.crc32(f"{link_name}:{visual_index}:{max_points}".encode("utf-8"))
        surface = (
            trimesh.sample.sample_surface(mesh, surface_count, seed=seed)[0]
            if surface_count > 0
            else np.zeros((0, 3), dtype=np.float64)
        )
        out.setdefault(link_name, []).append(np.concatenate([extrema, surface], axis=0))
    return out


def _sampled_mesh_points_from_fk(
    urdf_path: Path, T_world: Dict[str, np.ndarray], max_points: int, *, proximal_only: bool = False
) -> np.ndarray:
    sampled = _load_hand_visual_samples(str(urdf_path), int(max_points))
    pts_all: List[np.ndarray] = []
    for link_name, T_link in T_world.items():
        if proximal_only and ("tip" in link_name or "link2" in link_name):
            continue
        for v_local in sampled.get(link_name, []):
            vh = np.concatenate([v_local, np.ones((v_local.shape[0], 1))], axis=1)
            pts_all.append((T_link @ vh.T).T[:, :3])
    if not pts_all:
        return np.zeros((0, 3), dtype=np.float64)
    return np.concatenate(pts_all, axis=0)


def _build_hand_mesh(
    urdf_path: Path, urdf: _URDFTree, side: str, theta: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    (T_world, _) = _fk_world(urdf, side, theta)
    return _mesh_from_fk(urdf_path, T_world)


def _penetration_residual(
    urdf_path: Path,
    T_world: Dict[str, np.ndarray],
    collision_meshes: tuple[trimesh.Trimesh, ...],
    *,
    penetration_weight: float,
    penetration_margin_m: float,
    penetration_sample_points: int,
) -> np.ndarray:
    if not collision_meshes or penetration_weight <= 0.0:
        return np.zeros(0, dtype=np.float64)
    query = _sampled_mesh_points_from_fk(urdf_path, T_world, penetration_sample_points)
    if len(query) == 0:
        return np.zeros(0, dtype=np.float64)
    inside = signed_union_inside_depths(query, collision_meshes)
    return np.maximum(inside - penetration_margin_m, 0.0) * penetration_weight


def _source_contact_residual(
    urdf_path: Path,
    T_world: Dict[str, np.ndarray],
    source_contact_anchors_world: Optional[np.ndarray],
    source_contact_anchor_weights: Optional[np.ndarray],
    *,
    dense_contact_weight: float,
    dense_contact_sample_points: int,
) -> np.ndarray:
    if source_contact_anchors_world is None or dense_contact_weight <= 0.0:
        return np.zeros(0, dtype=np.float64)
    anchors = np.asarray(source_contact_anchors_world, dtype=np.float64)
    if len(anchors) == 0:
        return np.zeros(0, dtype=np.float64)
    hand_query = _sampled_mesh_points_from_fk(urdf_path, T_world, dense_contact_sample_points)
    if len(hand_query) == 0:
        return np.zeros(0, dtype=np.float64)
    weights = (
        np.asarray(source_contact_anchor_weights, dtype=np.float64)
        if source_contact_anchor_weights is not None
        else np.ones(len(anchors), dtype=np.float64)
    )
    if weights.shape[0] != anchors.shape[0]:
        weights = np.ones(len(anchors), dtype=np.float64)
    near_idx = cKDTree(hand_query).query(anchors, k=1)[1]
    near_pts = hand_query[near_idx]
    scale = dense_contact_weight / max(np.sqrt(float(len(anchors))), 1.0)
    return ((near_pts - anchors) * weights[:, None]).reshape(-1) * scale


def _source_contact_wrist_residual(
    urdf_path: Path,
    T_world: Dict[str, np.ndarray],
    wrist_world: np.ndarray,
    wrist_target: Optional[np.ndarray],
    source_contact_anchors_world: Optional[np.ndarray],
    source_contact_anchor_weights: Optional[np.ndarray],
    *,
    dense_contact_weight: float,
    dense_contact_sample_points: int,
) -> np.ndarray:
    if wrist_target is None or source_contact_anchors_world is None or dense_contact_weight <= 0.0:
        return np.zeros(0, dtype=np.float64)
    anchors = np.asarray(source_contact_anchors_world, dtype=np.float64)
    if len(anchors) == 0:
        return np.zeros(0, dtype=np.float64)
    hand_query = _sampled_mesh_points_from_fk(urdf_path, T_world, dense_contact_sample_points)
    if len(hand_query) == 0:
        return np.zeros(0, dtype=np.float64)
    weights = (
        np.asarray(source_contact_anchor_weights, dtype=np.float64)
        if source_contact_anchor_weights is not None
        else np.ones(len(anchors), dtype=np.float64)
    )
    if weights.shape[0] != anchors.shape[0]:
        weights = np.ones(len(anchors), dtype=np.float64)
    weights = np.clip(weights, 0.001, None)
    near_idx = cKDTree(hand_query).query(anchors, k=1)[1]
    near_pts = hand_query[near_idx]
    src_center = np.average(anchors, axis=0, weights=weights)
    hand_center = np.average(near_pts, axis=0, weights=weights)
    target_delta = src_center - np.asarray(wrist_target, dtype=np.float64)
    hand_delta = hand_center - np.asarray(wrist_world, dtype=np.float64)
    return (hand_delta - target_delta) * (1.5 * dense_contact_weight)


def _solve_retarget_only(
    urdf: _URDFTree,
    side: str,
    mano_joints: np.ndarray,
    mano_vertices: np.ndarray,
    wrist_position_weight: float = 1.0,
) -> np.ndarray:
    """Retarget-only seed: MANO fingertip vertices → XHand qpos."""
    active = LEFT_ACTIVE if side == "left" else RIGHT_ACTIVE
    is_left = side == "left"
    palm = _mano_palm_frame(mano_joints, is_left)
    hand_link = _xhand_palm_init(palm, is_left)
    theta0 = np.zeros(18)
    theta0[WRIST_XYZ] = hand_link[:3, 3]
    theta0[WRIST_ROT] = R.from_matrix(hand_link[:3, :3]).as_rotvec()
    q_prior = np.array([0.0, 0.6, 0.5, 0.0, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4])
    theta0[JOINTS] = q_prior
    (lo_q, hi_q) = _joint_bounds(urdf, active)
    lb = np.concatenate([theta0[WRIST_XYZ] - 0.3, np.full(3, -np.pi), lo_q])
    ub = np.concatenate([theta0[WRIST_XYZ] + 0.3, np.full(3, np.pi), hi_q])
    theta0 = np.clip(theta0, lb + 1e-06, ub - 1e-06)
    tip_targets = mano_vertices[MANO_TIP_VIDS]
    wrist_target = mano_joints[0]

    def res(theta: np.ndarray) -> np.ndarray:
        (T_world, T_pose) = _fk_world(urdf, side, theta)
        tip_links = LEFT_TIP_LINKS if side == "left" else RIGHT_TIP_LINKS
        tips = _extract_tips(T_world, tip_links)
        r_tip = (tips - tip_targets).reshape(-1)
        r_wrist = (T_pose[:3, 3] - wrist_target) * wrist_position_weight
        r_palm = _palm_orientation_error(T_world, T_pose, side, palm, tips) * PALM_ORIENT_RETARGET_WEIGHT
        r_q = (theta[JOINTS] - q_prior) * 0.05
        return np.concatenate([r_tip, r_wrist, r_palm, r_q], axis=0)

    out = least_squares(res, theta0, bounds=(lb, ub), max_nfev=300, method="trf", xtol=1e-08, ftol=1e-08)
    return out.x


__all__ = [
    "json",
    "zlib",
    "dataclass",
    "lru_cache",
    "Path",
    "Callable",
    "Dict",
    "List",
    "Optional",
    "Tuple",
    "np",
    "least_squares",
    "cKDTree",
    "R",
    "trimesh",
    "LEGACY_TO_OFFICIAL_FRAME",
    "OFFICIAL_XHAND_LEFT_URDF",
    "OFFICIAL_XHAND_RIGHT_URDF",
    "require_official_assets",
    "collision_meshes_from_object",
    "JOINTS",
    "WRIST_ROT",
    "WRIST_XYZ",
    "deepest_convex_union_penetration",
    "sample_points",
    "signed_union_inside_depths",
    "ET",
]
