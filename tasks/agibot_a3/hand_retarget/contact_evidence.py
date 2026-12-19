"""Exact convex surface queries and twelve-patch human contact evidence in object coordinates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import fcl
import mujoco
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from human2robot.data.contracts import Task, load_task
from human2robot.hands.collision_proxy import collision_meshes_from_object
from human2robot.hands.kinematics import MANO_TIP_VIDS, _mano_palm_frame
from tasks.shared_trajectory.collision import ConvexOracle

from ..hand_model import MANO_MCP, MANO_PIP, HandModel
from ..hands import phase_clearances
from .config import DIST_PATCH_SLICE, NUM_PATCHES, HandRetargetConfig
from .types import HandSequenceEvidence, ObjectSurfaceOracle

_SIDES = ("left", "right")
_QUERY_BATCH = 256
_SURFACE_TOL_M = 1e-14


def _closest_edges(
    points: np.ndarray, starts: np.ndarray, edges: np.ndarray, length_sq: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    delta = points[:, None, :] - starts
    along = np.clip(np.einsum("pek,ek->pe", delta, edges) / length_sq, 0, 1)
    delta -= along[:, :, None] * edges
    edge = np.einsum("pek,pek->pe", delta, delta).argmin(axis=1)
    return starts[edge] + along[np.arange(len(points)), edge, None] * edges[edge], edge


class _HullSurface:
    """Projection onto the triangular faces, edges, and vertices of one convex hull."""

    def __init__(self, hull: trimesh.Trimesh) -> None:
        self.normals = np.asarray(hull.face_normals)
        self.offsets = np.einsum("ij,ij->i", self.normals, hull.triangles[:, 0])
        edges, occurrences = np.unique(hull.edges_sorted, axis=0, return_index=True)
        self.edge_faces = hull.edges_face[occurrences]
        self.starts = np.asarray(hull.vertices[edges[:, 0]])
        self.edges = np.asarray(hull.vertices[edges[:, 1]] - self.starts)
        self.edge_length_sq = np.einsum("ij,ij->i", self.edges, self.edges)

    def heights(self, points: np.ndarray) -> np.ndarray:
        return points @ self.normals.T - self.offsets

    def closest(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        heights = self.heights(points)
        face = heights.argmax(axis=1)
        height = heights[np.arange(len(points)), face]
        normal = self.normals[face]
        closest = points - height[:, None] * normal
        # Inside, the shallowest supporting plane always gives a point on its face.
        # Outside, an interior face witness must also maximize the plane height.
        # If its projection misses the hull, the minimizer lies on a triangle edge.
        outside = np.flatnonzero(height > 0)
        if len(outside):
            misses = self.heights(closest[outside]).max(axis=1) > _SURFACE_TOL_M
            rows = outside[misses]
            if len(rows):
                closest[rows], edge = _closest_edges(
                    points[rows], self.starts, self.edges, self.edge_length_sq
                )
                normal[rows] = self.normals[self.edge_faces[edge]]
        return closest, normal, height < 0


def _outside_fragments(polygon: np.ndarray, outward: np.ndarray, other: _HullSurface) -> list[np.ndarray]:
    """Subtract a convex solid from a planar polygon, keeping its exposed convex fragments."""
    heights = other.heights(polygon)
    tolerance = 32 * np.finfo(float).eps * max(1.0, np.abs(polygon).max(), np.abs(other.offsets).max())
    heights[np.abs(heights) <= tolerance] = 0
    # Coplanar faces pointing the same way are exposed. Opposing coincident faces form an internal seam.
    separated = (heights.min(axis=0) >= 0) & ((heights.max(axis=0) > 0) | (other.normals @ outward > 0))
    if separated.any():
        return [polygon]
    fragments = []
    remaining = polygon
    for face in np.flatnonzero(heights.max(axis=0) > 0):
        h = remaining @ other.normals[face] - other.offsets[face]
        h[np.abs(h) <= tolerance] = 0
        if h.max() <= 0:
            continue
        if h.min() >= 0:
            return [polygon]  # Every point has escaped at least one half-space.
        next_h = np.roll(h, -1)
        crosses = h * next_h < 0
        corners = np.empty((len(h), 2, 3))
        corners[:, 0] = remaining
        fraction = (h[crosses] / (h[crosses] - next_h[crosses]))[:, None]
        corners[crosses, 1] = remaining[crosses] + fraction * (
            np.roll(remaining, -1, axis=0)[crosses] - remaining[crosses]
        )
        fragments.append(corners[np.column_stack((h >= 0, crosses))])
        remaining = corners[np.column_stack((h <= 0, crosses))]
    return fragments


class _ExposedBoundary:
    """Triangulated exterior used for interior queries when convex parts cover one another."""

    def __init__(self, triangles: np.ndarray, normals: np.ndarray) -> None:
        self.normals = normals
        self.offsets = np.einsum("fi,fi->f", normals, triangles[:, 0])
        edges = np.roll(triangles, -1, axis=1) - triangles
        self.inward = np.cross(normals[:, None], edges)
        self.edge_offsets = np.einsum("fei,fei->fe", self.inward, triangles)
        self.starts = triangles.reshape(-1, 3)
        self.edges = edges.reshape(-1, 3)
        self.length_sq = np.einsum("ij,ij->i", self.edges, self.edges)

    @classmethod
    def from_parts(
        cls, hulls: tuple[trimesh.Trimesh, ...], bounds: np.ndarray, surfaces: tuple[_HullSurface, ...]
    ) -> _ExposedBoundary | None:
        neighbors = np.all(bounds[:, None, 1] >= bounds[None, :, 0], axis=2)
        neighbors &= neighbors.T.copy()
        np.fill_diagonal(neighbors, False)
        if not neighbors.any():
            return None
        triangles, normals = [], []
        changed = False
        for i, hull in enumerate(hulls):
            for tri, n in zip(hull.triangles, hull.face_normals):
                pieces = [tri]
                for part in np.flatnonzero(neighbors[i]):
                    pieces = [
                        fragment
                        for poly in pieces
                        for fragment in _outside_fragments(poly, n, surfaces[part])
                    ]
                changed |= len(pieces) != 1 or pieces[0] is not tri
                for polygon in pieces:
                    for k in range(1, len(polygon) - 1):
                        triangles.append(polygon[[0, k, k + 1]])
                        normals.append(n)
        if not changed:
            return None
        tri = np.asarray(triangles)
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        return cls(tri[area > 0], np.asarray(normals)[area > 0])

    def closest(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        height = p @ self.normals.T - self.offsets
        on_face = np.ones(height.shape, dtype=bool)
        for k in range(3):
            on_face &= p @ self.inward[:, k].T >= self.edge_offsets[:, k]
        face_dist = np.where(on_face, np.abs(height), np.inf)
        face = face_dist.argmin(axis=1)
        q, edge = _closest_edges(p, self.starts, self.edges, self.length_sq)
        n = self.normals[edge // 3]
        rows = np.flatnonzero(face_dist[np.arange(len(p)), face] < np.linalg.norm(p - q, axis=1))
        n[rows] = self.normals[face[rows]]
        q[rows] = p[rows] - height[rows, face[rows], None] * n[rows]
        return q, n


class TriangleConvexOracle(ObjectSurfaceOracle):
    """Exact point-to-triangle surface geometry and FCL penetration of native hand links."""

    def __init__(self, meshes: list[trimesh.Trimesh]) -> None:
        if not meshes:
            raise ValueError("Contact evidence requires at least one convex collision part")
        self.hulls = tuple(mesh.convex_hull for mesh in meshes)
        self.triangles = np.concatenate([h.triangles for h in self.hulls])
        self.normals = np.concatenate([h.face_normals for h in self.hulls])
        self.bounds = np.stack([h.bounds for h in self.hulls])
        self._surfaces = tuple(_HullSurface(h) for h in self.hulls)
        self.planes = tuple((s.normals, s.offsets) for s in self._surfaces)
        self._exterior = _ExposedBoundary.from_parts(self.hulls, self.bounds, self._surfaces)
        self.objects = []
        for hull in self.hulls:
            faces = np.column_stack((np.full(len(hull.faces), 3), hull.faces)).ravel()
            self.objects.append(fcl.CollisionObject(fcl.Convex(hull.vertices, len(hull.faces), faces)))
        self._hand_oracles: dict[mujoco.MjModel, ConvexOracle] = {}

    def query_points(self, points_obj: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return signed distances, closest surface points, and outward unit normals for (N, 3)."""
        points = np.asarray(points_obj, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Expected object-frame query points of shape (N, 3)")
        if not np.isfinite(points).all():
            raise ValueError("Object-frame query points must be finite")
        distances = np.empty(len(points))
        closest = np.empty_like(points)
        normals = np.empty_like(points)
        for start in range(0, len(points), _QUERY_BATCH):
            batch = slice(start, start + _QUERY_BATCH)
            p, q, n = points[batch], closest[batch], normals[batch]
            inside = np.zeros(len(p), dtype=bool)
            best_sq = np.full(len(p), np.inf)
            for surface, (lo, hi) in zip(self._surfaces, self.bounds):
                aabb_gap = np.maximum(np.maximum(lo - p, p - hi), 0)
                rows = np.flatnonzero(np.einsum("ij,ij->i", aabb_gap, aabb_gap) <= best_sq)
                if not len(rows):
                    continue
                witness, face_normal, contained = surface.closest(p[rows])
                inside[rows] |= contained
                delta = p[rows] - witness
                sq = np.einsum("ij,ij->i", delta, delta)
                better = sq < best_sq[rows]
                update = rows[better]
                q[update], n[update], best_sq[update] = witness[better], face_normal[better], sq[better]
            if self._exterior is not None:
                # Exterior queries already see an exposed closest point. For interior queries
                # and shared faces, a nearer triangle can be buried inside another part.
                rows = np.flatnonzero(inside | (best_sq <= _SURFACE_TOL_M**2))
                if len(rows):
                    q[rows], n[rows] = self._exterior.closest(p[rows])
                    delta = p[rows] - q[rows]
                    exterior_sq = np.einsum("ij,ij->i", delta, delta)
                    inside[rows] |= (best_sq[rows] <= _SURFACE_TOL_M**2) & (exterior_sq > _SURFACE_TOL_M**2)
                    best_sq[rows] = exterior_sq
            signed = np.sqrt(best_sq)
            signed[inside] *= -1
            np.divide(p - q, signed[:, None], out=n, where=np.abs(signed[:, None]) >= 1e-9)
            distances[batch] = signed
        return distances, closest, normals

    def _distance_lower_bounds(self, points: np.ndarray) -> np.ndarray:
        """Supporting planes bound signed distance from below, including for inside points."""
        bounds = np.empty(len(points))
        for start in range(0, len(points), _QUERY_BATCH):
            batch = slice(start, start + _QUERY_BATCH)
            bounds[batch] = np.minimum.reduce(
                [surface.heights(points[batch]).max(axis=1) for surface in self._surfaces]
            )
        if self._exterior is not None:
            # Inside overlapping parts, the exit can be deeper than the exit from either
            # hull. The enclosing box supplies a conservative signed lower bound there.
            rows = bounds <= _SURFACE_TOL_M
            lo, hi = self.bounds[:, 0].min(axis=0), self.bounds[:, 1].max(axis=0)
            bounds[rows] = np.maximum(points[rows] - hi, lo - points[rows]).max(axis=1)
        return bounds

    def hand_depths(self, hand: HandModel, clearance: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Deepest object-part violation and its witness Jacobian per collidable hand geom."""
        model, data = hand.model, hand.data
        geoms = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
        if model not in self._hand_oracles:
            self._hand_oracles[model] = ConvexOracle(model, [(g, g) for g in geoms])
        links = self._hand_oracles[model]
        links.update(data)
        rotations = data.geom_xmat.reshape(-1, 3, 3)
        centers = data.geom_xpos + np.einsum("gij,gj->gi", rotations, model.geom_aabb[:, :3])
        radii = np.einsum("gij,gj->gi", abs(rotations), model.geom_aabb[:, 3:])
        depth = np.zeros(len(geoms))
        jac = np.zeros((len(geoms), hand.mapping.shape[1]))
        jp = np.empty((3, model.nv))
        for row, g in enumerate(geoms):
            near = np.all(centers[g] + radii[g] + clearance >= self.bounds[:, 0], axis=1)
            near &= np.all(centers[g] - radii[g] - clearance <= self.bounds[:, 1], axis=1)
            for part in np.flatnonzero(near):
                result = fcl.DistanceResult()
                distance = fcl.distance(links.objects[g], self.objects[part], links.request, result)
                if clearance - distance <= depth[row]:
                    continue
                depth[row] = clearance - distance
                witness, other = result.nearest_points
                direction = witness - other
                norm = np.linalg.norm(direction)
                if norm > 1e-10:
                    normal = (1 if distance >= 0 else -1) * direction / norm
                else:
                    witness = centers[g]
                    direction = witness - self.bounds[part].mean(axis=0)
                    norm = np.linalg.norm(direction)
                    normal = direction / norm if norm > 1e-10 else np.array([0.0, 1.0, 0.0])
                mujoco.mj_jac(model, data, jp, None, witness, int(model.geom_bodyid[g]))
                jac[row] = -normal @ jp @ hand.mapping
        return depth, jac


class _HandInput(NamedTuple):
    joints: np.ndarray
    tips: np.ndarray
    anchors: np.ndarray
    weights: np.ndarray


def _to_object(world: np.ndarray, qpos: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    return (world - qpos[:, None, :3]) @ rotation


def _check_frames(frames: np.ndarray, actual: np.ndarray) -> None:
    if not np.array_equal(frames, actual):
        raise ValueError("Contact evidence and object motion must use the same source frames")


def _hand_inputs(
    task: Task, frames: np.ndarray, qpos: np.ndarray, rotation: np.ndarray
) -> dict[str, _HandInput]:
    """Read canonical world-space landmarks or the manifest's object-local MANO samples."""
    if task.inputs.human_hands is not None and task.inputs.contact_targets is not None:
        with np.load(task.inputs.human_hands) as human, np.load(task.inputs.contact_targets) as contacts:
            _check_frames(frames, human["frames"])
            _check_frames(frames, contacts["frames"])
            return {
                side: _HandInput(
                    _to_object(human[f"{side}_joints_world"], qpos, rotation),
                    _to_object(human[f"{side}_tips_world"], qpos, rotation),
                    np.asarray(contacts[f"{side}_targets_obj"], dtype=np.float64),
                    np.asarray(contacts[f"{side}_weights"], dtype=np.float64),
                )
                for side in _SIDES
            }

    problem = task.inputs.hand_problem
    manifest = json.loads((problem / "inputs.json").read_text())
    entries = manifest["entries"]
    if len(entries) != len(frames):
        raise ValueError("Hand problem and object motion have different frame counts")
    if "frame_ids" in manifest:
        _check_frames(frames, manifest["frame_ids"])
    samples: dict[str, list[_HandInput]] = {side: [] for side in _SIDES}
    for entry in entries:
        with np.load(problem / entry["work_dir"] / "mano_pregrasp.npz") as frame:
            for side in _SIDES:
                samples[side].append(
                    _HandInput(
                        frame[f"{side}_joints"],
                        frame[f"{side}_vertices"][MANO_TIP_VIDS],
                        frame[f"{side}_finger_contact_targets_obj"],
                        frame[f"{side}_finger_contact_weights"],
                    )
                )
    return {
        side: _HandInput(*(np.asarray(field, dtype=np.float64) for field in zip(*samples[side])))
        for side in _SIDES
    }


def _landmarks(hand: _HandInput, side: str) -> tuple[np.ndarray, np.ndarray]:
    palmar = np.stack([-_mano_palm_frame(j, side == "left")[:3, 2] for j in hand.joints])
    wrist = hand.joints[:, 0]
    mcp, pip = hand.joints[:, MANO_MCP], hand.joints[:, MANO_PIP]
    radial = 0.32 * wrist + 0.68 * (0.55 * mcp[:, 1] + 0.45 * mcp[:, 2])
    ulnar = 0.35 * wrist + 0.65 * (0.45 * mcp[:, 3] + 0.55 * mcp[:, 4])
    palm = np.stack((radial, ulnar), axis=1) + 0.006 * palmar[:, None]
    proximal = 0.5 * (mcp + pip) + 0.005 * palmar[:, None]
    return np.concatenate((palm, proximal, 0.30 * pip + 0.70 * hand.tips), axis=1), palmar[0]


def _skin_partition(
    vertices: np.ndarray,
    normals: np.ndarray,
    joints: np.ndarray,
    tips: np.ndarray,
    landmarks: np.ndarray,
    palmar: np.ndarray,
    elbow: np.ndarray | None,
    config: HandRetargetConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign canonical mesh vertex IDs on frame zero and retain their identities throughout."""
    hand_dist = cKDTree(np.vstack((joints, tips))).query(vertices)[0]
    keep = (hand_dist <= config.hand_joint_skin_radius_m) & (
        normals @ palmar >= config.palmar_skin_normal_min_cos
    )
    if elbow is not None:
        keep &= hand_dist < np.linalg.norm(vertices - elbow, axis=1)
    ids = np.flatnonzero(keep)
    if elbow is None:
        # Without an elbow, exclude nearby forearm skin using the actual finger and palm segments.
        mcp, pip = np.array(MANO_MCP), np.array(MANO_PIP)
        chains = np.stack((np.tile(joints[0], (5, 1)), joints[mcp], joints[pip], joints[pip + 1], tips))
        starts = chains[:-1].reshape(-1, 3)
        edges = np.diff(chains, axis=0).reshape(-1, 3)
        delta = vertices[ids, None] - starts
        along = np.einsum("vbi,bi->vb", delta, edges) / np.maximum(np.einsum("bi,bi->b", edges, edges), 1e-20)
        delta -= np.clip(along, 0, 1)[:, :, None] * edges
        ids = ids[np.einsum("vbi,vbi->vb", delta, delta).min(axis=1) <= 0.030**2]
    return ids, cKDTree(landmarks).query(vertices[ids])[1]


def _patch_contacts(
    oracle: TriangleConvexOracle, samples: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Select exact minimum-signed-distance skin witnesses per frame and patch."""
    nt, nv = samples.shape[:2]
    lower = oracle._distance_lower_bounds(samples.reshape(-1, 3)).reshape(nt, nv)
    distances = np.empty((nt, NUM_PATCHES))
    targets = np.empty((nt, NUM_PATCHES, 3))
    frames = np.arange(nt)
    for patch in range(NUM_PATCHES):
        ids = np.flatnonzero(labels == patch)
        bounds = lower[:, ids]
        first = bounds.argmin(axis=1)
        best, point, _ = oracle.query_points(samples[frames, ids[first]])
        # Only vertices whose lower bound can beat the current exact witness need a projection.
        possible = bounds <= best[:, None] + 1e-12
        possible[frames, first] = False
        rows, cols = np.nonzero(possible)
        if len(rows):
            d, q, _ = oracle.query_points(samples[rows, ids[cols]])
            np.minimum.at(best, rows, d)
            wins = d == best[rows]
            point[rows[wins]] = q[wins]
        distances[:, patch], targets[:, patch] = best, point
    return distances, targets


def _scale_targets(
    oracle: TriangleConvexOracle, raw: np.ndarray, normals: np.ndarray, weights: np.ndarray, ratio: float
) -> tuple[np.ndarray, np.ndarray]:
    """Expand from the weighted palm contact while preserving opposing-surface contact."""
    palm_weights = weights[:, :2]
    active = palm_weights.max(axis=1) >= 0.15
    targets, target_normals = raw.copy(), normals.copy()
    if not active.any() or ratio == 1.0:
        return targets, target_normals
    w = palm_weights[active]
    center = np.einsum("tp,tpi->ti", w, raw[active, :2]) / w.sum(axis=1)[:, None]
    palm_normals = normals[active, :2]
    mean = np.einsum("tp,tpi->ti", w, palm_normals)
    length = np.linalg.norm(mean, axis=1, keepdims=True)
    palm = palm_normals[np.arange(len(w)), w.argmax(axis=1)].copy()
    np.divide(mean, length, out=palm, where=length > 1e-9)
    palm = palm[:, None, :]
    other = normals[active, 2:]
    delta = raw[active, 2:] - center[:, None]
    same_face = np.sum(palm * other, axis=2, keepdims=True) > 0.3
    axis = np.cross(palm, other)
    axis_sq = np.sum(axis * axis, axis=2, keepdims=True)
    # Antiparallel normals share a tangent plane. Otherwise their common tangent is a line.
    tangent = delta - np.sum(delta * palm, axis=2, keepdims=True) * palm
    np.divide(axis * np.sum(delta * axis, axis=2, keepdims=True), axis_sq, out=tangent, where=axis_sq > 1e-16)
    expansion = ((ratio - 1.0) * w.max(axis=1))[:, None, None]
    candidate = raw[active, 2:] + expansion * np.where(same_face, delta, tangent)
    _, q, n = oracle.query_points(candidate.reshape(-1, 3))
    targets[active, 2:], target_normals[active, 2:] = q.reshape(candidate.shape), n.reshape(candidate.shape)
    return targets, target_normals


def _finalize_contacts(
    oracle: TriangleConvexOracle,
    distances: np.ndarray,
    raw: np.ndarray,
    hand: _HandInput,
    clearance: np.ndarray,
    config: HandRetargetConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fuse distal evidence, smooth within permitted windows, and project both sets of targets."""
    full, zero = config.human_contact_full_dist_m, config.human_contact_zero_dist_m
    if zero <= full:
        raise ValueError("The zero-contact distance must exceed the full-contact distance")
    fraction = np.clip((distances - full) / (zero - full), 0, 1)
    mesh_weights = 0.5 * (1.0 + np.cos(np.pi * fraction))
    upstream = np.clip(hand.weights, 0, 1)
    # Gate mesh proximity by the upstream semantic hand-contact envelope so pre-grasp/release
    # grazing never activates spurious contact pulls before or after manipulation:
    hand_env = np.clip(
        np.max(upstream, axis=1, keepdims=True) / max(config.upstream_hand_gate_thresh, 1e-6),
        0.0,
        1.0,
    )
    weights = mesh_weights * hand_env
    weights[:, DIST_PATCH_SLICE] = np.clip(
        0.35 * weights[:, DIST_PATCH_SLICE] + 0.85 * upstream, 0.0, 1.0
    )
    use = upstream > 0.12
    distal = raw[:, DIST_PATCH_SLICE]
    if np.any(use):
        _, anchors, _ = oracle.query_points(hand.anchors[use])
        blend = np.clip(config.upstream_tip_blend * (0.35 + 0.65 * upstream[use]), 0.0, 1.0)[:, None]
        distal[use] += blend * (anchors - distal[use])

    free = clearance <= 0
    weights[~free] = 0.0
    edges = np.flatnonzero(np.diff(np.r_[False, free, False]))
    n_total = len(free)
    for start, end in edges.reshape(-1, 2):
        seg_len = int(end - start)
        if seg_len <= 0:
            continue
        # Gentle 2-frame edge feather inside permitted window + Gaussian filter to avoid 1-frame cliffs
        # without suppressing scale-adapted contact anchors during grasp establishment:
        if seg_len >= 10:
            if start > 0:
                weights[start] *= 0.55
                weights[start + 1] *= 0.82
            if end < n_total:
                weights[end - 1] *= 0.55
                weights[end - 2] *= 0.82
        for field in (weights, raw):
            field[start:end] = gaussian_filter1d(field[start:end], 0.90, axis=0, mode="nearest")
    np.clip(weights, 0.0, 1.0, out=weights)
    weights[~free] = 0.0
    _, raw_points, raw_normals = oracle.query_points(raw.reshape(-1, 3))
    raw_points, raw_normals = raw_points.reshape(raw.shape), raw_normals.reshape(raw.shape)
    targets, normals = _scale_targets(oracle, raw_points, raw_normals, weights, config.hand_scale_ratio)
    return weights, raw_points, targets, normals


def extract_bimanual_evidence(
    task_or_path: Task | Path | str, config: HandRetargetConfig = HandRetargetConfig()
) -> tuple[dict[str, HandSequenceEvidence], TriangleConvexOracle]:
    """Read a task JSON or loaded task and extract two object-frame contact sequences.

    Frame-zero assignments track palmar skin throughout the clip. Empty patches and clips
    without a skin mesh use skeletal landmarks. Both raw and scale-adapted targets lie on
    the returned oracle's surface, with outward object normals at the adapted targets.
    """
    task = load_task(Path(task_or_path)) if isinstance(task_or_path, (str, Path)) else task_or_path
    with np.load(task.inputs.object_motion) as obj:
        qpos = np.asarray(obj["qpos"], dtype=np.float64)
        frames, fps = np.asarray(obj["frames"], dtype=np.int64), float(obj["fps"])
    rotations = Rotation.from_quat(qpos[:, 3:7], scalar_first=True).as_matrix()
    if task.inputs.hand_problem is None:
        raise ValueError("Contact evidence requires collision geometry in the hand problem")
    with np.load(task.inputs.hand_problem / "object.npz") as obj:
        meshes, _ = collision_meshes_from_object(obj)
    oracle = TriangleConvexOracle(list(meshes))
    hands = _hand_inputs(task, frames, qpos, rotations)
    clearances = phase_clearances(task, len(frames))

    folder = Path(task.inputs.object_motion).parent
    mesh_path, body_path = folder / "human_mesh.npz", folder / "human.npz"
    vertices = None
    elbows: dict[str, np.ndarray] = {}
    if mesh_path.is_file():
        with np.load(mesh_path) as mesh:
            _check_frames(frames, mesh["frames"])
            vertices = mesh["vertices"]
            vertices0 = (vertices[0] - qpos[0, :3]) @ rotations[0]
            normals0 = trimesh.Trimesh(vertices0, mesh["faces"], process=False).vertex_normals
        if body_path.is_file():
            with np.load(body_path) as body:
                _check_frames(frames, body["frames"])
                elbow_world = body["human_joints"][0, [18, 19]]
                elbows = dict(zip(_SIDES, (elbow_world - qpos[0, :3]) @ rotations[0]))

    evidence = {}
    from human2robot.trajopt.schedule import clean_landmarks

    for side, hand in hands.items():
        # Apply temporal evidence in the object's frame before estimating palm
        # orientation or contact patches. Independently reconstructed contact
        # anchors and the object's pose keep their original metric coordinates.
        points = np.concatenate((hand.joints, hand.tips), axis=1)
        clean = clean_landmarks(points, fps, coherent_root=0)
        hand = hand._replace(joints=clean[:, :hand.joints.shape[1]], tips=clean[:, hand.joints.shape[1]:])
        landmarks, palmar0 = _landmarks(hand, side)
        if vertices is None:
            d, raw, _ = oracle.query_points(landmarks.reshape(-1, 3))
            d, raw = d.reshape(landmarks.shape[:2]), raw.reshape(landmarks.shape)
        else:
            ids, labels = _skin_partition(
                vertices0,
                normals0,
                hand.joints[0],
                hand.tips[0],
                landmarks[0],
                palmar0,
                elbows.get(side),
                config,
            )
            skin = _to_object(vertices[:, ids], qpos, rotations)
            missing = np.setdiff1d(np.arange(NUM_PATCHES), labels)
            samples = np.concatenate((skin, landmarks[:, missing]), axis=1)
            d, raw = _patch_contacts(oracle, samples, np.r_[labels, missing])
        weights, raw, targets, normals = _finalize_contacts(oracle, d, raw, hand, clearances[side], config)
        evidence[side] = HandSequenceEvidence(
            side=side,
            frames=frames,
            fps=fps,
            object_qpos=qpos,
            human_joints_obj=hand.joints,
            human_tips_obj=hand.tips,
            upstream_tip_anchors_obj=hand.anchors,
            upstream_tip_weights=hand.weights,
            patch_weights=weights,
            patch_raw_targets_obj=raw,
            patch_targets_obj=targets,
            patch_normals_obj=normals,
            phase_clearances_m=clearances[side],
        )
    return evidence, oracle
