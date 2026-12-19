"""Anatomical, differential, and source-data invariants for the A3 palmar retargeter."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import fcl
import mujoco
import numpy as np
import pytest
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from human2robot.data.contracts import Task, load_task
from human2robot.hands.kinematics import MANO_TIP_VIDS

from .hand_model import MANO_MCP, MANO_PIP, HandModel
from .hand_retarget.anatomy import HandPalmarAnatomy
from .hand_retarget.config import PATCH_NAMES, HandRetargetConfig
from .hand_retarget.contact_evidence import (
    TriangleConvexOracle,
    _patch_contacts,
    _scale_targets,
    _skin_partition,
    extract_bimanual_evidence,
)
from .hands import ConvexParts

# Packaged Stage A inputs (`<clip>/input_50hz/task.json`): local task assets, not part of the repository.
CLIPS = Path(os.environ.get("A3_STAGE_A_CLIPS", Path(__file__).resolve().parents[3] / "runs" / "stage_a_shared"))


def _finite_difference(function: Callable[[np.ndarray], np.ndarray], x: np.ndarray) -> np.ndarray:
    step = 1e-6
    return np.stack(
        [(function(x + d) - function(x - d)) / (2 * step) for d in step * np.eye(len(x))], axis=-1
    )


@pytest.mark.parametrize("side", ("left", "right"))
def test_pad_jacobians_in_rotated_frames(side: str) -> None:
    hand = HandModel(side)
    anatomy = HandPalmarAnatomy(hand)
    rng = np.random.default_rng(27)
    for _ in range(3):
        basis = Rotation.random(random_state=rng).as_matrix()
        x = np.r_[rng.uniform(-0.4, 0.4, 6), rng.uniform(hand.low, hand.high)]
        hand.forward(x, basis)
        p, jp, n, jn = anatomy.pads_kinematics()
        assert p.shape == n.shape == (12, 3)
        assert jp.shape == jn.shape == (12, 3, len(x))
        assert all(a.dtype == np.float64 for a in (p, jp, n, jn))
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-14)

        def values(state: np.ndarray) -> np.ndarray:
            hand.forward(state, basis)
            pos, _, normals, _ = anatomy.pads_kinematics()
            return np.stack((pos, normals))

        np.testing.assert_allclose(_finite_difference(values, x), [jp, jn], atol=1e-5, rtol=0)


@pytest.mark.parametrize("side", ("left", "right"))
def test_order_barrier_with_squeezed_fingers(side: str) -> None:
    hand = HandModel(side)
    anatomy = HandPalmarAnatomy(hand)
    rng = np.random.default_rng(13)
    basis = Rotation.random(random_state=rng).as_matrix()
    x = anatomy.anatomical_seed_bank(rng.normal(size=3))[1]
    x[3:6] = rng.uniform(-0.5, 0.5, 3)

    def violations(state: np.ndarray) -> np.ndarray:
        hand.forward(state, basis)
        pos, jac, _, _ = anatomy.pads_kinematics()
        return anatomy.finger_order_barrier(pos, jac)[0]

    # Native abduction limits keep the 4 mm hinge inactive. Deliberately squeeze the
    # fingers in FK to exercise all six derivatives, including the rotating lateral axis.
    for squeezed in (False, True):
        if squeezed:
            for finger, angle in (("index", -0.50), ("ring", 0.50), ("pinky", 1.20)):
                col = 6 + hand.active.index(f"{hand.prefix}{finger}_abad_joint")
                x[col] = (1 if side == "left" else -1) * angle + rng.uniform(-0.0005, 0.0005)
        hand.forward(x, basis)
        pos, jac, _, _ = anatomy.pads_kinematics()
        viol, jv = anatomy.finger_order_barrier(pos, jac)
        radial = np.array([3, 4, 5, 8, 9, 10])
        axis = hand.data.xmat[anatomy.wrist_body_id].reshape(3, 3)[:, 2]
        np.testing.assert_allclose(viol, np.maximum(0.004 - (pos[radial] - pos[radial + 1]) @ axis, 0))
        assert viol.shape == (6,) and jv.shape == (6, len(x))
        assert np.all(viol > 0) if squeezed else np.all(jv == 0)
        np.testing.assert_allclose(jv[:, :6], 0, atol=1e-13)
        np.testing.assert_allclose(_finite_difference(violations, x), jv, atol=1e-5, rtol=0)


def _mano_hand() -> tuple[np.ndarray, np.ndarray]:
    """An extended hand with non-collinear metacarpals and individually movable fingertips."""
    joints, tips = np.zeros((16, 3)), np.zeros((5, 3))
    for k, (mcp, pip) in enumerate(zip(MANO_MCP, MANO_PIP)):
        joints[mcp] = [0.040 if k == 0 else 0.065, 0.018 * (k - 2), 0]
        direction = joints[mcp] / np.linalg.norm(joints[mcp])
        joints[pip] = joints[mcp] + 0.025 * direction
        joints[pip + 1] = joints[pip] + 0.015 * direction
        tips[k] = joints[pip + 1] + 0.010 * direction
    return joints, tips


@pytest.mark.parametrize("side", ("left", "right"))
def test_seed_bounds_archetypes_and_measured_curl(side: str) -> None:
    hand = HandModel(side)
    anatomy = HandPalmarAnatomy(hand)
    origin = np.array([0.3, -0.1, 0.8])
    joints, tips = _mano_hand()
    seeds = anatomy.anatomical_seed_bank(origin, joints, tips)
    for bank in (seeds, anatomy.anatomical_seed_bank(origin)):
        assert len(bank) == 6
        assert len(np.unique(bank, axis=0)) == 6
        for state in bank:
            assert state.shape == (6 + len(hand.active),)
            np.testing.assert_array_equal(state[:6], np.r_[origin, np.zeros(3)])
            assert np.all(state[6:] >= hand.low + 1e-5)
            assert np.all(state[6:] <= hand.high - 1e-5)
    for finger, pinch in (("index", 0.50), ("middle", 0.50), ("ring", 0.32), ("pinky", 0.32)):
        col = hand.active.index(f"{hand.prefix}{finger}_pip_joint")
        fractions = (np.asarray(seeds)[1:, 6 + col] - hand.low[col]) / (hand.high[col] - hand.low[col])
        np.testing.assert_allclose(fractions, [0.12, 0.04, 0.52, 0.82, pinch])
    for joint, left_high in (("roll", False), ("abad", True), ("mcp", False)):
        col = hand.active.index(f"{hand.prefix}thumb_{joint}_joint")
        opposed_fraction = (seeds[4][6 + col] - hand.low[col]) / (hand.high[col] - hand.low[col])
        assert opposed_fraction > 0.8 if left_high == (side == "left") else opposed_fraction < 0.2

    # Bend only the index distal chain. The measured seed must respond in that finger.
    tips[1] = joints[MANO_PIP[1]] + [0, 0, 0.025]
    measured = anatomy.anatomical_seed_bank(origin, joints, tips)[0]
    index = 6 + hand.active.index(f"{hand.prefix}index_pip_joint")
    assert measured[index] - seeds[0][index] > 0.5
    np.testing.assert_allclose(np.delete(measured, index), np.delete(seeds[0], index))
    rot = Rotation.from_rotvec([0.4, -0.8, 0.3])
    moved = anatomy.anatomical_seed_bank(origin, rot.apply(joints) + origin, rot.apply(tips) + origin)
    np.testing.assert_allclose(moved[0], measured, atol=1e-12)


def test_mirrored_pads_face_the_grasp_enclosure() -> None:
    poses = {}
    for side in ("left", "right"):
        hand = HandModel(side)
        anatomy = HandPalmarAnatomy(hand)
        assert tuple(p.name for p in anatomy.pads) == PATCH_NAMES
        assert [p.patch_index for p in anatomy.pads] == list(range(12))
        np.testing.assert_allclose(
            [p.min_opp_cos for p in anatomy.pads],
            [0.60, 0.60, -1.0, 0.20, 0.20, 0.20, 0.20, -1.0, 0.15, 0.15, 0.15, 0.15],
        )
        poses[side] = []
        for state in anatomy.anatomical_seed_bank(np.zeros(3))[3:5]:
            hand.forward(state, np.eye(3))
            p, _, n, _ = anatomy.pads_kinematics()
            center = p[[0, 1, 7, 8, 9, 10, 11]].mean(axis=0)
            to_center = center - p
            cosines = np.einsum("ij,ij->i", n, to_center) / np.linalg.norm(to_center, axis=1)
            assert np.all(cosines > 0.15)
            poses[side].append((p, n))
    np.testing.assert_allclose(poses["right"], np.asarray(poses["left"]) * [1, -1, 1], atol=1e-7)


@pytest.mark.parametrize("side", ("left", "right"))
def test_pads_against_native_link_collision_surfaces(side: str) -> None:
    hand = HandModel(side)
    anatomy = HandPalmarAnatomy(hand)
    hand.forward(anatomy.anatomical_seed_bank(np.zeros(3))[4], np.eye(3))
    pos, _, _, _ = anatomy.pads_kinematics()
    geoms = np.flatnonzero(hand.model.geom_contype | hand.model.geom_conaffinity)
    boundary_dist = []
    for pad, point in zip(anatomy.pads, pos):
        kind = mujoco.mjtGeom.mjGEOM_BOX if pad.patch_index < 3 else mujoco.mjtGeom.mjGEOM_CYLINDER
        (g,) = geoms[(hand.model.geom_bodyid[geoms] == pad.body_id) & (hand.model.geom_type[geoms] == kind)]
        local = hand.data.geom_xmat[g].reshape(3, 3).T @ (point - hand.data.geom_xpos[g])
        size = hand.model.geom_size[g]
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            gap = np.abs(local) - size
        else:
            gap = np.array([np.linalg.norm(local[:2]) - size[0], abs(local[2]) - size[1]])
        boundary_dist.append(abs(np.linalg.norm(np.maximum(gap, 0)) + min(gap.max(), 0)))
    np.testing.assert_array_equal(pos[7:], hand.points(hand.tips)[0])
    assert np.max(boundary_dist[:8]) <= 0.0015
    # The four specified URDF tips are 3.410 mm beyond their pinned DIP cylinder caps.
    np.testing.assert_allclose(boundary_dist[8:], 0.003410, atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    ("mesh", "points", "inside"),
    [
        (
            trimesh.creation.box(extents=[0.3, 0.2, 0.4]),
            [[0.18, 0.03, 0.01], [0.18, -0.14, 0.24], [0.03, -0.07, 0.045]],
            [False, False, True],
        ),
        (
            trimesh.creation.cylinder(radius=0.1, height=0.4, sections=32),
            [[0.18, 0.03, -0.03], [0.15, -0.05, 0.25], [0.081, 0.01, 0.05], [0.02, 0.01, -0.18]],
            [False, False, True, True],
        ),
    ],
    ids=("box", "cylinder"),
)
def test_signed_triangle_distance_and_gradient(mesh: trimesh.Trimesh, points: list, inside: list) -> None:
    transform = trimesh.transformations.euler_matrix(0.17, 0.29, -0.73)
    transform[:3, 3] = [0.06, 0.22, -0.15]
    surface = mesh.copy().apply_transform(transform)
    p = trimesh.transform_points(points, transform)
    oracle = TriangleConvexOracle([surface])
    d, q, n = oracle.query_points(p)
    expected_q, unsigned, _ = trimesh.proximity.closest_point_naive(surface, p)
    np.testing.assert_allclose(d, np.where(inside, -unsigned, unsigned), atol=1e-12)
    np.testing.assert_allclose(q, expected_q, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-12)
    np.testing.assert_allclose(p - q, d[:, None] * n, atol=1e-12)
    gradient = _finite_difference(lambda shift: oracle.query_points(p + shift)[0], np.zeros(3))
    np.testing.assert_allclose(gradient, n, atol=1e-6, rtol=0)
    face = surface.triangles_center[0]
    offsets = np.array([-1e-11, 0, 1e-11])
    near = face + offsets[:, None] * surface.face_normals[0]
    d, q, n = oracle.query_points(near)
    np.testing.assert_allclose(d, offsets, atol=1e-14)
    np.testing.assert_allclose(n, np.tile(surface.face_normals[0], (3, 1)), atol=1e-12)


def test_patch_minima_equal_exhaustive_multipart_queries() -> None:
    a = trimesh.creation.icosphere(subdivisions=1, radius=0.05)
    b = a.copy().apply_translation([0.13, -0.02, 0])
    oracle = TriangleConvexOracle([a, b])
    rng = np.random.default_rng(38)
    samples = rng.uniform(-0.09, 0.09, (7, 72, 3)) + [0.04, 0, 0]
    labels = rng.permutation(np.tile(np.arange(12), 6))
    best, points = _patch_contacts(oracle, samples, labels)
    for row, frame in enumerate(samples):
        q, unsigned, _ = trimesh.proximity.closest_point_naive(trimesh.util.concatenate((a, b)), frame)
        d = np.where(a.contains(frame) | b.contains(frame), -unsigned, unsigned)
        winners = [np.flatnonzero(labels == i)[np.argmin(d[labels == i])] for i in range(12)]
        np.testing.assert_allclose(best[row], d[winners], atol=1e-12)
        np.testing.assert_allclose(points[row], q[winners], atol=1e-12)


def test_overlapping_parts_project_to_the_exposed_exit() -> None:
    horizontal = trimesh.creation.box(extents=[0.6, 0.2, 0.6])
    vertical = trimesh.creation.box(extents=[0.2, 0.6, 0.6])
    oracle = TriangleConvexOracle([horizontal, vertical])
    p = np.array([[0.075, 0.065, 0.01], [0.2, 0.063, -0.01]])
    # The nearest actual exit for the first point is a reentrant edge of the union.
    expected = np.array([[0.10, 0.10, 0.01], [0.2, 0.10, -0.01]])
    d, q, n = oracle.query_points(p)
    np.testing.assert_allclose(q, expected, atol=1e-12)
    np.testing.assert_allclose(d, -np.linalg.norm(expected - p, axis=1), atol=1e-12)
    gradient = _finite_difference(lambda v: oracle.query_points(p + v)[0], np.zeros(3))
    np.testing.assert_allclose(gradient, n, atol=1e-6)
    # The individual hull plane depths would incorrectly discard the deeper skin witness.
    samples = np.repeat(p[None], 12, axis=1)
    best, targets = _patch_contacts(oracle, samples, np.tile(np.arange(12), 2))
    np.testing.assert_allclose(best, d[0], atol=1e-12)
    np.testing.assert_allclose(targets[0], np.tile(expected[0], (12, 1)), atol=1e-12)


def test_shared_face_is_interior_to_adjacent_parts() -> None:
    first = trimesh.creation.box(extents=[0.2, 0.4, 0.3]).apply_translation([-0.1, 0, 0])
    second = first.copy().apply_translation([0.2, 0, 0])
    d, q, n = TriangleConvexOracle([first, second]).query_points(np.array([[0.0, 0.07, 0.09]]))
    np.testing.assert_allclose(q, [[0, 0.07, 0.15]], atol=1e-12)
    np.testing.assert_allclose(d, [-0.06], atol=1e-12)
    np.testing.assert_allclose(n, [[0, 0, 1]], atol=1e-12)


@pytest.mark.parametrize("side", ("left", "right"))
def test_link_depths_match_fcl_witness_jacobians(side: str) -> None:
    hand = HandModel(side)
    state = HandPalmarAnatomy(hand).anatomical_seed_bank(np.zeros(3))[3]
    hand.forward(state, np.eye(3))
    sign = -1 if side == "left" else 1
    mesh = trimesh.creation.box(extents=[0.055, 0.037, 0.042]).apply_translation([0.15, sign * 0.03, 0.007])
    oracle, reference = TriangleConvexOracle([mesh]), ConvexParts([mesh])
    for clearance in (0.0, 0.003):
        d, jac = oracle.hand_depths(hand, clearance)
        expected_d, expected_jac = reference.hand_depths(hand, clearance)
        assert d.max() > 0.001 and d.min() == 0
        np.testing.assert_allclose(d, expected_d, atol=1e-12)
        np.testing.assert_allclose(jac, expected_jac, atol=1e-9)
        np.testing.assert_allclose(jac[d == 0], 0, atol=0)


def test_coincident_fcl_witness_uses_center_direction(monkeypatch: pytest.MonkeyPatch) -> None:
    hand = HandModel("left")
    b = trimesh.creation.box(extents=[0.020, 0.017, 0.012]).apply_translation([0.127, -0.019, 0.003])
    oracle = TriangleConvexOracle([b])

    def coincident(a: object, b: object, request: object, result: fcl.DistanceResult) -> float:
        result.nearest_points = [np.zeros(3), np.zeros(3)]
        return -0.001

    monkeypatch.setattr(fcl, "distance", coincident)
    d, jac = oracle.hand_depths(hand)
    active = d > 0
    geoms = np.flatnonzero(hand.model.geom_contype | hand.model.geom_conaffinity)[active]
    rotations = hand.data.geom_xmat[geoms].reshape(-1, 3, 3)
    centers = hand.data.geom_xpos[geoms] + np.einsum("gij,gj->gi", rotations, hand.model.geom_aabb[geoms, :3])
    direction = centers - b.bounds.mean(axis=0)
    assert active.any() and np.isfinite(jac).all()
    np.testing.assert_allclose(jac[active, :3], -direction / np.linalg.norm(direction, axis=1)[:, None])


@pytest.mark.integration
@pytest.mark.parametrize(("clip", "loaded"), (("t2_02", False), ("t3_05", True)))
def test_real_bimanual_contact_evidence(clip: str, loaded: bool) -> None:
    path = CLIPS / clip / "input_50hz" / "task.json"
    if not path.is_file():
        pytest.skip(f"no packaged Stage A inputs under {CLIPS} (set A3_STAGE_A_CLIPS)")
    start = perf_counter()
    hands, oracle = extract_bimanual_evidence(load_task(path) if loaded else str(path))
    elapsed = perf_counter() - start
    assert elapsed < 3.0, f"{clip} extraction took {elapsed:.3f} s"
    assert set(hands) == {"left", "right"}
    with np.load(path.parent / "human_hands.npz") as source, np.load(path.parent / "object.npz") as motion:
        for side, e in hands.items():
            assert e.side == side and e.fps == float(motion["fps"])
            np.testing.assert_array_equal(e.frames, motion["frames"])
            np.testing.assert_array_equal(e.object_qpos, motion["qpos"])
            assert e.frames.dtype == np.int64
            nt = len(e.frames)
            assert e.object_qpos.shape == (nt, 7)
            assert e.human_joints_obj.shape == (nt, 16, 3)
            assert e.human_tips_obj.shape == e.upstream_tip_anchors_obj.shape == (nt, 5, 3)
            assert e.upstream_tip_weights.shape == (nt, 5)
            assert e.patch_weights.shape == (nt, 12) and e.phase_clearances_m.shape == (nt,)
            assert (
                e.patch_targets_obj.shape
                == e.patch_raw_targets_obj.shape
                == e.patch_normals_obj.shape
                == (nt, 12, 3)
            )
            for field in vars(e).values():
                if isinstance(field, np.ndarray) and field is not e.frames:
                    assert field.dtype == np.float64 and np.isfinite(field).all()
            rotation = Rotation.from_quat(e.object_qpos[:, 3:], scalar_first=True).as_matrix()
            for label, local in (("joints", e.human_joints_obj), ("tips", e.human_tips_obj)):
                world = local @ rotation.transpose(0, 2, 1) + e.object_qpos[:, None, :3]
                np.testing.assert_allclose(world, source[f"{side}_{label}_world"], atol=1e-12)
            assert np.all((e.patch_weights >= 0) & (e.patch_weights <= 1))
            assert np.all(e.patch_weights[e.phase_clearances_m > 0] == 0)
            (active,) = np.flatnonzero(e.frames == 150)
            for group in (slice(0, 2), slice(2, 7), slice(7, 12)):
                assert e.patch_weights[active, group].max() > 0.4
            np.testing.assert_allclose(np.linalg.norm(e.patch_normals_obj, axis=2), 1, atol=1e-12)
            for targets in (e.patch_targets_obj, e.patch_raw_targets_obj):
                assert np.abs(oracle.query_points(targets.reshape(-1, 3))[0]).max() < 1e-4
            assert np.linalg.norm(e.patch_targets_obj - e.patch_raw_targets_obj, axis=2).max() > 0.001


def test_shared_tangent_scaling_on_flat_and_opposing_faces() -> None:
    mesh = trimesh.creation.cylinder(radius=0.12, height=0.8, sections=16)
    oracle = TriangleConvexOracle([mesh])
    # All points lie in face interiors. The two back-face orientations cover oblique and
    # antiparallel normals, with the axis of the prism as the common slide direction.
    face_ids = np.array([0, 0, 0, 5, 8, 0, 5, 8, 0, 5, 8, 0])
    angles = (face_ids + 0.5) * 2 * np.pi / 16
    normals = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(12)))
    raw = 0.12 * np.cos(np.pi / 16) * normals
    raw[:, 2] = np.linspace(-0.04, 0.15, 12)
    along_face = np.array([-normals[0, 1], normals[0, 0], 0])
    raw[2] += 0.005 * along_face
    w = np.ones((2, 12))
    w[0, :2], w[1, :2] = [0.75, 0.25], [0.10, 0.04]
    targets, n = _scale_targets(oracle, np.tile(raw, (2, 1, 1)), np.tile(normals, (2, 1, 1)), w, 1.20)
    palm = w[0, :2] @ raw[:2]
    scale = 1.0 + 0.20 * w[0, :2].max()
    front, back = face_ids == 0, face_ids != 0
    front[:2] = False
    np.testing.assert_allclose(targets[0, front], palm + scale * (raw[front] - palm), atol=1e-12)
    np.testing.assert_allclose(targets[0, back, :2], raw[back, :2], atol=1e-12)
    np.testing.assert_allclose(targets[0, back, 2], palm[2] + scale * (raw[back, 2] - palm[2]), atol=1e-12)
    np.testing.assert_allclose(targets[0, :2], raw[:2], atol=1e-12)
    np.testing.assert_array_equal(targets[1], raw)
    np.testing.assert_allclose(n[0], normals, atol=1e-12)


def test_skin_selection_filters_dorsal_skin_elbow_and_forearm() -> None:
    joints, tips = _mano_hand()
    palmar = np.array([0.0, 0.0, -1.0])
    vertices = np.array([joints[1], joints[4], joints[7] + 0.015 * palmar, [-0.031, 0, 0]])
    normals = np.array([palmar, -palmar, palmar, palmar])
    landmarks = np.vstack((joints[[0, 1]], joints[list(MANO_MCP)], tips))
    for elbow, expected in ((vertices[2], [0, 3]), (None, [0, 2])):
        ids, labels = _skin_partition(
            vertices, normals, joints, tips, landmarks, palmar, elbow, HandRetargetConfig()
        )
        np.testing.assert_array_equal(ids, expected)
        np.testing.assert_array_equal(
            labels, np.linalg.norm(vertices[ids, None] - landmarks, axis=2).argmin(axis=1)
        )


def test_skeletal_evidence_upstream_blend_avoid_windows_and_manifest(tmp_path: Path) -> None:
    nt = 7
    frames = 10 + 4 * np.arange(nt)
    metadata = {"frames": frames, "fps": 50.0}
    rotations = Rotation.from_rotvec(np.arange(nt)[:, None] * np.array([0.03, -0.05, 0.04]))
    qpos = np.column_stack(
        (np.arange(nt)[:, None] * [0.01, 0.02, 0.07], rotations.as_quat(scalar_first=True))
    )
    np.savez(tmp_path / "object.npz", qpos=qpos, **metadata)
    problem = tmp_path / "hand_problem"
    problem.mkdir()
    mesh = trimesh.creation.box(extents=[0.5, 0.5, 0.2])
    np.savez(problem / "object.npz", obj_world_vertices=mesh.vertices, obj_faces=mesh.faces)
    joints, tips = _mano_hand()
    joints[:, 2] += 0.18
    tips[:, 2] += 0.18
    tips[[0, 2], 2] -= [0.12, 0.096]
    source, contact = {}, {}
    weights = np.zeros((nt, 5))
    weights[:, 1] = [0.20, 0.90, 0.20, 1.0, 0.75, 0.75, 0.75]
    anchors = np.tile([-0.05, 0.06, 0.16], (nt, 5, 1))
    anchors[3:, :, 0] = 0.17
    for side in ("left", "right"):
        for name, values in (("joints", joints), ("tips", tips)):
            source[f"{side}_{name}_world"] = (
                values @ rotations.as_matrix().transpose(0, 2, 1) + qpos[:, None, :3]
            )
        contact[f"{side}_weights"] = weights
        contact[f"{side}_targets_obj"] = anchors
    np.savez(tmp_path / "human_hands.npz", **source, **metadata)
    np.savez(tmp_path / "contacts.npz", **contact, **metadata)
    review = {
        "default_clearance_m": 0.0,
        "phases": [{"id": "apart", "start": 3, "end": 4}],
        "contacts": [
            {"a": side + "_hand", "b": "object", "phases": ["apart"], "mode": "avoid", "clearance_m": 0.009}
            for side in ("left", "right")
        ],
    }
    review_path = tmp_path / "model_review.json"
    review_path.write_text(json.dumps(review))
    task = Task.model_validate(
        {
            "name": "fixture",
            "intent": "contact",
            "fps": 50,
            "output_dir": tmp_path,
            "model_review": review_path,
            "inputs": {
                "human_motion": tmp_path / "body.npz",
                "object_motion": tmp_path / "object.npz",
                "hand_problem": problem,
                "human_hands": tmp_path / "human_hands.npz",
                "contact_targets": tmp_path / "contacts.npz",
            },
            "robot": {"xml": "robot.xml", "omni_xml": "robot.xml", "hand_package": "hands"},
            "object": {
                "name": "solid",
                "xml": "solid.xml",
                "body": "solid",
                "free_joint": "root",
                "mass_kg": 1.0,
            },
        }
    )
    direct, _ = extract_bimanual_evidence(task)
    e = direct["left"]
    cfg = HandRetargetConfig()
    np.testing.assert_array_equal(e.phase_clearances_m, [0, 0, 0, 0.009, 0, 0, 0])
    np.testing.assert_array_equal(e.patch_weights[3], np.zeros(12))
    permitted = [0, 1, 2, 4, 5, 6]
    hand_env = np.clip(weights[:, 1] / cfg.upstream_hand_gate_thresh, 0.0, 1.0)
    np.testing.assert_allclose(
        e.patch_weights[permitted, 7],
        gaussian_filter1d(0.35 * hand_env, 0.75, mode="nearest")[permitted],
        atol=0.15,
    )
    np.testing.assert_allclose(e.patch_weights[permitted, 10:], 0.0)
    assert np.all(e.patch_weights[permitted, 8] > 0.15)
    np.testing.assert_array_equal(e.patch_targets_obj, e.patch_raw_targets_obj)

    # A mesh with no eligible hand vertices exercises the fallback for every patch.
    distant = trimesh.creation.icosphere(subdivisions=0, radius=0.03).apply_translation([2, 0, 0])
    np.savez(
        tmp_path / "human_mesh.npz",
        vertices=np.tile(distant.vertices, (nt, 1, 1)),
        faces=distant.faces,
        **metadata,
    )
    entries = []
    for i in range(nt):
        folder = problem / str(i)
        folder.mkdir()
        payload = {}
        for side in direct:
            mano_vertices = np.zeros((778, 3))
            mano_vertices[MANO_TIP_VIDS] = tips
            payload.update(
                {
                    f"{side}_joints": joints,
                    f"{side}_vertices": mano_vertices,
                    f"{side}_finger_contact_targets_obj": anchors[i],
                    f"{side}_finger_contact_weights": weights[i],
                }
            )
        np.savez(folder / "mano_pregrasp.npz", **payload)
        entries.append({"frame": i, "work_dir": folder.name})
    (problem / "inputs.json").write_text(json.dumps({"frame_ids": frames.tolist(), "entries": entries}))
    task.inputs.human_hands = task.inputs.contact_targets = None
    fallback, _ = extract_bimanual_evidence(task)
    for side, original in direct.items():
        for name, value in vars(original).items():
            if isinstance(value, np.ndarray):
                np.testing.assert_allclose(getattr(fallback[side], name), value, atol=1e-12, err_msg=name)
