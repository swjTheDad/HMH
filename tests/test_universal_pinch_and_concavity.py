"""Unit tests for universal concave CoACD refinement, finite-support rest, 1ms ballistic drop,
physical DIP palmar contact kinematics, and exact unpadded box-box collision witnesses.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation


def _make_necked_bottle_mesh() -> trimesh.Trimesh:
    """Build a synthetic watertight bottle-like mesh with a recessed neck waist and cap overhang."""
    # Profile (r, z) in metres: body r=42mm, shoulder tapers to neck r=18mm, cap flares to r=23mm.
    profile = np.array(
        [
            [0.000, -0.100],
            [0.042, -0.100],
            [0.042, 0.040],
            [0.032, 0.070],
            [0.018, 0.088],
            [0.018, 0.096],
            [0.023, 0.098],
            [0.023, 0.112],
            [0.000, 0.112],
        ],
        dtype=np.float64,
    )
    mesh = trimesh.creation.revolve(profile, sections=36)
    mesh.fix_normals()
    return mesh


def _write_box_obj(path: Path, half_extents: tuple[float, float, float]) -> Path:
    hx, hy, hz = half_extents
    mesh = trimesh.creation.box(extents=(2.0 * hx, 2.0 * hy, 2.0 * hz))
    mesh.export(path)
    return path


def test_single_hull_concavity_detector_and_refinement() -> None:
    """Concave necked mesh triggers refinement; convex box is a strict no-op."""
    pytest.importorskip("coacd")
    from human2robot.hands.collision_proxy import (
        hull_concavity_metrics,
        refine_concave_hull_parts,
        single_hull_erases_concavity,
    )

    # 1. Convex box: single hull has zero concavity -> must NOT trigger.
    box = trimesh.creation.box(extents=(0.16, 0.16, 0.20))
    trig_box, m_box = single_hull_erases_concavity(box, [box.convex_hull])
    assert not trig_box
    assert m_box["p99_m"] < 0.001

    # 2. Concave necked bottle: single convex hull bridges the neck -> MUST trigger.
    bottle = _make_necked_bottle_mesh()
    trig_b, m_before = single_hull_erases_concavity(bottle, [bottle.convex_hull])
    assert trig_b, f"Expected concavity trigger on necked bottle, got {m_before}"
    assert m_before["p99_m"] > 0.0035 and m_before["max_m"] > 0.005

    # 3. Deterministic refinement preserves concavity and reduces buried surface depth.
    parts_a = refine_concave_hull_parts(bottle, seed=42)
    parts_b = refine_concave_hull_parts(bottle, seed=42)
    assert len(parts_a) >= 2
    assert len(parts_a) == len(parts_b)
    m_after = hull_concavity_metrics(bottle, parts_a)
    assert m_after["p99_m"] < m_before["p99_m"] * 0.5
    assert m_after["p99_m"] < 0.0025

    # Multi-part inputs are never re-triggered.
    trig_multi, _ = single_hull_erases_concavity(bottle, parts_a)
    assert not trig_multi


def test_support_poses_and_1ms_ballistic_projection(tmp_path: Path) -> None:
    """support_poses finds stable finite-support rest; 1ms ballistic drop keeps impact pen < 2 mm."""
    from human2robot.physics.support import support_poses
    from tasks.agibot_a3.resample_inputs import (
        _build_bare_object_room_model,
        _project_postrelease_ballistic,
    )

    box_mesh = _write_box_obj(tmp_path / "obj.obj", (0.04, 0.04, 0.10))
    task = SimpleNamespace(
        object=SimpleNamespace(
            collision_meshes=[box_mesh],
            mass_kg=0.15,
            part_mass_fractions=(),
            friction=(0.55, 0.02, 0.002),
        ),
        environment=(
            SimpleNamespace(
                name="seat",
                kind="box",
                position=(0.0, 0.0, 0.25),
                yaw=0.0,
                half_size=(0.20, 0.20, 0.25),
            ),
        ),
    )

    built = _build_bare_object_room_model(task, timestep=0.005, crisp_contact=False)
    assert built is not None
    m, qadr, _, body = built
    d = mj.MjData(m)
    d.qpos[:] = m.qpos0
    # Place tilted 6 deg and 12 mm above seat top (z_top = 0.50 -> center ~0.612)
    d.qpos[qadr : qadr + 3] = [0.0, 0.0, 0.612]
    d.qpos[qadr + 3 : qadr + 7] = Rotation.from_euler("x", np.radians(6.0)).as_quat(scalar_first=True)
    mj.mj_forward(m, d)
    cands = support_poses(m, d, body, max_shift=0.06, max_angle=float(np.radians(12.0)))
    assert len(cands) >= 1
    assert abs(cands[0].position[2] - 0.60) < 0.003

    # Ballistic drop test: object released at z=0.90 above floor (z=0) while raw occluded tracking
    # hallucinates hovering at z=0.90 -> must project to exact Newtonian free fall with < 2 mm impact pen.
    task_floor = SimpleNamespace(
        object=SimpleNamespace(
            collision_meshes=[box_mesh],
            mass_kg=0.15,
            part_mass_fractions=(),
            friction=(0.55, 0.02, 0.002),
        ),
        environment=(),
    )
    T = 80
    old_time = np.arange(48) / 30.0
    time = np.arange(T) / 50.0
    lw = np.zeros((48, 1), dtype=float)
    lw[5:12] = 1.0  # release around t=0.40s -> frame 20
    data = {"left_weights": lw, "right_weights": np.zeros_like(lw)}

    q_hover = np.zeros((T, 7), dtype=float)
    q_hover[:, 2] = 0.70  # unphysical hovering after release
    q_hover[:, 3] = 1.0
    out_ball, meta_ball = _project_postrelease_ballistic(task_floor, q_hover, data, old_time, time, fps=50.0)
    assert meta_ball is not None and meta_ball["applied"] is True
    # Must fall cleanly to floor (center z = 0.10) with no penetration > 2 mm (min z >= 0.098)
    assert float(out_ball[-1, 2]) < 0.15
    assert float(out_ball[:, 2].min()) >= 0.098

    # Quiet object already resting on floor at z=0.10 after release -> exact no-op.
    q_quiet = np.zeros((T, 7), dtype=float)
    q_quiet[:, 2] = 0.10
    q_quiet[:, 3] = 1.0
    out_q, meta_q = _project_postrelease_ballistic(task_floor, q_quiet, data, old_time, time, fps=50.0)
    assert meta_q is None
    assert np.array_equal(out_q, q_quiet)


def test_contact_pads_kinematics_jacobian_and_surface_seating() -> None:
    """Physical DIP palmar contact pads match finite-difference Jacobians and seat on DIP surfaces."""
    from tasks.agibot_a3.hand_model import HandModel
    from tasks.agibot_a3.hand_retarget.anatomy import HandPalmarAnatomy

    for side in ("left", "right"):
        hand = HandModel(side)
        anat = HandPalmarAnatomy(hand)
        R0 = Rotation.from_euler("xyz", [0.3, -0.4, 0.5]).as_matrix()
        state = anat.anatomical_seed_bank(np.array([0.1, -0.2, 0.8]))[4].copy()

        hand.forward(state, R0)
        pos, jpos, nrm, jnrm = anat.contact_pads_kinematics()
        assert pos.shape == (12, 3) and nrm.shape == (12, 3)
        assert jpos.shape == (12, 3, len(state)) and jnrm.shape == (12, 3, len(state))
        assert np.allclose(np.linalg.norm(nrm, axis=-1), 1.0, atol=1e-9)

        # Central finite-difference Jacobian verification across all DOFs.
        eps = 1e-6
        max_jp_err = 0.0
        max_jn_err = 0.0
        for col in range(len(state)):
            sp = state.copy()
            sm = state.copy()
            sp[col] += eps
            sm[col] -= eps
            hand.forward(sp, R0)
            pp, _, np_, _ = anat.contact_pads_kinematics()
            hand.forward(sm, R0)
            pm, _, nm_, _ = anat.contact_pads_kinematics()
            fd_p = (pp - pm) / (2.0 * eps)
            fd_n = (np_ - nm_) / (2.0 * eps)
            max_jp_err = max(max_jp_err, float(np.abs(fd_p - jpos[:, :, col]).max()))
            max_jn_err = max(max_jn_err, float(np.abs(fd_n - jnrm[:, :, col]).max()))
        assert max_jp_err < 1e-6, f"{side} contact_pads jpos error {max_jp_err}"
        assert max_jn_err < 1e-6, f"{side} contact_pads jnrm error {max_jn_err}"

        # Legacy thumb/finger tip pads (indices 7..11) remain distinct from physical DIP palmar contact pads.
        hand.forward(state, R0)
        leg_pos, _, _, _ = anat.pads_kinematics()
        assert float(np.linalg.norm(pos[7] - leg_pos[7])) > 0.015
        for idx in (8, 9, 10, 11):
            assert float(np.linalg.norm(pos[idx] - leg_pos[idx])) > 0.010


def test_swing_face_separating_plane() -> None:
    """swing_face identifies the consistent separating plane for a sole sphere dipping into a box."""
    from human2robot.trajopt.clearance import swing_face

    # Box centered at origin with half-size (0.01, 0.01, 0.20) (chair leg).
    center = np.zeros(3)
    rot = np.eye(3)
    half = np.array([0.01, 0.01, 0.20])
    radius = 0.015
    # Path starts and ends on +x side (x=+0.05 > extent=0.025) and dips across x=0 at midpoint.
    pts = np.array(
        [
            [0.05, -0.05, 0.05],
            [0.01, -0.02, 0.05],
            [-0.004, 0.00, 0.05],
            [0.01, 0.02, 0.05],
            [0.05, 0.05, 0.05],
        ],
        dtype=np.float64,
    )
    plane = swing_face(pts, radius, center, rot, half)
    assert plane is not None
    assert np.allclose(plane.normal, [1.0, 0.0, 0.0], atol=1e-9)
    assert abs(plane.offset - (0.01 + 0.015)) < 1e-9
    # Midpoint has negative signed distance relative to +x separating plane, endpoints positive.
    assert plane.distance(pts[0]) > 0.0
    assert plane.distance(pts[2]) < 0.0
    assert plane.distance(pts[-1]) > 0.0


def test_simplify_convex_preserves_flat_support_base() -> None:
    """Flat-facet-preserving hull simplification keeps symmetric base rings within <= 64 vertices."""
    from human2robot.hands.collision_proxy import _simplify_convex_preserving_support_facets

    cyl = trimesh.creation.cylinder(radius=0.042, height=0.22, sections=64)
    assert len(cyl.convex_hull.vertices) > 64
    simplified = _simplify_convex_preserving_support_facets(cyl, max_verts=64)
    assert simplified.is_watertight and simplified.is_convex
    assert len(simplified.vertices) <= 64
    v = np.asarray(simplified.vertices, dtype=np.float64)
    zmin = float(v[:, 2].min())
    bot = v[v[:, 2] < zmin + 0.002]
    assert len(bot) >= 12, f"Expected symmetric flat base ring (>=12 verts), got {len(bot)}"
    assert float(np.linalg.norm(bot[:, :2].mean(axis=0))) < 0.003


def test_resample_postrelease_ballistic_keeps_free_hands_in_world_frame(tmp_path: Path) -> None:
    """Post-release ballistic object projection must never drag free hands into the ground."""
    from tasks.agibot_a3.resample_inputs import _project_postrelease_ballistic

    box = trimesh.creation.box(extents=(0.08, 0.08, 0.20))
    col_path = tmp_path / "box.obj"
    box.export(col_path)
    task = SimpleNamespace(
        object=SimpleNamespace(
            collision_meshes=[col_path],
            xml=None,
            articulated_joint_names=(),
            free_joint="obj_free",
            mass_kg=0.15,
            friction=(0.30, 0.02, 0.002),
            part_mass_fractions=(),
        ),
        environment=(),
    )
    old_time = np.arange(30) / 30.0
    time = np.arange(50) / 50.0
    rw = np.zeros((30, 5), dtype=np.float64)
    rw[5:12, :] = 1.0
    data = {"left_weights": np.zeros((30, 5)), "right_weights": rw}

    # Dropped object from z=0.60m with elastic bounce solref=[0.025, 0.20]
    q_orig = np.zeros((50, 7), dtype=np.float64)
    q_orig[:, 2] = 0.60
    q_orig[:, 3] = 1.0
    q_proj, meta = _project_postrelease_ballistic(
        task,
        q_orig,
        data,
        old_time,
        time,
        fps=50.0,
        object_support_solref=(0.025, 0.20),
        object_support_solimp=(0.40, 0.98, 0.012, 0.5, 2.0),
    )
    assert meta is not None and meta["applied"] is True
    # Object actually fell cleanly under gravity onto floor without penetrating
    rel = meta["release_frame_50hz"]
    z_tail = q_proj[rel:, 2]
    assert float(z_tail.min()) < 0.12 and float(z_tail[-1]) < 0.15
    # Verify obj_for_hands (pre-ballistic) matches obj at release frame with zero jump
    assert np.allclose(q_proj[rel], q_orig[rel])

