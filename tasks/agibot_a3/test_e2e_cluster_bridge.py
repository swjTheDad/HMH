"""End-to-end integration tests for the `cluster_handoff.json` bridge (`full_obj_human-retaget` -> `human_robot_control`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str(REPO_ROOT / "pipeline" / "stage_b_utils"),
    str(REPO_ROOT / "pipeline"),
    str(REPO_ROOT),
    str(REPO_ROOT / "src"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import e2e_paths  # noqa: E402
import step0_package_human_task as step0  # noqa: E402
import step0b_build_room_scene_agent as step0b  # noqa: E402

from tasks.agibot_a3.scene_agent import compile_room_package, save_room_spec  # noqa: E402


def _make_synthetic_delivery(root: Path, ep_id: str) -> Path:
    deliv_dir = root / "videos" / ep_id / "video_task" / "deliveries" / "delivery_v001"
    media = deliv_dir / "media"
    media.mkdir(parents=True, exist_ok=True)
    human_p = media / "human_smplx.npz"
    obj_p = media / "object_motion.npz"
    hands_p = media / "human_hands.npz"
    ct_p = media / "contact_targets.npz"
    cs_p = deliv_dir / "contact_semantics.json"
    dyn_p = media / "dynamics.json"
    reg_p = deliv_dir / "registration.json"
    mesh_p = media / "object_mesh.obj"
    vid_p = media / "source.mp4"
    res_vid_p = media / "result.mp4"

    np.savez(human_p, transl=np.zeros((10, 3), dtype=np.float32))
    np.savez(obj_p, qpos=np.tile([0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0], (10, 1)).astype(np.float32))
    np.savez(hands_p, left_joints=np.zeros((10, 21, 3), dtype=np.float32))
    np.savez(ct_p, left_weights=np.zeros((10, 5), dtype=np.float32))
    cs_p.write_text(json.dumps({"frames": 10}) + "\n")
    dyn_p.write_text(json.dumps({"mass_kg": 1.15}) + "\n")
    reg_p.write_text(json.dumps({"source_to_task_scale": 1.0, "source_to_task_rigid": np.eye(4).tolist()}) + "\n")
    trimesh.creation.box(extents=(0.30, 0.22, 0.18)).export(mesh_p)
    vid_p.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    res_vid_p.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    djson = deliv_dir / "delivery.json"
    djson.write_text(
        json.dumps(
            {
                "episode": ep_id,
                "exports": {
                    "human": {"path": str(human_p)},
                    "object": {"path": str(obj_p)},
                    "human_hands": {"path": str(hands_p)},
                    "contact_targets": {"path": str(ct_p)},
                    "contact_semantics": {"path": str(cs_p)},
                    "dynamics": {"path": str(dyn_p)},
                },
                "registration": {"path": str(reg_p)},
                "mesh": {"path": str(mesh_p)},
                "source": {"path": str(vid_p)},
                "videos": {"result": {"path": str(res_vid_p)}},
                "visual_acceptance": True,
            },
            indent=2,
        )
        + "\n"
    )
    return djson


def test_cluster_handoff_discovery_and_seed_room_compilation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scene_dir = tmp_path / "shared_environment"
    scene_dir.mkdir(parents=True)
    scene_json = scene_dir / "scene.json"
    scene_json.write_text(
        json.dumps(
            {
                "coordinates": {"up_axis": [0.0, 0.0, 1.0]},
                "objects": [
                    {
                        "name": "floor",
                        "position": [0.0, 0.0, -0.02],
                        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                        "geometry": {"half_size": [3.0, 3.0, 0.02]},
                    },
                    {
                        "name": "back_wall",
                        "position": [0.0, 1.35, 1.10],
                        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                        "geometry": {"half_size": [1.80, 0.04, 1.10]},
                    },
                ],
            }
        )
        + "\n"
    )

    d1 = _make_synthetic_delivery(tmp_path, "crate_01")
    d2 = _make_synthetic_delivery(tmp_path, "crate_02")

    upstream_code = e2e_paths.UPSTREAM_RETARGET_CODE
    handoff_path = tmp_path / "cluster_handoff.json"
    if upstream_code.is_dir():
        if str(upstream_code) not in sys.path:
            sys.path.insert(0, str(upstream_code))
        from obj_retarget.cluster_export import discover_latest_deliveries, export_cluster_handoff

        found = discover_latest_deliveries([tmp_path])
        assert sorted(found.keys()) == ["crate_01", "crate_02"]
        export_cluster_handoff(
            handoff_path,
            task_group="crate_cluster",
            family="crate",
            object_name="crate",
            mass_kg=1.15,
            shared_scene=scene_json,
            deliveries_by_ep=found,
        )
    else:
        handoff_path.write_text(
            json.dumps(
                {
                    "schema": "obj-human-to-robot-cluster/v1",
                    "task_group": "crate_cluster",
                    "family": "crate",
                    "object_name": "crate",
                    "mass_kg": 1.15,
                    "shared_scene": str(scene_json),
                    "episodes": {
                        "crate_01": {"delivery_json": str(d1), "deliveries_dir": str(d1.parent.parent)},
                        "crate_02": {"delivery_json": str(d2), "deliveries_dir": str(d2.parent.parent)},
                    },
                }
            )
            + "\n"
        )

    # 1. Verify step0 `load_cluster_handoff` populates generic task clusters without t2/t3 assumptions:
    saved_eps = dict(step0.EPISODES)
    saved_scenes = dict(step0.SHARED_SCENES)
    saved_fams = dict(step0.FAMILY_DEFAULTS)
    try:
        loaded = step0.load_cluster_handoff(handoff_path, replace_defaults=True)
        assert loaded == ["crate_01", "crate_02"]
        assert step0.FAMILY_DEFAULTS["crate_cluster"]["family"] == "crate"
        assert abs(step0.FAMILY_DEFAULTS["crate_cluster"]["mass_kg"] - 1.15) < 1e-6
        assert step0.latest_delivery(step0.EPISODES["crate_01"]["deliveries_dir"]) == d1
    finally:
        step0.EPISODES.clear()
        step0.EPISODES.update(saved_eps)
        step0.SHARED_SCENES.clear()
        step0.SHARED_SCENES.update(saved_scenes)
        step0.FAMILY_DEFAULTS.clear()
        step0.FAMILY_DEFAULTS.update(saved_fams)

    # 2. Verify `e2e_paths.discover_suites` & `resolve_prior` fallback cleanly for unseen families:
    monkeypatch.setenv("A3_TASKS_DIR", str(tmp_path / "nonexistent_tasks"))
    monkeypatch.setenv("A3_CLUSTER_HANDOFF", str(handoff_path))
    suites = e2e_paths.discover_suites(tmp_path)
    assert suites == {"crate": ["crate_01", "crate_02"]}
    prior = e2e_paths.resolve_prior("crate")
    assert Path(prior["materials_file"]).is_file()

    # 3. Verify `step0b_build_room_scene_agent` compiles a valid dual-layer PBR RoomPackage from constraints:
    constraints = {
        "episodes": {},
        "fitted_planes": {
            "back_wall": {
                "fitted_plane_center_m": [0.0, 1.31, 1.10],
                "room_normal": [0.0, -1.0, 0.0],
                "half_size_m": [1.80, 1.10, 0.04],
                "min_human_skin_normal_m": 0.18,
                "min_active_wrist_center_normal_m": 0.25,
                "object_rest_or_lean_points": [{"normal_coord_from_fitted_plane_m": 0.015}],
            }
        },
    }
    ctx_dir = tmp_path / "crate_context"
    ctx_dir.mkdir(parents=True)
    (ctx_dir / "scene_constraints.json").write_text(json.dumps(constraints) + "\n")

    room_spec = step0b.build_seed_room_spec_from_constraints("crate_cluster", constraints)
    room_pkg = tmp_path / "crate_room_pkg"
    save_room_spec(room_spec, room_pkg / "room_spec.json")
    manifest = compile_room_package(room_pkg / "room_spec.json", room_pkg, ctx_dir)
    assert (room_pkg / "environment.json").is_file()
    assert (room_pkg / "back_wall.xml").is_file()
    assert (room_pkg / "textures" / "floor_wood_main.png").is_file()
    assert manifest["room_id"] == "crate_cluster_room_pkg"


def test_shrunk_support_polygon_projection_and_pure_contact_normal_preload() -> None:
    """Verify exact 2D shrunk convex-polygon CoM projection and pure surface-normal preload selection."""
    from pipeline.stage_b_utils.prepare_v5_clips import select_preload_inward_dir
    from tasks.agibot_a3.wholebody_retarget.solver import _project_point_to_shrunk_polygon

    # 1. Rectangle [-0.10, +0.16] x [-0.08, +0.08] shrunk by 0.04 m -> [-0.06, +0.12] x [-0.04, +0.04]:
    rect = np.array(
        [[-0.10, -0.08], [0.16, -0.08], [0.16, 0.08], [-0.10, 0.08]],
        dtype=np.float64,
    )
    inside = np.array([0.05, 0.01], dtype=np.float64)
    np.testing.assert_allclose(_project_point_to_shrunk_polygon(inside, rect, 0.04), inside, atol=1e-12)

    # Forward overhang projects strictly back to front safe edge x = +0.12 without lateral drift:
    front_over = np.array([0.19, 0.02], dtype=np.float64)
    np.testing.assert_allclose(
        _project_point_to_shrunk_polygon(front_over, rect, 0.04),
        np.array([0.12, 0.02]),
        atol=1e-9,
    )

    # Corner overhang projects onto shrunk corner (+0.12, +0.04):
    corner_over = np.array([0.20, 0.11], dtype=np.float64)
    np.testing.assert_allclose(
        _project_point_to_shrunk_polygon(corner_over, rect, 0.04),
        np.array([0.12, 0.04]),
        atol=1e-9,
    )

    # Negative margin disables projection cleanly:
    np.testing.assert_allclose(_project_point_to_shrunk_polygon(front_over, rect, -1.0), front_over, atol=1e-12)

    # 2. Pure contact-normal preload direction: never contaminate local face normal with CoM vector:
    obj_com = np.array([0.30, 0.00, 0.12], dtype=np.float64)
    best_p = np.array([0.30, 0.00, 0.28], dtype=np.float64)  # rim/arch above object CoM
    local_normal = np.array([0.0, 0.0, 2.0], dtype=np.float64)  # upward/inward local arch contact normal
    d_with_normal = select_preload_inward_dir(local_normal, obj_com, best_p)
    np.testing.assert_allclose(d_with_normal, np.array([0.0, 0.0, 1.0]), atol=1e-12)

    # Fallback to normalized CoM ray strictly when best_n is None:
    d_fallback = select_preload_inward_dir(None, obj_com, best_p)
    np.testing.assert_allclose(d_fallback, np.array([0.0, 0.0, -1.0]), atol=1e-12)


def test_hinge_comfort_c1_jacobian_and_preload_gate_selection() -> None:
    """Verify C^1 hinge comfort Jacobian, bare upper-body gravity feed-forward, and preload gate equivalence."""
    import mujoco as mj

    from pipeline.stage_b_utils.cpu_physics import MANIFEST
    from pipeline.stage_b_utils.prepare_v5_clips import (
        ARM_JOINTS,
        WAIST_JOINTS,
        compute_bare_upper_gravity_offset_knot,
        select_best_preload_candidate,
    )
    from tasks.agibot_a3.wholebody_retarget.solver import _hinge_comfort_residual_and_jac

    # 1. Exact finite-difference check of C^1 hinge comfort residual across interior, ramp, and linear tail:
    c_lo = np.array([-0.5, -0.4, -0.3], dtype=np.float64)
    c_hi = np.array([0.5, 0.4, 0.3], dtype=np.float64)
    c_w = np.array([0.04, 0.03, 0.02], dtype=np.float64)
    weights = np.array([22.0, 6.0, 12.0], dtype=np.float64)
    q_inside = np.array([0.0, 0.39, -0.29], dtype=np.float64)
    r0, j0, ex0 = _hinge_comfort_residual_and_jac(q_inside, c_lo, c_hi, c_w, weights)
    np.testing.assert_allclose(r0, 0.0, atol=1e-12)
    np.testing.assert_allclose(j0, 0.0, atol=1e-12)
    assert ex0 == 0.0

    q_probe = np.array([0.52, -0.415, 0.35], dtype=np.float64)
    r_p, j_p, ex_p = _hinge_comfort_residual_and_jac(q_probe, c_lo, c_hi, c_w, weights)
    assert ex_p > 0.049
    eps = 1e-7
    for k in range(len(q_probe)):
        dq = np.zeros_like(q_probe)
        dq[k] = eps
        rp_hi, _, _ = _hinge_comfort_residual_and_jac(q_probe + dq, c_lo, c_hi, c_w, weights)
        rp_lo, _, _ = _hinge_comfort_residual_and_jac(q_probe - dq, c_lo, c_hi, c_w, weights)
        fd = (rp_hi[k] - rp_lo[k]) / (2.0 * eps)
        np.testing.assert_allclose(j_p[k], fd, rtol=1e-5, atol=1e-6)

    # 2. Bare upper-body gravity feed-forward sign & headroom safety:
    m_bare = mj.MjModel.from_xml_path(str(MANIFEST.parent / "robot.xml"))
    d_bare = mj.MjData(m_bare)
    hinge_ids = [j for j in range(m_bare.njnt) if m_bare.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE]
    jnames = [m_bare.joint(j).name for j in hinge_ids]
    qadrs = np.array([int(m_bare.jnt_qposadr[j]) for j in hinge_ids], dtype=int)
    q_ref = np.zeros(len(jnames), dtype=np.float64)
    q_ref[jnames.index("waist_pitch_joint")] = 0.32
    q_ref[jnames.index("left_shoulder_pitch_joint")] = -0.75
    soft_limits = {}
    for j, jn in zip(hinge_ids, jnames, strict=True):
        lo, hi = m_bare.jnt_range[j]
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * 0.98
        soft_limits[jn] = (float(mid - half), float(mid + half))
    kp_map = {jn: 120.0 for jn in WAIST_JOINTS + ARM_JOINTS[0] + ARM_JOINTS[1]}
    eff_map = {jn: 80.0 for jn in WAIST_JOINTS + ARM_JOINTS[0] + ARM_JOINTS[1]}
    offsets = compute_bare_upper_gravity_offset_knot(
        m_bare,
        d_bare,
        qadrs,
        np.array([0.0, 0.0, 0.90]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        q_ref,
        jnames,
        kp_map,
        eff_map,
        soft_limits,
        q_ref[None, :],
        cap_rad=0.085,
    )
    assert offsets["waist_pitch_joint"] < -0.02  # pulls pitched torso upward against gravity
    assert offsets["left_shoulder_pitch_joint"] < -0.02  # supports raised left arm against gravity
    assert all(abs(v) <= 0.085 + 1e-9 for v in offsets.values())

    # 3. Preload gate equivalence band + lower-body contact guard:
    def _mk(sr: float, cf: float, gp: float, gr: float, lb: int = 0) -> dict:
        return {
            "success_rate": sr,
            "completion_fraction_mean": cf,
            "metrics_until_failure": {
                "object_pos": {"grasp": {"mean": gp}},
                "object_rot": {"grasp": {"mean": gr}},
            },
            "failure_causes": {"lower_body_contact": lb},
        }

    metrics = {
        "v4_orig": _mk(0.0, 0.2500, 0.1151, 0.292),
        "v51_arm35": _mk(0.0, 0.2485, 0.1020, 0.250, lb=0),  # 1-tick noise within 0.005 band, better grasp
        "v52_kick": _mk(0.0, 0.2600, 0.0800, 0.200, lb=2),  # rejected due to forbidden lower-body contact
    }
    assert select_best_preload_candidate(metrics) == "v51_arm35"


def test_suite_discovery_preserves_asset_prior_across_unseen_rooms(tmp_path, monkeypatch):
    import e2e_paths

    root = tmp_path / 'tasks'
    for ep, room in [('carry_one', 'first_room'), ('carry_two', 'second_room')]:
        task = root / ep / 'task.json'
        task.parent.mkdir(parents=True)
        e2e_paths.write_json(task, {'object': {'name': 'crate'}, 'environment': [{'name': room}]})
    e2e_paths.write_json(root / 'manifest.json', {'carry_one': {'family': 'crate'}, 'carry_two': {}})
    monkeypatch.setenv('A3_TASKS_DIR', str(root))
    suites = e2e_paths.discover_suites(tmp_path)
    assert len(suites) == 2
    assert sorted(ep for group in suites.values() for ep in group) == ['carry_one', 'carry_two']
    assert all(e2e_paths.episode_family(ep, root / ep / 'task.json') == 'crate' for ep in ('carry_one', 'carry_two'))


def test_observed_interval_preserves_unobserved_contact_and_object_motion():
    poses = np.repeat(np.eye(4)[None], 9, axis=0)
    poses[3:, 0, 3] = .01
    semantics = {"left_feet": ["unknown"] * 9, "right_feet": ["unknown"] * 9,
                 "human_valid": np.zeros(9, dtype=bool)}
    contact = {"left_weights": np.zeros((9, 5)), "right_weights": np.zeros((9, 5))}
    contact["right_weights"][6, 1] = .5
    assert step0.observed_interval(semantics, contact, poses, 1.) == (2, 7)
    semantics["human_valid"][0] = True
    semantics["left_feet"][0] = "fixed"
    assert step0.observed_interval(semantics, contact, poses, 1.) == (0, 7)


def test_contact_projection_speed_clamp_and_soft_wrist_jacobian() -> None:
    """Verify bidirectional speed clamping and exact C^inf-bounded soft wrist Jacobian."""
    from tasks.agibot_a3.contact_projection import ContactProjection

    # 1. Trajectory with an artificial 1-frame 0.85 rad spike gets projected strictly within step_lim:
    T = 25
    arr = np.full((T, 2), 1.20, dtype=float)
    arr[12, 0] = 0.35  # 0.85 rad jump vs 0.07 rad/frame limit
    step_lim = np.array([0.07, 0.07], dtype=float)
    lo = np.array([0.0, 0.0], dtype=float)
    hi = np.array([1.48, 1.48], dtype=float)
    clamped = ContactProjection._clamp_trajectory_speed(arr, step_lim, lo, hi, passes=12)
    assert np.all(clamped >= lo - 1e-12) and np.all(clamped <= hi + 1e-12)
    assert float(np.abs(np.diff(clamped, axis=0)).max()) <= 0.07 + 1e-9
    # Unperturbed feasible column stays completely unchanged:
    np.testing.assert_allclose(clamped[:, 1], 1.20, atol=1e-12)

    # 2. Exact finite-difference check of C^inf saturated soft wrist residual u / sqrt(1 + ||u||^2 / c^2):
    c = 0.015
    w = 0.05 * 1.5
    for u in (np.array([0.002, -0.003, 0.001]), np.array([0.008, 0.004, -0.005]), np.array([0.04, -0.03, 0.02])):
        def _f(x):
            inv = 1.0 / np.sqrt(1.0 + float(x @ x) / (c * c))
            return (w * inv) * x

        n2 = float(u @ u)
        inv = 1.0 / np.sqrt(1.0 + n2 / (c * c))
        J_ana = (w * inv) * (np.eye(3) - np.outer(u, u) / (c * c + n2))
        eps = 1e-7
        J_fd = np.zeros((3, 3), dtype=float)
        for k in range(3):
            du = np.zeros(3)
            du[k] = eps
            J_fd[:, k] = (_f(u + du) - _f(u - du)) / (2.0 * eps)
        np.testing.assert_allclose(J_ana, J_fd, rtol=1e-5, atol=1e-7)
        assert float(np.linalg.norm(_f(u))) < w * c + 1e-12  # strictly bounded for large reach error


def test_auditor_thin_panel_crossing_and_per_frame_floor_split(tmp_path: Path) -> None:
    """Verify thin-panel centerline crossing detection, core-joint vs peripheral brush, and p05/abs floor split."""
    from tasks.agibot_a3.scene_agent.auditor import audit_episode_clearance

    room_dir = tmp_path / "room_pkg"
    room_dir.mkdir()
    (room_dir / "room_validation.json").write_text(json.dumps({"all_gates_passed": True}) + "\n")
    # Thin 30 mm half-thickness wall centered at y = +1.00 m (room-facing surface at y = +0.97 m)
    (room_dir / "aesthetics.json").write_text(
        json.dumps(
            {
                "collision_boxes": [
                    {
                        "entity": "back_wall",
                        "geom": "wall_col",
                        "center": [0.0, 1.00, 1.00],
                        "rot": np.eye(3).tolist(),
                        "half_size": [2.00, 0.03, 1.00],
                        "load_bearing_or_lean": False,
                    }
                ]
            }
        )
        + "\n"
    )

    def _run_case(name: str, core_y: float, skin_y: float, floor_z_arr: np.ndarray) -> dict:
        ep = tmp_path / name
        (ep / "input").mkdir(parents=True)
        mesh_p = ep / "obj.obj"
        trimesh.creation.box(extents=(0.20, 0.20, 0.20)).export(mesh_p)
        (ep / "task.json").write_text(json.dumps({"fps": 30.0, "object": {"visual_mesh": str(mesh_p)}}) + "\n")
        T = len(floor_z_arr)
        verts = np.zeros((T, 16, 3), dtype=np.float32)
        verts[:, :, 1] = skin_y
        verts[:, :, 2] = floor_z_arr[:, None] + 0.50
        verts[:, 0, 2] = floor_z_arr  # lowest foot vertex
        np.savez(ep / "input" / "human_mesh.npz", vertices=verts)
        joints = np.zeros((T, 22, 3), dtype=np.float32)
        joints[:, :, 1] = 0.0  # pelvis well inside room (y = 0)
        joints[:, 1:18, 1] = core_y
        joints[:, :, 2] = 0.90
        np.savez(ep / "input" / "human.npz", human_joints=joints)
        np.savez(
            ep / "input" / "human_hands.npz",
            left_joints_world=np.zeros((T, 21, 3), dtype=np.float32),
            right_joints_world=np.zeros((T, 21, 3), dtype=np.float32),
            left_vertices_world=np.zeros((T, 8, 3), dtype=np.float32),
            right_vertices_world=np.zeros((T, 8, 3), dtype=np.float32),
        )
        np.savez(
            ep / "input" / "contacts.npz",
            left_weights=np.zeros((T, 5), dtype=np.float32),
            right_weights=np.zeros((T, 5), dtype=np.float32),
        )
        oq = np.tile([0.0, 0.0, 0.20, 1.0, 0.0, 0.0, 0.0], (T, 1)).astype(np.float32)
        np.savez(ep / "input" / "object.npz", qpos=oq)
        return audit_episode_clearance(room_dir, ep)

    # Case A: peripheral skin brushes 25 mm into wall surface (y=0.995 -> pen=25mm <= 48mm) while core stays clean,
    # and a single 1-frame floor dip to -80 mm (p05 = 0.0 m > -65 mm, abs = -80 mm > -120 mm) -> PASSES.
    z_dip = np.zeros(40, dtype=np.float32)
    z_dip[5] = -0.080
    res_ok = _run_case("ep_ok", core_y=0.50, skin_y=0.995, floor_z_arr=z_dip)
    assert res_ok["passed"], res_ok["reasons"]

    # Case B: core joint crosses thin panel centerline (y = 1.005 > 1.00) -> FAILS known_wall_penetration!
    res_cross = _run_case("ep_cross", core_y=1.005, skin_y=0.995, floor_z_arr=np.zeros(40, dtype=np.float32))
    assert not res_cross["passed"]
    assert any(r.startswith("known_wall_penetration_human:") for r in res_cross["reasons"])

    # Case C: sustained floor sink (-80 mm across all frames -> p05 = -80 mm < -65 mm) -> FAILS floor_sink!
    res_sink = _run_case("ep_sink", core_y=0.50, skin_y=0.50, floor_z_arr=np.full(40, -0.080, dtype=np.float32))
    assert not res_sink["passed"]
    assert any(r.startswith("floor_sink:") for r in res_sink["reasons"])

    # Case D: walking 2.2 m in front of a single back wall on open floor (y = -1.20 vs wall y = 1.00) -> PASSES.
    res_open = _run_case("ep_open_floor", core_y=-1.20, skin_y=-1.20, floor_z_arr=np.zeros(40, dtype=np.float32))
    assert res_open["passed"], res_open["reasons"]

    # Case E: gross off-room drift 5.0 m away from modeled wall (y = -4.00) -> FAILS out_of_modeled_room!
    res_far = _run_case("ep_far_drift", core_y=-4.00, skin_y=-4.00, floor_z_arr=np.zeros(40, dtype=np.float32))
    assert not res_far["passed"]
    assert "out_of_modeled_room" in res_far["reasons"]


def test_cluster_workspace_render_visual_obj_lock(tmp_path: Path) -> None:
    """Verify frozen_assets/lock.json locks optional UV-baked render_visual_obj and catches tampering."""
    import cluster_workspace as cw

    root = tmp_path / "cluster_root"
    frozen = root / "frozen_assets"
    (frozen / "upstream").mkdir(parents=True)
    (frozen / "metric" / "collision").mkdir(parents=True)
    (frozen / "room_pkg").mkdir(parents=True)
    (frozen / "physics").mkdir(parents=True)
    (frozen / "ckpt").mkdir(parents=True)

    def _mk(rel: str, content: str) -> tuple[str, str]:
        p = frozen / rel
        p.write_text(content)
        return str(p.resolve()), cw.sha256_file(p)

    up_oo, up_oo_h = _mk("upstream/object_outputs.json", "{}\n")
    up_sc, up_sc_h = _mk("upstream/scene.json", "{}\n")
    up_cm, up_cm_h = _mk("upstream/canonical.obj", "v 0 0 0\n")
    rf_p, rf_h = _mk("metric/room_frame.json", "{}\n")
    vis_p, vis_h = _mk("metric/object_visual.obj", "v 0 0 0\n")
    rvis_p, rvis_h = _mk("metric/object_visual_blind_uv.obj", "v 0 0 0\nvt 0 0\n")
    h0_p, h0_h = _mk("metric/collision/part_000.obj", "v 0 0 0\n")
    val_p, val_h = _mk("room_pkg/room_validation.json", json.dumps({"all_gates_passed": True}) + "\n")
    pri_p, pri_h = _mk("physics/priors.json", "{}\n")
    mat_p, mat_h = _mk("physics/materials.json", "{}\n")
    _, wm_h = _mk("ckpt/world_model.pt", "wm\n")
    _, act_h = _mk("ckpt/actor_ema.pt", "act\n")

    lock_doc = {
        "schema": cw.LOCK_SCHEMA,
        "upstream": {
            "object_outputs": up_oo,
            "object_outputs_sha256": up_oo_h,
            "scene_json": up_sc,
            "scene_sha256": up_sc_h,
            "canonical_mesh": up_cm,
            "canonical_mesh_sha256": up_cm_h,
        },
        "metric": {
            "shared_dir": str((frozen / "metric").resolve()),
            "room_frame_json": rf_p,
            "room_frame_sha256": rf_h,
            "object_visual_obj": vis_p,
            "visual_sha256": vis_h,
            "render_visual_obj": rvis_p,
            "render_visual_sha256": rvis_h,
            "collision_part_names": ["part_000.obj"],
            "collision_part_sha256": {"part_000.obj": h0_h},
        },
        "room_pkg": {
            "validation_json": val_p,
            "validation_sha256": val_h,
        },
        "physics": {
            "priors_path": pri_p,
            "priors_sha256": pri_h,
            "materials_path": mat_p,
            "materials_sha256": mat_h,
        },
        "base_stage_b": {
            "checkpoint_dir": str((frozen / "ckpt").resolve()),
            "world_model_sha256": wm_h,
            "actor_ema_sha256": act_h,
        },
    }
    lock_doc["lock_sha256"] = cw.sha256_json(lock_doc)
    (frozen / "lock.json").write_text(json.dumps(lock_doc, indent=2) + "\n")
    ws = cw.ClusterWorkspace(root)
    verified = ws.verify_frozen_assets()
    assert verified["metric"]["render_visual_obj"] == rvis_p

    # Tamper with frozen render_visual_obj -> verify_frozen_assets MUST raise!
    Path(rvis_p).write_text("# tampered\n")
    with pytest.raises(ValueError, match="render visual mesh"):
        ws.verify_frozen_assets()


def test_v31_steady_gait_defaults_and_monotone_upgrade_guards(tmp_path: Path) -> None:
    """Verify TrainingSpec aligns with v31 policy_hold_cosine defaults and upgrade guards protect adopted baselines."""
    import sys

    sys.path.insert(0, str(REPO_ROOT / "pipeline"))
    import cluster_workspace as cw
    import expand_cluster as ec

    # 1. TrainingSpec defaults match universal_v3 / v31 steady-gait recipe:
    ts = cw.TrainingSpec()
    assert ts.lr_schedule == "policy_hold_cosine"
    assert ts.lr_hold_frac == pytest.approx(0.70)
    assert ts.lr_min_ratio == pytest.approx(0.40)
    assert ts.policy_lr == pytest.approx(2e-4)
    assert ts.wm_lr == pytest.approx(2e-4)
    assert ts.max_iterations == 50001
    assert ts.max_shard_clips == 5
    d = ts.to_dict()
    assert d["lr_hold_frac"] == pytest.approx(0.70)
    assert d["lr_min_ratio"] == pytest.approx(0.40)

    # 2. Monotone gait ranking prioritizes StrictSR > SR > lower foot tilt > lower slip:
    weak = ec._gait_rank_key({"stable_sr": 0.031, "sr": 0.992, "stance_foot_tilt_p95_deg": 6.23, "sole_slip_ms": 0.096})
    steady = ec._gait_rank_key({"stable_sr": 0.414, "sr": 0.719, "stance_foot_tilt_p95_deg": 4.48, "sole_slip_ms": 0.063})
    assert steady > weak
    tie_lo = ec._gait_rank_key({"stable_sr": 0.50, "sr": 0.80, "stance_foot_tilt_p95_deg": 6.0, "sole_slip_ms": 0.08})
    tie_hi = ec._gait_rank_key({"stable_sr": 0.50, "sr": 0.80, "stance_foot_tilt_p95_deg": 4.5, "sole_slip_ms": 0.08})
    assert tie_hi > tie_lo

    # 3. _episode_val_s1_stats resolves validation-s1 stats (never leaking held-out s2/s3):
    rep_p = tmp_path / "base_6axis.json"
    rep_p.write_text(json.dumps({
        "selected_ckpt": {"base": "step_0015000"},
        "sweep_s1": {"base": {"step_0015000": {"by_ep": {"ep_01": {"stable_sr": 0.617, "sr": 0.68}}}}},
        "arms": {"base": {"by_ep": {"ep_01": {"stable_sr": 0.999, "sr": 0.999}}}},
    }))
    assert ec._episode_val_s1_stats("ep_01", {"eval_evidence": {"report_6axis": str(rep_p)}}, {})["stable_sr"] == pytest.approx(0.617)
    assert ec._episode_val_s1_stats("ep_02", {"eval_evidence": {"val_s1_stats": {"stable_sr": 0.85}, "heldout_stats": {"stable_sr": 0.10}}}, {})["stable_sr"] == pytest.approx(0.85)
    assert ec._episode_val_s1_stats("ep_03", {"eval_evidence": {"heldout_stats": {"stable_sr": 0.95}}}, {}) == {}

    # 4. ClusterWorkspace allow_upgrade protects adopted_baseline while permitting non-baseline upgrades:
    root = tmp_path / "cluster_up"
    frozen = root / "frozen_assets"
    for sub in ("upstream", "metric/collision", "room_pkg", "physics", "ckpt"):
        (frozen / sub).mkdir(parents=True)

    def _mk(rel: str, content: str) -> tuple[str, str]:
        p = frozen / rel
        p.write_text(content)
        return str(p.resolve()), cw.sha256_file(p)

    up_oo, up_oo_h = _mk("upstream/object_outputs.json", "{}\n")
    up_sc, up_sc_h = _mk("upstream/scene.json", "{}\n")
    up_cm, up_cm_h = _mk("upstream/canonical.obj", "v 0 0 0\n")
    rf_p, rf_h = _mk("metric/room_frame.json", "{}\n")
    vis_p, vis_h = _mk("metric/object_visual.obj", "v 0 0 0\n")
    _, h0_h = _mk("metric/collision/part_000.obj", "v 0 0 0\n")
    val_p, val_h = _mk("room_pkg/room_validation.json", json.dumps({"all_gates_passed": True}) + "\n")
    pri_p, pri_h = _mk("physics/priors.json", "{}\n")
    _, wm_h = _mk("ckpt/world_model.pt", "wm\n")
    _, act_h = _mk("ckpt/actor_ema.pt", "act\n")
    lock_doc = {
        "schema": cw.LOCK_SCHEMA,
        "upstream": {"object_outputs": up_oo, "object_outputs_sha256": up_oo_h, "scene_json": up_sc, "scene_sha256": up_sc_h, "canonical_mesh": up_cm, "canonical_mesh_sha256": up_cm_h},
        "metric": {"shared_dir": str((frozen / "metric").resolve()), "room_frame_json": rf_p, "room_frame_sha256": rf_h, "object_visual_obj": vis_p, "visual_sha256": vis_h, "collision_part_names": ["part_000.obj"], "collision_part_sha256": {"part_000.obj": h0_h}},
        "room_pkg": {"validation_json": val_p, "validation_sha256": val_h},
        "physics": {"priors_path": pri_p, "priors_sha256": pri_h},
        "base_stage_b": {"checkpoint_dir": str((frozen / "ckpt").resolve()), "world_model_sha256": wm_h, "actor_ema_sha256": act_h},
    }
    lock_doc["lock_sha256"] = cw.sha256_json(lock_doc)
    (frozen / "lock.json").write_text(json.dumps(lock_doc))

    v1 = tmp_path / "v1.mp4"
    v2 = tmp_path / "v2.mp4"
    v1.write_bytes(b"video-baseline")
    v2.write_bytes(b"video-expanded")
    v1_sha, v2_sha = cw.sha256_file(v1), cw.sha256_file(v2)
    clip2 = tmp_path / "ep_02_clip.json"
    clip2.write_text("{}\n")

    (root / "cluster.json").write_text(json.dumps({
        "schema": cw.CLUSTER_SCHEMA,
        "cluster_id": "test_cluster",
        "task_group": "tg",
        "family": "box",
        "object_name": "box",
        "id_prefix": "ep_",
        "id_width": 2,
        "next_index": 3,
        "lock_sha256": lock_doc["lock_sha256"],
        "video_index": {v1_sha: "ep_01", v2_sha: "ep_02"},
        "reserved_ids": {"ep_01": v1_sha, "ep_02": v2_sha},
    }))
    rel0 = root / "releases" / "r0000"
    rel0.mkdir(parents=True)
    (rel0 / "dataset.json").write_text(json.dumps({
        "schema": cw.RELEASE_SCHEMA,
        "release_id": "r0000",
        "parent_release_id": None,
        "batch_id": "b0000",
        "cluster_id": "test_cluster",
        "task_group": "tg",
        "family": "box",
        "lock_sha256": lock_doc["lock_sha256"],
        "episode_count": 2,
        "episodes": {
            "ep_01": {"episode_id": "ep_01", "origin": "adopted_baseline", "source_video": str(v1), "source_video_sha256": v1_sha},
            "ep_02": {"episode_id": "ep_02", "origin": "sharded_warmstart", "source_video": str(v2), "source_video_sha256": v2_sha, "clip_json": str(clip2)},
        },
    }))
    (root / "CURRENT").write_text("r0000\n")

    ws = cw.ClusterWorkspace.open(root)
    req = cw.BatchRequest(batch_id="b0001_up", explicit_inputs={"ep_01": v1, "ep_02": v2})
    # Default plan skips both published episodes:
    p_def = ws.plan_batch(req, ts, allow_upgrade=False)
    assert p_def["new_episodes"] == []
    assert sorted(p_def["already_published"]) == ["ep_01", "ep_02"]
    # Upgrade plan includes non-baseline ep_02 ONLY, still protecting adopted_baseline ep_01:
    p_up = ws.plan_batch(req, ts, allow_upgrade=True)
    assert p_up["new_episodes"] == ["ep_02"]
    assert p_up["already_published"] == ["ep_01"]
    assert p_up["items"][0]["is_upgrade"] is True

    new_row_ep2_no_ev = {"episode_id": "ep_02", "origin": "sharded_warmstart", "source_video": str(v2), "source_video_sha256": v2_sha, "clip_json": str(clip2)}
    new_row_ep2 = {**new_row_ep2_no_ev, "eval_evidence": {"val_s1_stats": {"sr": 0.9, "stable_sr": 0.75}, "heldout_stats": {"sr": 0.85, "stable_sr": 0.70}}}
    with pytest.raises(ValueError, match="Refusing to overwrite existing published episode"):
        ws.publish_release("r0001", expected_parent="r0000", batch_id="b0001_up", new_episodes={"ep_02": new_row_ep2}, allow_upgrade=False)
    with pytest.raises(ValueError, match="immutable adopted_baseline"):
        ws.publish_release("r0001", expected_parent="r0000", batch_id="b0001_up", new_episodes={"ep_01": {"episode_id": "ep_01", "source_video": str(v1)}}, allow_upgrade=True)
    with pytest.raises(ValueError, match="metrics-free upgrade"):
        ws.publish_release("r0001", expected_parent="r0000", batch_id="b0001_up", new_episodes={"ep_02": new_row_ep2_no_ev}, allow_upgrade=True)
    rel1 = ws.publish_release("r0001", expected_parent="r0000", batch_id="b0001_up", new_episodes={"ep_02": new_row_ep2}, allow_upgrade=True)
    assert rel1["added_episodes"] == []
    assert rel1["upgraded_episodes"] == ["ep_02"]
    assert rel1["episode_count"] == 2


def test_alloc_free_port_and_gait_rank_key_defensive():
    import socket

    import expand_cluster as ec

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.bind(("127.0.0.1", 0))
        bound_port = int(holder.getsockname()[1])
        used: set[int] = set()
        p0 = ec._alloc_free_port(0, used)
        assert p0 > 0
        p1 = ec._alloc_free_port(bound_port, used)
        assert p1 != bound_port and p1 > 0 and p1 != p0
        p2 = ec._alloc_free_port(p1, used)
        assert p2 != p1 and p2 != bound_port and p2 > 0
        assert len(used) == 3

    # None and NaN values must never raise TypeError or outrank finite stats
    assert ec._gait_rank_key({"stance_foot_tilt_p95_deg": None, "sole_slip_ms": None}) == (0.0, 0.0, -90.0, -10.0)
    assert ec._gait_rank_key({"stable_sr": 0.01}) > ec._gait_rank_key({"stable_sr": float("nan")})


def test_latest_delivery_rejects_unaccepted_render_manifest(tmp_path):
    import step0_package_human_task as s0

    bad = tmp_path / "manifest.json"
    bad.write_text(json.dumps({"visual_acceptance": False}))
    with pytest.raises(ValueError, match="visual_acceptance=false"):
        s0.latest_delivery(bad)
    assert s0.latest_delivery(bad, allow_unaccepted=True) == bad
    good = tmp_path / "delivery.json"
    good.write_text(json.dumps({"schema": "delivery/v1"}))
    assert s0.latest_delivery(good) == good
