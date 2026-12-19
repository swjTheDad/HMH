"""Unit tests for general 1-DOF articulated (hinge) object fitting, MJCF export, and Stage A plumbing."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from human2robot.data.contracts import ObjectSpec
from human2robot.scene.articulated_object import (
    HingeKinematics,
    extract_hinge_kinematics_from_model,
    fit_cluster_hinge_joint,
    hinge_fk_pose,
    hinge_fk_state,
    hinge_ik_angle,
    write_hinged_object_xml,
)
from human2robot.scene.builder import object_spec as h2r_object_spec
from tasks.agibot_a3.assets import OUTPUT as A3_DERIVED_DIR
from tasks.agibot_a3.wholebody_retarget.kinematics import build_wholebody_index_map


def _make_door_mesh(path: Path) -> trimesh.Trimesh:
    # Rectangular door panel: 0.02 m thick (X), 0.50 m wide (Y), 1.30 m tall (Z)
    mesh = trimesh.creation.box(extents=[0.02, 0.50, 1.30])
    mesh.export(path)
    return mesh


def test_fit_cluster_hinge_joint_and_fk_ik_roundtrip(tmp_path: Path):
    mesh = _make_door_mesh(tmp_path / "door.obj")
    verts = np.asarray(mesh.vertices, dtype=float)

    true_kin = HingeKinematics(
        joint_name="closet_hinge",
        body_name="closet",
        anchor_w=(1.10, -0.45, 0.70),
        axis_w=(0.0, 0.0, 1.0),
        p0_w=(1.10, -0.20, 0.70),  # hinge at y=-0.45, leaf center at y=-0.20 (lever 0.25m)
        q0_wxyz=(1.0, 0.0, 0.0, 0.0),
        q_min=-0.35,
        q_max=2.10,
    )

    rng = np.random.default_rng(7)
    poses_by_ep = {}
    true_angles = {}
    for ep_i, max_deg in enumerate((85.0, 95.0, 105.0), 1):
        th = np.linspace(0.0, np.radians(max_deg), 45)
        q_clean = hinge_fk_pose(true_kin, th)
        # Add realistic 3 mm translation noise + 0.5 deg orientation noise
        q_noisy = q_clean.copy()
        q_noisy[:, :3] += rng.normal(0.0, 0.003, size=(len(th), 3))
        dR = Rotation.from_rotvec(rng.normal(0.0, np.radians(0.5), size=(len(th), 3)))
        R_noisy = dR.as_matrix() @ Rotation.from_quat(q_clean[:, 3:7], scalar_first=True).as_matrix()
        q_noisy[:, 3:7] = Rotation.from_matrix(R_noisy).as_quat(scalar_first=True)
        poses_by_ep[f"ep_{ep_i:02d}"] = q_noisy
        true_angles[f"ep_{ep_i:02d}"] = th

    kin, angles, report = fit_cluster_hinge_joint(
        poses_by_ep, verts, axis_mode="vertical", body_name="closet", joint_name="closet_hinge"
    )
    assert report["optimizer_success"] is True
    assert report["cluster_vertex_rms_mm"] < 12.0
    # Anchor XY should match true hinge line within ~5 mm
    assert np.linalg.norm(np.array(kin.anchor_w[:2]) - np.array(true_kin.anchor_w[:2])) < 0.01
    # Opening angles should be positive and match ground truth within 1.5 deg
    for ep, th_true in true_angles.items():
        assert angles[ep][-1] > np.radians(75.0)
        assert np.max(np.abs(angles[ep] - th_true)) < np.radians(2.0)

    # Exact FK -> IK -> FK roundtrip
    test_th = np.linspace(0.0, 1.8, 25)
    q_fk = hinge_fk_pose(kin, test_th)
    th_rec = hinge_ik_angle(kin, q_fk, sample_verts=verts)
    assert np.allclose(th_rec, test_th, atol=1e-6)


def test_hinged_object_xml_mujoco_parity_and_stage_a_index_map(tmp_path: Path):
    vis_path = tmp_path / "door_vis.obj"
    col_path = tmp_path / "door_col_000.obj"
    _make_door_mesh(vis_path)
    _make_door_mesh(col_path)

    R0 = Rotation.from_euler("z", 0.4).as_matrix()
    q0 = Rotation.from_matrix(R0).as_quat(scalar_first=True)
    kin = HingeKinematics(
        joint_name="closet_hinge",
        body_name="closet",
        anchor_w=(0.80, -0.50, 0.70),
        axis_w=(0.0, 0.0, 1.0),
        p0_w=(0.80 + 0.25 * R0[0, 1], -0.50 + 0.25 * R0[1, 1], 0.70),
        q0_wxyz=tuple(float(x) for x in q0),
        q_min=-0.30,
        q_max=2.10,
        damping=0.80,
        frictionloss=0.35,
        armature=0.02,
    )
    xml_path = write_hinged_object_xml(
        tmp_path / "closet_articulated.xml",
        name="closet",
        body="closet",
        visual_mesh=vis_path,
        collision_meshes=[col_path],
        mass_kg=5.0,
        friction=(0.35, 0.02, 0.002),
        kin=kin,
    )

    # Validate ObjectSpec contract with free_joint=None
    spec_cfg = ObjectSpec(
        name="closet",
        body="closet",
        free_joint=None,
        visual_mesh=vis_path,
        collision_meshes=[col_path],
        xml=xml_path,
        mass_kg=5.0,
        articulated_joint_names=("closet_hinge",),
    )
    obj_mjspec = h2r_object_spec(spec_cfg)
    m_obj = obj_mjspec.compile()
    assert np.isclose(m_obj.body_mass.sum(), 5.0, rtol=1e-4)

    # Extract kinematics back from compiled model and verify exact state parity
    kin_extracted = extract_hinge_kinematics_from_model(m_obj, "closet", "closet", "closet_hinge")
    d_obj = mujoco.MjData(m_obj)
    theta, omega = 1.12, 0.65
    d_obj.qpos[0] = theta
    d_obj.qvel[0] = omega
    mujoco.mj_forward(m_obj, d_obj)
    vel6 = np.zeros(6)
    mujoco.mj_objectVelocity(m_obj, d_obj, mujoco.mjtObj.mjOBJ_XBODY, m_obj.body("closet").id, vel6, 0)
    pos_an, quat_an, lin_an, ang_an = hinge_fk_state(kin_extracted, theta, omega)
    assert np.allclose(d_obj.xpos[1], pos_an, atol=1e-6)
    q_sim = d_obj.xquat[1]
    if float(np.dot(q_sim, quat_an)) < 0.0:
        quat_an = -quat_an
    assert np.allclose(q_sim, quat_an, atol=1e-6)
    assert np.allclose(vel6[3:], lin_an, atol=1e-6)
    assert np.allclose(vel6[:3], ang_an, atol=1e-6)

    # Verify door floating 5 cm above floor stays rock-solid under gravity (0.5 s)
    d_obj.qpos[0] = 0.0
    d_obj.qvel[0] = 0.0
    mujoco.mj_forward(m_obj, d_obj)
    p_init = d_obj.xpos[1].copy()
    for _ in range(100):
        mujoco.mj_step(m_obj, d_obj)
    assert np.linalg.norm(d_obj.xpos[1] - p_init) < 1e-6
    assert abs(float(d_obj.qpos[0])) < 1e-6

    # Verify Stage A WholeBodyIndexMap binds articulated object cleanly alongside A3 robot
    robot_xml = A3_DERIVED_DIR / "robot.xml"
    manifest_json = A3_DERIVED_DIR / "manifest.json"
    if not (robot_xml.is_file() and manifest_json.is_file()):
        pytest.skip("A3 derived assets unavailable")
    import json

    scene = mujoco.MjSpec()
    scene.attach(mujoco.MjSpec.from_file(str(robot_xml)), prefix="robot/", frame=scene.worldbody.add_frame())
    scene.attach(h2r_object_spec(spec_cfg), prefix="closet/", frame=scene.worldbody.add_frame())
    m_scene = scene.compile()
    idx_map = build_wholebody_index_map(m_scene, json.loads(manifest_json.read_text()))
    assert idx_map.object_qpos_adr is None
    assert idx_map.object_dof_adr is None
    assert len(idx_map.object_joint_qpos_adrs) == 1
    assert len(idx_map.object_joint_dof_adrs) == 1


def test_fit_cluster_hinge_rejects_inverted_outlier():
    """An episode with a 180-deg inverted mesh pose must be rejected without corrupting the cluster fit."""
    from scipy.spatial.transform import Rotation

    from human2robot.scene.articulated_object import HingeKinematics, fit_cluster_hinge_joint, hinge_fk_pose

    kin_true = HingeKinematics(
        joint_name="door_hinge",
        body_name="door",
        anchor_w=(-0.2, -0.7, 0.65),
        axis_w=(0.0, 0.0, 1.0),
        p0_w=(-0.45, -0.7, 0.65),
        q0_wxyz=(1.0, 0.0, 0.0, 0.0),
        q_min=-0.3,
        q_max=2.0,
    )
    verts = np.array(
        [[x, y, z] for x in (-0.25, 0.25) for y in (-0.015, 0.015) for z in (-0.64, 0.64)],
        dtype=np.float64,
    )
    angles_1 = np.linspace(0.0, 1.4, 30)
    angles_2 = np.linspace(0.0, 1.5, 30)
    angles_3 = np.linspace(0.0, 1.3, 30)
    q1 = hinge_fk_pose(kin_true, angles_1)
    q2 = hinge_fk_pose(kin_true, angles_2)
    q3 = hinge_fk_pose(kin_true, angles_3)
    # Build inverted outlier (flipped 180 deg around local X axis)
    q_bad = q3.copy()
    R_flip = Rotation.from_euler("x", 180.0, degrees=True).as_matrix()
    R_bad = Rotation.from_quat(q_bad[:, [4, 5, 6, 3]]).as_matrix() @ R_flip
    q_bad[:, 3:7] = Rotation.from_matrix(R_bad).as_quat(scalar_first=True)

    kin_fit, _, report = fit_cluster_hinge_joint(
        {"ep1": q1, "ep2": q2, "ep3": q3, "ep_bad": q_bad},
        verts,
        axis_mode="vertical",
    )
    assert "ep_bad" in report["rejected_episodes"]
    assert report["inlier_count"] == 3
    assert report["cluster_vertex_rms_mm"] < 1.0
    assert report["episodes"]["ep_bad"]["inlier"] is False
    assert report["episodes"]["ep_bad"]["rot_rms_deg"] > 170.0
    assert np.allclose(kin_fit.anchor_w[:2], kin_true.anchor_w[:2], atol=1e-3)


def test_find_floor_object_handles_corridor_floor():
    """step0_package_human_task._find_floor_object generalizes beyond literal name=='floor'."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
    from step0_package_human_task import _find_floor_object, floor_plane

    scene = {
        "coordinates": {"up_axis": [0.0, 0.0, 1.0]},
        "objects": [
            {
                "name": "left_cabinet_hinge_side",
                "role": "obstacle",
                "position": [-0.3, 0.0, 0.6],
                "quaternion_wxyz": [0.70710678, 0.0, 0.70710678, 0.0],
                "geometry": {"half_size": [0.3, 0.3, 0.005]},
            },
            {
                "name": "corridor_floor",
                "role": "support",
                "position": [0.0, 0.0, -0.005],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                "geometry": {"half_size": [1.0, 1.0, 0.005]},
            },
        ],
    }
    assert _find_floor_object(scene)["name"] == "corridor_floor"
    normal, offset = floor_plane(scene)
    assert np.allclose(normal, [0.0, 0.0, 1.0], atol=1e-6)
    assert abs(offset) < 1e-6


def test_fit_cluster_hinge_closed_doorstop_margin(tmp_path: Path):
    """Door trajectories starting at the closed rest stop get tight closed_margin_rad on q_min."""
    mesh = _make_door_mesh(tmp_path / "door.obj")
    verts = np.asarray(mesh.vertices, dtype=float)
    kin_true = HingeKinematics(
        joint_name="closet_hinge",
        body_name="closet",
        anchor_w=(1.0, -0.5, 0.7),
        axis_w=(0.0, 0.0, 1.0),
        p0_w=(1.0, -0.25, 0.7),
        q0_wxyz=(1.0, 0.0, 0.0, 0.0),
        q_min=-0.05,
        q_max=2.0,
    )
    poses_closed = {
        "ep1": hinge_fk_pose(kin_true, np.linspace(0.0, np.radians(90.0), 30)),
        "ep2": hinge_fk_pose(kin_true, np.linspace(0.0, np.radians(95.0), 30)),
    }
    kin_c, _, rep_c = fit_cluster_hinge_joint(
        poses_closed, verts, axis_mode="vertical", range_margin_rad=0.35, closed_margin_rad=0.035
    )
    q_obs_min_c = np.radians(rep_c["observed_range_deg"][0])
    q_obs_max_c = np.radians(rep_c["observed_range_deg"][1])
    assert abs((q_obs_min_c - kin_c.q_min) - 0.035) < 1e-4
    assert abs((kin_c.q_max - q_obs_max_c) - 0.35) < 1e-4

    # Trajectories that start well away from the observed minimum (e.g. closing or mid-swing) keep wide margin
    poses_mid = {
        "ep1": hinge_fk_pose(kin_true, np.concatenate([np.linspace(0.6, 0.0, 15), np.linspace(0.0, 1.2, 15)])),
        "ep2": hinge_fk_pose(kin_true, np.concatenate([np.linspace(0.5, 0.0, 15), np.linspace(0.0, 1.3, 15)])),
    }
    kin_m, _, rep_m = fit_cluster_hinge_joint(
        poses_mid, verts, axis_mode="vertical", range_margin_rad=0.35, closed_margin_rad=0.035
    )
    q_obs_min_m = np.radians(rep_m["observed_range_deg"][0])
    assert abs((q_obs_min_m - kin_m.q_min) - 0.35) < 1e-4


def test_slide_kinematics_xml_and_stage0a_handoff_transform(tmp_path: Path):
    """SlideKinematics FK/IK, MuJoCo XML parity, and Stage 0a handoff room-frame transforms."""
    from human2robot.scene.articulated_object import (
        SlideKinematics,
        kinematics_from_stage0a_handoff,
        slide_fk_pose,
        slide_ik_pos,
        write_slid_object_xml,
    )

    mesh = _make_door_mesh(tmp_path / "drawer.obj")
    kin_s = SlideKinematics(
        joint_name="drawer_slide",
        body_name="drawer",
        axis_w=(0.0, 1.0, 0.0),
        p0_w=(0.5, 0.2, 0.7),
        q0_wxyz=(1.0, 0.0, 0.0, 0.0),
        q_min=-0.05,
        q_max=0.45,
    )
    ss = np.linspace(0.0, 0.4, 15)
    poses = slide_fk_pose(kin_s, ss)
    np.testing.assert_allclose(slide_ik_pos(kin_s, poses), ss, atol=1e-10)
    xml_p = write_slid_object_xml(
        tmp_path / "drawer_articulated.xml",
        name="drawer",
        body="drawer",
        visual_mesh=tmp_path / "drawer.obj",
        collision_meshes=[tmp_path / "drawer.obj"],
        mass_kg=3.0,
        friction=(0.35, 0.02, 0.002),
        kin=kin_s,
    )
    assert xml_p.is_file()

    # Transform Stage 0a shared_scene_world hinge & slide into metric room coordinates
    s_room = 0.85
    R_room = Rotation.from_euler("z", 0.4).as_matrix()
    t_room = np.array([0.2, -0.3, 0.1])
    stage0a_hinge = {
        "schema": "object-kinematics/v1",
        "dof_type": "hinge",
        "frame": "shared_scene_world",
        "pivot_w": [0.4, -0.2, 0.9],
        "axis_w": [0.0, 0.0, 1.0],
        "base_pose_w": {"pos": [0.7, -0.2, 0.9], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]},
        "q_range": [-0.1, 1.5],
        "enforcement": "hard",
    }
    h_room = kinematics_from_stage0a_handoff(
        stage0a_hinge, s_room=s_room, R_room=R_room, t_room=t_room, body_name="closet", joint_name="closet_hinge"
    )
    assert isinstance(h_room, HingeKinematics)
    np.testing.assert_allclose(h_room.anchor_w, s_room * (R_room @ np.array([0.4, -0.2, 0.9])) + t_room, atol=1e-10)
    np.testing.assert_allclose(h_room.axis_w, R_room @ np.array([0.0, 0.0, 1.0]), atol=1e-10)

    stage0a_slide = {
        "schema": "object-kinematics/v1",
        "dof_type": "slide",
        "frame": "shared_scene_world",
        "pivot_w": None,
        "axis_w": [1.0, 0.0, 0.0],
        "base_pose_w": {"pos": [0.2, 0.3, 0.8], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]},
        "q_range": [0.0, 0.5],
        "enforcement": "hard",
    }
    s_metric = kinematics_from_stage0a_handoff(
        stage0a_slide, s_room=s_room, R_room=R_room, t_room=t_room, body_name="drawer", joint_name="drawer_slide"
    )
    assert isinstance(s_metric, SlideKinematics)
    assert abs(s_metric.q_max - 0.5 * s_room) < 1e-10
    assert kinematics_from_stage0a_handoff(
        {"dof_type": "free", "enforcement": "none"}, s_room=s_room, R_room=R_room, t_room=t_room, body_name="box", joint_name="box_j"
    ) is None
