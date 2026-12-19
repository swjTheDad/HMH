"""Unit tests for Stage B (SuperMimic-ObjWM) 1-DOF articulated hinge support and WM manifold parity."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation

from supermimic.representations import ObjectGenCoordRepresentation
from supermimic.tasks.a3.assets import (
    ObjectAsset,
    extract_hinge_kinematics_tensors,
    hinge_angle_from_quat_torch,
    hinge_fk_torch,
    object_spec,
)


def _write_test_hinged_door(tmp_path: Path):
    mesh = trimesh.creation.box(extents=[0.02, 0.48, 1.28])
    vis_p = tmp_path / "door_vis.obj"
    col_p = tmp_path / "door_col.obj"
    mesh.export(vis_p)
    mesh.export(col_p)

    R0 = Rotation.from_euler("z", 0.25).as_matrix()
    q0 = Rotation.from_matrix(R0).as_quat(scalar_first=True)
    a_room = np.array([0.85, -0.50, 0.70])
    p0 = a_room + R0 @ np.array([0.0, 0.24, 0.0])
    u_room = np.array([0.0, 0.0, 1.0])
    a_mesh = R0.T @ (a_room - p0)
    u_mesh = R0.T @ u_room

    root = ET.Element("mujoco", model="closet")
    ET.SubElement(root, "compiler", angle="radian")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "mesh", name="closet_visual_mesh", file=str(vis_p), maxhullvert="128")
    ET.SubElement(asset, "mesh", name="closet_hull_000", file=str(col_p), maxhullvert="64")
    wb = ET.SubElement(root, "worldbody")
    body = ET.SubElement(wb, "body", name="closet", pos=" ".join(map(str, p0)), quat=" ".join(map(str, q0)))
    ET.SubElement(
        body,
        "joint",
        name="closet_hinge",
        type="hinge",
        pos=" ".join(map(str, a_mesh)),
        axis=" ".join(map(str, u_mesh)),
        limited="true",
        range="-0.3 2.1",
        damping="0.8",
        frictionloss="0.35",
        armature="0.02",
    )
    ET.SubElement(body, "inertial", pos="0 0 0", quat="1 0 0 0", mass="5.0", diaginertia="0.78 0.68 0.10")
    ET.SubElement(body, "geom", name="closet_visual", type="mesh", mesh="closet_visual_mesh", contype="0", conaffinity="0", group="2")
    ET.SubElement(body, "geom", name="closet_collision_000", type="mesh", mesh="closet_hull_000", contype="1", conaffinity="3", condim="4", group="3")
    xml_p = tmp_path / "closet.xml"
    xml_p.write_text(ET.tostring(root, encoding="unicode") + "\n")
    return vis_p, col_p, xml_p


def test_hinge_fk_torch_exact_mujoco_parity_and_gradients(tmp_path: Path):
    vis_p, col_p, xml_p = _write_test_hinged_door(tmp_path)
    asset = ObjectAsset(
        name="closet",
        body="closet",
        free_joint=None,
        visual_mesh=str(vis_p),
        collision_meshes=(str(col_p),),
        mass_kg=5.0,
        friction=(0.35, 0.02, 0.002),
        xml=str(xml_p),
        articulated_joint_names=("closet_hinge",),
    )
    spec = object_spec(asset)
    m = spec.compile()
    hk = extract_hinge_kinematics_tensors(m, "closet", "closet", "closet_hinge", device="cpu")

    d = mujoco.MjData(m)
    thetas = [0.0, 0.42, 1.35, 1.95]
    omegas = [0.0, 0.55, -0.80, 0.12]
    for th_v, om_v in zip(thetas, omegas, strict=True):
        d.qpos[0] = th_v
        d.qvel[0] = om_v
        mujoco.mj_forward(m, d)
        vel6 = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, m.body("closet").id, vel6, 0)

        th_t = torch.tensor([[th_v]], dtype=torch.float32, requires_grad=True)
        om_t = torch.tensor([[om_v]], dtype=torch.float32, requires_grad=True)
        pos, quat, lin, ang = hinge_fk_torch(
            th_t, om_t, hk["anchor_w"], hk["axis_w"], hk["p0_w"], hk["q0_wxyz"]
        )
        assert torch.allclose(pos[0], torch.tensor(d.xpos[1], dtype=torch.float32), atol=1e-5)
        q_sim = torch.tensor(d.xquat[1], dtype=torch.float32)
        q_pred = quat[0] if torch.dot(quat[0], q_sim) >= 0 else -quat[0]
        assert torch.allclose(q_pred, q_sim, atol=1e-5)
        assert torch.allclose(lin[0], torch.tensor(vel6[3:], dtype=torch.float32), atol=1e-5)
        assert torch.allclose(ang[0], torch.tensor(vel6[:3], dtype=torch.float32), atol=1e-5)

        th_rec = hinge_angle_from_quat_torch(quat, hk["q0_wxyz"], hk["axis_w"], hk["q_min"], hk["q_max"])
        assert torch.allclose(th_rec, th_t, atol=1e-5)

        loss = pos.square().sum() + lin.square().sum()
        loss.backward()
        assert th_t.grad is not None and torch.isfinite(th_t.grad).all()
        assert om_t.grad is not None and torch.isfinite(om_t.grad).all()


def test_wm_hinge_projection_stays_on_manifold_and_preserves_free_rigid(tmp_path: Path):
    vis_p, col_p, xml_p = _write_test_hinged_door(tmp_path)
    asset = ObjectAsset(
        name="closet",
        body="closet",
        free_joint=None,
        visual_mesh=str(vis_p),
        collision_meshes=(str(col_p),),
        mass_kg=5.0,
        xml=str(xml_p),
        articulated_joint_names=("closet_hinge",),
    )
    m = object_spec(asset).compile()
    hk = extract_hinge_kinematics_tensors(m, "closet", "closet", "closet_hinge", device="cpu")

    N, C = 10, 12
    rep = ObjectGenCoordRepresentation(N, C, torch.zeros(N))
    rep.register_buffer("_hinge_anchor_w", hk["anchor_w"], persistent=False)
    rep.register_buffer("_hinge_axis_w", hk["axis_w"], persistent=False)
    rep.register_buffer("_hinge_p0_w", hk["p0_w"], persistent=False)
    rep.register_buffer("_hinge_q0_wxyz", hk["q0_wxyz"], persistent=False)
    rep.register_buffer("_hinge_q_min", hk["q_min"], persistent=False)
    rep.register_buffer("_hinge_q_max", hk["q_max"], persistent=False)
    rep._has_hinge_kinematics = True

    B = 4
    theta0 = torch.tensor([[0.1], [0.5], [1.0], [1.8]])
    omega0 = torch.tensor([[0.4], [-0.3], [0.8], [1.5]])
    p_o, q_o, v_o, w_o = hinge_fk_torch(
        theta0, omega0, hk["anchor_w"], hk["axis_w"], hk["p0_w"], hk["q0_wxyz"]
    )
    robot_full = torch.zeros(B, 13 + 2 * N)
    robot_full[:, 2] = 0.95
    robot_full[:, 3] = 1.0
    contacts = torch.zeros(B, C)
    full = torch.cat([robot_full, p_o, q_o, v_o, w_o, contacts], dim=-1)

    aux = rep.extract_aux_state(full)
    rep_s = rep.represent(full)
    # Feed wild 3D linear & angular accelerations over 32 imagination steps
    torch.manual_seed(0)
    for _ in range(32):
        pred = torch.randn(B, rep.prediction_dim, requires_grad=True)
        aux, rep_s = rep.apply_prediction(aux, rep_s, pred, dt=0.02)
        p_cur, q_cur, v_cur, w_cur = rep.object_world_state(aux, rep_s)
        th_cur = hinge_angle_from_quat_torch(q_cur, hk["q0_wxyz"], hk["axis_w"], hk["q_min"], hk["q_max"])
        assert (th_cur >= hk["q_min"] - 1e-5).all() and (th_cur <= hk["q_max"] + 1e-5).all()
        om_cur = (w_cur * hk["axis_w"]).sum(dim=-1, keepdim=True)
        p_exp, q_exp, v_exp, w_exp = hinge_fk_torch(
            th_cur, om_cur, hk["anchor_w"], hk["axis_w"], hk["p0_w"], hk["q0_wxyz"]
        )
        assert torch.allclose(p_cur, p_exp, atol=1e-5)
        assert torch.allclose(v_cur, v_exp, atol=1e-5)
        assert torch.allclose(w_cur, w_exp, atol=1e-5)
        # Verify differentiable gradient back through object pose to prediction dw
        (p_cur.square().sum() + q_cur.square().sum()).backward(retain_graph=True)
        assert pred.grad is not None and torch.isfinite(pred.grad).all()


def test_xml_content_digest_ignores_per_episode_directory_paths(tmp_path):
    """Identical articulated XMLs pointing to byte-identical meshes in different episode dirs must match."""
    from supermimic.tasks.a3.env_cfg import A3Clip

    ep1 = tmp_path / "ep_01" / "assets"
    ep2 = tmp_path / "ep_02" / "assets"
    ep1.mkdir(parents=True)
    ep2.mkdir(parents=True)
    mesh_bytes = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    m1 = ep1 / "door.obj"
    m2 = ep2 / "door.obj"
    m1.write_bytes(mesh_bytes)
    m2.write_bytes(mesh_bytes)

    xml1 = ep1 / "door_articulated.xml"
    xml2 = ep2 / "door_articulated.xml"
    xml1.write_text(f'<mujoco><asset><mesh name="m" file="{m1}"/></asset><worldbody><body name="d"/></worldbody></mujoco>')
    xml2.write_text(f'<mujoco><asset><mesh name="m" file="{m2}"/></asset><worldbody><body name="d"/></worldbody></mujoco>')
    assert A3Clip._xml_content_digest(xml1) == A3Clip._xml_content_digest(xml2)

    # Mutating either mesh content or XML physics must change the digest
    m2.write_bytes(mesh_bytes + b"v 0 0 1\n")
    assert A3Clip._xml_content_digest(xml1) != A3Clip._xml_content_digest(xml2)


def test_pack_joint_v3_fixed_hinge_zero_preload(tmp_path: Path):
    """Fixed-base articulated clips receive zero gravity/take-up preload_offset in Bridge v5."""
    import json
    import os
    import sys

    import pytest

    repo_root = Path(__file__).resolve().parents[2]
    derived_dir = Path(os.environ.get("A3_DERIVED_DIR", str(Path(os.environ.get("HMH_DATA_ROOT", "data")) / "assets/agibot_a3/derived_v1")))
    robot_xml = derived_dir / "robot.xml"
    manifest_json = derived_dir / "manifest.json"
    if not (robot_xml.is_file() and manifest_json.is_file()):
        pytest.skip("A3 derived assets unavailable")

    vis_p, col_p, xml_p = _write_test_hinged_door(tmp_path)
    asset = ObjectAsset(
        name="closet",
        body="closet",
        free_joint=None,
        visual_mesh=str(vis_p),
        collision_meshes=(str(col_p),),
        mass_kg=5.0,
        friction=(0.35, 0.02, 0.002),
        xml=str(xml_p),
        articulated_joint_names=("closet_hinge",),
    )
    scene = mujoco.MjSpec()
    scene.attach(mujoco.MjSpec.from_file(str(robot_xml)), prefix="robot/", frame=scene.worldbody.add_frame())
    scene.attach(object_spec(asset), prefix="closet/", frame=scene.worldbody.add_frame())
    m = scene.compile()

    sys.path.insert(0, str(repo_root / "pipeline"))
    from pack_joint_v3_clips import compute_universal_wrench_preload

    names = [
        (m.joint(j).name or "").removeprefix("robot/")
        for j in range(m.njnt)
        if (m.joint(j).name or "").startswith("robot/") and m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
    ]
    T, N = 20, len(names)
    obj_geoms = [i for i in range(m.ngeom) if (m.geom(i).name or "").startswith("closet/") and m.geom_contype[i]]
    act_names = [
        (m.actuator(i).name or "").removeprefix("robot/")
        for i in range(m.nu)
        if (m.actuator(i).name or "").startswith("robot/")
    ]
    meta = {
        "act_names": act_names,
        "obj_body": m.body("closet/closet").id,
        "obj_qadr": None,
        "obj_joint_ids": [m.joint("closet/closet_hinge").id],
        "obj_joint_vadrs": [int(m.joint("closet/closet_hinge").dofadr[0])],
        "obj_geoms": obj_geoms,
    }
    motion = {
        "fps": np.array([50.0], dtype=np.float32),
        "joint_names": np.array(names),
        "joint_pos": np.zeros((T, N), dtype=np.float32),
        "object_lin_vel_w": np.zeros((T, 3), dtype=np.float32),
        "object_joint_vel": np.zeros((T, 1), dtype=np.float32),
        "contact_phase": np.ones((T, 2), dtype=np.int32),
    }
    preload = compute_universal_wrench_preload(m, meta, motion)
    assert preload.shape == (T, N)
    assert float(np.max(np.abs(preload))) == 0.0


def test_return_sampler_multiclip_isolated_bins_and_per_clip_bootstrap():
    """ReturnSampler keeps adjacent clip bins disjoint and bootstraps clip_end from per-clip V mean."""
    from supermimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg

    cfg = ReturnSamplerCfg(horizon=4, gamma=0.95, tail_share=0.06)
    seg_ends = torch.tensor([100, 200, 300], dtype=torch.long)
    sampler = ReturnSampler(
        cfg=cfg,
        bin_count=30,
        frame_count=300,
        num_envs=3,
        max_step_reward=0.2,
        device=torch.device("cpu"),
        seg_ends=seg_ends,
    )
    # 1. Verify disjoint bin ownership across all clips
    seen = set()
    for b_c in sampler._clip_bins:
        vals = set(b_c.tolist())
        assert len(vals) > 0
        assert seen.isdisjoint(vals), f"Shared boundary bins across clips: {seen & vals}"
        seen |= vals

    # 2. Give clip 0 low value (1.0) and clips 1-2 high value (10.0), then trigger clip_end on clip 0
    sampler.value[sampler._clip_bins[0]] = 1.0
    sampler.value[sampler._clip_bins[1]] = 10.0
    sampler.value[sampler._clip_bins[2]] = 10.0
    frames = torch.tensor([[99, 99, 99, 99], [199, 199, 199, 199], [299, 299, 299, 299]], dtype=torch.long)
    rewards = torch.zeros((3, 4))
    terminated = torch.zeros((3, 4), dtype=torch.bool)
    clip_end = torch.ones((3, 4), dtype=torch.bool)
    timed_out = torch.zeros((3, 4), dtype=torch.bool)
    sampler._frames[:] = frames
    sampler._rewards[:] = rewards
    sampler._terminated[:] = terminated
    sampler._clip_end[:] = clip_end
    sampler._timed_out[:] = timed_out
    rets = sampler._returns()
    # Clip 0 MUST bootstrap from its own mean (1.0 * gamma = 0.95), NOT global mean (7.0 * 0.95)!
    assert abs(float(rets[0, 0]) - 0.95) < 1e-5
    assert abs(float(rets[1, 0]) - 9.5) < 1e-5
