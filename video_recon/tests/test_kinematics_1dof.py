"""Unit tests for general single-rigid-body 1-DoF kinematics, tracking, wrench mechanics, and topology."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from obj_retarget.asset_fit import opening, outline
from obj_retarget.kinematics import RigidKinematics, fit_batch_kinematics
from obj_retarget.object_refinement.solver import solve_step, timeline
from obj_retarget.video_task.dynamics import deficit


def _make_hinge_kin() -> RigidKinematics:
    R0 = Rotation.from_euler("z", 0.35).as_matrix()
    xyzw = Rotation.from_matrix(R0).as_quat()
    q0 = (float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2]))
    return RigidKinematics(
        dof_type="hinge",
        frame="shared_scene_world",
        pivot_w=(0.25, -0.40, 1.10),
        axis_w=(0.0, 0.0, 1.0),
        base_pos_w=(0.55, -0.40, 1.10),
        base_quat_wxyz=q0,
        q_range=(-0.2, 1.8),
        enforcement="hard",
        source="batch_auto",
    )


def _make_slide_kin() -> RigidKinematics:
    R0 = Rotation.from_euler("xyz", [0.05, -0.02, 0.6]).as_matrix()
    xyzw = Rotation.from_matrix(R0).as_quat()
    q0 = (float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2]))
    return RigidKinematics(
        dof_type="slide",
        frame="shared_scene_world",
        pivot_w=None,
        axis_w=(0.6, 0.8, 0.0),
        base_pos_w=(0.1, 0.2, 0.8),
        base_quat_wxyz=q0,
        q_range=(-0.1, 0.7),
        enforcement="hard",
        source="batch_auto",
    )


def test_hinge_and_slide_fk_ik_and_registration_roundtrip():
    reg = {
        "source_to_task_scale": 1.75,
        "source_to_task_rigid": np.vstack(
            [
                np.column_stack([Rotation.from_euler("xyz", [0.2, -0.4, 1.1]).as_matrix(), [0.3, -0.7, 0.5]]),
                [0, 0, 0, 1],
            ]
        ).tolist(),
    }
    for kin in (_make_hinge_kin(), _make_slide_kin()):
        qs = np.linspace(0.0, 0.6, 25)
        poses = kin.poses_from_q(qs)
        q_rec = kin.q_from_poses(poses, unwrap=True, clamp=False)
        np.testing.assert_allclose(q_rec, qs, atol=1e-10)

        kin_src = kin.to_source_world(reg)
        kin_back = kin_src.to_shared_world(reg)
        assert kin_back.dof_type == kin.dof_type
        np.testing.assert_allclose(kin_back.axis, kin.axis, atol=1e-10)
        np.testing.assert_allclose(kin_back.base_pos, kin.base_pos, atol=1e-10)
        np.testing.assert_allclose(kin_back.base_rotmat, kin.base_rotmat, atol=1e-10)
        if kin.dof_type == "hinge":
            np.testing.assert_allclose(kin_back.pivot, kin.pivot, atol=1e-10)

        # Verify exact similarity equivariance of FK poses
        s = reg["source_to_task_scale"]
        T_reg = np.asarray(reg["source_to_task_rigid"])
        q_src = qs if kin.dof_type == "hinge" else qs / s
        poses_src = kin_src.poses_from_q(q_src)
        p_sh_from_src = s * np.einsum("ij,nj->ni", T_reg[:3, :3], poses_src[:, :3, 3]) + T_reg[:3, 3]
        R_sh_from_src = np.einsum("ij,njk->nik", T_reg[:3, :3], poses_src[:, :3, :3])
        np.testing.assert_allclose(p_sh_from_src, poses[:, :3, 3], atol=1e-10)
        np.testing.assert_allclose(R_sh_from_src, poses[:, :3, :3], atol=1e-10)


def test_fit_batch_kinematics_distinguishes_hinge_slide_and_free_with_outliers():
    rng = np.random.default_rng(7)
    extent = 0.6

    # 1. Hinge batch with 20% 180-deg flipped outlier videos
    kin_h = _make_hinge_kin()
    hinge_poses = {}
    for i in range(10):
        qs = np.linspace(0.0, 0.9 + 0.08 * i, 40)
        P = kin_h.poses_from_q(qs)
        if i >= 8:  # 180-deg upside-down flip + drift outlier
            flip = Rotation.from_euler("x", np.pi).as_matrix()
            P[:, :3, :3] = P[:, :3, :3] @ flip
            P[:, :3, 3] += rng.normal(0.0, 0.08, size=(40, 3))
        else:
            P[:, :3, 3] += rng.normal(0.0, 0.002, size=(40, 3))
        hinge_poses[f"v{i:02d}"] = P
    fit_h = fit_batch_kinematics(hinge_poses, extent, up_world=np.array([0.0, 0.0, 1.0]))
    assert fit_h.dof_type == "hinge"
    assert fit_h.is_constrained
    assert abs(float(fit_h.axis @ np.array([0.0, 0.0, 1.0]))) > 0.999
    assert len(fit_h.fit_report["hinge_fit"]["inliers"]) >= 8
    assert "v08" in fit_h.fit_report["hinge_fit"]["outliers"]

    # 2. Slide batch
    kin_s = _make_slide_kin()
    slide_poses = {}
    for i in range(6):
        qs = np.linspace(0.0, 0.35 + 0.03 * i, 35)
        P = kin_s.poses_from_q(qs)
        P[:, :3, 3] += rng.normal(0.0, 0.001, size=(35, 3))
        slide_poses[f"s{i:02d}"] = P
    fit_s = fit_batch_kinematics(slide_poses, extent, up_world=np.array([0.0, 0.0, 1.0]))
    assert fit_s.dof_type == "slide"
    assert fit_s.is_constrained
    assert abs(float(fit_s.axis @ kin_s.axis)) > 0.995

    # 3. Free 6-DoF batch (carried/tilted/translated in 3D)
    free_poses = {}
    for i in range(6):
        t = np.linspace(0.0, 1.0, 35)
        P = np.broadcast_to(np.eye(4), (35, 4, 4)).copy()
        eul = np.column_stack([0.6 * np.sin(3 * t + i), 0.5 * np.cos(2 * t - i), 1.2 * t])
        P[:, :3, :3] = Rotation.from_euler("xyz", eul).as_matrix()
        P[:, :3, 3] = np.column_stack([0.5 * t, 0.4 * np.sin(4 * t + i), 0.3 * np.cos(3 * t)])
        free_poses[f"f{i:02d}"] = P
    fit_f = fit_batch_kinematics(free_poses, extent, up_world=np.array([0.0, 0.0, 1.0]))
    assert fit_f.dof_type == "free"
    assert not fit_f.is_constrained


def test_solve_step_1dof_hinge_tracks_exact_manifold():
    kin = _make_hinge_kin()
    n = 12
    q_true = np.linspace(0.1, 0.75, n)
    world_true = kin.poses_from_q(q_true)
    # Perturb initial angle by +0.12 rad
    world_init = kin.poses_from_q(q_true + 0.12)
    # Camera looking at the door from +y / +x
    cam = np.eye(4)
    cam[:3, 3] = [0.6, -2.2, 1.1]
    R_cam = Rotation.from_euler("x", -np.pi / 2).as_matrix()
    cam[:3, :3] = R_cam
    cameras = np.broadcast_to(cam[None], (n, 4, 4)).copy()
    inv = np.linalg.inv(cameras)
    K = np.broadcast_to(np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])[None], (n, 3, 3)).copy()

    local_pts = np.array([[0.25, 0.0, 0.2], [0.25, 0.0, -0.2], [-0.25, 0.0, 0.2], [-0.25, 0.0, -0.2]])
    frames, locs, pixs = [], [], []
    cam_true = inv @ world_true
    for f in range(n):
        for lp in local_pts:
            p_c = cam_true[f, :3, :3] @ lp + cam_true[f, :3, 3]
            uv = K[f] @ p_c
            frames.append(f)
            locs.append(lp)
            pixs.append(uv[:2] / uv[2])
    corr = dict(
        frame=np.asarray(frames, int),
        local=np.asarray(locs, float),
        pixels=np.asarray(pixs, float),
        weight=np.ones(len(frames), float),
        K=K,
    )
    mapping, second, third = timeline(n, [])
    solved, report = solve_step(
        world_init, cameras, corr, 0.6, 30.0, mapping, second, third,
        options=dict(inner_evaluations=60, prior=1e-4, acceleration=0.0, jerk=0.0, rotation_step_deg=30.0),
        kinematics=kin,
    )
    assert report["variables"] == n  # 1 scalar per frame, NOT 6*n!
    assert report["dof_type"] == "hinge"
    q_solved = kin.q_from_poses(solved, unwrap=True, clamp=False)
    np.testing.assert_allclose(q_solved, q_true, atol=5e-3)
    # Exact 1-DoF manifold check
    np.testing.assert_allclose(solved, kin.poses_from_q(q_solved), atol=1e-12)


def test_reaction_wrench_basis_and_dynamics_deficit():
    kin = _make_hinge_kin()
    centre = np.array([0.0, 0.0, 0.0])
    length = 0.6
    S = kin.spatial_twist_obj(centre, length)
    R_perp = kin.reaction_wrench_basis(centre, length)
    assert R_perp.shape == (5, 6)
    np.testing.assert_allclose(R_perp @ S, np.zeros(5), atol=1e-13)
    np.testing.assert_allclose(R_perp @ R_perp.T, np.eye(5), atol=1e-13)

    # Vertical hinge static gravity is strictly along hinge axis -> ZERO generalized torque!
    gravity_wrench = np.array([0.0, 0.0, -9.81, 0.0, 0.0, 0.0])
    # Without reaction basis, 0 hand contacts has full gravity deficit (9.81)
    d_free = deficit(np.zeros((0, 3)), np.zeros((0, 3)), [], gravity_wrench, 0.6, {}, length)
    assert d_free == pytest.approx(9.81, rel=1e-5)
    # With hinge reaction basis, bearings carry vertical gravity -> 0 deficit even with 0 hand contacts!
    d_hinge = deficit(np.zeros((0, 3)), np.zeros((0, 3)), [], gravity_wrench, 0.6, {}, length, reaction_basis=R_perp)
    assert d_hinge < 1e-6

    # Pure torque along hinge axis CANNOT be absorbed by ideal hinge bearings -> nonzero deficit without hand!
    u_obj = kin.base_rotmat.T @ kin.axis
    torque_wrench = np.r_[np.zeros(3), 5.0 * u_obj]
    d_torque = deficit(np.zeros((0, 3)), np.zeros((0, 3)), [], torque_wrench, 0.6, {}, length, reaction_basis=R_perp)
    assert d_torque > 1.0


def test_torch_1dof_fk_differentiable():
    import torch

    kin = _make_hinge_kin()
    q = torch.tensor([0.1, 0.4, 0.8], dtype=torch.float32, requires_grad=True)
    w2c = torch.eye(4, dtype=torch.float32).unsqueeze(0).expand(3, 4, 4)
    R, t = kin.poses_from_q_torch(q, w2c)
    loss = t.square().sum() + R.square().sum()
    loss.backward()
    assert q.grad is not None and float(q.grad.abs().sum()) > 1e-4
    poses_np = kin.poses_from_q(q.detach().numpy())
    np.testing.assert_allclose(R.detach().numpy(), poses_np[:, :3, :3], atol=1e-5)
    np.testing.assert_allclose(t.detach().numpy(), poses_np[:, :3, 3], atol=1e-5)


def test_bridged_opening_detector_and_through_mode_validation():
    H, W = 128, 128
    # Rendered solid rectangle covering [30:90, 30:90], mask has an enclosed hollow window [50:70, 50:70]
    rendered = np.zeros((H, W), dtype=bool)
    rendered[30:90, 30:90] = True
    mask = rendered.copy()
    mask[50:70, 50:70] = False
    people = np.zeros((H, W), dtype=bool)
    res, hmask = outline.bridged_opening(rendered, mask, people)
    assert res["count"] == 1
    assert res["total_px"] == 400
    assert int(hmask.sum()) == 400

    # Exterior edge overhang (NOT enclosed) should NOT trigger bridged_opening
    mask_ext = rendered.copy()
    mask_ext[30:90, 80:90] = False  # strip along right outer edge
    res_ext, _ = outline.bridged_opening(rendered, mask_ext, people)
    assert res_ext["count"] == 0

    # Thin sliver tucked along outer edge (mask touches top, bottom, left, NOT right) -> must NOT trigger
    mask_sliver = rendered.copy()
    mask_sliver[40:80, 86:90] = False  # notch along right outer boundary
    res_sliver, _ = outline.bridged_opening(rendered, mask_sliver, people)
    assert res_sliver["count"] == 0

    # Through-opening cutter validation & geometry check
    frame = dict(
        name="F1",
        normal=np.array([0.0, 0.0, 1.0]),
        u=np.array([1.0, 0.0, 0.0]),
        v=np.array([0.0, 1.0, 0.0]),
        origin=np.array([0.0, 0.0, 0.5]),
        lo=np.array([-0.5, -0.5]),
        hi=np.array([0.5, 0.5]),
    )
    req = dict(
        name="handle_arch",
        face="F1",
        mode="through",
        centre=[0.5, 0.5],
        size=[0.3, 0.3],
        evidence=dict(why="through handle arch visible in video", frames=[__file__]),
    )
    opening.validate(req, frame, opening.SETTINGS)
    pieces, geom = opening.cutters(frame, req, 1.0, opening.SETTINGS)
    assert geom["mode"] == "through"
    assert len(pieces) == 1
    empty, solid = opening.probes(frame, geom, opening.SETTINGS)
    assert set(empty) == {"entrance", "middle", "exit"}
    assert len(solid) == 4


def test_through_opening_blender_carve_genus_plus_one(tmp_path):
    """End-to-end Blender exact boolean through-opening produces watertight genus+1 tunnel with solid bridge rim."""
    import json
    import shutil
    import trimesh
    from obj_retarget.object_refinement.storage import sha

    if not shutil.which("blender"):
        pytest.skip("blender unavailable")
    asset = tmp_path / "asset_v001"
    obj = asset / "object"
    obj.mkdir(parents=True)
    mesh = trimesh.creation.box(extents=[0.6, 0.4, 0.2]).subdivide().subdivide()
    mesh_p = obj / "mesh_centered.obj"
    mesh.export(mesh_p)
    np.savez_compressed(obj / "asset.npz", vertices=mesh.vertices, faces=mesh.faces, mesh_center=np.zeros(3))
    np.save(obj / "face_ids.npy", np.zeros(len(mesh.faces), dtype=np.int16))
    np.save(obj / "face_colors.npy", np.full((len(mesh.faces), 3), 200, dtype=np.uint8))
    (obj / "materials.json").write_text(json.dumps(dict(
        schema="object-diagnostic-materials/v1", mesh_sha256=sha(mesh_p),
        face_ids="face_ids.npy", face_colors="face_colors.npy",
        palette=[[0.6, 0.6, 0.6]], labels=["body"],
    )))
    (obj / "asset.json").write_text(json.dumps(dict(
        mesh_sha256=sha(mesh_p), shared_scale=True,
        source_scale={"v1": 1.0}, person_scale={"v1": 1.0},
    )))
    faces_out = opening.faces_board(asset, tmp_path / "faces", metre=1.0)
    faces_doc = json.loads((tmp_path / "faces" / "faces.json").read_text())
    # Pick the largest face (+z / -z broad face of the 0.6 x 0.4 x 0.2 slab)
    broad = max(faces_doc["faces"], key=lambda fn: faces_doc["faces"][fn]["extent_mesh_units"][0] * faces_doc["faces"][fn]["extent_mesh_units"][1])
    ev = tmp_path / "ev.jpg"
    ev.write_bytes(b"fake-jpg")
    req_p = tmp_path / "through_req.json"
    req_p.write_text(json.dumps(dict(
        schema="asset-opening-request/v1",
        asset_mesh_sha256=sha(mesh_p),
        name="handle_tunnel",
        face=broad,
        mode="through",
        centre=[0.5, 0.5],
        size=[0.35, 0.35],
        frame=faces_doc["faces"][broad]["frame"],
        evidence=dict(frames=[str(ev)], why="hollow handle arch visible through background"),
    )))
    res = opening.opening(asset, req_p, tmp_path / "asset_v002")
    assert all(res["checks"].values()), res["checks"]
    rec = json.loads(open(res["record"]).read())
    assert rec["checks"]["closed"]["euler"] == [2, 0]  # genus 0 -> genus 1!
    assert rec["checks"]["closed"]["watertight"] is True
    assert rec["checks"]["empty"]["ok"] is True
    assert rec["checks"]["solid"]["ok"] is True


def test_symmetry_branch_disambiguation_picks_front_handle_hinge():
    """When raw 6-DoF seeds majority-vote the 180-deg-yaw-flipped door, disambiguation picks Rz(pi)."""
    import trimesh
    from obj_retarget.asset_fit.fit import RayRenderer
    from obj_retarget.kinematics import _select_best_symmetry_branch

    # Door slab [0.8 x 0.04 x 1.6] + protruding handle on front (-y) free edge (+x, +z)
    slab = trimesh.creation.box(extents=[0.8, 0.04, 1.6]).subdivide().subdivide()
    handle = trimesh.creation.box(extents=[0.04, 0.06, 0.25]).subdivide()
    handle.apply_translation([0.30, -0.05, 0.35])
    mesh = trimesh.util.concatenate([slab, handle])
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    # Center mesh on AABB just like published mesh_centered.obj
    V = V - 0.5 * (V.min(axis=0) + V.max(axis=0))

    # True hinge: pivot at left edge [-0.4, 0, 0], vertical z-axis, front face (-y) facing camera at y=-2.5
    true_kin = RigidKinematics(
        dof_type="hinge",
        frame="shared_scene_world",
        pivot_w=(-0.4, 0.0, 0.0),
        axis_w=(0.0, 0.0, 1.0),
        base_pos_w=(0.0, 0.0, 0.0),
        base_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        q_range=(-0.3, 1.8),
        enforcement="hard",
    )
    # Camera at [0, -2.5, 0] looking along +y (standard OpenCV cam: x=right, y=down(-z_w), z=forward(+y_w))
    c2w = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, -2.5],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    w2c = np.linalg.inv(c2w)
    W, H = 160, 160
    K = np.array([[180.0, 0.0, W * 0.5], [0.0, 180.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    rr = RayRenderer(V, F, 1.0, (W, H))

    # Construct flipped kinematics (Rz(pi) applied to true_kin: handle buried at hinge edge facing away!)
    S_rz = np.diag([-1.0, -1.0, 1.0])
    lo5, hi95 = np.percentile(V, 5.0, axis=0), np.percentile(V, 95.0, axis=0)
    c_core = 0.5 * (lo5 + hi95)
    p0_flipped = np.zeros(3) + (c_core - S_rz @ c_core)
    flipped_kin = RigidKinematics(
        dof_type="hinge",
        frame="shared_scene_world",
        pivot_w=(-0.4, 0.0, 0.0),
        axis_w=(0.0, 0.0, 1.0),
        base_pos_w=tuple(float(x) for x in p0_flipped),
        base_quat_wxyz=(0.0, 0.0, 0.0, 1.0),  # Rz(pi)
        q_range=(-0.3, 1.8),
        enforcement="hard",
    )

    reg_id = {"source_to_task_scale": 1.0, "source_to_task_rigid": np.eye(4).tolist()}
    samples = []
    for q_val in [0.15, 0.55]:
        T_true_cam = w2c @ true_kin.pose_from_q(q_val)
        mask = rr.render(T_true_cam, K)[0] > 0
        # Paint synthetic RGB: bright white door + dark blue handle pixels where handle projects
        rgb = np.full((H, W, 3), 220, dtype=np.uint8)
        rgb[~mask] = 80
        # Project true handle box vertices to paint a distinct dark handle mark
        h_verts = V[len(slab.vertices):]
        pts_c = (T_true_cam[:3, :3] @ h_verts.T).T + T_true_cam[:3, 3]
        uvs = (K @ pts_c.T).T
        uvs = uvs[:, :2] / uvs[:, 2:3]
        for u, v in np.round(uvs).astype(int):
            if 1 <= u < W - 1 and 1 <= v < H - 1:
                rgb[v - 1 : v + 2, u - 1 : u + 2] = [20, 40, 140]
        samples.append(dict(
            q=q_val, reg=reg_id, w2c=w2c, K=K, scale_src=1.0,
            mask=mask, people=np.zeros((H, W), dtype=bool), rgb=rgb,
        ))

    fixed_kin, sym_rep = _select_best_symmetry_branch(flipped_kin, {}, V, F, 1.0, samples)
    assert sym_rep["checked"] is True
    assert sym_rep["selected_turn"] == "Rz", sym_rep
    # Verify fixed_kin matches true_kin rotation and core position!
    R_err = fixed_kin.pose_from_q(0.0)[:3, :3].T @ true_kin.pose_from_q(0.0)[:3, :3]
    assert np.allclose(R_err, np.eye(3), atol=1e-5)

    # Verify _pivot_outside_mesh_ratio distinguishes true edge hinge vs phantom floating corridor pivot!
    from obj_retarget.kinematics import _pivot_outside_mesh_ratio
    assert _pivot_outside_mesh_ratio(true_kin, V) < 0.05
    floating_kin = RigidKinematics(
        dof_type="hinge", frame="shared_scene_world",
        pivot_w=(1.1, 0.0, 0.0), axis_w=(0.0, 0.0, 1.0),
        base_pos_w=(0.0, 0.0, 0.0), base_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        q_range=(-0.3, 1.8), enforcement="hard",
    )
    assert _pivot_outside_mesh_ratio(floating_kin, V) > 0.35


def test_recover_seed_trajectory_1dof_fixes_flipped_seed():
    """Global 1-DoF Viterbi sweep recovers a 180-deg-flipped & drifted seed onto exact true q(t)."""
    import trimesh
    from obj_retarget.asset_fit.fit import RayRenderer
    from obj_retarget.kinematics import recover_seed_trajectory_1dof

    mesh = trimesh.creation.box(extents=[0.7, 0.06, 1.4])
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    kin = RigidKinematics(
        dof_type="hinge",
        frame="source_world",
        pivot_w=(-0.35, 0.0, 0.0),
        axis_w=(0.0, 0.0, 1.0),
        base_pos_w=(0.0, 0.0, 0.0),
        base_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        q_range=(-0.2, 1.6),
        enforcement="hard",
    )
    c2w = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, -2.4],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    w2c = np.linalg.inv(c2w)
    W, H = 128, 128
    K_mat = np.array([[140.0, 0.0, W * 0.5], [0.0, 140.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    rr = RayRenderer(V, F, 1.0, (W, H))

    T = 16
    q_true = np.linspace(0.05, 1.15, T)
    poses_true = kin.poses_from_q(q_true)
    masks = np.zeros((T, H, W), dtype=bool)
    depths = np.zeros((T, H, W), dtype=np.float32)
    for t in range(T):
        d = rr.render(w2c @ poses_true[t], K_mat)[0]
        masks[t] = d > 0
        depths[t] = d
    # Corrupt seed badly (180-deg flip + offset)
    poses_bad = poses_true.copy()
    poses_bad[:, :3, :3] = poses_bad[:, :3, :3] @ np.diag([-1.0, -1.0, 1.0])
    poses_bad[:, :3, 3] += np.array([0.4, 0.2, 0.0])

    rec_poses, rec_q, info = recover_seed_trajectory_1dof(
        kin,
        poses_bad,
        np.broadcast_to(c2w, (T, 4, 4)).copy(),
        np.broadcast_to(K_mat, (T, 3, 3)).copy(),
        masks,
        np.zeros((T, H, W), dtype=bool),
        V,
        F,
        1.0,
        depth=depths,
        force_global_sweep=True,
    )
    assert info["mode"] == "1dof_global_sweep"
    assert info["median_iou_after"] >= 0.90, info
    assert float(np.median(np.abs(rec_q - q_true))) < np.deg2rad(4.0), (rec_q, q_true)


def test_symmetry_aware_ransac_handles_four_way_klein_split():
    """Even when 12 videos are split evenly across all 4 180-deg Klein branches (I, Rx, Ry, Rz),
    symmetry-aware RANSAC recovers the exact 1-DoF hinge and 1-DoF slide with 100% inliers."""
    turns = [np.eye(3), np.diag([1.0, -1.0, -1.0]), np.diag([-1.0, 1.0, -1.0]), np.diag([-1.0, -1.0, 1.0])]
    rng = np.random.default_rng(7)

    # 1. Hinge split evenly 3/3/3/3 across I, Rx, Ry, Rz
    true_h = _make_hinge_kin()
    poses_h = {}
    for i in range(12):
        q = np.linspace(0.05, 1.35 + 0.05 * (i % 3), 24)
        P = true_h.poses_from_q(q)
        S = turns[i % 4]
        P[:, :3, :3] = np.einsum("nij,jk->nik", P[:, :3, :3], S)
        P[:, :3, 3] += rng.normal(0.0, 0.004, size=(24, 3))
        poses_h[f"v{i:02d}"] = P
    fit_h = fit_batch_kinematics(poses_h, mesh_extent=1.0, up_world=np.array([0.0, 0.0, 1.0]))
    assert fit_h.dof_type == "hinge", fit_h.fit_report
    assert fit_h.fit_report["hinge_fit"]["inlier_fraction"] >= 0.95
    assert fit_h.fit_report["hinge_fit"]["vertex_rms_ratio"] < 0.03

    # 2. Slide split evenly 3/3/3/3 across I, Rx, Ry, Rz
    true_s = _make_slide_kin()
    poses_s = {}
    for i in range(12):
        q = np.linspace(0.0, 0.45 + 0.03 * (i % 3), 24)
        P = true_s.poses_from_q(q)
        S = turns[i % 4]
        P[:, :3, :3] = np.einsum("nij,jk->nik", P[:, :3, :3], S)
        P[:, :3, 3] += rng.normal(0.0, 0.003, size=(24, 3))
        poses_s[f"s{i:02d}"] = P
    fit_s = fit_batch_kinematics(poses_s, mesh_extent=0.6, up_world=np.array([0.0, 0.0, 1.0]))
    assert fit_s.dof_type == "slide", fit_s.fit_report
    assert fit_s.fit_report["slide_fit"]["inlier_fraction"] >= 0.95
    assert fit_s.fit_report["slide_fit"]["vertex_rms_ratio"] < 0.03


def test_multiview_2d_refinement_snaps_out_of_body_hinge_pivot():
    """`_refine_kinematics_multiview_2d` pulls a biased out-of-body hinge pivot back onto the door edge."""
    import trimesh
    from obj_retarget.asset_fit.fit import RayRenderer
    from obj_retarget.kinematics import _pivot_outside_mesh_ratio, _refine_kinematics_multiview_2d

    mesh = trimesh.creation.box(extents=[0.7, 0.05, 1.4])
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    true_kin = RigidKinematics(
        dof_type="hinge", frame="shared_scene_world",
        pivot_w=(-0.35, 0.0, 0.0), axis_w=(0.0, 0.0, 1.0),
        base_pos_w=(0.0, 0.0, 0.0), base_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        q_range=(-0.3, 1.8), enforcement="hard",
    )
    c2w = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, -2.5],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    w2c = np.linalg.inv(c2w)
    W, H = 128, 128
    K = np.array([[150.0, 0.0, W * 0.5], [0.0, 150.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    rr = RayRenderer(V, F, 1.0, (W, H))
    reg_id = {"source_to_task_scale": 1.0, "source_to_task_rigid": np.eye(4).tolist()}

    # Biased hinge whose pivot sits 10 cm outside the door edge (-0.45 vs -0.35)
    biased_kin = RigidKinematics(
        dof_type="hinge", frame="shared_scene_world",
        pivot_w=(-0.45, -0.04, 0.0), axis_w=(0.0, 0.0, 1.0),
        base_pos_w=(0.0, 0.0, 0.0), base_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        q_range=(-0.3, 1.8), enforcement="hard",
    )
    assert _pivot_outside_mesh_ratio(biased_kin, V) > 0.06
    frames = []
    for q_val in [0.15, 0.55, 1.05, 1.40]:
        mask = rr.render(w2c @ true_kin.pose_from_q(q_val), K)[0] > 0
        frames.append(dict(
            vid="v0", reg=reg_id, w2c=w2c, K=K, scale_src=1.0,
            mask=mask, people=np.zeros((H, W), dtype=bool), q=q_val,
        ))
    refined, rep = _refine_kinematics_multiview_2d(biased_kin, frames, V, F, 1.0)
    assert rep["refined"] is True, rep
    assert rep["loss_after"] < rep["loss_before"], rep
    assert _pivot_outside_mesh_ratio(refined, V) < _pivot_outside_mesh_ratio(biased_kin, V)


def test_orchestrator_routes_seeds_reopen_with_kinematics_override(tmp_path):
    """Run.reopen_rows must dispatch valid `seeds` reopen carrying `kinematics_override` (even with no asset edits)."""
    import json
    from types import SimpleNamespace
    from obj_retarget.pipeline.orchestrator import Run
    from obj_retarget.pipeline.spec import table

    att = tmp_path / "att"
    decs = att / "decisions"
    decs.mkdir(parents=True)
    ev = tmp_path / "board.jpg"
    ev.write_bytes(b"img")
    from obj_retarget.common import sha256
    rec = dict(
        schema="decision/v1",
        id="seeds_review.batch.kin.0001",
        stage="seeds_review",
        kind="reopen",
        point="kinematics",
        scope="batch",
        question="Should P9 seeds re-estimate 1-DoF kinematics?",
        policy="agent",
        reason="hinge pivot off by 20px; re-estimate with verified axis override",
        target=dict(stage="seeds", scope="batch"),
        why="hinge pivot off by 20px; re-estimate with verified axis override",
        kinematics_override=dict(dof_type="hinge", axis_hint="vertical", q_range=[-0.4, 2.0]),
        evidence=[dict(path=str(ev), sha256=sha256(ev))],
        viewed=[dict(path=str(ev), sha256=sha256(ev))],
        decided_by=dict(agent="T2"),
        at=1.0,
    )
    (decs / "seeds_review.batch.kin.0001.json").write_text(json.dumps(rec))
    fake_run = SimpleNamespace(stages=table())
    rows = Run.reopen_rows(fake_run, "seeds_review", {"dir": str(att)})
    assert len(rows) == 1 and rows[0][0] == "seeds", rows
