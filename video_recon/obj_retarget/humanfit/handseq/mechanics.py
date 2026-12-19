"""Universal differentiable friction-cone wrench balance for sequence hand solving.

Given the already-solved rigid object trajectory and scene geometry, computes per-frame normalized required 6D wrenches
[force / (m g), torque / (m g L)] in the object's local frame (via MuJoCo inverse dynamics when available, else static
gravity) together with environment and partner-hand support cones. Inside `Solver.contact_terms`, evaluates the smooth
convex cone-projection residual via Danskin's envelope theorem so gradients flow directly into posed skin positions and
palmar normals without unrolling inner optimization steps on the autograd tape.
"""
import json
from pathlib import Path

import numpy as np
import torch


def cones_torch(points, normals, centre, mu, length, weights=None):
    """Differentiable 4-edge friction-pyramid wrenches [T, M, 4, 6] in object coordinates.

    points:  [T, M, 3] contact points in object frame (bench.geo units)
    normals: [T, M, 3] outward object surface normals (unit)
    centre:  [3] object COM in object frame
    weights: [T, M] smooth contact availability in [0, 1]
    """
    n = torch.nn.functional.normalize(normals, dim=-1, eps=1e-9)
    # Pick a stable reference vector per normal without data-dependent branching discontinuities
    abs_n = n.abs()
    idx = abs_n.argmin(dim=-1, keepdim=True)
    ref = torch.zeros_like(n).scatter_(-1, idx, 1.0)
    t1 = torch.nn.functional.normalize(torch.cross(n, ref, dim=-1), dim=-1, eps=1e-9)
    t2 = torch.cross(n, t1, dim=-1)
    dirs = torch.stack([
        -n + mu * t1,
        -n - mu * t1,
        -n + mu * t2,
        -n - mu * t2,
    ], dim=-2)                                                                     # [T, M, 4, 3]
    dirs = torch.nn.functional.normalize(dirs, dim=-1, eps=1e-9)
    arm = (points - centre.view(1, 1, 3)).unsqueeze(-2).expand_as(dirs)            # [T, M, 4, 3]
    torques = torch.cross(arm, dirs, dim=-1) / max(float(length), 1e-6)
    wrenches = torch.cat([dirs, torques], dim=-1)                                  # [T, M, 4, 6]
    if weights is not None:
        wrenches = wrenches * weights.unsqueeze(-1).unsqueeze(-1)
    return wrenches


def wrench_loss(patch_points, patch_skin_normals, patch_obj_normals, patch_gaps, patch_active,
                target, mm, mu=0.6, reg=1e-2, steps=15):
    """Per-frame differentiable normalized 6D wrench imbalance [T].

    Uses Danskin's envelope theorem on min_{lambda >= 0} 0.5 ||G(q) lambda - w_req||^2 + 0.5 reg ||lambda||^2:
    solves for optimal non-negative cone weights lambda* under no_grad via batched Nesterov projected gradient
    (in O(6 K) per step using the 6x6 Gram spectral bound ||G G^T||_F + reg), then evaluates the quadratic
    objective at lambda* with live gradients wrt `patch_points`, `patch_skin_normals`, and `patch_gaps`.
    """
    mask = target['mask']                                                          # [T]
    if not bool((mask > 0).any()) or not len(patch_points):
        return torch.zeros_like(mask)
    pts = torch.stack(patch_points, dim=1)                                         # [T, M, 3]
    skin_n = torch.stack(patch_skin_normals, dim=1)                                # [T, M, 3]
    obj_n = torch.stack(patch_obj_normals, dim=1)                                  # [T, M, 3]
    gaps = torch.stack(patch_gaps, dim=1)                                          # [T, M]
    act = torch.stack(patch_active, dim=1)                                         # [T, M]

    # Smooth contact force availability: decays past 4 mm gap and when palmar skin faces away from inward normal -obj_n
    tau, sig = 4.0 * mm, 4.0 * mm
    gap_gate = torch.exp(-0.5 * (torch.relu(gaps - tau) / max(sig, 1e-9)).square())
    cos_in = -(skin_n * obj_n).sum(dim=-1)
    face_gate = torch.sigmoid(4.0 * (cos_in - 0.15))
    avail = act * (0.05 + 0.95 * gap_gate * face_gate)                             # small floor keeps gradient alive when far

    hand_w = cones_torch(pts, obj_n, target['centre'], mu, target['length'], weights=avail).flatten(1, 2)  # [T, 4M, 6]
    if target.get('env_wrenches') is not None:
        all_w = torch.cat([hand_w, target['env_wrenches']], dim=1)                 # [T, K, 6]
    else:
        all_w = hand_w
    G = all_w.transpose(1, 2)                                                      # [T, 6, K]
    w_req = target['w_req']                                                        # [T, 6]

    with torch.no_grad():
        Gd = G.detach()
        GGt = Gd @ Gd.transpose(1, 2)                                              # [T, 6, 6] shares non-zero spectrum with G^T G
        L = (GGt.flatten(1).norm(dim=-1, keepdim=True) + reg).clamp(min=1e-4)
        lr = 1.0 / L
        lam = torch.zeros(Gd.shape[0], Gd.shape[2], device=Gd.device, dtype=Gd.dtype)
        prev = lam
        for it in range(steps):
            y = lam + (it / (it + 3.0)) * (lam - prev)
            res = torch.einsum('tik,tk->ti', Gd, y) - w_req
            grad = torch.einsum('tik,ti->tk', Gd, res) + reg * y
            prev = lam
            lam = torch.relu(y - lr * grad)

    residual = torch.einsum('tik,tk->ti', G, lam) - w_req
    loss = 0.5 * (residual.square().sum(dim=-1) + reg * lam.square().sum(dim=-1))
    return loss * mask


def build_wrench_target(bench, side, a, b, all_lines, fps, device):
    """Precompute normalized object 6D required wrenches and scene/partner support cones on frames a..b.

    Returns None when scene gravity or closed-mesh inertia cannot be established cleanly (never blocks solving).
    """
    try:
        import trimesh
        from ..clip import scene_world
        from ..stability import cones, mass_centre, surface_samples, thin
        from ...support_surface import TOUCH, finite_top
        from ...video_task.dynamics import required_wrench
    except Exception:
        return None

    handoff_path = Path(bench.out) / 'handoff.json'
    if not handoff_path.is_file() or not bench.sources.get('object'):
        return None
    handoff = json.loads(handoff_path.read_text())
    scene_path = (handoff.get('scene') or {}).get('path')
    mesh_path = (handoff.get('asset') or {}).get('mesh')
    if not scene_path or not Path(scene_path).is_file() or not mesh_path or not Path(mesh_path).is_file():
        return None

    with np.load(bench.sources['object'], allow_pickle=False) as z:
        poses_cam = np.asarray(z['poses_camera'], float)
        c2w = np.asarray(z['camera_to_world'], float)
        obj_scale = float(z['scale'])
    n_total = len(poses_cam)
    if b >= n_total:
        return None

    s = float(bench.s)
    centre_geo = mass_centre(bench.geo)                                            # in bench.geo (world) units
    extents_geo = np.ptp(np.asarray(bench.geo.vertices, float), axis=0)
    length_geo = max(float(np.linalg.norm(extents_geo)), 1e-3 * s)

    mesh_metric = trimesh.load(mesh_path, force='mesh', process=False)
    mesh_metric.apply_scale(obj_scale / s)
    mesh_metric.merge_vertices()
    centre_m = centre_geo / s
    if mesh_metric.is_volume and abs(float(mesh_metric.mass)) > 1e-12:
        inertia = np.asarray(mesh_metric.moment_inertia, float) / float(mesh_metric.mass)
        eig = np.linalg.eigvalsh(inertia)
        if not np.allclose(inertia, inertia.T) or eig.min() <= 0:
            inertia = np.eye(3) * max(float((length_geo / s) ** 2) / 12.0, 1e-4)
    else:
        inertia = np.eye(3) * max(float((length_geo / s) ** 2) / 12.0, 1e-4)

    sw = scene_world(scene_path)
    up_world = np.asarray(sw['up'], float)
    up_world = up_world / max(np.linalg.norm(up_world), 1e-9)
    gravity = -9.80665 * up_world
    g_mag = float(np.linalg.norm(gravity))

    world = c2w @ poses_cam
    poses_m = world.copy()
    poses_m[:, :3, 3] = world[:, :3, 3] / s + world[:, :3, :3] @ centre_m
    seconds = np.arange(n_total, dtype=float) / max(float(fps), 1.0)
    try:
        raw_req = required_wrench(poses_m, seconds, 1.0, inertia, gravity)
    except Exception:
        raw_req = np.zeros((n_total, 6), float)
        for f in range(n_total):
            f_obj = -(world[f, :3, :3].T @ gravity)
            raw_req[f, :3] = f_obj

    # Fill boundary frames (0 and n-1 where central diff is NaN) with quasi-static gravity wrench
    for f in range(n_total):
        if not np.isfinite(raw_req[f]).all():
            raw_req[f, :3] = -(world[f, :3, :3].T @ gravity)
            raw_req[f, 3:] = 0.0

    w_norm = np.zeros((b - a + 1, 6), np.float32)
    w_norm[:, :3] = raw_req[a:b + 1, :3] / g_mag
    w_norm[:, 3:] = raw_req[a:b + 1, 3:] / max(g_mag * (length_geo / s), 1e-6)

    # Active hold/contact mask for this hand and partner-hand / scene support cones
    other_side = 'left' if side == 'right' else 'right'
    other_active = np.zeros(b - a + 1, bool)
    own_active = np.zeros(b - a + 1, bool)
    for line in all_lines:
        span = line.get('span') or [0, -1]
        if line.get('contact') == 'free':
            continue
        lo, hi = max(a, int(span[0])), min(b, int(span[1]))
        if lo <= hi:
            if line.get('hand') == side:
                own_active[lo - a:hi - a + 1] = True
            elif line.get('hand') == other_side:
                other_active[lo - a:hi - a + 1] = True

    # Scene boxes in world coordinates for environment support reaction cones
    from ...asset_fit.scene_fit import scene_boxes
    from ...kinematics import load_episode_kinematics
    kin = load_episode_kinematics(handoff)
    joint_reactions = (
        kin.bilateral_reaction_wrenches(centre_geo, length_geo, scale=10.0)
        if (kin is not None and kin.is_constrained)
        else None
    )
    boxes, _ = scene_boxes(scene_path)
    samples_obj = surface_samples(bench.geo, count=1500)
    band_world = 0.015 * s                                                         # 15 mm support contact band
    cell_world = 0.025 * s
    max_env_contacts = 8
    n_joint_rays = len(joint_reactions) if joint_reactions is not None else 0
    env_cones = np.zeros((b - a + 1, max_env_contacts * 8 + n_joint_rays, 6), np.float32)

    other_wrist_cam = None
    if bench.arm_joints is not None:
        from ..body import WRISTS
        other_wrist_cam = bench.arm_joints[a:b + 1, WRISTS[other_side]]

    surf_pts = np.asarray(bench.geo.surface(2000), float)
    surf_nrm = np.asarray(bench.geo.normal(surf_pts), float)

    for idx_t, f in enumerate(range(a, b + 1)):
        if not own_active[idx_t]:
            continue
        Tw = world[f]
        pts_w = samples_obj @ Tw[:3, :3].T + Tw[:3, 3]
        env_pts, env_nrms = [], []
        for bx in boxes:
            h_top, over, _ = finite_top(pts_w, bx, up_world, TOUCH * length_geo)
            hit = over & (np.abs(h_top) <= band_world)
            if hit.any():
                local_hit = samples_obj[hit]
                out_n = -(Tw[:3, :3].T @ up_world)
                out_n = out_n / max(np.linalg.norm(out_n), 1e-9)
                th_p, _ = thin(local_hit, np.repeat(out_n[None], len(local_hit), 0), cell_world)
                for p_row in th_p[:4]:
                    env_pts.append(p_row)
                    env_nrms.append(out_n)
        if other_active[idx_t] and other_wrist_cam is not None:
            # Partner hand is co-holding: place a partner friction cone at the object surface nearest the partner wrist
            P_cam = bench.poses[f, :3, :4]
            w_obj = P_cam[:, :3].T @ (other_wrist_cam[idx_t] - P_cam[:, 3])
            d2 = np.sum((surf_pts - w_obj) ** 2, axis=1)
            j_near = int(np.argmin(d2))
            env_pts.append(surf_pts[j_near])
            env_nrms.append(surf_nrm[j_near])
        if env_pts:
            env_pts_arr = np.asarray(env_pts[:max_env_contacts], float)
            env_nrms_arr = np.asarray(env_nrms[:max_env_contacts], float)
            c_mat = cones(env_pts_arr, env_nrms_arr, centre_geo, 0.6, 8, length_geo)
            env_cones[idx_t, :len(c_mat)] = c_mat * 2.0                            # ample reaction capacity on supports
        if joint_reactions is not None:
            env_cones[idx_t, max_env_contacts * 8:] = joint_reactions

    dev = torch.device(device)
    return dict(
        w_req=torch.as_tensor(w_norm, dtype=torch.float32, device=dev),
        mask=torch.as_tensor(own_active.astype(np.float32), dtype=torch.float32, device=dev),
        centre=torch.as_tensor(centre_geo, dtype=torch.float32, device=dev),
        length=float(length_geo),
        env_wrenches=torch.as_tensor(env_cones, dtype=torch.float32, device=dev),
    )
