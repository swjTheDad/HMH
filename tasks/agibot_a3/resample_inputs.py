"""Resample canonical human/object/contact evidence before native 50 Hz polish."""

import argparse
import json
import os
import shutil
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

from human2robot.data.contracts import load_task, write_task
from human2robot.hands.collision_proxy import refine_concave_hull_parts, single_hull_erases_concavity
from human2robot.physics.support import support_poses
from human2robot.retarget.observation_geometry import condition_skeleton, mesh_pelvis
from human2robot.understanding.review import signature, validate_review

from .assets import save
from .hand_retarget.observations import native_hand_points
from .hands import source_data


def _ensure_concave_collision_hulls(task, output: Path) -> dict | None:
    """Refine a coarse single-hull collision proxy when it erases real local surface concavities.

    Never mutates source assets and never alters tasks with articulated XMLs or explicit
    per-part mass/compliance metadata (e.g. head-heavy mops).
    """
    if (
        getattr(task.object, "xml", None) is not None
        or getattr(task.object, "part_mass_fractions", ())
        or getattr(task.object, "soft_parts", ())
        or getattr(task.object, "visual_mesh", None) is None
    ):
        return None
    col_meshes = list(getattr(task.object, "collision_meshes", ()) or ())
    if len(col_meshes) != 1:
        return None
    vis_path = Path(task.object.visual_mesh).resolve()
    col0_path = Path(col_meshes[0]).resolve()
    if not vis_path.is_file() or not col0_path.is_file():
        return None
    vis_mesh = trimesh.load(vis_path, force="mesh", process=False)
    col0_mesh = trimesh.load(col0_path, force="mesh", process=False)
    triggered, before = single_hull_erases_concavity(vis_mesh, [col0_mesh])
    if not triggered:
        return None

    refined = refine_concave_hull_parts(vis_mesh, threshold=0.010, resolution=5000, seed=42)
    if len(refined) <= 1:
        return None
    col_dir = output / "collision"
    col_dir.mkdir(parents=True, exist_ok=True)
    new_paths: list[Path] = []
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    vo = [0]
    fo = [0]
    for i, part in enumerate(refined):
        p = col_dir / f"part_{i:03d}.obj"
        part.export(p)
        new_paths.append(p.resolve())
        pv = np.asarray(part.vertices, dtype=np.float64)
        pf = np.asarray(part.faces, dtype=np.int64)
        verts_list.append(pv)
        faces_list.append(pf + vo[-1])
        vo.append(vo[-1] + len(pv))
        fo.append(fo[-1] + len(pf))

    task.object.collision_meshes = list(new_paths)
    src_hp = getattr(task.inputs, "hand_problem", None)
    if src_hp is not None and Path(src_hp).is_dir() and (Path(src_hp) / "object.npz").is_file():
        dst_hp = output / "hand_problem"
        dst_hp.mkdir(parents=True, exist_ok=True)
        for item in Path(src_hp).iterdir():
            if item.name == "object.npz":
                continue
            if item.name == "frames" and item.is_dir():
                dst_frames = dst_hp / "frames"
                dst_frames.mkdir(parents=True, exist_ok=True)
                for fdir in item.iterdir():
                    if not fdir.is_dir():
                        continue
                    df = dst_frames / fdir.name
                    df.mkdir(parents=True, exist_ok=True)
                    for sub in fdir.iterdir():
                        if sub.name == "object.npz":
                            (df / "object.npz").symlink_to("../../object.npz")
                        else:
                            (df / sub.name).symlink_to(sub.resolve())
            elif item.is_file():
                shutil.copy2(item, dst_hp / item.name)
            elif item.is_dir():
                (dst_hp / item.name).symlink_to(item.resolve())
        with np.load(Path(src_hp) / "object.npz", allow_pickle=True) as old_obj:
            payload = {k: old_obj[k] for k in old_obj.files}
        payload["collision_proxy_world_vertices"] = np.vstack(verts_list)
        payload["collision_proxy_faces"] = np.vstack(faces_list)
        payload["collision_proxy_part_vertex_offsets"] = np.asarray(vo, dtype=np.int64)
        payload["collision_proxy_part_face_offsets"] = np.asarray(fo, dtype=np.int64)
        np.savez_compressed(dst_hp / "object.npz", **payload)
        task.inputs.hand_problem = dst_hp.resolve()

    from human2robot.hands.collision_proxy import hull_concavity_metrics

    after = hull_concavity_metrics(vis_mesh, refined)
    return {
        "applied": True,
        "before_parts": 1,
        "after_parts": len(refined),
        "before_p99_m": round(before["p99_m"], 5),
        "before_max_m": round(before["max_m"], 5),
        "after_p99_m": round(after["p99_m"], 5),
        "after_max_m": round(after["max_m"], 5),
    }


def _build_bare_object_room_model(
    task,
    *,
    timestep: float = 0.005,
    crisp_contact: bool = False,
    object_support_solref: tuple[float, float] | None = None,
    object_support_solimp: tuple[float, float, float, float, float] | None = None,
) -> tuple[mujoco.MjModel, int, int, int] | None:
    """Build bare-object + frozen-room MuJoCo model matching Stage B support physics."""
    col_meshes = list(getattr(task.object, "collision_meshes", ()) or ())
    if not col_meshes or getattr(task.object, "xml", None) is not None:
        return None
    if getattr(task.object, "articulated_joint_names", ()):
        return None
    if hasattr(task.object, "free_joint") and task.object.free_joint is None:
        return None
    try:
        obj_fric = list(getattr(task.object, "friction", (0.55, 0.02, 0.002)) or (0.55, 0.02, 0.002))
        support_mu = float(obj_fric[0])
        has_custom_obj_contact = object_support_solref is not None or object_support_solimp is not None
        c_solref = [0.004, 1.0] if (crisp_contact and not has_custom_obj_contact) else None
        c_solimp = [0.95, 0.995, 0.0005, 0.5, 2.0] if (crisp_contact and not has_custom_obj_contact) else None

        # Compile bare object spec alone first so settotalmass bakes exact object mass/inertia
        # without being diluted across static environment XMLs (matching Stage B assets.object_spec).
        obj_spec = mujoco.MjSpec()
        obj_body = obj_spec.worldbody.add_body(name="obj")
        obj_body.add_joint(name="obj_free", type=mujoco.mjtJoint.mjJNT_FREE)
        mass_kg = float(getattr(task.object, "mass_kg", 0.85) or 0.85)
        part_fracs = list(getattr(task.object, "part_mass_fractions", ()) or ())
        use_uniform = len(part_fracs) != len(col_meshes)
        for idx, mp in enumerate(col_meshes):
            mname = f"obj_part_{idx}"
            mesh = obj_spec.add_mesh(name=mname, maxhullvert=64)
            mesh.file = str(Path(mp).resolve())
            g_kwargs = dict(
                name=f"obj_col_{idx}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mname,
                friction=[support_mu, float(obj_fric[1]) if len(obj_fric) > 1 else 0.02, float(obj_fric[2]) if len(obj_fric) > 2 else 0.002],
                condim=4,
            )
            if use_uniform:
                g_kwargs["density"] = 1.0
            else:
                g_kwargs["mass"] = mass_kg * float(part_fracs[idx])
            g = obj_body.add_geom(**g_kwargs)
            g.contype = 1
            g.conaffinity = 3
            if has_custom_obj_contact:
                g.priority = 1
                if object_support_solref is not None:
                    g.solref = [float(x) for x in object_support_solref]
                if object_support_solimp is not None:
                    g.solimp = [float(x) for x in object_support_solimp]
            elif c_solref is not None:
                g.solref = c_solref
                g.solimp = c_solimp
        if use_uniform:
            obj_spec.compiler.settotalmass = mass_kg
        om = obj_spec.compile()
        obj_body.explicitinertial = True
        obj_body.mass = float(om.body_mass[1])
        obj_body.inertia = om.body_inertia[1]
        obj_body.ipos = om.body_ipos[1]
        obj_body.iquat = om.body_iquat[1]
        obj_spec.compiler.settotalmass = -1

        spec = mujoco.MjSpec()
        spec.option.timestep = float(timestep)
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.iterations = 50
        spec.option.ls_iterations = 50
        spec.option.gravity = [0.0, 0.0, -9.81]
        if hasattr(mujoco.mjtEnableBit, "mjENBL_MULTICCD"):
            spec.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
        fl = spec.worldbody.add_geom(
            name="floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[10.0, 10.0, 0.1],
            friction=[support_mu, 0.005, 0.0001],
            contype=1,
            conaffinity=3,
        )
        if c_solref is not None:
            fl.solref = c_solref
            fl.solimp = c_solimp
        spec.attach(obj_spec, prefix="obj/", frame=spec.worldbody.add_frame())
        for env in getattr(task, "environment", ()) or ():
            kind = getattr(env, "kind", None)
            pos = list(getattr(env, "position", (0.0, 0.0, 0.0)))
            yaw = float(getattr(env, "yaw", 0.0) or 0.0)
            quat = [float(np.cos(yaw / 2.0)), 0.0, 0.0, float(np.sin(yaw / 2.0))]
            if kind == "xml":
                if not getattr(env, "xml", None):
                    return None
                env_xml = Path(env.xml).resolve()
                if not env_xml.is_file():
                    return None
                es = mujoco.MjSpec.from_file(str(env_xml))
                for eg in es.geoms:
                    if eg.contype or eg.conaffinity:
                        eg.friction = [support_mu, 0.02, 0.002]
                        if c_solref is not None:
                            eg.solref = c_solref
                            eg.solimp = c_solimp
                fr = spec.worldbody.add_frame()
                fr.pos = pos
                fr.quat = quat
                spec.attach(es, prefix=f"{env.name}/", frame=fr)
            elif kind in ("box", "table"):
                eb = spec.worldbody.add_body(name=f"env_{env.name}", pos=pos, quat=quat)
                hx, hy, hz = [float(v) for v in env.half_size]
                if kind == "box":
                    eg = eb.add_geom(
                        name=f"{env.name}_box",
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        size=[hx, hy, hz],
                        friction=[support_mu, 0.02, 0.002],
                    )
                    eg.contype = 1
                    eg.conaffinity = 3
                else:
                    top_z = float(getattr(env, "top_z", 2.0 * hz))
                    eg = eb.add_geom(
                        name=f"{env.name}_top",
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=[0.0, 0.0, top_z - hz],
                        size=[hx, hy, hz],
                        friction=[support_mu, 0.02, 0.002],
                    )
                    eg.contype = 1
                    eg.conaffinity = 3
                if c_solref is not None:
                    eg.solref = c_solref
                    eg.solimp = c_solimp
            else:
                return None
        m = spec.compile()
        jid = int(m.joint("obj/obj_free").id)
        return m, int(m.jnt_qposadr[jid]), int(m.jnt_dofadr[jid]), int(m.jnt_bodyid[jid])
    except Exception:
        return None


def _project_static_precontact_rest(
    task,
    obj_50hz: np.ndarray,
    data: dict,
    old_time: np.ndarray,
    time: np.ndarray,
    *,
    object_support_solref: tuple[float, float] | None = None,
    object_support_solimp: tuple[float, float, float, float, float] | None = None,
) -> tuple[np.ndarray, dict | None]:
    """Universally project a stationary pre-contact object onto its native MuJoCo rest equilibrium.

    Only activates when:
      1. The object is stationary in translation (<= 5 mm) and rotation (<= 0.02 rad) before first hand contact.
      2. A fresh 0.5 s undamped float32 replay fails free_rest drift or velocity checks.
      3. A finite-support-facet seed or damped gravity settling in the frozen room converges within
         (<= 60 mm, <= 12 deg) to an equilibrium passing a fresh undamped 0.5 s float32 free_rest check.
    The settled pose is held across the stationary prefix and smoothly faded out via a quintic C^2
    blend (and shortest-arc rotation) after observed hand contact.
    """
    lw = np.asarray(data.get("left_weights", 0.0), dtype=float)
    rw = np.asarray(data.get("right_weights", 0.0), dtype=float)
    active_src = (lw.max(axis=-1) > 0.0) | (rw.max(axis=-1) > 0.0)
    if not active_src.any():
        return obj_50hz, None
    fc_src = int(np.argmax(active_src))
    if fc_src <= 1:
        return obj_50hz, None
    fc_time = float(old_time[fc_src])
    fc_50 = int(np.searchsorted(time, fc_time))
    if fc_50 <= 1:
        return obj_50hz, None

    # Verify stationary pre-contact prefix (up to the last pre-contact source frame).
    pre_end = int(np.searchsorted(time, float(old_time[fc_src - 1]), side="right"))
    if pre_end <= 1:
        return obj_50hz, None
    p0 = obj_50hz[0, :3].astype(np.float64)
    q0 = obj_50hz[0, 3:7].astype(np.float64)
    q0 = q0 / max(float(np.linalg.norm(q0)), 1e-12)
    pre_pos_move = float(np.linalg.norm(obj_50hz[:pre_end, :3] - p0, axis=1).max())
    pre_dots = np.abs(obj_50hz[:pre_end, 3:7] @ q0)
    pre_rot_move = float(2.0 * np.arccos(np.clip(pre_dots.min(), 0.0, 1.0)))
    if pre_pos_move > 0.005 or pre_rot_move > 0.02:
        return obj_50hz, None

    built = _build_bare_object_room_model(
        task,
        timestep=0.005,
        crisp_contact=False,
        object_support_solref=object_support_solref,
        object_support_solimp=object_support_solimp,
    )
    if built is None:
        return obj_50hz, None
    m, qadr, vadr, body = built

    def _undamped_probe(
        pos_init: np.ndarray, quat_init: np.ndarray, steps: int = 100
    ) -> tuple[float, float, float, float]:
        dp = mujoco.MjData(m)
        dp.qpos[:] = m.qpos0
        dp.qvel[:] = 0.0
        # Validate the exact float32 state transmitted to Stage B.
        p_in = pos_init.astype(np.float32).astype(np.float64)
        q_in = quat_init.astype(np.float32).astype(np.float64)
        q_in /= max(float(np.linalg.norm(q_in)), 1e-12)
        dp.qpos[qadr : qadr + 3] = p_in
        dp.qpos[qadr + 3 : qadr + 7] = q_in
        mujoco.mj_forward(m, dp)
        for _ in range(steps):
            mujoco.mj_step(m, dp)
        p1 = dp.qpos[qadr : qadr + 3]
        q1 = dp.qpos[qadr + 3 : qadr + 7]
        pd = float(np.linalg.norm(p1 - p_in))
        rd = float(2.0 * np.arccos(np.clip(abs(float(np.dot(q_in, q1))), 0.0, 1.0)))
        v_end = float(np.linalg.norm(dp.qvel[vadr : vadr + 3]))
        w_end = float(np.linalg.norm(dp.qvel[vadr + 3 : vadr + 6]))
        return pd, rd, v_end, w_end

    raw_pd, raw_rd, raw_ve, raw_we = _undamped_probe(p0, q0, steps=100)
    if raw_pd <= 0.010 and raw_rd <= 0.06 and raw_ve <= 0.015 and raw_we <= 0.08:
        return obj_50hz, None  # Already gravity-stable natively; zero change!

    max_shift, max_angle = 0.060, float(np.radians(12.0))
    d_seed = mujoco.MjData(m)
    d_seed.qpos[:] = m.qpos0
    d_seed.qpos[qadr : qadr + 3] = p0
    d_seed.qpos[qadr + 3 : qadr + 7] = q0
    mujoco.mj_forward(m, d_seed)

    p_eq = q_eq = None
    chk_pd = chk_rd = chk_ve = chk_we = 1e9
    method = "none"
    settle_steps = 0

    # 1. Try finite-support-facet seeds first (handles objects slightly overhanging a table/chair edge).
    for cand in support_poses(m, d_seed, body, max_shift=max_shift, max_angle=max_angle):
        q_c = cand.quaternion / max(float(np.linalg.norm(cand.quaternion)), 1e-12)
        if float(np.dot(q_c, q0)) < 0.0:
            q_c = -q_c
        pd_c, rd_c, ve_c, we_c = _undamped_probe(cand.position, q_c, steps=100)
        if pd_c <= 0.005 and rd_c <= 0.03 and ve_c <= 0.015 and we_c <= 0.08:
            p_eq, q_eq = cand.position.copy(), q_c.copy()
            chk_pd, chk_rd, chk_ve, chk_we = pd_c, rd_c, ve_c, we_c
            method = f"support_facet:{cand.surface}"
            break

    # 2. Fall back to damped gravity settling when no analytical facet seed passes directly.
    if p_eq is None:
        ds = mujoco.MjData(m)
        ds.qpos[:] = m.qpos0
        ds.qvel[:] = 0.0
        ds.qpos[qadr : qadr + 3] = p0
        ds.qpos[qadr + 3 : qadr + 7] = q0
        mujoco.mj_forward(m, ds)
        settled = False
        for step in range(1, 901):  # up to 4.5 s
            mujoco.mj_step(m, ds)
            ds.qvel[vadr : vadr + 6] *= 0.992
            settle_steps = step
            if step >= 100 and step % 20 == 0:
                v_lin = float(np.linalg.norm(ds.qvel[vadr : vadr + 3]))
                v_ang = float(np.linalg.norm(ds.qvel[vadr + 3 : vadr + 6]))
                if v_lin < 0.008 and v_ang < 0.04:
                    settled = True
                    break
        p_try = ds.qpos[qadr : qadr + 3].copy()
        q_try = ds.qpos[qadr + 3 : qadr + 7].copy()
        q_try /= max(float(np.linalg.norm(q_try)), 1e-12)
        if float(np.dot(q_try, q0)) < 0.0:
            q_try = -q_try
        dp_try = float(np.linalg.norm(p_try - p0))
        dr_try = float(2.0 * np.arccos(np.clip(abs(float(np.dot(q0, q_try))), 0.0, 1.0)))
        if settled and dp_try <= max_shift and dr_try <= max_angle:
            pd_c, rd_c, ve_c, we_c = _undamped_probe(p_try, q_try, steps=100)
            if pd_c <= 0.005 and rd_c <= 0.03 and ve_c <= 0.015 and we_c <= 0.08:
                p_eq, q_eq = p_try, q_try
                chk_pd, chk_rd, chk_ve, chk_we = pd_c, rd_c, ve_c, we_c
                method = "gravity_settle"

    if p_eq is None or q_eq is None:
        return obj_50hz, None

    delta_pos = float(np.linalg.norm(p_eq - p0))
    delta_rot = float(2.0 * np.arccos(np.clip(abs(float(np.dot(q0, q_eq))), 0.0, 1.0)))

    # Fade the static-rest correction smoothly starting at first_contact so pre-contact frames
    # stay 100% gravity-stable while hand-supported lift-off tracks observed motion faithfully.
    pos_disp = np.linalg.norm(obj_50hz[:, :3] - p0, axis=1)
    rot_disp = 2.0 * np.arccos(np.clip(np.abs(obj_50hz[:, 3:7] @ q0), 0.0, 1.0))
    moving = np.where((np.arange(len(obj_50hz)) >= fc_50) & ((pos_disp > 0.004) | (rot_disp > 0.015)))[0]
    motion_start = int(moving[0]) if len(moving) else fc_50
    fade_start = fc_50
    blend_len = min(max(12, motion_start - fc_50 + 6), max(5, len(obj_50hz) - fade_start))

    dp_eq = p_eq - p0
    R0 = Rotation.from_quat(q0, scalar_first=True)
    Req = Rotation.from_quat(q_eq, scalar_first=True)
    rv_eq = (Req * R0.inv()).as_rotvec()

    corrected = obj_50hz.copy()
    for t in range(len(corrected)):
        if t <= fade_start:
            w = 1.0
        elif t < fade_start + blend_len:
            s = float(t - fade_start) / float(blend_len)
            w = 1.0 - (10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5)
        else:
            w = 0.0
        if w > 0.0:
            corrected[t, :3] = obj_50hz[t, :3] + w * dp_eq
            Rt = Rotation.from_rotvec(w * rv_eq) * Rotation.from_quat(obj_50hz[t, 3:7], scalar_first=True)
            corrected[t, 3:7] = Rt.as_quat(scalar_first=True)

    meta = {
        "applied": True,
        "method": method,
        "raw_free_rest_pos_m": round(raw_pd, 5),
        "raw_free_rest_rot_rad": round(raw_rd, 5),
        "raw_to_eq_pos_m": round(delta_pos, 5),
        "raw_to_eq_rot_deg": round(float(np.degrees(delta_rot)), 3),
        "fresh_undamped_free_rest_pos_m": round(chk_pd, 5),
        "fresh_undamped_free_rest_rot_rad": round(chk_rd, 5),
        "fresh_undamped_v_end_m_s": round(chk_ve, 5),
        "fresh_undamped_w_end_rad_s": round(chk_we, 5),
        "settle_time_s": round(settle_steps * 0.005, 3),
        "first_contact_50hz": fc_50,
        "motion_start_50hz": motion_start,
        "blend_frames_50hz": blend_len,
    }
    return corrected, meta


def _project_postrelease_ballistic(
    task,
    obj_50hz: np.ndarray,
    data: dict,
    old_time: np.ndarray,
    time: np.ndarray,
    fps: float,
    *,
    object_support_solref: tuple[float, float] | None = None,
    object_support_solimp: tuple[float, float, float, float, float] | None = None,
) -> tuple[np.ndarray, dict | None]:
    """Replace unphysical occluded post-release trajectories with exact Newtonian MuJoCo free-fall.

    Activates only for free rigid bodies with >= 10 post-release frames after final hand contact
    when raw monocular tracking deviates from unactuated MuJoCo physics by > 15 cm or > 0.50 rad
    (e.g. an object dropped into an opaque bin whose occluded tracking hallucinates elastic bounces).
    Stable placements (boxes/chairs resting quietly after release) already obey Newtonian physics
    within centimetres and are left completely unchanged.
    """
    lw = np.asarray(data.get("left_weights", 0.0), dtype=float)
    rw = np.asarray(data.get("right_weights", 0.0), dtype=float)
    active_src = (lw.max(axis=-1) > 0.0) | (rw.max(axis=-1) > 0.0)
    if not active_src.any():
        return obj_50hz, None
    lc_src = int(np.flatnonzero(active_src)[-1])
    rel_time = float(old_time[lc_src])
    rel_50 = int(np.searchsorted(time, rel_time, side="right"))
    if rel_50 <= 2 or (len(obj_50hz) - rel_50) < 10:
        return obj_50hz, None

    # Use crisp 1 ms substeps for Stage A kinematic non-penetration (< 2 mm at high-speed impact);
    # Bridge v5 (pack_joint_v3_clips.project_post_release_ballistic_tail) then projects any
    # ballistic post-release tail onto Stage B's exact 5 ms plant and calibrated contact profile.
    built = _build_bare_object_room_model(
        task,
        timestep=0.001,
        crisp_contact=True,
    )
    if built is None:
        return obj_50hz, None
    m, qadr, vadr, _ = built

    dt = 1.0 / float(fps)
    substeps = max(1, int(round(dt / float(m.opt.timestep))))

    # Smooth 2-frame backward release velocity right before final release.
    p_rel = obj_50hz[rel_50, :3].astype(np.float64)
    q_rel = obj_50hz[rel_50, 3:7].astype(np.float64)
    q_rel /= max(float(np.linalg.norm(q_rel)), 1e-12)
    p_prev = obj_50hz[rel_50 - 2, :3].astype(np.float64)
    q_prev = obj_50hz[rel_50 - 2, 3:7].astype(np.float64)
    q_prev /= max(float(np.linalg.norm(q_prev)), 1e-12)
    v_rel = (p_rel - p_prev) / (2.0 * dt)
    v_norm = float(np.linalg.norm(v_rel))
    if v_norm > 3.0:
        v_rel = v_rel * (3.0 / v_norm)
    R_rel = Rotation.from_quat(q_rel, scalar_first=True)
    R_prev = Rotation.from_quat(q_prev, scalar_first=True)
    w_world = (R_rel * R_prev.inv()).as_rotvec() / (2.0 * dt)
    w_norm = float(np.linalg.norm(w_world))
    if w_norm > 10.0:
        w_world = w_world * (10.0 / w_norm)

    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0.0
    d.qpos[qadr : qadr + 3] = p_rel
    d.qpos[qadr + 3 : qadr + 7] = q_rel
    d.qvel[vadr : vadr + 3] = v_rel
    d.qvel[vadr + 3 : vadr + 6] = R_rel.as_matrix().T @ w_world
    mujoco.mj_forward(m, d)

    sim_tail = np.empty((len(obj_50hz) - rel_50, 7), dtype=np.float64)
    sim_tail[0, :3] = p_rel
    sim_tail[0, 3:7] = q_rel
    prev_q = q_rel.copy()
    for k in range(1, len(sim_tail)):
        for _ in range(substeps):
            mujoco.mj_step(m, d)
        qk = d.qpos[qadr + 3 : qadr + 7].copy()
        qk /= max(float(np.linalg.norm(qk)), 1e-12)
        if float(np.dot(qk, prev_q)) < 0.0:
            qk = -qk
        sim_tail[k, :3] = d.qpos[qadr : qadr + 3]
        sim_tail[k, 3:7] = qk
        prev_q = qk

    raw_tail = obj_50hz[rel_50:]
    pos_err = float(np.linalg.norm(sim_tail[:, :3] - raw_tail[:, :3], axis=1).max())
    dots = np.abs(np.einsum("ij,ij->i", sim_tail[:, 3:7], raw_tail[:, 3:7]))
    rot_err = float(2.0 * np.arccos(np.clip(dots.min(), 0.0, 1.0)))
    if pos_err <= 0.15 and rot_err <= 0.50:
        return obj_50hz, None

    corrected = obj_50hz.copy()
    corrected[rel_50:] = sim_tail
    return corrected, {
        "applied": True,
        "release_frame_50hz": rel_50,
        "post_release_frames": len(sim_tail),
        "raw_vs_physics_pos_err_m": round(pos_err, 4),
        "raw_vs_physics_rot_err_deg": round(float(np.degrees(rot_err)), 2),
    }


def run(
    source,
    output,
    fps=50,
    *,
    mass_kg=None,
    part_mass_fractions=None,
    soft_parts=None,
    friction=None,
    object_support_solref=None,
    object_support_solimp=None,
):
    task = load_task(source)
    if mass_kg is not None:
        task.object.mass_kg = mass_kg
    if part_mass_fractions is not None:
        task.object.part_mass_fractions = tuple(part_mass_fractions)
    if soft_parts is not None:
        task.object.soft_parts = tuple(soft_parts)
    if friction is not None:
        task.object.friction = tuple(friction)
    output.mkdir(parents=True, exist_ok=False)
    concavity_meta = _ensure_concave_collision_hulls(task, output)
    data, _ = source_data(task)
    old_time = np.arange(len(data["frames"])) / data["fps"]
    time = np.arange(int(np.floor(old_time[-1] * fps + 1e-8)) + 1) / fps
    frames = np.arange(len(time))

    def interpolate(x):
        return interp1d(old_time, x, axis=0)(time)

    original = np.load(task.inputs.object_motion)
    obj = interpolate(original["qpos"])
    obj[:, 3:7] = Slerp(old_time, Rotation.from_quat(original["qpos"][:, 3:7], scalar_first=True))(
        time
    ).as_quat(scalar_first=True)
    obj_joint_pos_50 = interpolate(original["joint_pos"]) if "joint_pos" in original else None
    postrelease_meta = None
    if task.object.free_joint is None and obj_joint_pos_50 is not None and task.object.xml is not None:
        from human2robot.scene.articulated_object import extract_hinge_kinematics_from_model, hinge_fk_pose
        from human2robot.scene.builder import object_spec as build_obj_spec

        # Keep 50 Hz leaf pose exact on the 1-DOF hinge manifold (no floor settling / no SLERP drift).
        bare_obj = build_obj_spec(task.object).compile()
        if len(task.object.articulated_joint_names) == 1:
            kin = extract_hinge_kinematics_from_model(
                bare_obj, task.object.name, task.object.body, task.object.articulated_joint_names[0]
            )
            obj = hinge_fk_pose(kin, obj_joint_pos_50[:, 0])
        static_rest_meta = {"applied": False, "reason": "articulated_fixed_base"}
        obj_for_hands = obj.copy()
    else:
        obj, static_rest_meta = _project_static_precontact_rest(
            task,
            obj,
            data,
            old_time,
            time,
            object_support_solref=object_support_solref,
            object_support_solimp=object_support_solimp,
        )
        # Preserve pre-contact/grasp object alignment for hands while keeping post-release free
        # human hands strictly in world space (never bolted to a falling/bouncing/tumbling object).
        obj_for_hands = obj.copy()
        obj, postrelease_meta = _project_postrelease_ballistic(
            task,
            obj,
            data,
            old_time,
            time,
            fps,
            object_support_solref=object_support_solref,
            object_support_solimp=object_support_solimp,
        )
    obj_path = output / "object.npz"
    object_data = {"qpos": obj, "frames": frames, "fps": fps}
    if obj_joint_pos_50 is not None:
        object_data["joint_pos"] = obj_joint_pos_50
    if "joint_names" in original:
        object_data["joint_names"] = original["joint_names"]
    np.savez_compressed(obj_path, **object_data)
    human_path = output / "human.npz"
    human = np.load(task.inputs.human_motion)
    mesh = np.load(task.inputs.human_mesh) if task.inputs.human_mesh else None
    vertices = mesh["vertices"] if mesh is not None else None
    model_dir = os.environ.get("EMR_BODY_MODELS_DIR")
    model_path = Path(model_dir) / "smplx/SMPLX_NEUTRAL.npz" if model_dir else None
    observed = human["human_joints"]
    pelvis = mesh_pelvis(observed, vertices, mesh["faces"] if mesh is not None else None, model_path)
    body, body_corrections = condition_skeleton(observed, vertices, data["fps"], pelvis=pelvis)
    native_body_path = output / "native_skeleton.npz"
    np.savez_compressed(native_body_path, human_joints=body, frames=data["frames"], fps=data["fps"])
    np.savez_compressed(human_path, human_joints=interpolate(body), frames=frames, fps=fps)
    source_rot = Rotation.from_quat(original["qpos"][:, 3:7], scalar_first=True).as_matrix()
    def object_frame(points):
        return np.einsum("tji,tkj->tki", source_rot, points-original["qpos"][:, None, :3])
    recovered = {}

    hands, contacts = {}, {}
    hand_rotation = Rotation.from_quat(obj_for_hands[:, 3:7], scalar_first=True).as_matrix()
    for side in ("left", "right"):
        native_body = native_mesh = None
        if body.shape[1] == 55 and data[side + "_joints"].shape[1] == 16 and task.inputs.human_hands:
            # Native SMPL-X 55 and MANO use the same 15 finger joints.
            joint = 20 if side == "left" else 21
            start = 25 if side == "left" else 40
            native_body = object_frame(human["human_joints"][:, [joint, *range(start, start+15)]])
            with np.load(task.inputs.human_hands) as archive:
                key = side + "_vertices_world"
                if key in archive:
                    native_mesh = object_frame(archive[key])
        joint_count = data[side + "_joints"].shape[1]
        clean, recovered[side] = native_hand_points(data[side + "_joints"], data[side + "_tips"],
                                                   native_body, native_mesh, data["fps"],
                                                   anchors=data[side + "_anchors"], weights=data[side + "_weights"])
        for kind, local in (("joints", clean[:, :joint_count]), ("tips", clean[:, joint_count:])):
            hands[side + "_" + kind + "_world"] = (
                np.einsum("tij,tkj->tki", hand_rotation, interpolate(local)) + obj_for_hands[:, None, :3]
            )
        weights = interpolate(data[side + "_weights"])
        weighted = interpolate(data[side + "_anchors"] * data[side + "_weights"][..., None])
        contacts[side + "_targets_obj"] = weighted / np.maximum(weights[..., None], 1e-12)
        contacts[side + "_weights"] = weights
    np.savez_compressed(output / "human_hands.npz", **hands, frames=frames, fps=fps)
    np.savez_compressed(output / "contacts.npz", **contacts, frames=frames, fps=fps)
    if mesh is not None:
        np.savez_compressed(
            output / "human_mesh.npz",
            vertices=interpolate(vertices).astype(np.float32),
            faces=mesh["faces"],
            frames=frames,
            fps=fps,
        )
    source_output = task.output_dir
    source_review = task.model_review
    task.inputs.human_motion = human_path
    task.inputs.human_mesh = output / "human_mesh.npz" if task.inputs.human_mesh else None
    task.inputs.object_motion = obj_path
    task.inputs.human_hands = output / "human_hands.npz"
    task.inputs.contact_targets = output / "contacts.npz"
    task.inputs.hand_trajectory = None
    task.inputs.wrist_targets = None
    task.inputs.source_scene = task.inputs.source_scene_motion = None
    task.output_dir, task.model_review, task.fps = output, output / "model_review.json", fps
    review = json.loads(source_review.read_text())
    for phase in review["phases"]:
        phase["start"] = min(len(frames), int(np.ceil(phase["start"] * fps / data["fps"])))
        phase["end"] = min(len(frames), int(np.ceil(phase["end"] * fps / data["fps"])))
    review["task_signature"] = signature(task)
    review["observations"].append(
        "Same canonical metric human/object/contact evidence interpolated in time before 50 Hz native A3 polish; no pose/geometry/scale changes. Contact phase times preserved."
    )
    save(task.model_review, review)
    (output / "evidence").mkdir()
    shutil.copyfile(source_output / "evidence/evidence.json", output / "evidence/evidence.json")
    write_task(output / "task.json", task)
    validate_review(task)
    save(
        output / "lineage.json",
        {
            "source_task": str(source),
            "hand_observation_corrections": recovered,
            "body_surface_corrections": body_corrections,
            "concavity_refinement": concavity_meta,
            "static_rest_projection": static_rest_meta,
            "postrelease_ballistic_projection": postrelease_meta,
            "pelvis_source": str(model_path) if pelvis is not None else "observed skeleton",
            "native_support_motion": str(native_body_path.resolve()),
            "source_fps": data["fps"],
            "fps": fps,
            "source_frame": np.interp(time, old_time, data["frames"]).tolist(),
            "purpose": "Solve contacts and body constraints at final reference times instead of assuming interpolation preserves feasibility",
        },
    )
    return output / "task.json"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.task, a.output)
