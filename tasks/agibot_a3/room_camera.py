"""Visibility-aware room cameras for inspecting the A3 and its object in native scenes."""

import mujoco as mj
import numpy as np


def update_sightline_room_alpha(
    model: mj.MjModel,
    data: mj.MjData,
    obs_gids: list[int],
    cam: mj.MjvCamera,
    target_bids: list[int],
) -> None:
    """Keep room 100% opaque unless a foreground panel directly blocks camera->subject sightlines."""
    if not obs_gids:
        return
    model.geom_rgba[obs_gids, 3] = 1.0

    a, b = np.deg2rad([float(cam.azimuth), float(cam.elevation)])
    fwd = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)], dtype=np.float64)
    eye = np.asarray(cam.lookat, dtype=np.float64) - float(cam.distance) * fwd

    obs_set = set(obs_gids)
    saved_groups = model.geom_group.copy()
    mask = np.zeros(6, dtype=np.uint8)
    mask[4] = 1
    hit_id = np.empty(1, dtype=np.int32)
    faded_entities: set[str] = set()
    try:
        model.geom_group[obs_gids] = 4
        for bid in target_bids:
            pt = data.xpos[bid]
            ray = pt - eye
            length = float(np.linalg.norm(ray))
            if length < 1e-4:
                continue
            d_hit = mj.mj_ray(model, data, eye, ray / length, mask, True, -1, hit_id)
            gid = int(hit_id[0])
            if 0.0 <= d_hit < (length - 0.03) and gid in obs_set:
                gname = model.geom(gid).name or ""
                if "/" in gname:
                    faded_entities.add(gname.split("/")[0] + "/")
                else:
                    model.geom_rgba[gid, 3] = 0.16
    finally:
        model.geom_group[:] = saved_groups

    if faded_entities:
        prefixes = tuple(faded_entities)
        for g in obs_gids:
            gname = model.geom(g).name or ""
            # Only fade foreground entities whose center is closer to the camera than `lookat`:
            if gname.startswith(prefixes):
                if float((data.geom_xpos[g] - eye) @ fwd) < float(cam.distance) - 0.08:
                    model.geom_rgba[g, 3] = 0.16


def lookat(q):
    return np.array([q[0], q[1], max(q[2] - 0.25, 0.4)])


def camera_for_room(model, q, ref, clip=None):
    """Choose one common orbit that keeps the torso, wrists and object visible in both panels."""
    d = mj.MjData(model)
    if clip is not None:
        obj_prefix = clip.object.name
        obj_body = f"{clip.object.name}/{clip.object.body}"
    else:
        free_bodies = [
            model.body(int(model.jnt_bodyid[j])).name
            for j in range(model.njnt)
            if model.jnt_type[j] in (mj.mjtJoint.mjJNT_FREE, mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE)
            and not (model.body(int(model.jnt_bodyid[j])).name or "").startswith("robot/")
        ]
        if not free_bodies:
            raise ValueError("No non-robot movable object body found in scene model")
        obj_body = free_bodies[0]
        obj_prefix = obj_body.split("/", 1)[0]
    bids = [
        model.body(n).id
        for n in ("robot/torso_link", "robot/left_wrist_yaw_link", "robot/right_wrist_yaw_link", obj_body)
    ]
    poses = []
    for seq in (q, ref):
        for ix in np.linspace(0, len(seq) - 1, 28).astype(int):
            pose = seq[ix]
            d.qpos[:] = pose
            mj.mj_kinematics(model, d)
            poses.append((lookat(d.xpos[model.body("robot/pelvis").id]), d.xpos[bids].copy()))
    # Exclude robot and object from the room visibility queries (check all room collision + visual geoms!).
    groups = model.geom_group.copy()
    mask = np.array([1, 1, 1, 1, 0, 0], dtype=np.uint8)
    hits = np.empty(1, dtype=np.int32)
    best = None
    try:
        for i in range(model.ngeom):
            if (model.geom(i).name or "").startswith(("robot/", f"{obj_prefix}/")):
                model.geom_group[i] = 5
        mj.mj_forward(model, d)
        for distance in (2.85, 2.65, 3.10):
            for elevation in (-16.0, -22.0, -12.0):
                for azimuth in range(0, 360, 15):
                    a, b = np.deg2rad([azimuth, elevation])
                    offset = -distance * np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])
                    misses = 0
                    for target, points in poses:
                        eye = target + offset
                        for pt in points:
                            ray = pt - eye
                            length = np.linalg.norm(ray)
                            hit = mj.mj_ray(model, d, eye, ray / length, mask, True, -1, hits)
                            misses += int(0 <= hit < length - 0.015)
                    rank = (misses, abs(distance - 2.85), abs(elevation + 16.0), abs(azimuth - 135))
                    if best is None or rank < best[0]:
                        best = (rank, azimuth, elevation, distance)
    finally:
        model.geom_group[:] = groups
    return {
        "azimuth": best[1],
        "elevation": best[2],
        "distance": best[3],
        "occluded_probe_rays": best[0][0],
        "tested_rays_per_orbit": len(poses) * len(bids),
    }
