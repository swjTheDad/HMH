"""Render clean, unobstructed studio-view Stage A V3 visual audit sheets for ALL 20 clips."""

from __future__ import annotations

import os
os.environ["MUJOCO_GL"] = "egl"

from pathlib import Path
import mujoco
import numpy as np
from PIL import Image, ImageDraw

ALL_20 = [
    "c1_01", "c1_02", "c1_03", "c1_04", "c1_05", "c1_06", "c1_07", "c1_08",
    "t2_01", "t2_02", "t2_03", "t2_04", "t2_05", "t2_06",
    "t3_01", "t3_02", "t3_03", "t3_04", "t3_05", "t3_06",
]
REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = Path(os.environ.get("HMH_WORK_ROOT", os.environ.get("A3_E2E_WORK_ROOT", str(REPO_ROOT / "work"))))
STAGE_A_DIR = Path(os.environ.get("HMH_STAGE_A_OUT", str(WORK_ROOT / "stage_a_v3_all20")))
OUT_DIR = Path(os.environ.get("HMH_FIGURES_DIR", str(WORK_ROOT / "figures")))


def render_clip_strip(ep: str, fracs=(0.12, 0.40, 0.70, 0.99)):
    ref_dir = STAGE_A_DIR / ep / "reference_50hz"
    model = mujoco.MjModel.from_binary_path(str(ref_dir / "scene.mjb"))
    data = mujoco.MjData(model)
    z = np.load(ref_dir / "motion_50hz.npz", allow_pickle=True)
    jp = z["physical_joint_pos"]
    jnames = [str(x) for x in z["physical_joint_names"]]
    bnames = [str(x) for x in z["body_names"]]
    root_bid = bnames.index("pelvis")
    rpos = z["body_pos_w"][:, root_bid]
    rquat = z["body_quat_w"][:, root_bid]
    opos = z["object_pos_w"]
    oquat = z["object_quat_w"]
    T = len(jp)

    j_map = []
    for i, jn in enumerate(jnames):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{jn}")
        if jid >= 0:
            j_map.append((i, int(model.jnt_qposadr[jid])))

    robot_fj_adr = obj_fj_adr = obj_body_root = None
    for jid in range(model.njnt):
        if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            bid = int(model.jnt_bodyid[jid])
            bn = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
            adr = int(model.jnt_qposadr[jid])
            if bn.startswith("robot/") and robot_fj_adr is None:
                robot_fj_adr = adr
            else:
                obj_fj_adr = adr
                obj_body_root = bid

    # Hide walls/cabinets so full robot stance/knees/hands/object are 100% visible
    for gid in range(model.ngeom):
        bid = int(model.geom_bodyid[gid])
        bn = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").lower()
        gn = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
        is_robot = bn.startswith("robot/")
        is_obj = obj_body_root is not None and (bid == obj_body_root or model.body_rootid[bid] == obj_body_root)
        is_floor = (model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE) or ("floor" in gn) or ("ground" in gn)
        if not (is_robot or is_obj or is_floor):
            model.geom_rgba[gid, 3] = 0.0

    renderer = mujoco.Renderer(model, height=260, width=260)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    mid = T // 2
    qw, qx, qy, qz = rquat[mid]
    fx = 1 - 2 * (qy * qy + qz * qz)
    fy = 2 * (qx * qy + qw * qz)
    cam.azimuth = float(np.degrees(np.arctan2(fy, fx))) + 50.0
    cam.elevation = -12.0
    cam.distance = 2.25

    imgs = []
    for frac in fracs:
        t = min(T - 1, max(0, int(round(frac * (T - 1)))))
        data.qpos[:] = 0.0
        data.qpos[robot_fj_adr : robot_fj_adr + 3] = rpos[t]
        data.qpos[robot_fj_adr + 3 : robot_fj_adr + 7] = rquat[t]
        for si, qa in j_map:
            data.qpos[qa] = jp[t, si]
        data.qpos[obj_fj_adr : obj_fj_adr + 3] = opos[t]
        data.qpos[obj_fj_adr + 3 : obj_fj_adr + 7] = oquat[t]
        mujoco.mj_forward(model, data)
        cam.lookat[:] = [rpos[t, 0], rpos[t, 1], 0.80]
        renderer.update_scene(data, camera=cam)
        imgs.append((t, T, Image.fromarray(renderer.render())))
    renderer.close()
    return imgs


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    W, H = 260, 260
    # Split into 3 clean sheets: c1 (8 rows), t2 (6 rows), t3 (6 rows)
    groups = [("c1_all8", ALL_20[:8]), ("t2_all6", ALL_20[8:14]), ("t3_all6", ALL_20[14:])]
    for name, eps in groups:
        canvas = Image.new("RGB", (W * 4, H * len(eps)), (20, 20, 20))
        draw = ImageDraw.Draw(canvas)
        for ri, ep in enumerate(eps):
            imgs = render_clip_strip(ep)
            for ci, (t, T, im) in enumerate(imgs):
                x, y = ci * W, ri * H
                canvas.paste(im, (x, y))
                draw.rectangle([x + 2, y + 2, x + 150, y + 20], fill=(0, 0, 0))
                draw.text((x + 6, y + 4), f"{ep} V3 f={t}/{T}", fill=(120, 255, 160))
        out = OUT_DIR / f"stage_a_v3_{name}.jpg"
        canvas.save(out, quality=90)
        print("Saved:", out)


if __name__ == "__main__":
    main()
