"""Render Stage B closed-loop physical rollouts and Stage A references in dressed PBR rooms."""

from __future__ import annotations

import argparse
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from campaign_paths import (
    CLIPS,
    EPISODES,
    RUNS,
    SCRIPTS,
    SM,
    SOURCE,
    SUITES,
    campaign_env,
    read_json,
    write_json,
)
from mjlab.scene import Scene
from PIL import Image, ImageDraw
from supermimic.scripts.eval_objwm_a3 import FAILURE_TERMS
from supermimic.tasks.a3.assets import a3_native_spec, environment_spec, object_spec
from supermimic.tasks.a3.env_cfg import A3Clip, a3_objwm_env_cfg

from tasks.agibot_a3.room_camera import camera_for_room, lookat, update_sightline_room_alpha


def resolve_room_dir(clip: A3Clip) -> Path | None:
    """Use the measured environment paths stored in the clip to locate its visual assets."""
    packages = {Path(item["xml"]).resolve().parent for item in clip.environment}
    dressed = sorted(folder for folder in packages if (folder / "aesthetics.json").is_file())
    if len(dressed) > 1:
        raise ValueError(f"The environment refers to multiple room appearance packages: {dressed}")
    return dressed[0] if dressed else None


def _free_joint_qposadr(model: mj.MjModel, prefix: str) -> int:
    for j in range(model.njnt):
        if int(model.jnt_type[j]) == int(mj.mjtJoint.mjJNT_FREE):
            jname = model.joint(j).name or ""
            bname = model.body(int(model.jnt_bodyid[j])).name or ""
            if jname.startswith(prefix) or bname.startswith(prefix):
                return int(model.jnt_qposadr[j])
    raise KeyError(f"No free joint found for prefix {prefix!r}")


def build_dressed_scene_model(
    clip: A3Clip,
    phys_model: mj.MjModel,
    joint_names: list[str],
    *,
    offwidth: int = 1280,
    offheight: int = 720,
) -> tuple[mj.MjModel, list[int], tuple[np.ndarray, np.ndarray]]:
    """Build PBR-dressed MuJoCo visual model (`textures + 4096 soft shadows + 4x MSAA`) and qpos mapper."""
    room_dir = resolve_room_dir(clip)
    spec = mj.MjSpec()
    spec.option.timestep = 0.005
    spec.worldbody.add_geom(
        name="terrain",
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=(16.0, 16.0, 0.1) if room_dir is not None else (100.0, 100.0, 0.1),
        contype=0,
        conaffinity=0,
        rgba=(1.0, 1.0, 1.0, 1.0) if room_dir is not None else (0.20, 0.28, 0.36, 1.0),
    )
    spec.attach(a3_native_spec(), prefix="robot/", frame=spec.worldbody.add_frame())
    spec.attach(object_spec(clip.object), prefix=f"{clip.object.name}/", frame=spec.worldbody.add_frame())
    for item in clip.environment:
        xml_vis = (
            str(room_dir / f"{item['name']}.xml")
            if (room_dir is not None and (room_dir / f"{item['name']}.xml").is_file())
            else item["xml"]
        )
        espec = environment_spec(xml_vis, item["name"])
        yaw = float(item.get("yaw", 0.0))
        b0 = list(espec.worldbody.bodies)[0]
        b0.pos = tuple(float(x) for x in item.get("position", (0.0, 0.0, 0.0)))
        b0.quat = (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))
        spec.attach(espec, prefix=f"{item['name']}/", frame=spec.worldbody.add_frame())

    if room_dir is not None:
        from tasks.agibot_a3.scene_agent.compiler import dress_scene_spec

        dress_scene_spec(spec, room_dir, obj_name=clip.object.name, shadowsize=4096, offsamples=4)

    spec.visual.global_.offwidth = max(int(offwidth), 960)
    spec.visual.global_.offheight = max(int(offheight), 720)
    vis_model = spec.compile()
    vis_model.vis.global_.offwidth = max(int(vis_model.vis.global_.offwidth), int(offwidth), 960)
    vis_model.vis.global_.offheight = max(int(vis_model.vis.global_.offheight), int(offheight), 720)

    env_prefixes = tuple(f"{item['name']}/" for item in clip.environment)
    obs_gids: list[int] = []
    for g in range(vis_model.ngeom):
        gname = vis_model.geom(g).name or ""
        bname = vis_model.body(int(vis_model.geom_bodyid[g])).name or ""
        if bname.startswith("robot/") and ("camera" in gname or "camera" in bname) and "hand" in gname:
            vis_model.geom_rgba[g, 3] = 0.45
        if env_prefixes and (gname.startswith(env_prefixes) or bname.startswith(env_prefixes)):
            if int(vis_model.geom_group[g]) != 3 and int(vis_model.geom_contype[g]) == 0:
                obs_gids.append(g)

    # Exact qpos index mapping from `phys_model` -> `vis_model`:
    src_idx: list[int] = []
    dst_idx: list[int] = []
    sr_r = _free_joint_qposadr(phys_model, "robot/")
    ds_r = _free_joint_qposadr(vis_model, "robot/")
    src_idx.extend(range(sr_r, sr_r + 7))
    dst_idx.extend(range(ds_r, ds_r + 7))

    for jn in joint_names:
        src_idx.append(int(phys_model.joint("robot/" + jn).qposadr[0]))
        dst_idx.append(int(vis_model.joint("robot/" + jn).qposadr[0]))

    obj_jname = f"{clip.object.name}/{clip.object.free_joint}"
    sr_o = int(phys_model.joint(obj_jname).qposadr[0])
    ds_o = int(vis_model.joint(obj_jname).qposadr[0])
    src_idx.extend(range(sr_o, sr_o + 7))
    dst_idx.extend(range(ds_o, ds_o + 7))

    return vis_model, obs_gids, (np.asarray(src_idx, dtype=np.int32), np.asarray(dst_idx, dtype=np.int32))


def map_qpos_seq(
    q_phys: np.ndarray,
    vis_model: mj.MjModel,
    qmap: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    src_idx, dst_idx = qmap
    out = np.tile(vis_model.qpos0, (len(q_phys), 1))
    out[:, dst_idx] = q_phys[:, src_idx]
    return out


def make_visual_scene_option() -> mj.MjvOption:
    s_opt = mj.MjvOption()
    s_opt.geomgroup[3] = 0  # Hide group=3 CoACD/box collision hulls
    return s_opt


def render_paired_room(
    model,
    clip,
    q,
    ref,
    info,
    path,
    world,
    policy="zero residual, Warp CPU",
    camera=None,
    obs_gids=None,
):
    if camera is None:
        camera = camera_for_room(model, q, ref, clip)
    write_json(path.parent / "render_camera.json", camera)
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = camera["azimuth"], camera["elevation"], camera["distance"]
    s_opt = make_visual_scene_option()
    d = mj.MjData(model)
    obj_body = f"{clip.object.name}/{clip.object.body}"
    target_bids = [
        model.body(n).id
        for n in ("robot/torso_link", "robot/left_wrist_yaw_link", "robot/right_wrist_yaw_link", obj_body)
    ]
    gids = list(obs_gids or [])

    with mj.Renderer(model, 480, 640) as renderer, imageio.get_writer(
        path, fps=clip.fps, quality=8, macro_block_size=8
    ) as writer:
        for i in range(len(q)):
            canvas = Image.new("RGB", (1280, 520), (20, 20, 20))
            draw = ImageDraw.Draw(canvas)
            for left, pose, label in (
                (0, q[i], f"PHYSICS ({policy}) world {world}"),
                (640, ref[i], "REFERENCE (Stage A, kinematic)"),
            ):
                d.qpos[:] = pose
                mj.mj_forward(model, d)
                cam.lookat[:] = lookat(d.xpos[model.body("robot/pelvis").id])
                update_sightline_room_alpha(model, d, gids, cam, target_bids)
                renderer.update_scene(d, cam, scene_option=s_opt)
                canvas.paste(Image.fromarray(renderer.render()), (left, 0))
                draw.rectangle([left, 0, left + 639, 22], fill=(0, 0, 0))
                draw.text(
                    (left + 6, 5),
                    f"{label}  step={i:04d}  clip frame={int(info['frame'][i]+1):04d}  {i/clip.fps:.2f} s",
                )
            draw.text(
                (8, 486),
                f"{clip.episode}  object error {100*info['object_pos'][i]:.1f} cm, {np.rad2deg(info['object_rot'][i]):.0f} deg"
                f"   L/R contact {info['contact_left'][i]:.0f}/{info['contact_right'][i]:.0f}"
                f"   L/R phase {info['phase_left'][i]:.0f}/{info['phase_right'][i]:.0f}   {info['flag'][i]}",
            )
            writer.append_data(np.asarray(canvas))


def render(ep, result_set="eval_zero_s2", make_sheets=True, *, clip_path=None, out=None, label=None, seed=None):
    out = Path(out) if out is not None else RUNS / result_set / ep
    clip = A3Clip.load(clip_path or (CLIPS / ep / "clip.json"))
    metrics = read_json(out / "metrics.json")
    n_envs = int(metrics["num_envs"])
    assert (
        metrics["env_seed"] == (seed if seed is not None else 1 if result_set == "pilot_s1" else 3 if result_set == "eval_s3_best" else 2)
        and metrics["no_object_teleport"] is True
        and len(metrics["object_writes_during_episode"]) == n_envs
        and all(x == 0 for x in metrics["object_writes_during_episode"])
    )
    if result_set == "eval_zero_s2":
        assert metrics["policy"] == "zero"
        label = label or "zero residual, Warp"
    else:
        assert metrics["policy"] in ("learned", "learned_ema")
        ema_tag = " EMA" if metrics["policy"] == "learned_ema" else ""
        stage_tag = "v5 Polish" if "polish" in result_set else ("v5 Best" if "best" in result_set else "v5 Phase1")
        label = label or f"{stage_tag}{ema_tag}, Warp CUDA"
    vi = metrics["video_env"]
    cfg = a3_objwm_env_cfg(clip, play=True)
    phys_model = Scene(cfg.scene, "cpu").compile()
    cfg.sim.mujoco.apply(phys_model)
    with np.load(out / "rollout.npz") as z, np.load(clip.motion_file) as motion:
        j_names = motion["joint_names"].tolist()
        vis_model, obs_gids, qmap = build_dressed_scene_model(clip, phys_model, j_names)
        q_phys = z["qpos_all"][:, vi]
        fr = np.minimum(z["frame"][vi].astype(int) + 1, clip.frames - 1)
        ref_phys = np.tile(q_phys[0], (len(q_phys), 1))
        root = _free_joint_qposadr(phys_model, "robot/")
        ref_phys[:, root:root + 3] = motion["root_pos_w"][fr]
        ref_phys[:, root + 3:root + 7] = motion["root_quat_w"][fr]
        adr = [phys_model.joint("robot/" + n).qposadr[0] for n in j_names]
        ref_phys[:, adr] = motion["joint_pos"][fr]
        j = int(phys_model.joint(f"{clip.object.name}/{clip.object.free_joint}").qposadr[0])
        ref_phys[:, j : j + 3], ref_phys[:, j + 3 : j + 7] = motion["object_pos_w"][fr], motion["object_quat_w"][fr]

        q_vis = map_qpos_seq(q_phys, vis_model, qmap)
        ref_vis = map_qpos_seq(ref_phys, vis_model, qmap)
        cam_cfg = camera_for_room(phys_model, q_phys, ref_phys, clip)

        info = {
            k: z[k][vi]
            for k in ("frame", "object_pos", "object_rot", "contact_left", "contact_right", "phase_left", "phase_right")
        }
        flags = {
            term: z["flag_" + term][vi]
            for term in FAILURE_TERMS
            if ("flag_" + term) in z
        }
        info["flag"] = [",".join(term for term, mask in flags.items() if mask[t]) for t in range(len(q_phys))]
        path = out / f"{ep}_physics_vs_reference.mp4"
        render_paired_room(vis_model, clip, q_vis, ref_vis, info, path, vi, label, camera=cam_cfg, obs_gids=obs_gids)
    if not make_sheets:
        return
    wrapper = SOURCE / "bin/video-sheets"
    subprocess.run([wrapper, path, out / "sheets"], env=campaign_env(), cwd=out, check=True)


def job(ep):
    out = RUNS / "eval_zero_s2" / ep
    with (out / "render.log").open("w") as log:
        env = campaign_env()
        env.update(
            CUDA_VISIBLE_DEVICES="",
            LIBGL_ALWAYS_SOFTWARE="1",
            EGL_PLATFORM="surfaceless",
            __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/50_mesa.json",
            LP_NUM_THREADS="3",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        subprocess.run(
            [SM, SCRIPTS / "render_zero.py", "--episode", ep], env=env, cwd=out, check=True, stdout=log, stderr=subprocess.STDOUT
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episode", choices=EPISODES)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--family", choices=tuple(SUITES.keys()))
    p.add_argument("--result-set", choices=("pilot_s1", "eval_zero_s2", "eval_s2", "eval_s2_polish", "eval_s2_best", "eval_s3_best"))
    p.add_argument("--skip-sheets", action="store_true")
    args = p.parse_args()
    if args.episode:
        render(args.episode, args.result_set or "eval_zero_s2", not args.skip_sheets)
    else:
        if args.result_set or args.skip_sheets:
            p.error("--result-set and --skip-sheets require --episode")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            episodes = EPISODES if args.family is None else list(SUITES[args.family])
            list(pool.map(job, episodes))
