"""Close-up review of native OmniHands in the actual task object frame."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from human2robot.data.contracts import load_task
from human2robot.scene.builder import object_spec

from .assets import OUTPUT


def render(source, hand_path, output, frames=None):
    task = load_task(source)
    hands = dict(np.load(hand_path))
    if frames is not None:
        count = len(hands["frames"])
        hands = {k: v[frames] if v.ndim > 0 and len(v) == count else v for k, v in hands.items()}
    spec = mujoco.MjSpec()
    spec.visual.headlight.ambient = [0.6, 0.6, 0.6]
    spec.visual.headlight.diffuse = [0.7, 0.7, 0.7]
    entities = {s: mujoco.MjSpec.from_file(str(OUTPUT / f"{s}_hand.xml")) for s in ("left", "right")}
    entities[task.object.name] = object_spec(task.object)
    for name, child in entities.items():
        spec.attach(child, prefix=name + "/", frame=spec.worldbody.add_frame())
    model = spec.compile()
    model.vis.global_.offheight = model.vis.global_.offwidth = 800
    data = mujoco.MjData(model)
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    for g in range(model.ngeom):
        if model.geom(g).name.startswith(task.object.name + "/") and model.geom_group[g] == 2:
            model.geom_rgba[g] = [0.62, 0.68, 0.75, 1]
    output.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, 800, 800) as renderer:
        for frame, fid in enumerate(hands["frames"]):
            for side in ("left", "right"):
                a = model.joint(side + "/hand_free_joint").qposadr[0]
                data.qpos[a : a + 7] = hands[side + "_qpos"][frame, :7]
                for k, name in enumerate(hands[side + "_joint_names"]):
                    data.qpos[model.joint(side + "/" + name).qposadr[0]] = hands[side + "_qpos"][frame, 7 + k]
            a = model.joint(task.object.name + "/" + task.object.free_joint).qposadr[0]
            data.qpos[a : a + 7] = hands["object_qpos"][frame]
            mujoco.mj_forward(model, data)
            points = np.vstack([hands[side + "_qpos"][frame, :3] for side in ("left", "right")])
            center = points.mean(0)
            distance = max(0.65, np.linalg.norm(points[0] - points[1]) * 2.2)
            canvas = Image.new("RGB", (1600, 1660), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text(
                (15, 12),
                f"A3 Ultra native OmniHand / source frame {fid} / physical mimic linkage",
                fill="black",
            )
            for k, angle in enumerate((0, 90, 180, 270)):
                camera = mujoco.MjvCamera()
                camera.lookat[:] = center
                camera.distance = distance
                camera.azimuth = angle
                camera.elevation = -25
                renderer.update_scene(data, camera, option)
                canvas.paste(Image.fromarray(renderer.render()), (800 * (k % 2), 40 + 810 * (k // 2)))
            canvas.save(output / f"frame_{int(fid):04d}.png")
            for side in ("left", "right"):
                pose = hands[side + "_qpos"][frame]
                rotation = Rotation.from_quat(pose[3:7], scalar_first=True).as_matrix()
                close = Image.new("RGB", (1600, 1660), "white")
                ImageDraw.Draw(close).text(
                    (15, 12), f"{side} native hand / frame {fid} / opaque object", fill="black"
                )
                for k, angle in enumerate((0, 90, 180, 270)):
                    camera = mujoco.MjvCamera()
                    camera.lookat[:] = pose[:3] + rotation @ np.array([0.12, 0, 0])
                    camera.distance = 0.48
                    camera.azimuth = angle
                    camera.elevation = -25
                    renderer.update_scene(data, camera, option)
                    close.paste(Image.fromarray(renderer.render()), (800 * (k % 2), 40 + 810 * (k // 2)))
                close.save(output / f"frame_{int(fid):04d}_{side}.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", type=Path)
    p.add_argument("hands", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--frames", type=int, nargs="+")
    args = p.parse_args()
    render(args.task, args.hands, args.output, args.frames)
