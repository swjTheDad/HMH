"""Hand close-ups and feet/collision inspection use the actual compiled scene."""

from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image

from human2robot.scene.constraints import load_model

from .render import label


def render_details(task, scene, motion, output, *, views=("hands", "feet", "collision")):
    if not set(views) <= {"hands", "feet", "collision"}:
        raise ValueError("Unknown detail view")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model = load_model(scene)
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 960
    model.vis.headlight.active = 1
    model.vis.headlight.ambient[:] = (0.5, 0.5, 0.5)
    model.vis.headlight.diffuse[:] = (0.8, 0.8, 0.8)
    data = mujoco.MjData(model)
    arrays = np.load(motion)
    fps = float(arrays["fps"])
    q = arrays["qpos"]
    original_rgba = model.geom_rgba.copy()
    physical = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    for view in views:
        model.geom_rgba[:] = original_rgba
        options = mujoco.MjvOption()
        options.geomgroup[3] = view == "collision"
        camera = mujoco.MjvCamera()
        camera.azimuth = 135
        camera.elevation = -20
        camera.distance = 1.1 if view == "hands" else 1.6
        if view == "collision":
            camera.distance = 2.8
            # Collision hulls are normally transparent, including the CoACD pieces.
            # Reveal the compiled geometry without changing any collision settings.
            model.geom_rgba[~physical, 3] = 0.12
            hidden_hulls = physical & (original_rgba[:, 3] < 0.1)
            model.geom_rgba[hidden_hulls] = (0.15, 0.85, 0.65, 0.65)
            options.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            options.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False  # FK has no physical contact force.
        with (
            mujoco.Renderer(model, height=544, width=960) as renderer,
            imageio.get_writer(output / (view + ".mp4"), fps=fps, codec="libx264", quality=8) as writer,
        ):
            for i, row in enumerate(q):
                data.qpos[:] = row
                for key in ("mocap_pos", "mocap_quat"):
                    if key in arrays:
                        getattr(data, key)[:] = arrays[key][i]
                mujoco.mj_forward(model, data)
                names = [
                    "robot/" + s + ("_xhand_base" if view == "hands" else "_ankle_roll_link")
                    for s in ("left", "right")
                ]
                camera.lookat[:] = np.mean([data.body(n).xpos for n in names], axis=0)
                if view == "collision":
                    camera.lookat[2] += 0.65
                renderer.update_scene(data, camera=camera, scene_option=options)
                detail = "physical geometry + contact points" if view == "collision" else view
                frame = label(
                    renderer.render(), f"{task.name} | {detail} | {i / fps:.2f}s | kinematic replay"
                )
                writer.append_data(frame)
                if i in (0, len(q) // 2, len(q) - 1):
                    Image.fromarray(frame).save(output / (view + f"_{i:06d}.png"))
