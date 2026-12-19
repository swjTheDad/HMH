"""Render Stage A references as labelled contact sheets (one row per trajectory, same scene and cameras).

Usage:
  render_reference_sheet.py OUT.jpg LABEL=REFERENCE_DIR [LABEL=REFERENCE_DIR ...] [--frames N]

Each REFERENCE_DIR holds `scene.mjb` (or its `.zip`/`.xml` sibling) and `robot_reference.npz`. The scene of
the first directory is used for every row, so rows differ only in the robot motion.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from tasks.agibot_a3.assets import load_a3_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("rows", nargs="+", help="LABEL=REFERENCE_DIR")
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--select", type=int, nargs="*", default=None, help="explicit frame indices")
    parser.add_argument("--azimuth", type=float, nargs="*", default=[130.0])
    parser.add_argument("--elevation", type=float, default=-12.0)
    parser.add_argument("--distance", type=float, default=2.6)
    parser.add_argument("--width", type=int, default=400)
    parser.add_argument("--height", type=int, default=420)
    args = parser.parse_args()

    rows = [(spec.split("=", 1)[0], Path(spec.split("=", 1)[1])) for spec in args.rows]
    model = load_a3_model(rows[0][1] / "scene.mjb")
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
    data = mujoco.MjData(model)
    pelvis = model.body("robot/pelvis").id
    trajectories = [np.load(directory / "robot_reference.npz")["qpos"] for _, directory in rows]
    count = min(len(q) for q in trajectories)
    frames = args.select if args.select else np.linspace(0, count - 1, args.frames, dtype=int).tolist()

    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    tiles = []
    for azimuth in args.azimuth:
        for (label, _), qpos in zip(rows, trajectories):
            strip = []
            for frame in frames:
                data.qpos[:] = qpos[frame]
                mujoco.mj_forward(model, data)
                camera.lookat[:] = [data.xpos[pelvis, 0], data.xpos[pelvis, 1], 0.75]
                camera.distance, camera.azimuth, camera.elevation = args.distance, azimuth, args.elevation
                renderer.update_scene(data, camera=camera)
                image = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, args.width, 16), fill=(0, 0, 0))
                draw.text((4, 3), f"{label}  f={frame}  az={int(azimuth)}", fill=(255, 255, 0))
                strip.append(image)
            tiles.append(strip)
    renderer.close()
    sheet = Image.new("RGB", (args.width * len(frames), args.height * len(tiles)))
    for r, strip in enumerate(tiles):
        for c, image in enumerate(strip):
            sheet.paste(image, (c * args.width, r * args.height))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, quality=88)
    print(f"{args.out}: {len(tiles)} rows x {len(frames)} frames {frames}")


if __name__ == "__main__":
    main()
