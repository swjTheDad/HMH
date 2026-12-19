"""Render the downloaded robot and inspect its dimensions in MuJoCo."""

import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .assets import OUTPUT, save


def inspect(output=None):
    if output is None:
        work = Path(os.environ.get("HMH_WORK_ROOT", str(Path(__file__).resolve().parents[2] / "work")))
        output = work / "asset_review"
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    spec = mujoco.MjSpec.from_file(str(OUTPUT / "robot.xml"))
    spec.worldbody.add_geom(
        name="terrain", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1], rgba=[0.24, 0.27, 0.3, 1]
    )
    model = spec.compile()
    model.vis.global_.offwidth = model.vis.global_.offheight = 800
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    foot = [
        i for i in range(model.ngeom) if "foot" in model.geom(i).name and "collision" in model.geom(i).name
    ]
    data.qpos[2] -= min(data.geom_xpos[i, 2] - model.geom_size[i, 0] for i in foot)
    mujoco.mj_forward(model, data)
    vertices = []
    for i in range(model.ngeom):
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_group[i] == 2:
            mesh = int(model.geom_dataid[i])
            start = model.mesh_vertadr[mesh]
            count = model.mesh_vertnum[mesh]
            vertices.extend(
                model.mesh_vert[start : start + count] @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i]
            )
    vertices = np.array(vertices)
    center = (vertices.min(0) + vertices.max(0)) / 2
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    canvas = Image.new("RGB", (1600, 840), "white")
    with mujoco.Renderer(model, 800, 800) as renderer:
        for k, angle in enumerate((0, 90)):
            camera = mujoco.MjvCamera()
            camera.lookat[:] = center
            camera.distance = 2.65
            camera.elevation = -12
            camera.azimuth = angle
            renderer.update_scene(data, camera, options)
            canvas.paste(Image.fromarray(renderer.render()), (k * 800, 40))
    ImageDraw.Draw(canvas).text(
        (15, 12), "Official A3 Ultra T3.0 / grounded zero joint pose / native linked OmniHands", fill="black"
    )
    canvas.save(output / "robot.png")
    report = {
        "visual_bounds_m": [vertices.min(0).tolist(), vertices.max(0).tolist()],
        "visual_height_m": float(np.ptp(vertices[:, 2])),
        "grounded_root": data.qpos[:7].tolist(),
        "manifest": str(OUTPUT / "manifest.json"),
    }
    save(output / "dimensions.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    inspect()
