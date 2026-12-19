"""Offscreen MuJoCo rendering for human evidence and every robot stage."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from human2robot.data.transforms import save_json
from human2robot.scene.builder import environment_spec, object_spec
from human2robot.scene.constraints import load_model


def camera_for(points, view="overview"):
    lo, hi = np.min(points, axis=0), np.max(points, axis=0)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (lo + hi) / 2
    camera.distance = max(2.5, float(np.linalg.norm(hi - lo)) * 1.2)
    camera.azimuth = {"overview": 135, "side": 45, "front": 225}.get(view, 135)
    camera.elevation = -18
    return camera


def label(frame, text):
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 28), fill=(20, 24, 30))
    draw.text((8, 8), text, fill="white")
    return np.asarray(image)


def human_scene(task, vertices, faces):
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.worldbody.add_geom(
        name="terrain", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(100, 100, 0.1), rgba=(0.24, 0.3, 0.33, 1)
    )
    spec.worldbody.add_light(pos=(0, 0, 6), dir=(0, 0, -1), type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    for name, entity in [
        (task.object.name, object_spec(task.object)),
        *[(e.name, environment_spec(e)) for e in task.environment],
    ]:
        spec.attach(entity, prefix=name + "/", frame=spec.worldbody.add_frame())
    spec.add_mesh(name="human", uservert=vertices.ravel().tolist(), userface=faces.ravel().tolist())
    spec.worldbody.add_body(name="human").add_geom(
        name="human",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="human",
        contype=0,
        conaffinity=0,
        rgba=(0.64, 0.76, 0.86, 1),
        density=0,
    )
    return spec.compile()


def render_human(task, output, *, video=True, samples=12):
    """Primary LLM evidence: metric digital human, object, and actual scene."""
    if task.inputs.human_mesh is None:
        raise ValueError("human_mesh is required for primary visual evidence")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    human = np.load(task.inputs.human_mesh)
    obj = np.load(task.inputs.object_motion)
    vertices = human["vertices"]
    faces = human["faces"]
    model = human_scene(task, vertices[0], faces)
    data = mujoco.MjData(model)
    mid = model.mesh("human").id
    start = int(model.mesh_vertadr[mid])
    n = int(model.mesh_vertnum[mid])
    # MuJoCo recenters/reorients mesh vertices at compile time.
    rotation = Rotation.from_quat(model.mesh_quat[mid][[1, 2, 3, 0]]).as_matrix()
    origin = model.mesh_pos[mid].copy()
    camera = camera_for(vertices[:, ::100].reshape(-1, 3))
    adr = (
        int(model.joint(task.object.name + "/" + task.object.free_joint).qposadr[0])
        if task.object.free_joint
        else None
    )
    indices = set(np.linspace(0, len(vertices) - 1, min(samples, len(vertices)), dtype=int).tolist())
    writer = (
        imageio.get_writer(output / "human.mp4", fps=task.fps, codec="libx264", quality=8) if video else None
    )
    evidence = []
    pictures = []
    import trimesh

    with mujoco.Renderer(model, height=544, width=960) as renderer:
        for i in range(len(vertices)) if video else sorted(indices):
            model.mesh_vert[start : start + n] = (vertices[i] - origin) @ rotation
            mesh = trimesh.Trimesh(vertices=vertices[i], faces=faces, process=False)
            na = int(model.mesh_normaladr[mid])
            nn = int(model.mesh_normalnum[mid])
            if nn == n:
                model.mesh_normal[na : na + nn] = mesh.vertex_normals @ rotation
            renderer._gl_context.make_current()
            mujoco.mjr_uploadMesh(model, renderer._mjr_context, mid)
            if adr is not None:
                data.qpos[adr : adr + 7] = obj["qpos"][i]
            for j, name in enumerate(task.object.articulated_joint_names):
                data.qpos[model.joint(task.object.name + "/" + name).qposadr[0]] = obj["joint_pos"][i, j]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            frame = label(
                renderer.render(), f"{task.name} | human evidence | sample {i} | {i / task.fps:.2f}s"
            )
            if writer:
                writer.append_data(frame)
            if i in indices:
                name = f"human_{i:06d}"
                path = output / (name + ".png")
                Image.fromarray(frame).save(path)
                evidence.append(
                    {
                        "id": name,
                        "path": str(path),
                        "sample": i,
                        "time_s": i / task.fps,
                        "kind": "digital_human_scene",
                    }
                )
                pictures.append(Image.fromarray(frame).resize((480, 270)))
    if writer:
        writer.close()
    sheet = Image.new("RGB", (480 * 3, 270 * ((len(pictures) + 2) // 3)))
    for i, p in enumerate(pictures):
        sheet.paste(p, ((i % 3) * 480, (i // 3) * 270))
    sheet.save(output / "contact_sheet.jpg")
    save_json(output / "evidence.json", evidence)
    return evidence


def render_motion(
    scene, motion, output, *, title="robot", view="overview", fps=None, max_frames=None, focus_body=None
):
    model = load_model(scene)
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 960
    model.vis.headlight.active = 1
    model.vis.headlight.ambient[:] = (0.5, 0.5, 0.5)
    model.vis.headlight.diffuse[:] = (0.8, 0.8, 0.8)
    data = mujoco.MjData(model)
    arrays = dict(np.load(motion)) if str(motion).endswith(".npz") else {"qpos": np.load(motion)}
    q = arrays["qpos"]
    fps = float(fps or arrays.get("fps", 50))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    points = []
    for row in q[:: max(1, len(q) // 20)]:
        data.qpos[:] = row
        mujoco.mj_forward(model, data)
        points.extend(data.xpos[1:])
    camera = camera_for(np.asarray(points), view)
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    with (
        mujoco.Renderer(model, height=544, width=960) as renderer,
        imageio.get_writer(output, fps=fps, codec="libx264", quality=8) as writer,
    ):
        for i, row in enumerate(q[:max_frames]):
            data.qpos[:] = row
            for key in ("mocap_pos", "mocap_quat"):
                if key in arrays:
                    getattr(data, key)[:] = arrays[key][i]
            mujoco.mj_forward(model, data)
            if focus_body:
                camera.lookat[:] = data.body(focus_body).xpos
                camera.distance = 1.2
                camera.elevation = -30
            renderer.update_scene(data, camera=camera, scene_option=options)
            frame = label(renderer.render(), f"{title} | sample {i} | {i / fps:.2f}s")
            writer.append_data(frame)
            if i in (0, len(q) // 2, len(q) - 1):
                Image.fromarray(frame).save(output.with_name(output.stem + f"_{i:06d}.png"))
    return output
