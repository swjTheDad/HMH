"""Scene entities are built once and instantiated independently in every world."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from human2robot.assets.robot_spec import robot_spec
from human2robot.scene.rigid_object import rigid_object_spec


def _inline_spec_meshes(spec: mujoco.MjSpec, xml_path: Path) -> None:
    """Embed mesh files referenced by an XML spec so attach/to_zip stay portable."""
    meshdir = Path(spec.meshdir) if spec.meshdir else Path(".")
    if not meshdir.is_absolute():
        meshdir = xml_path.parent / meshdir
    assets = dict(spec.assets) if spec.assets else {}
    for m in spec.meshes:
        if not m.file or m.file in assets:
            continue
        p = Path(m.file)
        if not p.is_absolute():
            p = meshdir / p
        assets[m.file] = p.resolve().read_bytes()
    if assets:
        spec.assets = assets
        spec.meshdir = ""


def object_spec(config):
    if config.xml:
        xml_path = Path(config.xml).resolve()
        spec = mujoco.MjSpec.from_file(str(xml_path))
        _inline_spec_meshes(spec, xml_path)
        # The object's own XML expresses articulation and local geometry.
        for key in list(spec.keys):
            spec.delete(key)
        if not np.isclose(spec.compile().body_mass.sum(), config.mass_kg, rtol=1e-4):
            raise ValueError("Object XML mass differs from mass_kg; correct its inertial model explicitly")
        if len(spec.actuators):
            raise ValueError(
                "Object actuators need an explicit control adapter; passive joints are supported"
            )
    else:
        return rigid_object_spec(config)
    return spec


def environment_spec(config, *, mocap=True):
    if config.kind == "xml":
        spec = mujoco.MjSpec.from_file(str(config.xml))
        if len(spec.joints) or len(spec.actuators):
            raise ValueError("Environment XML must be rigid; articulation belongs in an object adapter")
        bodies = list(spec.worldbody.bodies)
        if len(bodies) != 1:
            raise ValueError("Environment XML requires exactly one root body")
        bodies[0].mocap = mocap
        bodies[0].name = config.name
        bodies[0].pos = config.position
        bodies[0].quat = (np.cos(config.yaw / 2), 0, 0, np.sin(config.yaw / 2))
        return spec
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(
        name=config.name,
        pos=config.position,
        quat=(np.cos(config.yaw / 2), 0, 0, np.sin(config.yaw / 2)),
        mocap=mocap,
    )
    kwargs = dict(
        type=mujoco.mjtGeom.mjGEOM_BOX, contype=1, conaffinity=3, friction=config.friction, condim=3, group=2
    )
    half = np.asarray(config.half_size)
    if config.kind == "box":
        body.add_geom(name=config.name + "_box", size=half, rgba=(0.38, 0.25, 0.14, 1), **kwargs)
    else:
        body.add_geom(
            name=config.name + "_top",
            pos=(0, 0, config.top_z - half[2]),
            size=half,
            rgba=(0.38, 0.25, 0.14, 1),
            **kwargs,
        )
        height = config.top_z - 2 * half[2]
        for i, (x, y) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
            body.add_geom(
                name=f"{config.name}_leg_{i}",
                pos=(
                    x * (half[0] - config.leg_edge_inset),
                    y * (half[1] - config.leg_edge_inset),
                    height / 2,
                ),
                size=(config.leg_half_width, config.leg_half_width, height / 2),
                rgba=(0.22, 0.24, 0.26, 1),
                **kwargs,
            )
    return spec


def build_scene(task, *, repaired_collision=True):
    """Build an offline FK scene with the same entity names and physical geometry."""
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.005
    spec.worldbody.add_geom(
        name="terrain",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(100, 100, 0.1),
        contype=1,
        conaffinity=3,
        friction=(1, 0.005, 0.0001),
        rgba=(0.2, 0.3, 0.4, 1),
    )
    entities = {
        "robot": robot_spec(task.robot, repaired_collision=repaired_collision),
        task.object.name: object_spec(task.object),
    }
    entities.update({e.name: environment_spec(e) for e in task.environment})
    for name, entity in entities.items():
        frame = spec.worldbody.add_frame()
        spec.attach(entity, prefix=name + "/", frame=frame)
    return spec


def initialize_motion(task, output: Path):
    """Assemble human-independent robot neutral states plus object/hand motion.

    This permits a new task to start without any previous robot body trajectory.
    Omni replaces the body's initial columns; object and fingers stay explicit.
    """
    from human2robot.data.transforms import save_json
    from human2robot.hands.retarget_and_optimize import LEFT_ACTIVE, RIGHT_ACTIVE

    if (output / "scene.mjb").exists():
        raise FileExistsError("Scene output exists; select a new directory")
    spec = build_scene(task, repaired_collision=False)
    model = spec.compile()
    human = np.load(task.inputs.human_motion)
    obj = np.load(task.inputs.object_motion)
    if task.inputs.hand_trajectory is None:
        raise ValueError("Run X-Hand optimization before scene initialization")
    hands = np.load(task.inputs.hand_trajectory)
    q = np.tile(model.qpos0, (len(human["frames"]), 1))
    if len(obj["qpos"]) != len(q) or len(hands["frames"]) != len(q):
        raise ValueError("Human, object and hand timelines differ")
    if task.object.free_joint:
        a = model.joint(task.object.name + "/" + task.object.free_joint).qposadr[0]
        q[:, a : a + 7] = obj["qpos"]
    for side, names in [("left", LEFT_ACTIVE), ("right", RIGHT_ACTIVE)]:
        ids = [model.joint("robot/" + name).qposadr[0] for name in names]
        q[:, ids] = hands["sim_" + side + "_qpos"][:, 7:]
    if task.object.articulated_joint_names:
        if tuple(obj["joint_names"]) != task.object.articulated_joint_names:
            raise ValueError("Object joint ordering differs from scene configuration")
        for i, name in enumerate(task.object.articulated_joint_names):
            q[:, model.joint(task.object.name + "/" + name).qposadr[0]] = obj["joint_pos"][:, i]
    output.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(model, str(output / "scene.mjb"))
    spec.to_zip(str(output / "scene.zip"))
    from human2robot.scene.archive import load_scene_spec

    load_scene_spec(output / "scene.zip", archive_copy=output / "scene.zip")
    data = mujoco.MjData(model)
    np.savez_compressed(
        output / "scene_motion.npz",
        qpos=q,
        frames=human["frames"],
        fps=task.fps,
        mocap_pos=np.tile(data.mocap_pos, (len(q), 1, 1)),
        mocap_quat=np.tile(data.mocap_quat, (len(q), 1, 1)),
    )

    from human2robot.understanding.review import signature

    save_json(
        output / "stage.json",
        {
            "stage": "scene",
            "task_signature": signature(task),
            "robot_body_source": "model default only; no previous robot trajectory",
            "frames": len(q),
        },
    )
    from human2robot.data.contracts import write_task

    write_task(output / "task.resolved.json", task)
    return output / "scene.mjb", output / "scene_motion.npz"


def validate_environment_layout(task, model):
    """Reject imported scenes whose obstacles differ from the reviewed task."""
    actual = mujoco.MjData(model)
    mujoco.mj_forward(model, actual)
    for item in task.environment:
        expected = environment_spec(item).compile()
        data = mujoco.MjData(expected)
        mujoco.mj_forward(expected, data)
        for geom in range(expected.ngeom):
            local = expected.geom(geom).name
            candidates = (item.name + "/" + local, local)
            ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in candidates]
            index = next((i for i in ids if i >= 0), -1)
            if index < 0:
                raise ValueError(f"Imported scene misses environment geom {item.name}/{local}")
            same = (
                int(model.geom_type[index]) == int(expected.geom_type[geom])
                and np.allclose(actual.geom_xpos[index], data.geom_xpos[geom], atol=1e-6, rtol=0)
                and np.allclose(actual.geom_xmat[index], data.geom_xmat[geom], atol=1e-6, rtol=0)
                and np.allclose(model.geom_size[index], expected.geom_size[geom], atol=1e-6, rtol=0)
            )
            if not same:
                raise ValueError(f"Imported scene disagrees with task geometry: {item.name}/{local}")
