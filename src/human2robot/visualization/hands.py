"""Free wrist X-Hand replay using the optimizer's own URDF FK and visual meshes."""

from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from human2robot.hands.kinematics import _fk_world, _load_hand_visuals, _URDFTree
from human2robot.scene.builder import object_spec

from .render import render_motion


def render_hands(task, trajectory, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(
        name="terrain", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(100, 100, 0.1), rgba=(0.3, 0.35, 0.4, 1)
    )
    trees = {}
    links = {}
    for side in ("left", "right"):
        source = task.robot.hand_package / "urdf" / f"xhand_{side}.urdf"
        trees[side] = _URDFTree(source)
        links[side] = []
        for name, meshes in _load_hand_visuals(str(source)).items():
            if not meshes:
                continue
            body = spec.worldbody.add_body(name=side + "/" + name, mocap=True)
            links[side].append(name)
            for i, mesh in enumerate(meshes):
                identifier = f"{side}_{name}_{i}"
                spec.add_mesh(
                    name=identifier,
                    uservert=mesh["vertices_local"].ravel().tolist(),
                    userface=mesh["faces"].ravel().tolist(),
                )
                body.add_geom(
                    name=identifier,
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname=identifier,
                    contype=0,
                    conaffinity=0,
                    rgba=(0.7, 0.8, 0.9, 1) if side == "left" else (0.9, 0.75, 0.55, 1),
                    group=2,
                )
    spec.attach(object_spec(task.object), prefix=task.object.name + "/", frame=spec.worldbody.add_frame())
    model = spec.compile()
    data = np.load(trajectory)
    count = len(data["frames"])
    q = np.tile(model.qpos0, (count, 1))
    md = mujoco.MjData(model)
    mp = np.tile(md.mocap_pos, (count, 1, 1))
    mq = np.tile(md.mocap_quat, (count, 1, 1))
    for side in ("left", "right"):
        poses = data["sim_" + side + "_qpos"]
        rv = Rotation.from_quat(poses[:, [4, 5, 6, 3]]).as_rotvec()
        for i, pose in enumerate(poses):
            transforms, _ = _fk_world(trees[side], side, np.r_[pose[:3], rv[i], pose[7:]])
            for name in links[side]:
                adr = model.body(side + "/" + name).mocapid[0]
                t = transforms[name]
                mp[i, adr] = t[:3, 3]
                mq[i, adr] = Rotation.from_matrix(t[:3, :3]).as_quat()[[3, 0, 1, 2]]
    if task.object.free_joint:
        root = model.joint(task.object.name + "/" + task.object.free_joint).qposadr[0]
        q[:, root : root + 7] = data["sim_object_qpos"]
    elif task.object.articulated_joint_names and "sim_object_joint_pos" in data:
        for j, name in enumerate(task.object.articulated_joint_names):
            jadr = model.joint(task.object.name + "/" + name).qposadr[0]
            q[:, jadr] = data["sim_object_joint_pos"][:, j]
    mujoco.mj_saveModel(model, str(output / "scene.mjb"))
    np.savez_compressed(
        output / "motion.npz", qpos=q, frames=data["frames"], fps=data["fps"], mocap_pos=mp, mocap_quat=mq
    )
    render_motion(
        output / "scene.mjb",
        output / "motion.npz",
        output / "xhand.mp4",
        title=task.name + " free X-Hand",
        focus_body=task.object.name + "/" + task.object.body,
    )
    return output / "xhand.mp4"
