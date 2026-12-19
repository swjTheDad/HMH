"""Migrate the previous wheelbarrow's human/rigid-object evidence, never its robot pose."""

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from human2robot.data.contracts import Task, write_task
from human2robot.hands.collision_proxy import collision_meshes_from_object
from human2robot.visualization.render import render_human

from .assets import save


def world_skin(human, skin):
    """Apply the original MuJoCo skin's bind transforms and normalized weights."""
    local = human["human_skin_vertices"]
    vertices = np.zeros_like(local, dtype=np.float64)
    weight_sum = np.zeros(local.shape[1])
    rotations = Rotation.from_quat(human["human_joint_quat"].reshape(-1, 4), scalar_first=True).as_matrix()
    rotations = rotations.reshape(len(local), 55, 3, 3)
    for bone in skin.findall("bone"):
        joint = int(bone.get("body").split("_")[1])
        ids = np.fromstring(bone.get("vertid"), sep=" ", dtype=int)
        weight = np.fromstring(bone.get("vertweight"), sep=" ")
        position = np.fromstring(bone.get("bindpos"), sep=" ")
        bind = Rotation.from_quat(np.fromstring(bone.get("bindquat"), sep=" "), scalar_first=True).as_matrix()
        transformed = np.einsum("tij,tkj->tki", rotations[:, joint], (local[:, ids] - position) @ bind)
        transformed += human["human_joints"][:, joint, None]
        vertices[:, ids] += weight[None, :, None] * transformed
        weight_sum[ids] += weight
    if np.any(weight_sum <= 0):
        raise ValueError("Unbound source human vertices")
    return (vertices / weight_sum[None, :, None]).astype(np.float32)


def prepare(source, template, output):
    output.mkdir(parents=True, exist_ok=False)
    human_path = source / "01_corrected_human/motion.npz"
    human = np.load(human_path)
    contacts_path = source / "02_corrected_xhand/xhand_trajectory.npz"
    contacts = np.load(contacts_path)
    qpos = np.c_[human["object_pos"], human["object_quat"]]
    np.testing.assert_allclose(qpos, contacts["sim_object_qpos"], atol=1e-6)
    n, fps = len(qpos), float(human["fps"])
    metadata = dict(frames=np.arange(n), fps=fps)
    skin = ET.parse(source / "01_corrected_human/scene.xml").find("asset/skin")
    faces = np.fromstring(skin.get("face"), sep=" ", dtype=int).reshape(-1, 3)
    vertices, joints = world_skin(human, skin), human["human_joints"]
    np.savez_compressed(output / "human.npz", human_joints=joints, **metadata)
    np.savez_compressed(output / "human_mesh.npz", vertices=vertices, faces=faces, **metadata)
    np.savez_compressed(output / "object.npz", qpos=qpos, **metadata)
    hands, regions = {}, {}
    contact_arrays = {}
    for side, wrist, first, tips in (
        ("left", 20, 25, [5361, 4933, 5058, 5169, 5286]),
        ("right", 21, 40, [8079, 7669, 7794, 7905, 8022]),
    ):
        hands[side + "_joints_world"] = joints[:, np.r_[wrist, np.arange(first, first + 15)]]
        hands[side + "_tips_world"] = vertices[:, tips]
        targets = contacts[side + "_finger_contact_targets_obj"]
        weights = contacts[side + "_finger_contact_weights"]
        contact_arrays[side + "_targets_obj"] = targets
        contact_arrays[side + "_weights"] = weights
        active = targets[weights > 0]
        center = np.median(active, axis=0)
        regions[side] = dict(
            center=center.tolist(), radius=float(np.linalg.norm(active - center, axis=1).max())
        )
    np.savez_compressed(output / "human_hands.npz", **hands, **metadata)
    np.savez_compressed(output / "contacts.npz", **contact_arrays, **metadata)
    problem = output / "hand_problem"
    problem.mkdir()
    shutil.copyfile(source / "02_corrected_xhand/object.npz", problem / "object.npz")
    save(problem / "inputs.json", {"entries": [], "canonical_human_hands": str(output / "human_hands.npz")})
    asset = dict(np.load(problem / "object.npz"))
    np.testing.assert_allclose(asset["obj_pos"], 0)
    np.testing.assert_allclose(asset["obj_rot"], np.eye(3))
    parts, _ = collision_meshes_from_object(asset)
    assets = output / "assets"
    assets.mkdir()
    shutil.copyfile(source / "02_corrected_xhand/object_visual.obj", assets / "object_visual.obj")
    meshes = []
    for i, mesh in enumerate(parts):
        path = assets / f"part_{i:03d}.obj"
        mesh.export(path)
        meshes.append(str(path))
    model = mujoco.MjModel.from_binary_path(str(source / "03_inputs/native/scene.mjb"))
    object_bodies = [i for i in range(model.nbody) if "wheelbarrow" in model.body(i).name]
    mass = float(model.body_mass[object_bodies].sum())
    if not mass > 0:
        raise ValueError("Cannot identify original rigid object mass")
    task = json.loads(template.read_text())
    task.update(
        name="wheelbarrow_source_a3",
        intent="Use both handles to push the previous wheelbarrow along its recorded path.",
        output_dir=str(output),
        environment=[],
        goal_support=None,
        fps=fps,
        contact_regions=regions,
        model_review=str(output / "model_review.json"),
    )
    task["inputs"] = {
        "human_motion": str(output / "human.npz"),
        "human_mesh": str(output / "human_mesh.npz"),
        "object_motion": str(output / "object.npz"),
        "human_hands": str(output / "human_hands.npz"),
        "contact_targets": str(output / "contacts.npz"),
        "hand_problem": str(problem),
    }
    task["object"] = dict(
        name="wheelbarrow",
        body="wheelbarrow",
        free_joint="wheelbarrow_free_joint",
        visual_mesh=str(assets / "object_visual.obj"),
        collision_meshes=meshes,
        mass_kg=mass,
        friction=[0.9, 0.015, 0.001],
    )
    task["evaluation"]["require_release"] = False
    task = Task.model_validate(task)
    write_task(output / "task.json", task)
    save(
        output / "provenance.json",
        {
            "source": str(source),
            "human": str(human_path),
            "contacts": str(contacts_path),
            "robot_poses_used": False,
            "xhand_joint_angles_used": False,
            "mass_kg": mass,
            "mass_semantics": "Original collision-volume placeholder, not measured mass",
            "object_model": "Original rigid mesh; no independently articulated wheel or inferred wheel angle",
            "human_geometry_or_path_changed": False,
            "human_mesh_decode": "Original skin bind transforms + per-frame world joint poses; skin vertices are not world-space inputs",
        },
    )
    render_human(task, output / "evidence", video=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "template", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    prepare(a.source, a.template, a.output)
