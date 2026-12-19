"""Canonical metric human-hand geometry/contact data to X-Hand problems.

No camera reconstruction occurs here. The upstream producer must supply world
coordinates, actual fingertip positions, hand meshes, and object-local contact
anchors/weights. This is the boundary to the video reconstruction pipeline.
"""

import shutil
from pathlib import Path

import numpy as np
import trimesh

from human2robot.data.transforms import matrices, save_json

from .human_prior import MANO_TIP_VIDS


def prepare_problem(task, human_hands, contacts, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if task.object.xml or task.object.visual_mesh is None:
        raise ValueError(
            "This input adapter requires a rigid grasp mesh; articulated objects need a rigid-link grasp adapter"
        )
    hands = np.load(human_hands)
    contact = np.load(contacts)
    objects = np.load(task.inputs.object_motion)
    poses = matrices(objects["qpos"])
    n = len(poses)
    for side in ("left", "right"):
        for key, shape in [("joints_world", (n, 16, 3)), ("tips_world", (n, 5, 3))]:
            value = hands[side + "_" + key]
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid {side}_{key}; expected {shape}")
        weights = contact[side + "_weights"]
        targets = contact[side + "_targets_obj"]
        if (
            weights.shape != (n, 5)
            or targets.shape != (n, 5, 3)
            or not np.isfinite(targets).all()
            or np.any((weights < 0) | (weights > 1))
        ):
            raise ValueError("Contact anchors/weights have invalid dimensions or values")
    output.mkdir(parents=True)
    mesh = trimesh.load(task.object.visual_mesh, force="mesh", process=False)
    shutil.copy2(task.object.visual_mesh, output / "object_visual.obj")
    vertices = []
    faces = []
    vo = [0]
    fo = [0]
    for file in task.object.collision_meshes:
        part = trimesh.load(file, force="mesh", process=False)
        if not part.is_watertight:
            raise ValueError("Collision parts must be watertight convex meshes")
        vertices.append(part.vertices)
        faces.append(part.faces + vo[-1])
        vo.append(vo[-1] + len(part.vertices))
        fo.append(fo[-1] + len(part.faces))
    samples = trimesh.sample.sample_surface(mesh, 12000, seed=7)[0]
    surface = np.vstack(
        [
            mesh.vertices,
            samples,
            *[contact[s + "_targets_obj"][contact[s + "_weights"] > 0] for s in ("left", "right")],
        ]
    )
    np.savez_compressed(
        output / "object.npz",
        object_name=task.object.name,
        obj_world_vertices=mesh.vertices,
        obj_faces=mesh.faces,
        obj_vertices_grab=mesh.vertices,
        obj_pos=np.zeros(3),
        obj_rot=np.eye(3),
        object_scale=1.0,
        collision_proxy_world_vertices=np.vstack(vertices),
        collision_proxy_faces=np.vstack(faces),
        collision_proxy_part_vertex_offsets=vo,
        collision_proxy_part_face_offsets=fo,
        contact_surface_points_world=surface,
    )
    entries = []
    for i, pose in enumerate(poses):
        folder = output / "frames" / f"{i:06d}"
        folder.mkdir(parents=True)
        (folder / "object.npz").symlink_to("../../object.npz")
        payload = {
            "object_name": task.object.name,
            "frame_idx": i,
            "hand_prior_mode": "metric_source",
            "category": "bimanual",
            "obj_pos": np.zeros(3),
            "obj_rot": np.eye(3),
        }

        def local(world):
            return (world - pose[:3, 3]) @ pose[:3, :3]

        for side in ("left", "right"):
            joints = local(hands[side + "_joints_world"][i])
            tips = local(hands[side + "_tips_world"][i])
            pseudo = np.repeat(joints[:1], 778, axis=0)
            pseudo[MANO_TIP_VIDS] = tips
            weights = contact[side + "_weights"][i]
            targets = contact[side + "_targets_obj"][i]
            if np.any(weights > 0):
                distances = trimesh.proximity.closest_point(mesh, targets[weights > 0])[1]
                if distances.max() > 0.001:
                    raise ValueError("Active contact anchors are not on the metric object surface")
            for name, value in dict(
                joints=joints,
                vertices=pseudo,
                vertices_wt=local(hands[side + "_vertices_world"][i]),
                faces_wt=hands[side + "_faces"],
                wrist_pos=joints[0],
                active=int(np.any(weights > 0)),
                contact_anchors_world=targets,
                contact_anchor_weights=weights,
                finger_contact_targets_world=targets,
                finger_contact_targets_obj=targets,
                finger_contact_weights=weights,
            ).items():
                payload[side + "_" + name] = value
        np.savez_compressed(folder / "mano_pregrasp.npz", **payload)
        entries.append({"frame": i, "work_dir": str(folder.resolve())})
    save_json(
        output / "inputs.json",
        {
            "schema": "human2robot-hand-problem/v1",
            "object_name": task.object.name,
            "frames": n,
            "fps": task.fps,
            "frame_ids": objects["frames"].tolist(),
            "object_qpos": objects["qpos"].tolist(),
            "entries": entries,
            "solve_frame": "object local metric",
        },
    )
    return output
