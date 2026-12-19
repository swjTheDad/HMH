"""Clean entrypoint and legacy data/collision helpers for AgiBot A3 OmniHand retargeting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import fcl
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from human2robot.hands.collision_proxy import collision_meshes_from_object
from human2robot.hands.kinematics import MANO_TIP_VIDS
from tasks.shared_trajectory.collision import ConvexOracle

INTER_HAND_CLEARANCE_M = 0.0025


class ConvexParts:
    """Convex-part collision proxy retained for downstream `reference.py` / `resample_inputs.py`."""

    def __init__(self, meshes):
        self.bounds = np.array([m.bounds for m in meshes])
        self.planes = []
        self.objects = []
        self.hand_oracles = {}
        for mesh in meshes:
            hull = mesh.convex_hull
            normals = hull.face_normals
            offsets = np.einsum("ij,ij->i", normals, hull.triangles[:, 0])
            self.planes.append(np.unique(np.round(np.c_[normals, offsets], 9), axis=0))
            faces = np.c_[np.full(len(hull.faces), 3), hull.faces].ravel()
            self.objects.append(fcl.CollisionObject(fcl.Convex(hull.vertices, len(hull.faces), faces)))

    def hand_depths(self, hand, clearance=0.0):
        model, data = hand.model, hand.data
        geoms = np.flatnonzero(model.geom_contype | model.geom_conaffinity)
        if hand.side not in self.hand_oracles:
            self.hand_oracles[hand.side] = ConvexOracle(model, [(g, g) for g in geoms])
        oracle = self.hand_oracles[hand.side]
        oracle.update(data)
        rotation = data.geom_xmat.reshape(-1, 3, 3)
        center = data.geom_xpos + np.einsum("gij,gj->gi", rotation, model.geom_aabb[:, :3])
        radius = np.einsum("gij,gj->gi", abs(rotation), model.geom_aabb[:, 3:])
        depth = np.zeros(len(geoms))
        jac = np.zeros((len(geoms), hand.mapping.shape[1]))
        for row, g in enumerate(geoms):
            near = np.all(center[g] + radius[g] + clearance >= self.bounds[:, 0], axis=1)
            near &= np.all(center[g] - radius[g] - clearance <= self.bounds[:, 1], axis=1)
            best = None
            for part in np.flatnonzero(near):
                result = fcl.DistanceResult()
                distance = fcl.distance(oracle.objects[g], self.objects[part], oracle.request, result)
                if clearance - distance > depth[row]:
                    depth[row] = clearance - distance
                    best = distance, np.asarray(result.nearest_points), part
            if best is not None:
                distance, points, part = best
                direction = points[0] - points[1]
                norm = np.linalg.norm(direction)
                if norm > 1e-10:
                    normal = (1.0 if distance >= 0.0 else -1.0) * direction / norm
                    witness = points[0]
                else:
                    witness = center[g]
                    sep = witness - self.bounds[part].mean(axis=0)
                    sn = np.linalg.norm(sep)
                    normal = sep / sn if sn > 1e-10 else np.array([0.0, 1.0, 0.0])
                jp = np.zeros((3, model.nv))
                mujoco.mj_jac(model, data, jp, None, witness, int(model.geom_bodyid[g]))
                jac[row] = -normal @ jp @ hand.mapping
        return depth, jac

    def depths(self, points):
        candidate = np.all(points[:, None] >= self.bounds[None, :, 0], axis=-1)
        candidate &= np.all(points[:, None] <= self.bounds[None, :, 1], axis=-1)
        depth, gradient = np.zeros(len(points)), np.zeros_like(points)
        for part in np.flatnonzero(candidate.any(axis=0)):
            ids = np.flatnonzero(candidate[:, part])
            planes = self.planes[part]
            values = points[ids] @ planes[:, :3].T - planes[:, 3]
            faces = values.argmax(axis=1)
            inside = -values[np.arange(len(ids)), faces]
            use = inside > depth[ids]
            depth[ids[use]] = inside[use]
            gradient[ids[use]] = -planes[faces[use], :3]
        return depth, gradient


def source_data(task):
    """Load canonical object-frame human hand joints, tips, and contact anchors."""
    manifest = json.loads((task.inputs.hand_problem / "inputs.json").read_text())
    obj = dict(np.load(task.inputs.object_motion))
    object_qpos = np.asarray(obj["qpos"])
    rotations = Rotation.from_quat(object_qpos[:, 3:7], scalar_first=True).as_matrix()
    source = {"frames": obj["frames"], "fps": float(obj["fps"]), "object_qpos": object_qpos}
    if task.inputs.human_hands:
        human = dict(np.load(task.inputs.human_hands))
        contacts = dict(np.load(task.inputs.contact_targets))
        np.testing.assert_array_equal(human["frames"], obj["frames"])
        np.testing.assert_array_equal(contacts["frames"], obj["frames"])
        for side in ("left", "right"):
            for label in ("joints", "tips"):
                world = human[side + "_" + label + "_world"]
                source[side + "_" + label] = np.einsum(
                    "tji,tkj->tki", rotations, world - object_qpos[:, None, :3]
                )
            source[side + "_anchors"] = contacts[side + "_targets_obj"]
            source[side + "_weights"] = contacts[side + "_weights"]
    else:
        for side in ("left", "right"):
            joints, tips, anchors, weights = [], [], [], []
            for entry in manifest["entries"]:
                frame = dict(np.load(Path(entry["work_dir"]) / "mano_pregrasp.npz", allow_pickle=True))
                joints.append(frame[side + "_joints"])
                tips.append(frame[side + "_vertices"][MANO_TIP_VIDS])
                anchors.append(frame[side + "_finger_contact_targets_obj"])
                weights.append(frame[side + "_finger_contact_weights"])
            source.update(
                {
                    side + "_joints": np.array(joints),
                    side + "_tips": np.array(tips),
                    side + "_anchors": np.array(anchors),
                    side + "_weights": np.array(weights),
                }
            )
    meshes, _ = collision_meshes_from_object(dict(np.load(task.inputs.hand_problem / "object.npz")))
    return source, ConvexParts(meshes)


def phase_clearances(task, count):
    """Parse per-frame hand-object clearance rules from `model_review.json`."""
    review = json.loads(task.model_review.read_text())
    result = {s: np.full(count, max(0.0, review["default_clearance_m"])) for s in ("left", "right")}
    for phase in review["phases"]:
        for side in result:
            rules = [
                r
                for r in review["contacts"]
                if phase["id"] in r["phases"] and {r["a"], r["b"]} == {side + "_hand", "object"}
            ]
            if rules:
                result[side][phase["start"] : phase["end"]] = max(
                    r["clearance_m"] if r["mode"] == "avoid" else 0.0 for r in rules
                )
    return result


def run(source: Path, output: Path, frames=None):
    """Solve 12-patch contact-topology bimanual OmniHand trajectory and export artifacts."""
    from .hand_retarget.config import HandRetargetConfig
    from .hand_retarget.pipeline import save_trajectory_outputs, solve_bimanual_trajectory

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    res = solve_bimanual_trajectory(
        source,
        config=HandRetargetConfig(),
        frames=frames,
        progress_dir=output,
    )
    save_trajectory_outputs(res, Path(source), output, representatives_only=(frames is not None))
    return dict(np.load(output / "hand_trajectory.npz"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, nargs="+")
    cli_args = parser.parse_args()
    run(cli_args.source, cli_args.output, cli_args.frames)
