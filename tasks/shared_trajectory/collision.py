"""Signed convex distances with unchanged MJCF geometry and contact semantics."""

import fcl
import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from human2robot.scene.constraints import ScenePolicy, phase_at


class CollisionLinearizationError(RuntimeError):
    """A trial pose has no reliable distance derivative and must be rejected."""


class ConvexOracle:
    def __init__(self, model, pairs):
        self.model = model
        self.objects, self.vertices = {}, {}
        self.request = fcl.DistanceRequest(enable_nearest_points=True, enable_signed_distance=True)
        for g in sorted({g for pair in pairs for g in pair}):
            kind = int(model.geom_type[g])
            size = model.geom_size[g]
            shape = None
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                shape = fcl.Box(*(2 * size))
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                shape = fcl.Sphere(size[0])
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                shape = fcl.Capsule(size[0], 2 * size[1])
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                # Use a 32-sided circumscribed fcl.Convex prism instead of fcl.Cylinder to avoid
                # python-fcl's C++ GjkSolver_libccd std::logic_error abort on grazing cylinder pairs.
                n_sides = 32
                r_circ = float(size[0]) / np.cos(np.pi / n_sides)
                hz = float(size[1])
                angles = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
                ring = np.column_stack([r_circ * np.cos(angles), r_circ * np.sin(angles)])
                vertices = np.vstack(
                    [np.column_stack([ring, np.full(n_sides, -hz)]), np.column_stack([ring, np.full(n_sides, hz)])]
                )
                hull = ConvexHull(vertices)
                faces = hull.simplices.copy()
                normal = np.cross(
                    vertices[faces[:, 1]] - vertices[faces[:, 0]],
                    vertices[faces[:, 2]] - vertices[faces[:, 0]],
                )
                flip = np.sum(normal * hull.equations[:, :3], axis=1) < 0
                faces[flip] = faces[flip][:, [0, 2, 1]]
                shape = fcl.Convex(
                    vertices, len(faces), np.column_stack([np.full(len(faces), 3), faces]).ravel()
                )
                self.vertices[g] = vertices
            elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                shape = fcl.Ellipsoid(*size)
            elif kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = int(model.geom_dataid[g])
                start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
                vertices = np.asarray(model.mesh_vert[start : start + count], float)
                hull = ConvexHull(vertices)
                faces = hull.simplices.copy()
                normal = np.cross(
                    vertices[faces[:, 1]] - vertices[faces[:, 0]],
                    vertices[faces[:, 2]] - vertices[faces[:, 0]],
                )
                flip = np.sum(normal * hull.equations[:, :3], axis=1) < 0
                faces[flip] = faces[flip][:, [0, 2, 1]]
                shape = fcl.Convex(
                    vertices, len(faces), np.column_stack([np.full(len(faces), 3), faces]).ravel()
                )
                self.vertices[g] = vertices
            elif kind != mujoco.mjtGeom.mjGEOM_PLANE:
                raise ValueError(f"Unsupported collision geometry: {kind}")
            if shape is not None:
                self.objects[g] = fcl.CollisionObject(shape)

    def update(self, data, geoms=None):
        self.data = data
        items = (
            self.objects.items()
            if geoms is None
            else ((g, self.objects[g]) for g in geoms if g in self.objects)
        )
        for g, obj in items:
            obj.setTransform(fcl.Transform(data.geom_xmat[g].reshape(3, 3), data.geom_xpos[g]))

    def lowest(self, g, direction):
        m, d = self.model, self.data
        rot, center = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        local = rot.T @ direction
        kind, size = int(m.geom_type[g]), m.geom_size[g]
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            point = -np.sign(local) * size
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            point = -size[0] * local
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            point = -size[0] * local
            point[2] -= np.sign(local[2]) * size[1]
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            point = np.r_[
                -size[0] * local[:2] / max(np.linalg.norm(local[:2]), 1e-12), -np.sign(local[2]) * size[1]
            ]
        elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            point = -(size**2) * local / np.linalg.norm(size * local)
        else:
            vertices = self.vertices[g]
            point = vertices[np.argmin(vertices @ local)]
        return center + rot @ point

    def distance(self, a, b):
        m, d = self.model, self.data
        for plane, shape in ((a, b), (b, a)):
            if m.geom_type[plane] == mujoco.mjtGeom.mjGEOM_PLANE:
                normal = d.geom_xmat[plane].reshape(3, 3)[:, 2]
                point = self.lowest(shape, normal)
                distance = float(normal @ (point - d.geom_xpos[plane]))
                projected = point - distance * normal
                points = np.r_[projected, point] if plane == a else np.r_[point, projected]
                return distance, points
        result = fcl.DistanceResult()
        distance = float(fcl.distance(self.objects[a], self.objects[b], self.request, result))
        return distance, np.concatenate(result.nearest_points)


class ConvexScenePolicy(ScenePolicy):
    def __init__(self, original):
        self.__dict__.update(original.__dict__)
        self.oracle = ConvexOracle(self.model, self.pairs)

    def set_state(self, qpos, frame, mocap_pos=None, mocap_quat=None):
        self.frame = float(frame)
        self.data.qpos[:] = qpos
        if mocap_pos is not None:
            self.data.mocap_pos[:] = mocap_pos
            self.data.mocap_quat[:] = mocap_quat
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        self.oracle.update(self.data)

    def samples(self, detection=0.08, excluded_pairs=frozenset()):
        detection = max(
            detection,
            self.program["default_clearance_m"] + 0.01,
            max((r["clearance_m"] + 0.01 for r in self.program["contacts"]), default=0),
        )
        _, phase = phase_at(self.program, self.frame)
        pair_a, pair_b = self.pair_array.T
        bound = self.model.geom_rbound[pair_a] + self.model.geom_rbound[pair_b] + detection
        near = np.linalg.norm(self.data.geom_xpos[pair_a] - self.data.geom_xpos[pair_b], axis=1) <= bound
        rotation = self.data.geom_xmat.reshape(-1, 3, 3)
        center = self.data.geom_xpos + np.einsum("gij,gj->gi", rotation, self.model.geom_aabb[:, :3])
        radius = np.einsum("gij,gj->gi", np.abs(rotation), self.model.geom_aabb[:, 3:])
        gap = np.maximum(np.abs(center[pair_a] - center[pair_b]) - radius[pair_a] - radius[pair_b], 0)
        near &= np.linalg.norm(gap, axis=1) <= detection + 1e-8
        near |= (self.model.geom_type[pair_a] == mujoco.mjtGeom.mjGEOM_PLANE) | (
            self.model.geom_type[pair_b] == mujoco.mjtGeom.mjGEOM_PLANE
        )
        result = []
        for index in np.flatnonzero(near):
            a, b = self.pairs[index]
            if (a, b) in excluded_pairs:
                continue
            distance, points = self.oracle.distance(a, b)
            if not np.isfinite(distance) or not np.isfinite(points).all():
                raise ValueError("Nonfinite convex distance")
            if distance >= detection:
                continue
            matches = []
            for rule, first, _ in self.rules.get((a, b), []):
                p, q = (points[:3], points[3:]) if first == a else (points[3:], points[:3])
                if (
                    phase in rule["phases"]
                    and self._inside(self.regions[rule["a"]], p)
                    and self._inside(self.regions[rule["b"]], q)
                ):
                    matches.append(rule)
            if len({(r["mode"], r["load_bearing"]) for r in matches}) > 1:
                raise ValueError("Conflicting contact rules")
            margin = self.program["default_clearance_m"]
            if matches:
                margin = max(
                    r["clearance_m"] if r["mode"] == "avoid" else -r["penetration_tolerance_m"]
                    for r in matches
                )
            result.append(
                {
                    "a": a,
                    "b": b,
                    "distance": distance,
                    "margin": margin,
                    "points": points,
                    "rules": [r["id"] for r in matches],
                    "violation": max(0, margin - distance),
                }
            )
        return result
