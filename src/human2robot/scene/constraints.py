"""Full-scene distances, including unnamed meshes and moving rigid objects."""

from __future__ import annotations

import itertools

import mujoco
import numpy as np

from .model_io import load_model  # noqa: F401  (re-exported: historical import location)


def descendants(model, root):
    result = set()
    for body in range(model.nbody):
        current = body
        while current and current != root:
            current = int(model.body_parentid[current])
        if current == root:
            result.add(body)
    return result


def resolve_regions(model, regions):
    resolved = {}
    for region in regions:
        bodies = {model.body(name).id for name in region.get("bodies", [])}
        for name in region.get("subtrees", []):
            bodies.update(descendants(model, model.body(name).id))
        geoms = {model.geom(name).id for name in region.get("geoms", [])}
        geoms.update(i for i in range(model.ngeom) if int(model.geom_bodyid[i]) in bodies)
        geoms = {i for i in geoms if model.geom_contype[i] or model.geom_conaffinity[i]}
        if not geoms:
            raise ValueError(f"Region {region['id']} has no physical collision geometry")
        if region.get("box"):
            model.body(region["box"]["body"])
        resolved[region["id"]] = {**region, "geom_ids": sorted(geoms)}
    return resolved


def phase_at(program, frame):
    for i, phase in enumerate(program["phases"]):
        if phase["start"] <= frame < phase["end"]:
            return i, phase["id"]
    raise IndexError(f"Frame {frame} outside declared timeline")


class ScenePolicy:
    def __init__(self, task, program):
        self.task, self.program = task, program
        self.model = load_model(task["scene"])
        self.data = mujoco.MjData(self.model)
        self.regions = resolve_regions(self.model, task["regions"])
        robot_bodies = descendants(self.model, self.model.body(task["robot_root"]).id)
        enabled = [
            i for i in range(self.model.ngeom) if self.model.geom_contype[i] or self.model.geom_conaffinity[i]
        ]
        robot = [i for i in enabled if int(self.model.geom_bodyid[i]) in robot_bodies]
        environment = [i for i in enabled if int(self.model.geom_bodyid[i]) not in robot_bodies]
        pairs = {tuple(sorted(p)) for p in itertools.product(robot, environment)}
        self.rules = {}
        for rule in program["contacts"]:
            first, second = self.regions[rule["a"]], self.regions[rule["b"]]
            for a, b in itertools.product(first["geom_ids"], second["geom_ids"]):
                if (
                    a == b
                    or self.model.body_weldid[self.model.geom_bodyid[a]]
                    == self.model.body_weldid[self.model.geom_bodyid[b]]
                ):
                    continue
                pair = tuple(sorted((a, b)))
                pairs.add(pair)
                self.rules.setdefault(pair, []).append((rule, a, b))
        self.pairs = sorted(pairs)
        self.pair_array = np.asarray(self.pairs, dtype=int).reshape(-1, 2)
        self.frame = 0

    def set_state(self, qpos, frame, mocap_pos=None, mocap_quat=None):
        self.frame = float(frame)
        self.data.qpos[:] = qpos
        if mocap_pos is not None:
            self.data.mocap_pos[:] = mocap_pos
            self.data.mocap_quat[:] = mocap_quat
        mujoco.mj_forward(self.model, self.data)

    def _inside(self, region, point):
        if "box" not in region:
            return True
        box = region["box"]
        body = self.model.body(box["body"]).id
        local = self.data.xmat[body].reshape(3, 3).T @ (point - self.data.xpos[body])
        return bool(np.all(local >= box["lower"]) and np.all(local <= box["upper"]))

    def samples(self, detection=0.08):
        detection = max(
            detection,
            self.program["default_clearance_m"] + 0.01,
            max((r["clearance_m"] + 0.01 for r in self.program["contacts"]), default=0),
        )
        _, phase = phase_at(self.program, self.frame)
        rows = []
        pair_a, pair_b = self.pair_array.T
        bound = self.model.geom_rbound[pair_a] + self.model.geom_rbound[pair_b] + detection
        near = np.linalg.norm(self.data.geom_xpos[pair_a] - self.data.geom_xpos[pair_b], axis=1) <= bound
        near |= (self.model.geom_type[pair_a] == mujoco.mjtGeom.mjGEOM_PLANE) | (
            self.model.geom_type[pair_b] == mujoco.mjtGeom.mjGEOM_PLANE
        )
        for pair_index in np.flatnonzero(near):
            a, b = self.pairs[pair_index]
            points = np.zeros(6)
            distance = float(mujoco.mj_geomDistance(self.model, self.data, a, b, detection, points))
            if not np.isfinite(distance):
                raise ValueError("Nonfinite scene collision distance")
            if distance >= detection:
                continue
            matches = []
            for rule, first, _second in self.rules.get((a, b), []):
                p, q = (points[:3], points[3:]) if first == a else (points[3:], points[:3])
                if (
                    phase in rule["phases"]
                    and self._inside(self.regions[rule["a"]], p)
                    and self._inside(self.regions[rule["b"]], q)
                ):
                    matches.append(rule)
            if len({(r["mode"], r["load_bearing"]) for r in matches}) > 1:
                raise ValueError(f"Conflicting contact rules for geoms {a}/{b} in phase {phase}")
            margin = self.program["default_clearance_m"]
            if matches:
                margin = max(
                    r["clearance_m"] if r["mode"] == "avoid" else -r["penetration_tolerance_m"]
                    for r in matches
                )
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "distance": distance,
                    "margin": margin,
                    "points": points,
                    "rules": [r["id"] for r in matches],
                    "violation": max(0.0, margin - distance),
                }
            )
        return rows

    def report(self, detection=0.08):
        rows = self.samples(detection)
        bad = [row for row in rows if row["violation"] > 1e-6]
        details = []
        for row in sorted(bad, key=lambda row: -row["violation"]):
            details.append(
                {
                    **{k: v for k, v in row.items() if k != "points"},
                    "bodies": [self.model.body(int(self.model.geom_bodyid[row[k]])).name for k in ("a", "b")],
                }
            )
        return {
            "sample": self.frame,
            "violation_count": len(bad),
            "maximum_violation_m": max((r["violation"] for r in rows), default=0.0),
            "violations": details,
        }


def load_trajectory(task, model):
    with np.load(task["trajectory"], allow_pickle=False) as data:
        qpos = np.asarray(data[task.get("qpos_key", "qpos")], dtype=float)
        if qpos.shape != (task["timeline"]["frames"], model.nq) or not np.isfinite(qpos).all():
            raise ValueError("Trajectory must contain finite [timeline.frames, scene.nq] qpos")
        if (
            "fps" in data
            and abs(float(np.asarray(data["fps"]).reshape(-1)[0]) - task["timeline"]["fps"]) > 1e-6
        ):
            raise ValueError("FPS mismatch; explicitly resample the input before this stage")
        arrays = {
            "qpos": qpos,
            "frames": np.asarray(data["frames"]) if "frames" in data else np.arange(len(qpos)),
        }
        for name in ("mocap_pos", "mocap_quat"):
            if name in data:
                arrays[name] = np.asarray(data[name])
    if ("mocap_pos" in arrays) != ("mocap_quat" in arrays):
        raise ValueError("Mocap position and quaternion must be supplied together")
    if arrays["frames"].shape != (len(qpos),) or not np.isfinite(arrays["frames"]).all():
        raise ValueError("Invalid source frame IDs")
    if np.any(np.diff(arrays["frames"]) <= 0):
        raise ValueError("Source frame IDs must be strictly increasing")
    if model.nmocap and "mocap_pos" not in arrays:
        # Explicit fixed-scene default transforms; never infer per-environment offsets.
        d = mujoco.MjData(model)
        arrays["mocap_pos"] = np.tile(d.mocap_pos, (len(qpos), 1, 1))
        arrays["mocap_quat"] = np.tile(d.mocap_quat, (len(qpos), 1, 1))
    for name, width in (("mocap_pos", 3), ("mocap_quat", 4)):
        if name in arrays and (
            arrays[name].shape != (len(qpos), model.nmocap, width) or not np.isfinite(arrays[name]).all()
        ):
            raise ValueError(f"Invalid {name} trajectory")
    if "mocap_quat" in arrays and not np.allclose(
        np.linalg.norm(arrays["mocap_quat"], axis=-1), 1, atol=1e-4
    ):
        raise ValueError("Non-unit mocap quaternion")
    for j in range(model.njnt):
        kind = model.jnt_type[j]
        if kind in (mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_BALL):
            adr = model.jnt_qposadr[j] + (3 if kind == mujoco.mjtJoint.mjJNT_FREE else 0)
            if not np.allclose(np.linalg.norm(qpos[:, adr : adr + 4], axis=-1), 1, atol=1e-4):
                raise ValueError("Non-unit quaternion in trajectory")
    return arrays


class OmniSceneConstraints:
    """Optional oracle for the existing bare-G1 solver; external DOFs are frozen."""

    def __init__(self, task, program, robot_model):
        self.policy = ScenePolicy(task, program)
        self.arrays = load_trajectory(task, self.policy.model)
        self.robot_model = robot_model
        self.frame = 0
        self.maps = []
        self.controlled_bodies = set()
        self.invariant_pairs = set()
        self.prefix = task.get("robot_joint_prefix", "robot/")
        prefix = task.get("robot_joint_prefix", "robot/")
        for j in range(robot_model.njnt):
            target = self.policy.model.joint(prefix + robot_model.joint(j).name)
            self.controlled_bodies.add(int(self.policy.model.jnt_bodyid[target.id]))
            kind = robot_model.jnt_type[j]
            if self.policy.model.jnt_type[target.id] != kind:
                raise ValueError("Robot joint type differs between optimizer and scene")
            width, dofs = (
                (7, 6)
                if kind == mujoco.mjtJoint.mjJNT_FREE
                else (4, 3)
                if kind == mujoco.mjtJoint.mjJNT_BALL
                else (1, 1)
            )
            self.maps.append(
                (
                    int(robot_model.jnt_qposadr[j]),
                    int(target.qposadr[0]),
                    width,
                    int(robot_model.jnt_dofadr[j]),
                    int(target.dofadr[0]),
                    dofs,
                )
            )
        self.dof_map = {a + k: b + k for _, _, _, a, b, n in self.maps for k in range(n)}

    def configure_locked_bodies(self, names):
        """Separate constant constraints under exact body SE(3) targets.

        This is structural dependency analysis, not a hand/object exemption:
        collisions of a moving forearm with an obstacle remain controllable.
        All pairs, including constant violations, stay in measure/audit.
        """
        model = self.policy.model
        locked = {model.body(self.prefix + name).id for name in names}
        fixed = set()
        for body in range(model.nbody):
            current = body
            while current:
                if current in locked:
                    fixed.add(body)
                    break
                if current in self.controlled_bodies:
                    break
                current = int(model.body_parentid[current])
            else:
                fixed.add(body)
        self.invariant_pairs = {
            (a, b)
            for a, b in self.policy.pairs
            if int(model.geom_bodyid[a]) in fixed and int(model.geom_bodyid[b]) in fixed
        }

    def set_frame(self, frame):
        self.frame = int(frame)

    def compose(self, qpos, frame=None):
        frame = self.frame if frame is None else frame
        scene_qpos = self.arrays["qpos"][frame].copy()
        for a, b, n, _, _, _ in self.maps:
            scene_qpos[b : b + n] = qpos[a : a + n]
        return scene_qpos

    def _update(self, qpos):
        kwargs = {
            key: self.arrays[key][self.frame] for key in ("mocap_pos", "mocap_quat") if key in self.arrays
        }
        self.policy.set_state(self.compose(qpos), self.frame, **kwargs)

    def measure(self, qpos):
        self._update(qpos)
        return self.policy.report()

    def linearize(self, qpos, dofs):
        self._update(qpos)
        model, data = self.policy.model, self.policy.data
        columns = [self.dof_map[int(k)] for k in dofs]
        rows, lower = [], []
        for item in self.policy.samples():
            if (item["a"], item["b"]) in self.invariant_pairs:
                continue
            first, second = item["points"][:3], item["points"][3:]
            direction = first - second
            norm = np.linalg.norm(direction)
            if norm < 1e-10:
                if item["violation"] > 1e-6:
                    raise RuntimeError("Degenerate penetration normal; repair initialization before solving")
                continue
            normal = np.sign(item["distance"] or 1.0) * direction / norm
            jacobians = []
            for geom, point in ((item["a"], first), (item["b"], second)):
                jac = np.zeros((3, model.nv))
                mujoco.mj_jac(model, data, jac, None, point, int(model.geom_bodyid[geom]))
                jacobians.append(jac[:, columns])
            rows.append(normal @ (jacobians[0] - jacobians[1]))
            lower.append(item["margin"] - item["distance"])
        return np.asarray(rows).reshape(-1, len(columns)), np.asarray(lower)
