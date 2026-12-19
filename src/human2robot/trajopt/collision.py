"""Exact signed distances between the robot and everything it must not penetrate.

Geometry comes from the scene model itself: MuJoCo's collision pipeline reports every geom pair within
a detection distance with its signed distance, normal and witness point (native GJK/EPA for convex
meshes, analytic routines for primitives). These are the geoms the physics stage simulates and the gate
metrics measure. The depth of a capsule whose axis passes right through a thin box is not meaningful
in MuJoCo; rows are reliable in the near-contact regime the solver operates in.

Which pairs matter, and how far apart they must stay, is decided by the scene policy (regions,
phases and contact rules written at packaging time) plus the clearance margins below.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class CollisionConfig:
    detection_m: float = 0.03
    """Pairs closer than this are evaluated exactly."""
    safety_m: float = 0.001
    """Added to every clearance the policy asks for, so the result clears the audit with room to spare."""
    lower_body_object_clearance_m: float = 0.02
    """The physics stage terminates on leg-object contact, so the reference keeps real clearance."""


def _descendants(model: mujoco.MjModel, root: int) -> set[int]:
    out = set()
    for body in range(model.nbody):
        current = body
        while current and current != root:
            current = int(model.body_parentid[current])
        if current == root:
            out.add(body)
    return out


class CollisionWorld:
    """Policy-aware distance rows for one robot in one scene."""

    def __init__(
        self,
        robot,
        policy: dict,
        object_bodies: tuple[str, ...],
        lower_body_roots: tuple[str, ...],
        config: CollisionConfig = CollisionConfig(),
    ):
        self.config = config
        m = robot.model
        # Detection distance: the per-geom margin, and the per-body maximum that MuJoCo's midphase
        # culls with (computed at compile time, so it has to follow a margin changed afterwards).
        # Keep narrow-phase noise below the smallest useful line-search displacement.
        m.opt.ccd_tolerance = min(m.opt.ccd_tolerance, 1e-9)
        self._box = m.geom_type == mujoco.mjtGeom.mjGEOM_BOX
        self._segment = np.empty(6)
        self._solids: dict[int, object] = {}
        m.geom_margin[:] = config.detection_m
        m.body_margin[:] = config.detection_m
        task, program = policy["task"], policy["program"]
        if any("box" in region for region in task["regions"]):
            raise NotImplementedError("Box-restricted regions are not supported by the trajectory solver")
        geom_body = m.geom_bodyid
        collidable = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        robot_bodies = _descendants(m, robot.root_body)
        self.robot_geom = collidable & np.isin(geom_body, list(robot_bodies))
        self.object_geom = collidable & np.isin(geom_body, [m.body(n).id for n in object_bodies])
        self.plane_geom = m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
        hands = [_descendants(m, int(robot.body_ids[w])) for w in robot.wrists]
        self.hand_of = np.full(m.ngeom, -1)
        for h, bodies in enumerate(hands):
            self.hand_of[self.robot_geom & np.isin(geom_body, list(bodies))] = h
        lower = {robot.root_body}
        for name in lower_body_roots:
            lower |= _descendants(m, m.body(robot.spec.prefix + name).id)
        self.lower_geom = self.robot_geom & np.isin(geom_body, list(lower))
        feet = [int(robot.body_ids[f]) for f in robot.feet]
        self.sole_geom = self.robot_geom & np.isin(geom_body, feet)
        self._filter_pairs(m, collidable)

        # Region membership and rules, resolved once.
        regions = {}
        for region in task["regions"]:
            bodies = {m.body(n).id for n in region.get("bodies", [])}
            for name in region.get("subtrees", []):
                bodies |= _descendants(m, m.body(name).id)
            member = np.isin(geom_body, list(bodies)) & collidable
            for name in region.get("geoms", []):
                member[m.geom(name).id] = True
            regions[region["id"]] = member
        self.rules = [
            (regions[r["a"]], regions[r["b"]], r["mode"] == "avoid", float(r["clearance_m"]),
             float(r["penetration_tolerance_m"]), frozenset(r["phases"]))
            for r in program["contacts"]
        ]  # fmt: skip
        self.default_clearance = float(program["default_clearance_m"])
        frames = int(task["timeline"]["frames"])
        self.phase = np.empty(frames, dtype=object)
        for phase in program["phases"]:
            self.phase[int(phase["start"]) : int(phase["end"])] = phase["id"]
        if any(p is None for p in self.phase):
            raise ValueError("Scene policy phases do not cover the timeline")
        self._margin_cache: dict[tuple[int, int, str], float | None] = {}
        self._jp = np.empty((3, m.nv))

    def _filter_pairs(self, m: mujoco.MjModel, collidable: np.ndarray) -> None:
        """Keep MuJoCo from generating the pairs the body solve never acts on.

        Object against environment, geoms of the same hand, and feet against the floor plane make up
        most near pairs of a scene. Collision bits remove them before the narrow phase: one bit for
        the robot body, one per hand, one for the feet; everything else only receives.
        """
        body, left, right, foot, everything = 1, 2, 4, 8, 15
        contype = np.where(self.robot_geom, body, 0)
        affinity = np.where(collidable, everything, 0)
        for hand, bit in ((0, left), (1, right)):
            contype[self.hand_of == hand] = bit
            affinity[self.hand_of == hand] = everything & ~bit
        contype[self.sole_geom] = foot
        affinity[collidable & self.plane_geom] = everything & ~foot
        m.geom_contype[:] = contype
        m.geom_conaffinity[:] = affinity

    def required_distance(self, g1: int, g2: int, phase: str) -> float | None:
        """Signed distance the pair must keep in this phase, or ``None`` if the body solve has no say.

        The policy is read exactly as the scene audit reads it: rules that match a pair replace the
        default clearance, and an allowed contact may be as deep as its penetration tolerance (a
        negative requirement).
        """
        key = (g1, g2, phase)
        if key in self._margin_cache:
            return self._margin_cache[key]
        r1, r2 = bool(self.robot_geom[g1]), bool(self.robot_geom[g2])
        margin: float | None
        if not (r1 or r2):
            margin = None  # object against environment: fixed by the data
        elif r1 and r2 and self.hand_of[g1] >= 0 and self.hand_of[g1] == self.hand_of[g2]:
            margin = None  # inside one hand: finger joints are not body variables
        elif (self.sole_geom[g1] and self.plane_geom[g2]) or (self.sole_geom[g2] and self.plane_geom[g1]):
            margin = None  # soles against the floor are handled by the stance and floor rows
        else:
            matches = [
                (avoid, clearance, tolerance)
                for a, b, avoid, clearance, tolerance, phases in self.rules
                if phase in phases and ((a[g1] and b[g2]) or (a[g2] and b[g1]))
            ]
            if any(not avoid for avoid, _, _ in matches):
                margin = max(c if avoid else -t for avoid, c, t in matches)
            else:
                margin = max((c for _, c, _ in matches), default=self.default_clearance) + self.config.safety_m
                lower_object = (self.lower_geom[g1] and self.object_geom[g2]) or (
                    self.lower_geom[g2] and self.object_geom[g1]
                )
                if lower_object:
                    margin = max(margin, self.config.lower_body_object_clearance_m)
        self._margin_cache[key] = margin
        return margin

    def rows(self, robot, frame: int, jacobians: bool, out: list) -> None:
        """Append ``(frame, distance, required, jacobian, (g1, g2))`` for every relevant near pair.

        Distances, normals and witness points are MuJoCo's own contacts (native GJK/EPA for convex
        meshes, analytic for primitives), with the pair's deepest contact kept.
        """
        m, d = robot.model, robot.data
        mujoco.mj_collision(m, d)
        if d.ncon == 0:
            return
        contacts = d.contact
        geoms, distance = contacts.geom, contacts.dist
        g1, g2 = geoms[:, 0], geoms[:, 1]
        index = np.arange(d.ncon)
        # Deepest contact of each pair: sort by pair, then by distance, and take each pair's first.
        pair = g1[index].astype(np.int64) * m.ngeom + g2[index]
        order = index[np.lexsort((distance[index], pair))]
        ordered = g1[order].astype(np.int64) * m.ngeom + g2[order]
        phase = self.phase[min(frame, len(self.phase) - 1)]
        for k in order[np.r_[True, ordered[1:] != ordered[:-1]]]:
            a, b = int(g1[k]), int(g2[k])
            required = self.required_distance(a, b, phase)
            if required is not None:
                self._append(robot, frame, contacts[k], a, b, required, jacobians, out)

    def _box_witness(self, m, d, a: int, b: int):
        """Resolve a degenerate zero-length native box-box witness via exact FCL queries."""
        import fcl

        def _solid(g: int):
            if g not in self._solids:
                self._solids[g] = fcl.CollisionObject(fcl.Box(*(2.0 * m.geom_size[g])))
            obj = self._solids[g]
            obj.setTransform(fcl.Transform(d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]))
            return obj

        first, second = _solid(a), _solid(b)
        result = fcl.DistanceResult()
        gap = fcl.distance(first, second, fcl.DistanceRequest(enable_nearest_points=True), result)
        if gap > 0.0:
            p, q = result.nearest_points
            return float(gap), (p + q) * 0.5, (q - p) / gap
        overlaps = fcl.CollisionResult()
        fcl.collide(first, second, fcl.CollisionRequest(8, True), overlaps)
        if not overlaps.contacts:
            raise ValueError("Box distance and collision witnesses disagree")
        deepest = max(overlaps.contacts, key=lambda c: c.penetration_depth)
        return -float(deepest.penetration_depth), deepest.pos, deepest.normal

    def witness(self, m, d, a: int, b: int, contact):
        """Query exact unpadded box-box signed distance and normal.

        MuJoCo's padded box manifold can switch clipping features abruptly under large
        detection margins and report deep overlap even for separated boxes.
        """
        if self._box[a] and self._box[b]:
            seg = self._segment
            radius = self.config.detection_m
            dist = mujoco.mj_geomDistance(m, d, a, b, radius, seg)
            if dist >= radius:
                return None
            if abs(dist) > 1e-10:
                normal = (seg[3:] - seg[:3]) / dist
                return float(dist), (seg[:3] + seg[3:]) * 0.5, normal
            return self._box_witness(m, d, a, b)
        return float(contact.dist), contact.pos.copy(), contact.frame[:3].copy()

    def _append(self, robot, frame, contact, g1, g2, required, jacobians, out) -> None:
        m, d = robot.model, robot.data
        measurement = self.witness(m, d, g1, g2, contact)
        if measurement is None:
            return
        distance, pos, normal = measurement
        jac = None
        if jacobians:
            half = 0.5 * distance * normal
            mujoco.mj_jac(m, d, self._jp, None, pos + half, int(m.geom_bodyid[g2]))
            jac = normal @ self._jp[:, robot.dofs]
            mujoco.mj_jac(m, d, self._jp, None, pos - half, int(m.geom_bodyid[g1]))
            jac = jac - normal @ self._jp[:, robot.dofs]
        out.append((frame, distance, required, jac, (g1, g2)))


def attach(robot, policy: dict, object_bodies: tuple[str, ...], lower_body_roots: tuple[str, ...],
           config: CollisionConfig = CollisionConfig()) -> CollisionWorld:  # fmt: skip
    """Give ``robot`` a collision world; its sweeps then include near-contact rows."""
    robot.collision = CollisionWorld(robot, policy, object_bodies, lower_body_roots, config)
    return robot.collision
