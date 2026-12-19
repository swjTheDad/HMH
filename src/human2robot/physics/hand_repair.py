"""Accepted local arm/finger physical-contact repair; fixed body and object."""

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class HandRepair:
    def __init__(self, model, side, object_prefix, environment_prefixes):
        self.m, self.d, self.side = model, mujoco.MjData(model), side
        self.base = model.body("robot/" + side + "_xhand_base").id
        arm_names = [
            side + "_" + s + "_joint"
            for s in (
                "shoulder_pitch",
                "shoulder_roll",
                "shoulder_yaw",
                "elbow",
                "wrist_roll",
                "wrist_pitch",
                "wrist_yaw",
            )
        ]
        self.jids = np.array(
            [model.joint("robot/" + n).id for n in arm_names]
            + [j for j in range(model.njnt) if model.joint(j).name.startswith("robot/" + side + "_hand_")]
        )
        self.adr = model.jnt_qposadr[self.jids]
        self.bounds = model.jnt_range[self.jids]
        names = [side + "_xhand_palm_collision"] + [
            side + "_hand_" + s + "_collision"
            for s in ("thumb_rota_tip", "index_rota_tip", "mid_tip", "ring_tip", "pinky_tip")
        ]
        self.hand = [model.geom("robot/" + n).id for n in names]
        self.obj = [
            g
            for g in range(model.ngeom)
            if model.geom(g).name.startswith(object_prefix)
            and (model.geom_contype[g] or model.geom_conaffinity[g])
        ]
        self.tables = [
            g for g in range(model.ngeom) if model.geom(g).name.startswith(tuple(environment_prefixes))
        ]
        root = model.body("robot/" + side + "_shoulder_pitch_link").id
        arm_bodies = {root}
        for b in range(root + 1, model.nbody):
            if model.body_parentid[b] in arm_bodies:
                arm_bodies.add(b)
        self.arm = [
            g
            for g in range(model.ngeom)
            if model.geom_bodyid[g] in arm_bodies
            and model.geom_contype[g] | model.geom_conaffinity[g]
            and g not in self.hand
        ]
        self.previous_delta = np.zeros(len(self.adr))
        self.previous_x = None
        self.anchors = {}

    def forward(self, q):
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_collision(self.m, self.d)
        self.contact_distances = {}
        for contact in self.d.contact[: self.d.ncon]:
            pair = tuple(sorted((int(contact.geom1), int(contact.geom2))))
            self.contact_distances[pair] = min(float(contact.dist), self.contact_distances.get(pair, np.inf))

    def distances(self, ids, other):
        # Bounding spheres prune only pairs farther than the distance cutoff.
        result = []
        other = np.array(other, dtype=int)
        for g in ids:
            near = np.linalg.norm(self.d.geom_xpos[other] - self.d.geom_xpos[g], axis=1) < (
                self.m.geom_rbound[other] + self.m.geom_rbound[g] + 0.08
            )
            distances = []
            for h in other[near]:
                pair = tuple(sorted((g, int(h))))
                if pair in self.contact_distances:
                    distance = self.contact_distances[pair]
                else:
                    witness = np.zeros(6)
                    distance = mujoco.mj_geomDistance(self.m, self.d, g, int(h), 0.08, witness)
                    # Native CCD sometimes returns zero with distinct closest
                    # points and NO actual contact. Retain that measured gap;
                    # treating it as contact produces a flat, false optimum.
                    if abs(distance) < 1e-12:
                        distance = float(np.linalg.norm(witness[3:] - witness[:3]))
                distances.append(distance)
            result.append(min(distances, default=0.08))
        return np.asarray(result)

    def contact_anchor(self, geom):
        matches = [
            c
            for c in self.d.contact[: self.d.ncon]
            if (c.geom1 == geom and c.geom2 in self.obj) or (c.geom2 == geom and c.geom1 in self.obj)
        ]
        if matches:
            c = min(matches, key=lambda c: abs(c.dist + 0.0002))
            normal = np.asarray(c.frame[:3]).copy()
            p1, p2 = c.pos - 0.5 * c.dist * normal, c.pos + 0.5 * c.dist * normal
            if c.geom1 == geom:
                hand, obj, oid = p1, p2, int(c.geom2)
            else:
                hand, obj, oid, normal = p2, p1, int(c.geom1), -normal
        elif geom in self.anchors:
            return self.anchors[geom]
        else:
            candidates = []
            for oid in self.obj:
                witness = np.zeros(6)
                mujoco.mj_geomDistance(self.m, self.d, geom, oid, 0.15, witness)
                gap = np.linalg.norm(witness[3:] - witness[:3])
                if gap > 1e-9:
                    candidates.append((gap, oid, witness.copy()))
            _, oid, witness = min(candidates, key=lambda x: x[0])
            hand, obj = witness[:3], witness[3:]
            normal = (obj - hand) / np.linalg.norm(obj - hand)
        hand_r = self.d.geom_xmat[geom].reshape(3, 3)
        obj_r = self.d.geom_xmat[oid].reshape(3, 3)
        return (
            geom,
            oid,
            hand_r.T @ (hand - self.d.geom_xpos[geom]),
            obj_r.T @ (obj - self.d.geom_xpos[oid]),
            obj_r.T @ normal,
        )

    def solve(self, q, active, max_nfev=70):
        self.forward(q)
        baseline = self.distances(self.hand, self.obj)
        target_pos = self.d.xpos[self.base].copy()
        target_rot = self.d.xmat[self.base].reshape(3, 3).copy()
        desired = (baseline < 0.004) & active
        desired[0] = False  # A palm proximity is not a required grasp contact.
        if active and desired[1:].sum() < 2:
            # Preserve the supplied grasp phase even at the final interpolated
            # samples; never relabel a missed grasp as an inactive hand.
            desired[1 + np.argsort(baseline[1:])[:2]] = True
        anchors = []
        xref = q[self.adr].copy()
        lower = np.maximum(self.bounds[:, 0], xref - np.r_[np.full(7, 0.16), np.full(12, 0.45)])
        upper = np.minimum(self.bounds[:, 1], xref + np.r_[np.full(7, 0.16), np.full(12, 0.45)])
        x0 = np.clip(xref + self.previous_delta * 0.7, lower + 1e-10, upper - 1e-10)
        work = q.copy()

        def residual(x):
            work[self.adr] = x
            self.forward(work)
            dist = self.distances(self.hand, self.obj)
            table = self.distances(self.hand + self.arm, self.tables)
            arm_object = self.distances(self.arm, self.obj)
            rot = Rotation.from_matrix(self.d.xmat[self.base].reshape(3, 3) @ target_rot.T).as_rotvec()
            delta = x - xref
            grasp = []
            for g, oid, hand_local, object_local, normal_local in anchors:
                hand = self.d.geom_xpos[g] + self.d.geom_xmat[g].reshape(3, 3) @ hand_local
                obj_r = self.d.geom_xmat[oid].reshape(3, 3)
                obj = self.d.geom_xpos[oid] + obj_r @ object_local
                normal = obj_r @ normal_local
                difference = obj - hand
                gap = difference @ normal
                grasp.extend([(gap + 0.0002) / 0.00015, *((difference - gap * normal) / 0.0002)])
            return np.r_[
                np.minimum(dist + 0.0003, 0) / 0.0001,
                (dist[desired] + 0.0002) / 0.001,
                grasp,
                np.minimum(table - 0.003, 0) / 0.0002,
                np.minimum(arm_object - 0.003, 0) / 0.0002,
                (self.d.xpos[self.base] - target_pos) / 0.004,
                rot / 0.04,
                delta[:7] / 0.06,
                delta[7:] / 0.25,
                (delta - self.previous_delta) / 0.04,
            ]

        if self.previous_x is not None and active:
            alternative = np.clip(self.previous_x, lower + 1e-10, upper - 1e-10)
            if np.linalg.norm(residual(alternative)) < np.linalg.norm(residual(x0)):
                x0 = alternative
        sol = least_squares(
            residual,
            x0,
            bounds=(lower, upper),
            max_nfev=max_nfev,
            diff_step=1e-5,
            ftol=1e-5,
            xtol=1e-6,
            gtol=1e-5,
        )
        work[self.adr] = sol.x
        self.forward(work)
        touching = {
            g for g in self.hand[1:] if any(tuple(sorted((g, h))) in self.contact_distances for h in self.obj)
        }
        if active and len(touching) < 2:
            distances = self.distances(self.hand, self.obj)
            chosen = list(touching)
            for i in np.argsort(distances[1:]):
                g = self.hand[int(i) + 1]
                if g not in chosen:
                    chosen.append(g)
                if len(chosen) >= 2:
                    break
            anchors = [self.contact_anchor(g) for g in chosen]
            sol = least_squares(
                residual,
                sol.x,
                bounds=(lower, upper),
                max_nfev=max_nfev,
                diff_step=1e-5,
                ftol=1e-6,
                xtol=1e-7,
                gtol=1e-6,
            )
        result = q.copy()
        result[self.adr] = sol.x
        self.previous_delta = sol.x - xref
        self.previous_x = sol.x.copy()
        self.forward(result)
        for i, g in enumerate(self.hand):
            if desired[i]:
                self.anchors[g] = self.contact_anchor(g)
        dist = self.distances(self.hand, self.obj)
        return result, {
            "side": self.side,
            "active": bool(active),
            "nfev": sol.nfev,
            "initial_max_penetration_mm": float(max(0, -baseline.min()) * 1000),
            "final_max_penetration_mm": float(max(0, -dist.min()) * 1000),
            "near_contact_tips": int((dist[1:] < 0.001).sum()),
            "wrist_position_change_mm": float(np.linalg.norm(self.d.xpos[self.base] - target_pos) * 1000),
            "wrist_rotation_change_deg": float(
                np.degrees(
                    Rotation.from_matrix(self.d.xmat[self.base].reshape(3, 3) @ target_rot.T).magnitude()
                )
            ),
            "joint_delta_max_rad": float(abs(sol.x - xref).max()),
        }
