"""Native coupled OmniHand FK and derivatives, independent of task identity."""

import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from human2robot.hands.kinematics import _palm_frame_from_landmarks

from .assets import OUTPUT, load_a3_model
from .hand_collision import HandSelfCollision

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
MANO_MCP = (13, 1, 4, 10, 7)
MANO_PIP = (14, 2, 5, 11, 8)


def skew(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def left_rotation_jacobian(v):
    a = np.linalg.norm(v)
    k = skew(v)
    if a < 1e-6:
        return np.eye(3) + 0.5 * k + k @ k / 6
    return np.eye(3) + (1 - np.cos(a)) / a**2 * k + (a - np.sin(a)) / a**3 * (k @ k)


class HandModel:
    def __init__(self, side, assets=OUTPUT):
        self.side = side
        self.prefix = "L_" if side == "left" else "R_"
        self.model = load_a3_model(assets / f"{side}_hand.mjb")
        self.data = mujoco.MjData(self.model)
        self.self_collision = HandSelfCollision(
            self.model, load_a3_model(assets / "robot.mjb")
        )
        self.manifest = json.loads((assets / "manifest.json").read_text())
        self.names = [self.model.joint(i).name for i in range(1, self.model.njnt)]
        self.active = [n for n in self.names if n not in self.manifest["mimic"]]
        self.qids = np.array([self.model.joint(n).qposadr[0] for n in self.names])
        self.dids = np.array([self.model.joint(n).dofadr[0] for n in self.names])
        self.coupling = np.zeros((len(self.names), len(self.active)))
        self.low, self.high, self.speed = [], [], []
        for name in self.active:
            lim = self.manifest["joint_limits"][name]
            lo, hi = self.model.joint(name).range
            self.low.append(max(lo, lim["lower"]))
            self.high.append(min(hi, lim["upper"]))
            self.speed.append(lim["velocity"])
        self.low, self.high, self.speed = map(np.array, (self.low, self.high, self.speed))
        for i, name in enumerate(self.names):
            coupling = self.manifest["mimic"].get(name)
            parent = coupling["joint"] if coupling else name
            ratio = float(coupling.get("multiplier", 1)) if coupling else 1.0
            if coupling and float(coupling.get("offset", 0)) != 0:
                raise ValueError("Nonzero mimic offsets require an explicit adapter")
            col = self.active.index(parent)
            self.coupling[i, col] = ratio
            bounds = sorted(self.model.joint(name).range / ratio)
            self.low[col] = max(self.low[col], bounds[0])
            self.high[col] = min(self.high[col], bounds[1])
            self.speed[col] = min(
                self.speed[col], self.manifest["joint_limits"][name]["velocity"] / abs(ratio)
            )
        urdf = ET.parse(self.manifest["urdf"]).getroot()
        tips = []
        for finger in FINGERS:
            j = urdf.find(f"joint[@name='{self.prefix}{finger}_tip_joint']")
            tips.append(
                (
                    self.model.body(j.find("parent").get("link")).id,
                    np.fromstring(j.find("origin").get("xyz"), sep=" "),
                )
            )
        self.tips = tips
        self.mcps = [
            (
                self.model.body(
                    self.prefix + finger + ("_mcp_link" if finger == "thumb" else "_pip_link")
                ).id,
                np.zeros(3),
            )
            for finger in FINGERS
        ]
        self.pips = [
            (
                self.model.body(
                    self.prefix + finger + ("_pip_link" if finger == "thumb" else "_dip_link")
                ).id,
                np.zeros(3),
            )
            for finger in FINGERS
        ]
        # A deterministic physical-surface sample for the object collision barrier.
        samples = []
        for g in range(self.model.ngeom):
            if not (self.model.geom_contype[g] or self.model.geom_conaffinity[g]):
                continue
            geom_type = self.model.geom_type[g]
            size = self.model.geom_size[g]
            if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
                points = (
                    np.array(
                        [
                            [x, y, z]
                            for x in (-1, 0, 1)
                            for y in (-1, 0, 1)
                            for z in (-1, 0, 1)
                            if max(abs(x), abs(y), abs(z)) == 1
                        ]
                    )
                    * size
                )
            elif geom_type == mujoco.mjtGeom.mjGEOM_MESH:
                mid = self.model.geom_dataid[g]
                a, n = self.model.mesh_vertadr[mid], self.model.mesh_vertnum[mid]
                points = self.model.mesh_vert[a : a + n][np.linspace(0, n - 1, min(40, n), dtype=int)]
            elif geom_type in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
                angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
                points = np.array(
                    [
                        [size[0] * np.cos(a), size[0] * np.sin(a), z]
                        for z in (-size[1], 0, size[1])
                        for a in angles
                    ]
                )
                if geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
                    points = np.vstack([points, [0, 0, size[1] + size[0]], [0, 0, -size[1] - size[0]]])
            elif geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
                points = np.vstack([np.eye(3), -np.eye(3)]) * size[0]
            else:
                raise ValueError(f"Unsupported physical hand shape: {geom_type}")
            rotation = Rotation.from_quat(self.model.geom_quat[g], scalar_first=True).as_matrix()
            points = points @ rotation.T + self.model.geom_pos[g]
            samples.extend((int(self.model.geom_bodyid[g]), p) for p in points)
        self.surface = samples
        self.forward(np.zeros(6 + len(self.active)), np.eye(3))
        mcp, _ = self.points(self.mcps)
        self.palm_local = _palm_frame_from_landmarks(
            np.array([0.048, 0, 0]), *mcp[1:], is_left=side == "left"
        )
        self.mcp_center = mcp[1:].mean(0)

    def forward(self, x, basis):
        rotation = Rotation.from_rotvec(x[3:6]).as_matrix() @ basis
        self.data.qpos[:3] = x[:3]
        self.data.qpos[3:7] = Rotation.from_matrix(rotation).as_quat(scalar_first=True)
        self.data.qpos[self.qids] = self.coupling @ x[6:]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        self.mapping = np.zeros((self.model.nv, len(x)))
        self.mapping[:3, :3] = np.eye(3)
        self.mapping[3:6, 3:6] = rotation.T @ left_rotation_jacobian(x[3:6])
        self.mapping[self.dids, 6:] = self.coupling

    def points(self, points):
        positions, jacobians = [], []
        cache = {}
        for bid, local in points:
            if bid not in cache:
                jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
                mujoco.mj_jacBody(self.model, self.data, jp, jr, bid)
                cache[bid] = jp @ self.mapping, jr @ self.mapping
            jp, jr = cache[bid]
            offset = self.data.xmat[bid].reshape(3, 3) @ local
            positions.append(self.data.xpos[bid] + offset)
            jacobians.append(jp - skew(offset) @ jr)
        return np.array(positions), np.array(jacobians)
