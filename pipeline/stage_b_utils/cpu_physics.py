"""Native MuJoCo geometry, contact wrench and reset probes for the v4 clips."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from campaign_paths import A3_DERIVED_DIR, CLIPS, REFS, RUNS, read_json
from scipy.spatial.transform import Rotation

MANIFEST = A3_DERIVED_DIR / "manifest.json"
FLEX = ("thumb_mcp_joint", "index_pip_joint", "middle_pip_joint", "ring_pip_joint", "pinky_pip_joint")
WRISTS = ["robot/" + side + "_wrist_yaw_link" for side in ("left", "right")]


def rot_error(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return 2.0 * float(np.arccos(np.clip(abs(a @ b), 0.0, 1.0)))


def scene_subset(path, wrists):
    """Keep the free object and every support. Optionally retain two articulated hands."""
    root = ET.parse(path).getroot()
    world = root.find("worldbody")
    robot = world.find("body[@name='robot/pelvis']")
    world.remove(robot)
    for name in WRISTS if wrists else []:
        hand = robot.find(f".//body[@name='{name}']")
        hand.remove(hand.find("joint"))
        hand.set("mocap", "true")
        hand.set("pos", "0 0 0")
        hand.set("quat", "1 0 0 0")
        world.append(hand)
    names = {e.get("name") for e in world.iter()}
    for section in ("contact", "equality", "actuator"):
        parent = root.find(section)
        for e in list(parent):
            if any(e.get(k) not in names for k in
                   ("body1", "body2", "geom1", "geom2", "joint", "joint1", "joint2")
                   if k in e.attrib):
                parent.remove(e)
    for section in ("keyframe", "sensor"):
        root.remove(root.find(section))
    used = {g.get("mesh") for g in world.iter("geom")}
    for mesh in root.findall("asset/mesh"):
        if mesh.get("name") not in used:
            root.find("asset").remove(mesh)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class SceneModel:
    def __init__(self, model, motion, family, obj_name=None, obj_body=None, obj_free_joint=None, obj_art_joints=()):
        self.object_writes = 0
        self.m = model
        self.d = mj.MjData(model)
        self.family = family
        obj_name = obj_name or family
        obj_body = obj_body or family
        self.obj = model.body(f"{obj_name}/{obj_body}").id
        if obj_free_joint is None and not obj_art_joints:
            obj_free_joint = f"{obj_name}_free_joint"
        if obj_free_joint:
            joint = model.joint(f"{obj_name}/{obj_free_joint}")
            self.oq = int(joint.qposadr[0])
            self.ov = int(joint.dofadr[0])
        else:
            self.oq = None
            self.ov = None
        self.obj_art_q = np.array([int(model.joint(f"{obj_name}/{jn}").qposadr[0]) for jn in obj_art_joints], dtype=int)
        self.obj_art_v = np.array([int(model.joint(f"{obj_name}/{jn}").dofadr[0]) for jn in obj_art_joints], dtype=int)
        self.names = motion["joint_names"].tolist()
        self.act_names = [model.joint(int(j)).name.split("/")[-1] for j in model.actuator_trnid[:, 0]]
        self.act_cols = [self.names.index(n) for n in self.act_names]
        self.act_range = model.jnt_range[model.actuator_trnid[:, 0]]
        self.geom_class = []
        for i in range(model.ngeom):
            name = model.geom(i).name
            if name.startswith(obj_name + "/"):
                kind = "object"
            elif name == "terrain" or name.startswith("terrain/"):
                kind = "floor"
            elif name.startswith(("robot/L_", "robot/left_wrist_yaw_link")):
                kind = "left"
            elif name.startswith(("robot/R_", "robot/right_wrist_yaw_link")):
                kind = "right"
            elif name.startswith("robot/"):
                kind = "foot" if "_foot" in name else "robot"
            else:
                kind = "room"
            self.geom_class.append(kind)
        self.obj_geoms = [i for i, n in enumerate(self.geom_class)
                          if n == "object" and model.geom_contype[i]]
        self.mass = float(model.body_mass[self.obj])
        self.inertia = model.body_inertia[self.obj].copy()
        self.joint_rows = []
        self.wrists = []
        for j in range(model.njnt):
            jname = model.joint(j).name or ""
            if model.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE and jname.startswith("robot/"):
                self.joint_rows.append((model.jnt_qposadr[j], model.jnt_dofadr[j],
                                        self.names.index(jname.split("/")[-1])))
        self.hq, self.hv, self.hc = np.array(self.joint_rows, dtype=int).reshape(-1, 3).T
        self.root = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "robot/free_joint")
        for name in WRISTS:
            bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
            if bid >= 0:
                self.wrists.append(bid)
        self.motion = motion

    def reset(self, frame, *, still=False, wrists=None):
        z, m, d = self.motion, self.m, self.d
        mj.mj_resetData(m, d)
        def free_joint(qadr, vadr, stem):
            p, q = z[stem + "_pos_w"][frame], z[stem + "_quat_w"][frame].astype(float)
            d.qpos[qadr:qadr+7] = np.r_[p, q / np.linalg.norm(q)]
            if not still:
                d.qvel[vadr:vadr+3] = z[stem + "_lin_vel_w"][frame]
                r = Rotation.from_quat(q[[1, 2, 3, 0]])
                d.qvel[vadr+3:vadr+6] = r.inv().apply(z[stem + "_ang_vel_w"][frame])
        if self.oq is not None:
            free_joint(self.oq, self.ov, "object")
        if len(self.obj_art_q) > 0 and "object_joint_pos" in z:
            d.qpos[self.obj_art_q] = z["object_joint_pos"][frame]
            if not still and "object_joint_vel" in z:
                d.qvel[self.obj_art_v] = z["object_joint_vel"][frame]
        self.object_writes += 1
        if self.root >= 0:
            free_joint(m.jnt_qposadr[self.root], m.jnt_dofadr[self.root], "root")
        d.qpos[self.hq] = z["joint_pos"][frame, self.hc]
        if not still:
            d.qvel[self.hv] = z["joint_vel"][frame, self.hc]
        if wrists is not None:
            ids = m.body_mocapid[self.wrists]
            d.mocap_pos[ids], d.mocap_quat[ids] = wrists
        self.control(frame, 0)
        mj.mj_forward(m, d)

    def control(self, frame, offset):
        target = self.motion["joint_pos"][frame] + offset
        self.d.ctrl[:] = np.clip(target[self.act_cols], *self.act_range.T)

    def scale_mass(self, factor):
        self.m.body_mass[self.obj] = self.mass * factor
        self.m.body_inertia[self.obj] = self.inertia * factor
        mj.mj_setConst(self.m, self.d)

    def geometry(self):
        depth = dict.fromkeys(("object_room", "robot_room", "object_floor",
                               "nonfoot_floor", "foot_floor", "hand_object"), 0.0)
        pairs = {}
        for c in self.d.contact:
            a, b = self.geom_class[c.geom1], self.geom_class[c.geom2]
            kinds = {a, b}
            if "room" in kinds and "floor" not in kinds:
                key = "object_room" if "object" in kinds else "robot_room"
            elif "floor" in kinds:
                key = "object_floor" if "object" in kinds else "foot_floor" if "foot" in kinds else "nonfoot_floor"
            elif "object" in kinds and kinds.intersection(("left", "right")):
                key = "hand_object"
            else:
                continue
            if -c.dist > depth[key]:
                depth[key] = float(-c.dist)
                pairs[key] = [self.m.geom(c.geom1).name, self.m.geom(c.geom2).name]
        return depth, pairs

    def hand_wrenches(self):
        """World-frame force and moment about object COM, positive force on object."""
        wrench = np.zeros((2, 6))
        normal = np.zeros(2)
        f = np.zeros(6)
        for i, c in enumerate(self.d.contact):
            a, b = self.geom_class[c.geom1], self.geom_class[c.geom2]
            if "object" not in (a, b):
                continue
            other = a if b == "object" else b
            if other not in ("left", "right"):
                continue
            h = int(other == "right")
            mj.mj_contactForce(self.m, self.d, i, f)
            world = c.frame.reshape(3, 3).T
            sign = 1 if b == "object" else -1
            force = sign * (world @ f[:3])
            wrench[h, :3] += force
            wrench[h, 3:] += sign * (world @ f[3:]) + np.cross(c.pos - self.d.xipos[self.obj], force)
            normal[h] += max(0.0, float(f[0]))
        return normal, wrench


class ClipAudit:
    def __init__(self, ep):
        self.ep = ep
        self.clip = read_json(CLIPS / ep / "clip.json")
        self.family = self.clip["family"]
        self.z = dict(np.load(CLIPS / ep / "motion_objwm.npz"))
        self.raw = dict(np.load(REFS / ep / "reference_50hz/motion_50hz.npz"))
        model_path = RUNS / "preparation/cpu_models" / (self.clip.get("scene_group", self.family) + ".xml")
        obj_spec = self.clip["object"]
        obj_kw = dict(
            obj_name=obj_spec["name"],
            obj_body=obj_spec["body"],
            obj_free_joint=obj_spec.get("free_joint"),
            obj_art_joints=tuple(obj_spec.get("articulated_joint_names") or ()),
        )
        self.robot = SceneModel(mj.MjModel.from_xml_path(str(model_path)), self.z, self.family, **obj_kw)
        self.hands = SceneModel(scene_subset(model_path, True), self.z, self.family, **obj_kw)
        self.bare = SceneModel(scene_subset(model_path, False), self.z, self.family, **obj_kw)
        assert self.robot.m.neq == self.hands.m.neq == 12
        assert self.robot.m.nu == 51 and self.hands.m.nu == 20
        assert np.isclose(self.robot.mass, self.clip["object"]["mass_kg"])
        self.T = self.clip["frames"]
        self.legacy = np.load(RUNS / "preparation" / ep / "native_default.npy")

    def wrist_poses(self, frame):
        self.robot.reset(frame, still=True)
        d, ids = self.robot.d, self.robot.wrists
        return d.xpos[ids].copy(), d.xquat[ids].copy()

    def static_probe(self, frame, grip=None):
        model = self.bare if grip is None else self.hands
        if grip is None:
            model.reset(frame, still=True)
        else:
            model.reset(frame, still=True, wrists=self.wrist_poses(frame))
            model.control(frame, grip[frame])
        d, m = model.d, model.m
        p0, q0 = d.xpos[model.obj].copy(), d.xquat[model.obj].copy()
        pos, rot, forces, upward = [], [], [], []
        for _ in range(40):
            mj.mj_step(m, d, nstep=4)
            pos.append(float(np.linalg.norm(d.xpos[model.obj] - p0)))
            rot.append(rot_error(d.xquat[model.obj], q0))
            if grip is not None:
                normal, wrench = model.hand_wrenches()
                forces.append(normal)
                upward.append(wrench[:, 2].sum())
        vel6 = np.zeros(6)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_XBODY, model.obj, vel6, 0)
        return {
            "duration_s": 0.8, "position_drift_max_m": max(pos),
            "angle_drift_max_rad": max(rot), "position_drift_end_m": pos[-1],
            "angle_drift_end_rad": rot[-1],
            "terminal_speed_m_s": float(np.linalg.norm(vel6[3:])),
            "terminal_angular_speed_rad_s": float(np.linalg.norm(vel6[:3])),
            "final_100ms_normal_force_N": np.mean(forces[-5:], axis=0).tolist() if forces else None,
            "final_100ms_hand_vertical_force_N": float(np.mean(upward[-5:])) if forces else None,
        }

    def geometry_scan(self):
        out = []
        for f in range(self.T):
            self.robot.reset(f, still=True)
            depth, pair = self.robot.geometry()
            normal, _ = self.robot.hand_wrenches()
            out.append({"frame": f, "depth_m": depth, "contact_pairs": pair,
                        "reset_hand_normal_N": normal.tolist()})
        return out
