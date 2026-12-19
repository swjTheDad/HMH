"""A3 scene and semantic body adapter for the shared trajectory equations."""

import itertools
import json
import shutil

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from human2robot.data.contracts import load_task, write_task
from human2robot.retarget.omni import HardRetargetConfig, OmniStyleHardEndEffectorRetargeter
from human2robot.retarget.omni.io import load_human_joints
from human2robot.retarget.omni.types import KinematicPoint, WristTargetTrajectory
from human2robot.scene.builder import environment_spec, object_spec, validate_environment_layout
from human2robot.scene.constraints import OmniSceneConstraints, load_model
from human2robot.understanding.review import signature, validate_review
from tasks.shared_trajectory.robot_geometry import Sole

from .assets import OUTPUT, save


def transforms(pose):
    t = np.tile(np.eye(4), (len(pose), 1, 1))
    t[:, :3, 3] = pose[:, :3]
    t[:, :3, :3] = Rotation.from_quat(pose[:, 3:7], scalar_first=True).as_matrix()
    return t


def assemble(source, hands_path, output):
    original = load_task(source)
    hands = dict(np.load(hands_path))
    human, obj = np.load(original.inputs.human_motion), np.load(original.inputs.object_motion)
    np.testing.assert_array_equal(hands["frames"], human["frames"])
    np.testing.assert_array_equal(hands["frames"], obj["frames"])
    np.testing.assert_array_equal(hands["object_qpos"], obj["qpos"])
    output.mkdir(parents=True, exist_ok=False)
    task = original.model_copy(deep=True)
    task.name = original.name + "_a3_ultra"
    task.output_dir = output
    task.robot.xml = OUTPUT / "robot.xml"
    task.robot.omni_xml = OUTPUT / "body.mjb"
    task.robot.hand_package = OUTPUT
    task.robot.hand_collision_manifest = None
    task.robot.palm_bounds = {}
    task.robot.root_body = "pelvis"
    # The existing core field explicitly means 12-DoF X-Hand. Native A3 hands
    # have their own named-joint contract in robot_adapter.json and lineage.json.
    task.inputs.hand_trajectory = None
    task.inputs.wrist_targets = output / "wrist_targets.npz"
    task.inputs.source_scene = output / "scene/scene.mjb"
    task.inputs.source_scene_motion = output / "scene/scene_motion.npz"
    task.model_review = output / "model_review.json"
    task.optimization.gait_initial = None
    # A3 elbow q=0 is already flexed; a G1 zero-angle anatomical bound would
    # remove valid A3 motion. Native mechanical limits and source bone tracking remain.
    task.optimization.omni["enforce_arm_elbow_hyperextension_constraint"] = False
    np.savez_compressed(
        task.inputs.wrist_targets,
        frames=hands["frames"],
        fps=hands["fps"],
        left_transform=transforms(hands["left_qpos"]),
        right_transform=transforms(hands["right_qpos"]),
        object_transform=transforms(hands["object_qpos"]),
    )
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.005
    spec.option.ccd_iterations = 50
    spec.worldbody.add_geom(
        name="terrain",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[100, 100, 0.1],
        contype=1,
        conaffinity=7,
        friction=[1, 0.005, 0.0001],
        rgba=[0.2, 0.3, 0.4, 1],
    )
    entities = {
        "robot": mujoco.MjSpec.from_file(str(task.robot.xml)),
        task.object.name: object_spec(task.object),
    }
    entities.update({e.name: environment_spec(e) for e in task.environment})
    for name, entity in entities.items():
        spec.attach(entity, prefix=name + "/", frame=spec.worldbody.add_frame())
    # libccd agrees with the audited convex backend at degenerate contacts.
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD
    model = spec.compile()
    validate_environment_layout(task, model)
    q = np.tile(model.qpos0, (len(hands["frames"]), 1))
    if task.object.free_joint:
        a = model.joint(task.object.name + "/" + task.object.free_joint).qposadr[0]
        q[:, a : a + 7] = obj["qpos"]
    for side in ("left", "right"):
        for k, name in enumerate(hands[side + "_joint_names"]):
            q[:, model.joint("robot/" + name).qposadr[0]] = hands[side + "_qpos"][:, 7 + k]
    for k, name in enumerate(task.object.articulated_joint_names):
        q[:, model.joint(task.object.name + "/" + name).qposadr[0]] = obj["joint_pos"][:, k]
    scene = output / "scene"
    scene.mkdir()
    mujoco.mj_saveModel(model, str(task.inputs.source_scene))
    spec.to_zip(str(scene / "scene.zip"))
    data = mujoco.MjData(model)
    np.savez_compressed(
        task.inputs.source_scene_motion,
        qpos=q,
        frames=hands["frames"],
        fps=hands["fps"],
        mocap_pos=np.tile(data.mocap_pos, (len(q), 1, 1)),
        mocap_quat=np.tile(data.mocap_quat, (len(q), 1, 1)),
    )
    review = json.loads(original.model_review.read_text())
    review["task_name"] = task.name
    review["task_signature"] = signature(task)
    review["observations"].append(
        "A3 Ultra robot adapter: reviewed human/object/environment and contact phases are retained; native linked OmniHands replace X-Hand. Body and hand trajectory still require their own numerical and visual review."
    )
    save(task.model_review, review)
    (output / "evidence").mkdir()
    shutil.copyfile(original.output_dir / "evidence/evidence.json", output / "evidence/evidence.json")
    write_task(output / "task.json", task)
    validate_review(task)
    save(
        output / "robot_adapter.json",
        {
            "robot": "A3 Ultra T3.0",
            "assets": str(OUTPUT / "manifest.json"),
            "body_source": "this human only; no historical robot body",
            "hand_end_effector_frame": "native wrist_yaw_link",
            "native_hand_trajectory": str(hands_path.resolve()),
            "source_task": str(source),
            "original_geometry_unchanged": True,
            "neck_reference": "fixed at native zero",
            "rl_training_started": False,
        },
    )
    source_lineage = original.inputs.human_motion.parent / "lineage.json"
    if source_lineage.exists():
        lineage = json.loads(source_lineage.read_text())
        if "source_fps" in lineage and "source_task" in lineage:
            canonical = load_task(lineage["source_task"])
            adapter = json.loads((output / "robot_adapter.json").read_text())
            adapter["source_support_evidence"] = {
                "human_motion": lineage.get("native_support_motion", str(canonical.inputs.human_motion)),
                "fps": canonical.fps,
                "conditioned": "native_support_motion" in lineage,
            }
            save(output / "robot_adapter.json", adapter)
    return task


def build_scene_policy(task, output):
    """Regions, phases and contact rules of the reviewed task plus native self-collision pairs.

    Writes `scene_policy.json` and `native_self_pairs.json` below `output` and returns the policy.
    """
    review = validate_review(task)
    regions = [
        {"id": "ground", "geoms": ["terrain"]},
        {"id": "object", "bodies": [task.object.name + "/" + task.object.body]},
    ]
    for side in ("left", "right"):
        regions += [
            {"id": side + "_hand", "subtrees": ["robot/" + side + "_wrist_yaw_link"]},
            {"id": side + "_foot", "subtrees": ["robot/" + side + "_ankle_roll_link"]},
        ]
    for e in task.environment:
        if e.kind == "table":
            regions.append({"id": e.name, "geoms": [e.name + "/" + e.name + "_top"]})
        else:
            regions.append({"id": e.name, "subtrees": [e.name + "/" + e.name]})
    regions += review.regions
    config = {
        "scene": str(task.inputs.source_scene),
        "trajectory": str(task.inputs.source_scene_motion),
        "timeline": {"frames": len(np.load(task.inputs.source_scene_motion)["qpos"]), "fps": task.fps},
        "robot_root": "robot/pelvis",
        "robot_joint_prefix": "robot/",
        "regions": regions,
    }
    program = {
        "phases": review.phases,
        "contacts": review.contacts,
        "default_clearance_m": review.default_clearance_m,
    }
    # Derive self-collision coverage from the native physical model, including
    # forearms/torso and actual moving finger geometry. Respect only the
    # vendor's explicit exclusions and MuJoCo welded/parent-body filtering.
    full = load_model(task.inputs.source_scene)
    native_bodies = sorted(
        {
            int(full.geom_bodyid[g])
            for g in range(full.ngeom)
            if (full.geom_contype[g] or full.geom_conaffinity[g]) and full.geom(g).name.startswith("robot/")
        }
    )
    excluded = {int(x) for x in full.exclude_signature}
    for bid in native_bodies:
        regions.append({"id": f"native_body_{bid}", "bodies": [full.body(bid).name]})
    self_pairs = []
    for a, b in itertools.combinations(native_bodies, 2):
        wa, wb = int(full.body_weldid[a]), int(full.body_weldid[b])
        if (
            wa == wb
            or int(full.body_weldid[full.body_parentid[wa]]) == wb
            or int(full.body_weldid[full.body_parentid[wb]]) == wa
        ):
            continue
        if (a << 16) + b in excluded:
            continue
        self_pairs.append((a, b))
        program["contacts"].append(
            {
                "id": f"native_self_{a}_{b}",
                "a": f"native_body_{a}",
                "b": f"native_body_{b}",
                "mode": "avoid",
                "load_bearing": False,
                "phases": [p["id"] for p in review.phases],
                "clearance_m": 0.0,
                "penetration_tolerance_m": 0.0,
                "reason": "Native model self-collision; vendor exclusions retained",
            }
        )
    output.mkdir(parents=True, exist_ok=True)
    save(output / "native_self_pairs.json", [[full.body(a).name, full.body(b).name] for a, b in self_pairs])
    save(output / "scene_policy.json", {"task": config, "program": program})
    return {"task": config, "program": program}


def prepare_backend(task, output):
    policy = build_scene_policy(task, output)
    config, program = policy["task"], policy["program"]
    robot = load_model(task.robot.omni_xml)
    provider = OmniSceneConstraints(config, program, robot)
    data = mujoco.MjData(robot)
    mujoco.mj_forward(robot, data)
    root = data.xpos[robot.body("pelvis").id]
    hips = np.array([data.xpos[robot.body(s + "_hip_pitch_link").id] for s in ("left", "right")])
    shoulders = np.array([data.xpos[robot.body(s + "_shoulder_pitch_link").id] for s in ("left", "right")])
    points = {
        "pelvis": KinematicPoint("pelvis", tuple(hips.mean(0) - root)),
        "chest": KinematicPoint(
            "torso_link", tuple(shoulders.mean(0) - data.xpos[robot.body("torso_link").id])
        ),
    }
    manifest = json.loads((OUTPUT / "manifest.json").read_text())
    for side in ("left", "right"):
        for semantic, body in (
            ("shoulder", "shoulder_pitch"),
            ("elbow", "elbow"),
            ("wrist", "wrist_yaw"),
            ("hip", "hip_pitch"),
            ("knee", "knee"),
            ("ankle", "ankle_roll"),
        ):
            points[side + "_" + semantic] = KinematicPoint(side + "_" + body + "_link")
        sole_points = np.array(manifest["feet"][side]["points"])
        points[side + "_foot"] = KinematicPoint(
            side + "_ankle_roll_link", (float(sole_points[:, 0].max()), 0.0, float(sole_points[:, 2].min()))
        )
    settings = {**task.optimization.omni, "fail_on_infeasible": False}
    backend = OmniStyleHardEndEffectorRetargeter(
        robot, config=HardRetargetConfig(**settings), robot_keypoints=points, scene_constraints=provider
    )
    backend.sole_geometry = {
        s: Sole(
            np.array(manifest["feet"][s]["points"]),
            np.array(manifest["feet"][s]["radii"]),
            np.array(manifest["feet"][s]["support_points"]),
        )
        for s in ("left", "right")
    }
    backend.joint_velocity_limits = {n: x["velocity"] for n, x in manifest["joint_limits"].items()}
    adapter = json.loads((task.output_dir / "robot_adapter.json").read_text())
    if "source_support_evidence" in adapter:
        evidence = adapter["source_support_evidence"]
        backend.source_support_evidence = {
            "human": np.load(evidence["human_motion"])["human_joints"],
            "fps": evidence["fps"],
        }
    w = np.load(task.inputs.wrist_targets)
    targets = WristTargetTrajectory(
        w["frames"],
        w["left_transform"],
        w["right_transform"],
        float(w["fps"]),
        source_semantics="A3 native wrist_yaw_link",
        object_transforms=w["object_transform"],
    )
    raw = load_human_joints(task.inputs.human_motion, targets.frames)
    return backend, provider, targets, raw
