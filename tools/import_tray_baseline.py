"""Import an existing tray artifact bundle into a self-contained task directory.

This is a migration adapter, not a dependency of normal tasks. Configure paths via
environment variables (HMH_ROOT, HMH_DATA_ROOT, HMH_LEGACY_OUTPUTS).
"""

import json
import os
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("HMH_ROOT", str(Path(__file__).resolve().parents[1])))
DATA = Path(os.environ.get("HMH_DATA_ROOT", str(ROOT / "data")))
OLD = Path(os.environ.get("HMH_LEGACY_OUTPUTS", str(DATA / "legacy_outputs")))
TASK = DATA / "tasks/tray_v1"
TASK.mkdir(parents=True, exist_ok=True)


def copy(src, dst):
    dst = TASK / dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return str(dst)


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


native = OLD / "g1_tray_transport_xhand_v2/native"
physics = OLD / "g1_tray_omni_scene_gait_v1_hand_physics_v1"
hands = OLD / "xhand_runs/tray_smplx_v4"
human = copy(native / "00_source/human.npz", "input/human.npz")
handtraj = copy(hands / "xhand_trajectory.npz", "input/xhand_trajectory.npz")
wrist = copy(native / "02e_robot_reference/wrist_targets.npz", "input/wrist_targets.npz")
copy(hands / "source_hands.npz", "input/source_hands.npz")
copy(native / "00_source/tray_visual.obj", "assets/object_visual.obj")
collision = []
for p in sorted((OLD / "g1_tray_transport_v1/01_collision/wheelbarrow_coacd").glob("*.obj")):
    collision.append(copy(p, Path("assets/collision") / p.name))
shutil.copytree(physics / "hand_collision", TASK / "hand_collision", dirs_exist_ok=True)
# Manifest-relative mesh files keep their original hand_collision/ prefix.
manifest = json.loads((TASK / "hand_collision/manifest.json").read_text())
for item in manifest["geoms"]:
    item["mesh_file"] = str((TASK / item["mesh_file"]).resolve())
dump(TASK / "hand_collision/manifest.json", manifest)
source_scene = copy(OLD / "g1_tray_joint_v3_oldhand_ik_v1/scene.mjb", "input/scene.mjb")
source_motion = copy(OLD / "g1_tray_omni_grounded_tilt_v1/robot_reference.npz", "input/scene_motion.npz")
z = np.load(hands / "xhand_trajectory.npz")
np.savez_compressed(
    TASK / "input/object_motion.npz", qpos=z["sim_object_qpos"], frames=z["frames"], fps=z["fps"]
)
# Explicit canonical human surface in the same metric world as human.npz.
provenance = json.loads((OLD / "g1_tray_transport_v1/00_source/provenance.json").read_text())
source = OLD / "obj_retarget/hand_runs/tray_a2_grasp_default_v2"
h = np.load(source / "human_refined.npz")
o = np.load(source / "object_refined.npz")
scene = np.load(source / "exports/scene_motion.npz")
s = provenance["meters_per_scene_unit"]
a = np.asarray(provenance["world_rotation"])
b = np.asarray(provenance["world_translation"])
cam = o["camera_to_world"]


def world(points):
    return (np.einsum("tij,tkj->tki", cam[:, :3, :3], points * s) + cam[:, None, :3, 3] * s) @ a.T + b


vertices = world(h["vertices_camera"])
assert np.max(np.abs(world(h["joints_camera"][:, :55]) - np.load(human)["human_joints"])) < 1e-5
np.savez_compressed(
    TASK / "input/human_mesh.npz",
    vertices=vertices.astype(np.float32),
    faces=scene["human_faces"],
    frames=scene["frame_ids"],
    fps=scene["fps"],
)
# Optimizer-ready hand input contains only processed geometry, not upstream code.
problem = TASK / "input/hand_problem"
problem.mkdir(exist_ok=True)
for name in ["object.npz", "object_visual.obj", "source_hands.npz"]:
    shutil.copy2(hands / name, problem / name)
manifest = json.loads((hands / "inputs.json").read_text())
manifest["source"] = "imported processed digital human"
manifest.pop("smplx_model", None)
manifest["object_qpos"] = z["sim_object_qpos"].tolist()
for item in manifest["entries"]:
    frame = int(item["frame"])
    directory = problem / "frames" / f"{frame:06d}"
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(hands / "frames" / f"{frame:06d}" / "mano_pregrasp.npz", directory / "mano_pregrasp.npz")
    if not (directory / "object.npz").exists():
        (directory / "object.npz").symlink_to("../../object.npz")
    item["work_dir"] = str(directory)
dump(problem / "inputs.json", manifest)
settings = json.loads((OLD / "g1_tray_omni_scene_v2/task.resolved.json").read_text())["omni_settings"]
sceneconfig = json.loads((native / "02e_robot_reference/scene.json").read_text())
palms = json.loads((native / "02d_rim_grasp/grasp.json").read_text())["sides"]
task = {
    "schema_version": "human2robot-task/v1",
    "name": "tray_v1",
    "intent": "双手拿起托盘，行走搬运并送到终点桌面；保留已确定的托盘奖励方案。",
    "output_dir": str(DATA / "runs/tray_v1"),
    "inputs": {
        "human_motion": human,
        "human_mesh": str(TASK / "input/human_mesh.npz"),
        "object_motion": str(TASK / "input/object_motion.npz"),
        "hand_trajectory": handtraj,
        "hand_problem": str(problem),
        "wrist_targets": wrist,
        "source_scene": source_scene,
        "source_scene_motion": source_motion,
    },
    "robot": {
        "xml": str(DATA / "assets/g1_xhand/model/g1_29dof_xhand.xml"),
        "omni_xml": str(DATA / "assets/g1_omni/xml/g1.xml"),
        "hand_package": str(DATA / "assets/g1_xhand"),
        "hand_collision_manifest": str(TASK / "hand_collision/manifest.json"),
        "palm_bounds": {s: palms[s]["palm_bounds"] for s in palms},
    },
    "object": {
        "name": "tray",
        "body": "tray",
        "free_joint": "tray_free_joint",
        "visual_mesh": str(TASK / "assets/object_visual.obj"),
        "collision_meshes": collision,
        "mass_kg": sceneconfig["tray_mass_kg"],
    },
    "environment": [
        {
            "name": t["name"],
            "kind": "table",
            "position": t["center_xy"] + [0.0],
            "yaw": t["yaw"],
            "half_size": t["half_size"],
            "top_z": t["top_z"],
        }
        for t in sceneconfig["tables"]
    ],
    "goal_support": "table_end",
    "fps": 24.0,
    "optimization": {"omni": settings, "gait_iterations": 24},
    "training": {},
    "contact_regions": {
        "left": {"center": [0.215, 0, 0.02], "radius": 0.12},
        "right": {"center": [-0.215, 0, 0.02], "radius": 0.12},
    },
    "model_review": str(TASK / "model_review.json"),
    "evaluation": {
        "require_release_for_success": True,
        "position_tolerance_m": 0.06,
        "linear_speed_tolerance_mps": 0.08,
        "angular_speed_tolerance_radps": 0.3,
        "hold_seconds": 0.5,
    },
}
dump(TASK / "task.json", task)
# Frozen reference/test fixtures; normal execution never reads the old repository.
reference = TASK / "baseline"
reference.mkdir(exist_ok=True)
for name in [
    "motion_50hz.npz",
    "qpos_50hz.npy",
    "scene.mjb",
    "scene.zip",
    "xhand_trajectory.npz",
    "robot_reference.npz",
]:
    shutil.copy2(physics / "reference" / name, reference / name)
for name in ["candidate.npz", "solve_initial.npz", "gait_reference.npz", "stance_anchors.npy"]:
    shutil.copy2(OLD / "g1_tray_omni_scene_gait_v1" / name, reference / ("gait_" + name))
shutil.copy2(OLD / "g1_tray_omni_scene_v2/candidate.npz", reference / "omni_candidate.npz")
shutil.copy2(physics / "train/model_2000.pt", reference / "policy_2000.pt")
shutil.copy2(
    physics / "review/validation_4096/rewards.json",
    ROOT / "src/human2robot/configs/tray_reward_baseline.json",
)
shutil.copy2(physics / "train/params/env.yaml", reference / "env.yaml")
shutil.copy2(physics / "train/params/agent.yaml", reference / "agent.yaml")
shutil.copy2(OLD / "g1_tray_omni_scene_v2/program.json", TASK / "baseline/scene_program.json")
print(TASK / "task.json")
