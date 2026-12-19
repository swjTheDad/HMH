"""Native 50 Hz reference contract, linked-finger repair and scene validation."""

import argparse
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from human2robot.data.contracts import load_task
from human2robot.data.transforms import resample_qpos
from human2robot.physics.reference import body_kinematics, velocities
from human2robot.scene.constraints import ScenePolicy, load_model
from tasks.shared_trajectory.collision import ConvexScenePolicy

from .assets import OUTPUT, load_a3_model, save
from .hand_model import HandModel
from .hands import phase_clearances, source_data


def repair_fingers(model, q, task, fps):
    """Only native independent fingers may move; body, wrists and object stay fixed."""
    _, parts = source_data(task)
    clearances = phase_clearances(task, len(np.load(task.inputs.human_motion)["frames"]))
    data = mujoco.MjData(model)
    obj_adr = model.joint(task.object.name + "/" + task.object.free_joint).qposadr[0]
    hands = {side: HandModel(side) for side in ("left", "right")}
    addresses = {
        s: np.array([model.joint("robot/" + n).qposadr[0] for n in h.names]) for s, h in hands.items()
    }
    fixed = sorted(set(range(model.nq)) - set(np.concatenate(list(addresses.values()))))
    original = q.copy()
    records, previous = [], {}
    for frame, pose in enumerate(q):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        object_rotation = Rotation.from_quat(pose[obj_adr + 3 : obj_adr + 7], scalar_first=True).as_matrix()
        for side, hand in hands.items():
            bid = model.body("robot/" + side + "_wrist_yaw_link").id
            basis = object_rotation.T @ data.xmat[bid].reshape(3, 3)
            origin = object_rotation.T @ (data.xpos[bid] - pose[obj_adr : obj_adr + 3])
            active_columns = [hand.names.index(n) for n in hand.active]
            seed = pose[addresses[side][active_columns]].copy()
            source_seed = seed.copy()
            low, high = hand.low.copy(), hand.high.copy()
            if side in previous:
                low = np.maximum(low, previous[side] - hand.speed / fps)
                high = np.minimum(high, previous[side] + hand.speed / fps)
            seed = np.clip(seed, low + 1e-9, high - 1e-9)
            index = min(len(clearances[side]) - 1, int(round(frame * task.fps / fps)))
            clearance = float(clearances[side][index])

            def system(x):
                hand.forward(np.r_[origin, np.zeros(3), x], basis)
                depth, jac = parts.hand_depths(hand, clearance)
                self_depth, self_jac = hand.self_collision.depths(hand)
                return (
                    np.r_[
                        (x - seed) / 0.25,
                        np.maximum(depth - 0.0003, 0) / 0.0002,
                        np.maximum(self_depth - 0.0003, 0) / 0.0002,
                    ],
                    np.vstack(
                        [
                            np.eye(len(x)) / 0.25,
                            jac[:, 6:] * (depth > 0.0003)[:, None] / 0.0002,
                            self_jac[:, 6:] * (self_depth > 0.0003)[:, None] / 0.0002,
                        ]
                    ),
                    depth,
                    self_depth,
                )

            _, _, before, self_before = system(seed)
            result = seed
            if max(before.max(initial=0), self_before.max(initial=0)) > 0.0008:
                result = least_squares(
                    lambda x: system(x)[0],
                    seed,
                    jac=lambda x: system(x)[1],
                    bounds=(low, high),
                    max_nfev=70,
                    ftol=1e-6,
                    xtol=1e-7,
                ).x
            _, _, after, self_after = system(result)
            pose[addresses[side]] = hand.coupling @ result
            previous[side] = result
            records.append(
                {
                    "frame": frame,
                    "side": side,
                    "before_m": float(before.max(initial=0)),
                    "after_m": float(after.max(initial=0)),
                    "self_before_m": float(self_before.max(initial=0)),
                    "self_after_m": float(self_after.max(initial=0)),
                    "required_clearance_m": clearance,
                    "object_penetration_after_m": max(0.0, float(after.max(initial=0)) - clearance),
                    "joint_change_rad": float(abs(result - source_seed).max()),
                }
            )
        if frame % 100 == 0:
            print("Native linked-finger repair", frame, "/", len(q), flush=True)
    np.testing.assert_array_equal(q[:, fixed], original[:, fixed])
    return records


def export(task_path, motion, output, fps=50):
    task = load_task(task_path)
    arrays = dict(np.load(motion))
    model = load_model(task.inputs.source_scene)
    output.mkdir(parents=True, exist_ok=False)
    native_fps = float(arrays["fps"])
    source_times = np.arange(len(arrays["qpos"])) / native_fps
    times = np.arange(int(np.floor(source_times[-1] * fps + 1e-8)) + 1) / fps
    q = resample_qpos(model, arrays["qpos"], source_times, times)
    before = q.copy()
    repairs = repair_fingers(model, q, task, fps)
    # Guard against scene-blind repair_fingers pushing an already scene-repaired finger into a cabinet/wall:
    policy_chk_cfg = json.loads((task.output_dir / "backend/scene_policy.json").read_text())
    policy_chk = ConvexScenePolicy(ScenePolicy(policy_chk_cfg["task"], policy_chk_cfg["program"]))
    hand_qadr = np.concatenate(
        [[model.joint("robot/" + n).qposadr[0] for n in HandModel(s).names] for s in ("left", "right")]
    )
    revert_frames = []
    for i in range(len(q)):
        if np.allclose(q[i, hand_qadr], before[i, hand_qadr]):
            continue
        policy_chk.set_state(q[i], times[i] * native_fps)
        v_after = max((s["violation"] for s in policy_chk.samples(detection=0.005)), default=0.0)
        if v_after >= 0.0019:
            policy_chk.set_state(before[i], times[i] * native_fps)
            v_before = max((s["violation"] for s in policy_chk.samples(detection=0.005)), default=0.0)
            if v_before < v_after:
                revert_frames.append(i)
    if revert_frames:
        alpha = np.zeros(len(q))
        idx_arr = np.arange(len(q))
        for rf in revert_frames:
            dist_f = np.clip(np.abs(idx_arr - rf) / 14.0, 0.0, 1.0)
            alpha = np.maximum(alpha, 0.5 * (1.0 + np.cos(np.pi * dist_f)))
        q[:, hand_qadr] = (1.0 - alpha[:, None]) * q[:, hand_qadr] + alpha[:, None] * before[:, hand_qadr]
    save(output / "hand_repair.json", repairs)
    np.save(output / "before_hand_repair.npy", before)
    source_frame = np.interp(times, source_times, arrays["frames"])
    input_lineage = task.inputs.human_motion.parent / "lineage.json"
    original_source_frame = source_frame.copy()
    original_source_fps = native_fps
    if input_lineage.exists():
        lineage = json.loads(input_lineage.read_text())
        if "source_frame" in lineage:
            original_source_frame = np.interp(times, source_times, lineage["source_frame"])
            original_source_fps = float(lineage["source_fps"])
    mujoco.mj_saveModel(model, str(output / "scene.mjb"))
    shutil.copyfile(task.output_dir / "scene/scene.zip", output / "scene.zip")
    manifest = json.loads((OUTPUT / "manifest.json").read_text())
    save(output / "robot_manifest.json", manifest)
    bare = load_a3_model(OUTPUT / "robot.mjb")
    actuator_joints = [bare.joint(int(bare.actuator_trnid[i, 0])).name for i in range(bare.nu)]
    physical_joints = [
        bare.joint(i).name for i in range(bare.njnt) if bare.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
    ]
    bodies = [bare.body(i).name for i in range(1, bare.nbody)]
    ids = [model.joint("robot/" + n).id for n in actuator_joints]
    all_ids = [model.joint("robot/" + n).id for n in physical_joints]
    velocity = velocities(model, q, fps)
    result = {
        "fps": np.array([fps]),
        "joint_names": np.array(actuator_joints),
        "joint_pos": q[:, model.jnt_qposadr[ids]].astype(np.float32),
        "joint_vel": velocity[:, model.jnt_dofadr[ids]].astype(np.float32),
        "physical_joint_names": np.array(physical_joints),
        "physical_joint_pos": q[:, model.jnt_qposadr[all_ids]].astype(np.float32),
        "physical_joint_vel": velocity[:, model.jnt_dofadr[all_ids]].astype(np.float32),
        "body_names": np.array(bodies),
        "source_frame": source_frame,
        "original_source_frame": original_source_frame,
        "original_source_fps": np.array(original_source_fps),
    }
    for names, keys, squeeze in (
        (
            ["robot/" + n for n in bodies],
            ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"),
            False,
        ),
        (
            [task.object.name + "/" + task.object.body],
            ("object_pos_w", "object_quat_w", "object_lin_vel_w", "object_ang_vel_w"),
            True,
        ),
    ):
        for key, value in zip(keys, body_kinematics(model, q, fps, names)):
            result[key] = (value[:, 0] if squeeze else value).astype(np.float32)
    adapter = json.loads((task.output_dir / "robot_adapter.json").read_text())
    hand_source = np.load(adapter["native_hand_trajectory"])
    np.testing.assert_array_equal(hand_source["frames"], arrays["frames"])
    nearest = np.clip(np.rint(times * native_fps).astype(int), 0, len(hand_source["frames"]) - 1)
    for side in ("left", "right"):
        h = HandModel(side)
        result[side + "_hand_joint_names"] = np.array(h.names)
        result[side + "_hand_active_joint_names"] = np.array(h.active)
        result[side + "_active"] = hand_source[side + "_active"][nearest]
        pos, quat, _, _ = body_kinematics(model, q, fps, ["robot/" + side + "_wrist_yaw_link"])
        adr = [model.joint("robot/" + n).qposadr[0] for n in h.names]
        result[side + "_hand_qpos"] = np.c_[pos[:, 0], quat[:, 0], q[:, adr]]
    if task.object.articulated_joint_names:
        joint_ids = [model.joint(task.object.name + "/" + n).id for n in task.object.articulated_joint_names]
        result.update(
            object_joint_names=np.array(task.object.articulated_joint_names),
            object_joint_pos=q[:, model.jnt_qposadr[joint_ids]],
            object_joint_vel=velocity[:, model.jnt_dofadr[joint_ids]],
        )
    np.savez_compressed(output / "motion_50hz.npz", **result)
    object_address = model.joint(task.object.name + "/" + task.object.free_joint).qposadr[0]
    native_hands = {
        "frames": np.arange(len(q)),
        "fps": np.array(fps),
        "object_qpos": q[:, object_address : object_address + 7],
    }
    for side in ("left", "right"):
        native_hands[side + "_qpos"] = result[side + "_hand_qpos"]
        native_hands[side + "_joint_names"] = result[side + "_hand_joint_names"]
        native_hands[side + "_active"] = result[side + "_active"]
    np.savez_compressed(output / "native_hands.npz", **native_hands)
    data = mujoco.MjData(model)
    np.savez_compressed(
        output / "robot_reference.npz",
        qpos=q,
        qvel=velocity,
        fps=fps,
        frames=np.arange(len(q)),
        source_frame=source_frame,
        original_source_frame=original_source_frame,
        original_source_fps=original_source_fps,
        mocap_pos=np.tile(data.mocap_pos, (len(q), 1, 1)),
        mocap_quat=np.tile(data.mocap_quat, (len(q), 1, 1)),
    )
    limits, speed, mimic, quaternions = [], [], [], []
    for name, jid in zip(physical_joints, all_ids):
        bound = manifest["joint_limits"][name]
        values = q[:, model.jnt_qposadr[jid]]
        limits.append(max(0, bound["lower"] - values.min(), values.max() - bound["upper"]))
        speed.append(max(0, abs(velocity[:, model.jnt_dofadr[jid]]).max() - bound["velocity"]))
    for name, rule in manifest["mimic"].items():
        a, b = [model.joint("robot/" + n).qposadr[0] for n in (name, rule["joint"])]
        mimic.append(
            abs(q[:, a] - float(rule.get("multiplier", 1)) * q[:, b] - float(rule.get("offset", 0))).max()
        )
    for jid in range(model.njnt):
        if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            adr = model.jnt_qposadr[jid]
            quaternions.append(abs(np.linalg.norm(q[:, adr + 3 : adr + 7], axis=1) - 1).max())
    policy_config = json.loads((task.output_dir / "backend/scene_policy.json").read_text())
    policy = ConvexScenePolicy(ScenePolicy(policy_config["task"], policy_config["program"]))
    collisions, worst, robot_self = [], [], []
    for i, pose in enumerate(q):
        policy.set_state(pose, times[i] * native_fps)
        samples = policy.samples(detection=0.005)
        violations = [s for s in samples if s["violation"] > 0.002]
        collisions.append(max((s["violation"] for s in samples), default=0))
        for s in sorted(violations, key=lambda v: v["violation"], reverse=True)[:3]:
            worst.append(
                {
                    "frame": i,
                    "source_frame": float(source_frame[i]),
                    "a": model.geom(s["a"]).name,
                    "b": model.geom(s["b"]).name,
                    "distance_m": s["distance"],
                    "violation_m": s["violation"],
                    "rules": s["rules"],
                }
            )
        data.qpos[:] = pose
        mujoco.mj_fwdPosition(model, data)
        self_depth = 0.0
        for c in data.contact:
            if all(model.geom(int(g)).name.startswith("robot/") for g in c.geom):
                self_depth = max(self_depth, -float(c.dist))
        robot_self.append(self_depth)
        if i % 100 == 0:
            save(output / "audit_progress.json", {"completed": i + 1, "total": len(q)})
            print("Native reference scene audit", i, "/", len(q), flush=True)
    finite = all(np.isfinite(v).all() for v in result.values() if np.asarray(v).dtype.kind in "fiu")
    report = {
        "schema": "human2robot-a3-reference/v1",
        "robot": "A3 Ultra T3.0",
        "frames": len(q),
        "fps": fps,
        "source": str(motion),
        "finite": bool(finite),
        "actuated_joint_count": len(ids),
        "physical_joint_count": len(all_ids),
        "mimic_error_max_rad": float(max(mimic)),
        "joint_limit_violation_max_rad": float(max(limits)),
        "joint_speed_violation_max_rad_s": float(max(speed)),
        "quaternion_norm_error_max": float(max(quaternions)),
        "scene_violation_max_m": float(max(collisions)),
        "native_self_penetration_max_m": float(max(robot_self)),
        "hand_object_penetration_max_m": max(r["object_penetration_after_m"] for r in repairs),
        "hand_clearance_violation_max_m": max(r["after_m"] for r in repairs),
        "body_and_object_fixed_during_hand_repair": True,
        "dynamics_validated": False,
        "visual_review_required": True,
        "rl_training_started": False,
        "requires_native_A3_training_adapter": True,
        "joint_order": "joint_names is native actuator order; physical_joint_names includes passive mimic joints",
    }
    report["kinematic_scene_passed"] = bool(
        finite
        and max(limits) < 1e-5
        and max(speed) < 1e-4
        and max(mimic) < 1e-10
        and max(quaternions) < 1e-10
        and max(collisions) < 0.002
        and max(robot_self) < 0.002
    )
    save(output / "validation.json", report)
    save(output / "worst_scene_pairs.json", sorted(worst, key=lambda v: v["violation_m"], reverse=True)[:100])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", type=Path)
    p.add_argument("motion", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    print(json.dumps(export(a.task, a.motion, a.output)), flush=True)
