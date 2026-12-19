"""Portable 50 Hz references with FK-derived velocities and explicit joint names."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from human2robot.data.transforms import resample_qpos, save_json
from human2robot.hands.retarget_and_optimize import LEFT_ACTIVE, RIGHT_ACTIVE
from human2robot.scene.builder import build_scene
from human2robot.scene.constraints import load_model

from .hand_repair import HandRepair

XHAND_ACTIVE_JOINTS = {"left": LEFT_ACTIVE, "right": RIGHT_ACTIVE}


def remap_qpos(source, target, qpos):
    result = np.tile(target.qpos0, (len(qpos), 1))
    for j in range(target.njnt):
        name = target.joint(j).name
        try:
            old = source.joint(name)
        except KeyError:
            raise ValueError("Source trajectory is missing joint " + name) from None
        if source.jnt_type[old.id] != target.jnt_type[j]:
            raise ValueError("Joint type mismatch " + name)
        n = {0: 7, 1: 4, 2: 1, 3: 1}[int(target.jnt_type[j])]
        a = int(old.qposadr[0])
        b = int(target.jnt_qposadr[j])
        result[:, b : b + n] = qpos[:, a : a + n]
    return result


def velocities(model, qpos, fps):
    result = np.zeros((len(qpos), model.nv))
    for i in range(len(qpos)):
        a, b = max(0, i - 1), min(len(qpos) - 1, i + 1)
        if b > a:
            mujoco.mj_differentiatePos(model, result[i], (b - a) / fps, qpos[a], qpos[b])
    return result


def body_kinematics(model, qpos, fps, names):
    data = mujoco.MjData(model)
    ids = [model.body(n).id for n in names]
    pos = []
    quat = []
    for q in qpos:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        pos.append(data.xpos[ids].copy())
        quat.append(data.xquat[ids].copy())
    pos = np.asarray(pos)
    quat = np.asarray(quat)
    for i in range(1, len(quat)):
        flip = np.sum(quat[i] * quat[i - 1], axis=-1) < 0
        quat[i, flip] *= -1
    lin = np.gradient(pos, 1 / fps, axis=0) if len(pos) > 1 else np.zeros_like(pos)
    angular = np.zeros_like(pos)
    for i in range(len(pos)):
        a, b = max(0, i - 1), min(len(pos) - 1, i + 1)
        if b > a:
            r0 = Rotation.from_quat(quat[a][:, [1, 2, 3, 0]])
            r1 = Rotation.from_quat(quat[b][:, [1, 2, 3, 0]])
            angular[i] = (r1 * r0.inv()).as_rotvec() * fps / (b - a)
    return pos, quat, lin, angular


def export_reference(task, scene, motion, output, *, fps=50, repair=True, max_nfev=70):
    output = Path(output)
    if (output / "motion_50hz.npz").exists():
        raise FileExistsError("Reference output exists; select a new directory")
    output.mkdir(parents=True, exist_ok=True)
    source = load_model(scene)
    arrays = dict(np.load(motion))
    old_q = arrays["qpos"]
    native_fps = float(arrays.get("fps", task.fps))
    spec = build_scene(task, repaired_collision=True)
    model = spec.compile()
    model.opt.ccd_iterations = 50
    # Persist the physics solver setting in both serialized scene formats.
    spec.option.ccd_iterations = 50
    mujoco.mj_saveModel(model, str(output / "scene.mjb"))
    spec.to_zip(str(output / "scene.zip"))
    from human2robot.scene.archive import load_scene_spec

    load_scene_spec(output / "scene.zip", archive_copy=output / "scene.zip")
    mapped = remap_qpos(source, model, old_q)
    duration = (len(mapped) - 1) / native_fps
    times = np.arange(int(round(duration * fps)) + 1) / fps
    if times[-1] > duration + 1e-9:
        times = times[times <= duration + 1e-9]
    q = resample_qpos(model, mapped, np.arange(len(mapped)) / native_fps, times)
    before = q.copy()
    hands = np.load(task.inputs.hand_trajectory)
    nearest = np.clip(np.rint(times * task.fps).astype(int), 0, len(hands["frames"]) - 1)
    active = {s: hands[s + "_active"][nearest].astype(bool) for s in ("left", "right")}
    repairs = []
    if repair:
        solvers = [
            HandRepair(
                model,
                s,
                task.object.name + "/"
                if task.object.xml
                else task.object.name + "/" + task.object.name + "_collision",
                [e.name + "/" for e in task.environment],
            )
            for s in ("left", "right")
        ]
        mutable = {int(a) for solver in solvers for a in solver.adr}
        fixed = sorted(set(range(model.nq)) - mutable)
        for i in range(len(q)):
            for solver in solvers:
                q[i], report = solver.solve(q[i], bool(active[solver.side][i]), max_nfev=max_nfev)
                repairs.append({"sample": i, **report})
            if i % 25 == 0:
                np.save(output / "repair_partial.npy", q)
                save_json(output / "repair_progress.json", {"completed": i + 1, "total": len(q)})
                print("Physical hand repair", i + 1, "/", len(q), flush=True)
        np.testing.assert_array_equal(q[:, fixed], before[:, fixed])
        save_json(output / "hand_repair.json", repairs)
    np.save(output / "qpos_50hz.npy", q)
    np.save(output / "before_hand_repair.npy", before)
    bare = load_model(task.robot.omni_xml)
    joints = [bare.joint(j).name for j in range(bare.njnt) if bare.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    bodies = [bare.body(i).name for i in range(1, bare.nbody)]
    ids = [model.joint("robot/" + n).id for n in joints]
    gv = velocities(model, q, fps)
    motion_data = {
        "fps": np.array([fps]),
        "joint_names": np.array(joints),
        "body_names": np.array(bodies),
        "joint_pos": q[:, model.jnt_qposadr[ids]].astype(np.float32),
        "joint_vel": gv[:, model.jnt_dofadr[ids]].astype(np.float32),
        "source_frame": np.interp(
            times, np.arange(len(old_q)) / native_fps, arrays.get("frames", np.arange(len(old_q)))
        ),
    }
    b = body_kinematics(model, q, fps, ["robot/" + n for n in bodies])
    for key, value in zip(("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"), b, strict=True):
        motion_data[key] = value.astype(np.float32)
    ob = body_kinematics(model, q, fps, [task.object.name + "/" + task.object.body])
    for key, value in zip(
        ("object_pos_w", "object_quat_w", "object_lin_vel_w", "object_ang_vel_w"), ob, strict=True
    ):
        motion_data[key] = value[:, 0].astype(np.float32)
    h = {}
    for side in ("left", "right"):
        positions, quaternions, _, _ = body_kinematics(model, q, fps, ["robot/" + side + "_xhand_base"])
        joint_ids = [model.joint("robot/" + n).qposadr[0] for n in XHAND_ACTIVE_JOINTS[side]]
        h[side] = np.c_[positions[:, 0], quaternions[:, 0], q[:, joint_ids]]
        motion_data["xhand_" + side + "_qpos"] = h[side].astype(np.float32)
        motion_data[side + "_active"] = active[side]
    if task.object.articulated_joint_names:
        ids = [model.joint(task.object.name + "/" + n).id for n in task.object.articulated_joint_names]
        motion_data.update(
            object_joint_names=np.array(task.object.articulated_joint_names),
            object_joint_pos=q[:, model.jnt_qposadr[ids]].astype(np.float32),
            object_joint_vel=gv[:, model.jnt_dofadr[ids]].astype(np.float32),
        )
    np.savez_compressed(output / "motion_50hz.npz", **motion_data)
    data = mujoco.MjData(model)
    np.savez_compressed(
        output / "robot_reference.npz",
        qpos=q,
        frames=np.arange(len(q)),
        fps=fps,
        source_frame=motion_data["source_frame"],
        mocap_pos=np.tile(data.mocap_pos, (len(q), 1, 1)),
        mocap_quat=np.tile(data.mocap_quat, (len(q), 1, 1)),
    )
    if task.object.free_joint:
        object_adr = model.joint(task.object.name + "/" + task.object.free_joint).qposadr[0]
        sim_object_qpos = q[:, object_adr : object_adr + 7]
    else:
        sim_object_qpos = np.c_[ob[0][:, 0], ob[1][:, 0]]
    np.savez_compressed(
        output / "xhand_trajectory.npz",
        frames=np.arange(len(q)),
        fps=fps,
        sim_object_qpos=sim_object_qpos,
        sim_left_qpos=h["left"],
        sim_right_qpos=h["right"],
        left_active=active["left"],
        right_active=active["right"],
    )
    report = {
        "schema": "human2robot-reference/v1",
        "frames": len(q),
        "fps": fps,
        "duration_s": times[-1],
        "source": str(motion),
        "hand_repair": repair,
        "body_object_fixed_during_hand_repair": True,
        "kimodo": False,
        "dynamics_validated": False,
        "finite": bool(
            all(np.isfinite(v).all() for v in motion_data.values() if np.asarray(v).dtype.kind in "fiu")
        ),
    }
    save_json(output / "validation.json", report)
    return output / "motion_50hz.npz"
