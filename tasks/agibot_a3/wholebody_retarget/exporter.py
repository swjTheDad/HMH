"""Canonical 50 Hz A3 reference exporter and validator (`human2robot-a3-reference/v1`)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from human2robot.physics.reference import body_kinematics, velocities
from human2robot.scene.constraints import ScenePolicy

from ...shared_trajectory.collision import ConvexScenePolicy
from ..assets import OUTPUT, load_a3_model, save
from ..hand_model import HandModel
from .types import WholeBodySolveResult


def export_and_validate_reference(
    model: mujoco.MjModel,
    solve_result: WholeBodySolveResult,
    hands_npz_path: Path,
    scene_policy_cfg: dict[str, Any],
    scene_zip_src: Path,
    output_dir: Path,
    *,
    object_name: str,
    object_body: str,
    object_free_joint: str,
    articulated_joint_names: tuple[str, ...] = (),
    task: Any = None,
    stance_phase: np.ndarray | None = None,
    frame_kind: np.ndarray | None = None,
) -> dict[str, Any]:
    """Export `motion_50hz.npz`, `robot_reference.npz`, `native_hands.npz`, `scene.mjb`, and `validation.json`."""
    del task
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    q = solve_result.qpos.copy()
    fps = float(solve_result.fps)
    n_frames = len(q)

    mujoco.mj_saveModel(model, str(output_dir / "scene.mjb"))
    if Path(scene_zip_src).exists():
        shutil.copyfile(scene_zip_src, output_dir / "scene.zip")

    manifest = json.loads((OUTPUT / "manifest.json").read_text())
    save(output_dir / "robot_manifest.json", manifest)

    bare = load_a3_model(OUTPUT / "robot.mjb")
    actuator_joints = [bare.joint(int(bare.actuator_trnid[i, 0])).name for i in range(bare.nu)]
    physical_joints = [
        bare.joint(i).name for i in range(bare.njnt) if bare.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
    ]
    bodies = [bare.body(i).name for i in range(1, bare.nbody)]

    act_ids = [model.joint("robot/" + n).id for n in actuator_joints]
    all_ids = [model.joint("robot/" + n).id for n in physical_joints]
    velocity = velocities(model, q, fps)

    result: dict[str, Any] = {
        "fps": np.array([int(round(fps))]),
        "joint_names": np.array(actuator_joints),
        "joint_pos": q[:, model.jnt_qposadr[act_ids]].astype(np.float32),
        "joint_vel": velocity[:, model.jnt_dofadr[act_ids]].astype(np.float32),
        "physical_joint_names": np.array(physical_joints),
        "physical_joint_pos": q[:, model.jnt_qposadr[all_ids]].astype(np.float32),
        "physical_joint_vel": velocity[:, model.jnt_dofadr[all_ids]].astype(np.float32),
        "body_names": np.array(bodies),
        "source_frame": solve_result.source_frame,
        "original_source_frame": solve_result.original_source_frame,
        "original_source_fps": np.array(solve_result.original_source_fps),
    }

    for names, keys, squeeze in (
        (
            ["robot/" + n for n in bodies],
            ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"),
            False,
        ),
        (
            [f"{object_name}/{object_body}"],
            ("object_pos_w", "object_quat_w", "object_lin_vel_w", "object_ang_vel_w"),
            True,
        ),
    ):
        for key, value in zip(keys, body_kinematics(model, q, fps, names)):
            result[key] = (value[:, 0] if squeeze else value).astype(np.float32)

    hand_source = np.load(hands_npz_path)
    for side in ("left", "right"):
        h = HandModel(side)
        result[f"{side}_hand_joint_names"] = np.array(h.names)
        result[f"{side}_hand_active_joint_names"] = np.array(h.active)
        result[f"{side}_active"] = np.asarray(hand_source[f"{side}_active"][:n_frames], dtype=bool)
        pos, quat, _, _ = body_kinematics(model, q, fps, [f"robot/{side}_wrist_yaw_link"])
        adr = [model.joint("robot/" + n).qposadr[0] for n in h.names]
        result[f"{side}_hand_qpos"] = np.c_[pos[:, 0], quat[:, 0], q[:, adr]]

    if articulated_joint_names:
        j_ids = [model.joint(f"{object_name}/{n}").id for n in articulated_joint_names]
        result.update(
            object_joint_names=np.array(articulated_joint_names),
            object_joint_pos=q[:, model.jnt_qposadr[j_ids]],
            object_joint_vel=velocity[:, model.jnt_dofadr[j_ids]],
        )

    if stance_phase is not None:
        sp = np.asarray(stance_phase, dtype=np.float32)
        if sp.shape != (n_frames, 2):
            raise ValueError(f"Expected stance_phase shape {(n_frames, 2)}, got {sp.shape}")
        result["stance_phase"] = sp

    if frame_kind is not None:
        fk = np.asarray(frame_kind)
        if fk.shape != (n_frames,):
            raise ValueError(f"Expected frame_kind shape {(n_frames,)}, got {fk.shape}")
        result["frame_kind"] = fk

    np.savez_compressed(output_dir / "motion_50hz.npz", **result)

    if object_free_joint:
        obj_adr = model.joint(f"{object_name}/{object_free_joint}").qposadr[0]
        native_obj_qpos = q[:, obj_adr : obj_adr + 7]
    else:
        native_obj_qpos = np.c_[result["object_pos_w"], result["object_quat_w"]].astype(np.float64)
    native_hands: dict[str, Any] = {
        "frames": np.arange(n_frames),
        "fps": np.array(int(round(fps))),
        "object_qpos": native_obj_qpos,
    }
    for side in ("left", "right"):
        native_hands[f"{side}_qpos"] = result[f"{side}_hand_qpos"]
        native_hands[f"{side}_joint_names"] = result[f"{side}_hand_joint_names"]
        native_hands[f"{side}_active"] = result[f"{side}_active"]
    np.savez_compressed(output_dir / "native_hands.npz", **native_hands)

    data = mujoco.MjData(model)
    np.savez_compressed(
        output_dir / "robot_reference.npz",
        qpos=q,
        qvel=velocity,
        fps=int(round(fps)),
        frames=np.arange(n_frames),
        source_frame=solve_result.source_frame,
        original_source_frame=solve_result.original_source_frame,
        original_source_fps=solve_result.original_source_fps,
        mocap_pos=np.tile(data.mocap_pos, (n_frames, 1, 1)),
        mocap_quat=np.tile(data.mocap_quat, (n_frames, 1, 1)),
    )

    limits, speed, mimic, quaternions = [], [], [], []
    for name, jid in zip(physical_joints, all_ids):
        bound = manifest["joint_limits"][name]
        vals = q[:, model.jnt_qposadr[jid]]
        limits.append(max(0.0, float(bound["lower"] - vals.min()), float(vals.max() - bound["upper"])))
        speed.append(max(0.0, float(np.abs(velocity[:, model.jnt_dofadr[jid]]).max() - bound["velocity"])))

    for name, rule in manifest["mimic"].items():
        adr_a, adr_b = [model.joint("robot/" + n).qposadr[0] for n in (name, rule["joint"])]
        mimic.append(
            float(
                np.abs(
                    q[:, adr_a] - float(rule.get("multiplier", 1.0)) * q[:, adr_b] - float(rule.get("offset", 0.0))
                ).max()
            )
        )

    for jid in range(model.njnt):
        if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            adr = model.jnt_qposadr[jid]
            quaternions.append(float(np.abs(np.linalg.norm(q[:, adr + 3 : adr + 7], axis=1) - 1.0).max()))

    policy_task = dict(scene_policy_cfg["task"])
    policy_task["scene"] = str(output_dir / "scene.mjb")
    policy_task["trajectory"] = str(output_dir / "robot_reference.npz")
    policy = ConvexScenePolicy(ScenePolicy(policy_task, scene_policy_cfg["program"]))

    collisions: list[float] = []
    worst: list[dict[str, Any]] = []
    robot_self: list[float] = []
    for i, pose in enumerate(q):
        policy.set_state(pose, float(i))
        samples = policy.samples(detection=0.005)
        violations = [s for s in samples if s["violation"] > 0.002]
        collisions.append(max((float(s["violation"]) for s in samples), default=0.0))
        for s in sorted(violations, key=lambda v: v["violation"], reverse=True)[:3]:
            worst.append(
                {
                    "frame": i,
                    "source_frame": float(solve_result.source_frame[i]),
                    "a": model.geom(s["a"]).name,
                    "b": model.geom(s["b"]).name,
                    "distance_m": float(s["distance"]),
                    "violation_m": float(s["violation"]),
                    "rules": s["rules"],
                }
            )
        data.qpos[:] = pose
        mujoco.mj_fwdPosition(model, data)
        self_depth = 0.0
        for ci in range(data.ncon):
            c = data.contact[ci]
            if all((model.geom(int(g)).name or "").startswith("robot/") for g in c.geom):
                self_depth = max(self_depth, -float(c.dist))
        robot_self.append(self_depth)

    finite = all(np.isfinite(v).all() for v in result.values() if np.asarray(v).dtype.kind in "fiu")
    validation_report = {
        "schema": "human2robot-a3-reference/v1",
        "robot": "A3 Ultra T3.0",
        "frames": int(n_frames),
        "fps": int(round(fps)),
        "source": str(hands_npz_path),
        "finite": bool(finite),
        "actuated_joint_count": len(act_ids),
        "physical_joint_count": len(all_ids),
        "mimic_error_max_rad": float(max(mimic)),
        "joint_limit_violation_max_rad": float(max(limits)),
        "joint_speed_violation_max_rad_s": float(max(speed)),
        "quaternion_norm_error_max": float(max(quaternions)),
        "scene_violation_max_m": float(max(collisions)),
        "native_self_penetration_max_m": float(max(robot_self)),
        "wholebody_diagnostics": solve_result.diagnostics,
        "dynamics_validated": False,
        "visual_review_required": True,
        "rl_training_started": False,
        "requires_native_A3_training_adapter": True,
    }
    validation_report["kinematic_scene_passed"] = bool(
        finite
        and max(limits) < 1e-5
        and max(speed) < 1e-4
        and max(mimic) < 1e-10
        and max(quaternions) < 1e-10
        and max(collisions) < 0.002
        and max(robot_self) < 0.002
    )
    save(output_dir / "validation.json", validation_report)
    save(
        output_dir / "worst_scene_pairs.json",
        sorted(worst, key=lambda v: v["violation_m"], reverse=True)[:100],
    )
    return validation_report


def _default_rl_python(repo_root: Path) -> Path:
    env_py = os.environ.get("A3_RL_PYTHON") or os.environ.get("SM_PYTHON")
    if env_py:
        return Path(env_py)
    for cand in (
        repo_root / ".venv-rl/bin/python",
        repo_root.parent / "human2robot/.venv-rl/bin/python",
        repo_root.parent / "envs/supermimic/bin/python",
    ):
        if cand.is_file():
            return cand
    return Path(sys.executable)


def _visible_gpu_set() -> set[int]:
    raw = os.environ.get("A3_GPU_IDS", "").strip()
    if raw:
        return {int(i.strip()) for i in raw.split(",") if i.strip()}
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            found = {int(line.strip()) for line in proc.stdout.splitlines() if line.strip().isdigit()}
            if found:
                return found
    except Exception:
        pass
    return {0}


def run_gpu_smoke_check(
    reference_dir: Path,
    smoke_json_path: Path,
    *,
    gpu_id: int | None = None,
    rl_python: Path | None = None,
    human2robot_root: Path | None = None,
) -> dict[str, Any]:
    """Verify MuJoCo-Warp GPU loading and mimic equality on an assigned physical GPU."""
    allowed_gpus = _visible_gpu_set()
    if gpu_id is None:
        gpu_id = min(allowed_gpus)
    if gpu_id not in allowed_gpus:
        raise ValueError(f"GPU {gpu_id} is outside the assigned physical GPU set {sorted(allowed_gpus)}")
    human2robot_root = human2robot_root or Path(__file__).resolve().parents[3]
    rl_python = rl_python or _default_rl_python(human2robot_root)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu_id),
        "MUJOCO_EGL_DEVICE_ID": str(gpu_id),
        "PYTHONPATH": f"{human2robot_root}:{human2robot_root / 'src'}",
    }
    cmd = [
        str(rl_python),
        "-m",
        "tasks.agibot_a3.smoke_gpu",
        str(reference_dir / "scene.mjb"),
        str(reference_dir / "robot_reference.npz"),
        str(smoke_json_path),
    ]
    subprocess.run(cmd, cwd=str(human2robot_root), env=env, check=True, capture_output=True, text=True)
    return json.loads(Path(smoke_json_path).read_text())
