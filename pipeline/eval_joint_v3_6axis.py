#!/usr/bin/env python3
"""
Universal 6-Axis Trajectory Quality, Hand-Contact & Ending-Stability Evaluator (t2 / t3 / c1):
  Axis 1 (Robustness):     Paired s2+s3 SR, SafeSR (>=20% margin to all 4 failure limits), CF, 95% CIs
  Axis 2 (Smoothness):     Separate 31-joint body_all (Acc/Jerk xRef), legs/ankles/waist/arms, AND 32-joint fingers!
  Axis 3 (Stability):      50 Hz PelvRollAcc (deg/s^2, xRef), PelvXYAcc (m/s^2), stance-weighted SoleSlip (m/s)
  Axis 4 (Hand Contact):   grasp_contact_match, L/R grasp recall, unsupported_grasp_frac (0/0 during required grasp),
                           wrist_rel_obj_err_cm (exact MuJoCo FK in object frame), mimic_err (rad)
  Axis 5 (Clip Endings):   Final-20% end_roll_acc, end_anchor_pos_cm, end_obj_pos_cm, end_obj_rot_deg, end_grasp_match
  Axis 6 (Efficiency):     s1 checkpoint curve & wall-clock minutes from run metrics.jsonl
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import mujoco
import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "supermimic" / "src"))

from supermimic.tasks.a3.assets import is_finger_joint, sole_center_offsets
from supermimic.tasks.a3.env_cfg import A3Clip, a3_objwm_env_cfg
from supermimic.tasks.a3.motion import kinematic_stance_phase
from supermimic.utils.tracking_reward import ANKLE_NAMES

EVAL_ROOT = WORKSPACE / "runs" / "eval_v3"
CACHE_ROOT = Path("/tmp/joint_v3_eval_cache")
PY_SUPERMIMIC = WORKSPACE / "bin" / "py-supermimic"
WRIST_NAMES = ("left_wrist_yaw_link", "right_wrist_yaw_link")

SUITE_CLIPS = {
    "t2": {f"t2_0{i}": WORKSPACE / "clips" / f"t2_0{i}" / "clip.json" for i in range(1, 7)},
    "t3": {f"t3_0{i}": WORKSPACE / "clips" / f"t3_0{i}" / "clip.json" for i in range(1, 7)},
    "c1_sol": {f"c1_0{i}": WORKSPACE / "clips" / f"c1_0{i}" / "clip.json" for i in (1, 3, 5, 7)},
    "c1_neon": {f"c1_0{i}": WORKSPACE / "clips" / f"c1_0{i}" / "clip.json" for i in (2, 4, 6, 8)},
    "c1": {f"c1_0{i}": WORKSPACE / "clips" / f"c1_0{i}" / "clip.json" for i in (1, 3, 5, 7)},
}

LIMIT_ANCHOR_POS = 0.25
LIMIT_ANCHOR_ORI = 0.80
LIMIT_OBJ_POS = 0.30
LIMIT_OBJ_ORI = 1.00
SAFE_MARGIN = 0.80


def quat_rot_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector(s) v (..., 3) by inverse of unit quat q (..., 4, wxyz)."""
    qn = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    w = qn[..., 0:1]
    u = -qn[..., 1:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cell_binding(run_dir: Path, ckpt: str, policy: str, seed: int, clip_path: Path) -> dict:
    ckpt_dir = Path(run_dir).resolve() / "checkpoints" / ckpt
    actor_name = "actor_ema.pt" if policy == "learned_ema" else "actor.pt"
    clip_p = Path(clip_path).resolve()
    clip_doc = json.loads(clip_p.read_text()) if clip_p.is_file() else {}
    motion_raw = clip_doc.get("motion_file")
    motion_p = Path(motion_raw) if motion_raw else None
    if motion_p is not None and not motion_p.is_absolute():
        motion_p = (clip_p.parent / motion_p).resolve()
    elif motion_p is not None:
        motion_p = motion_p.resolve()
    return {
        "schema": "eval-cell-binding/v1",
        "run_dir": str(Path(run_dir).resolve()),
        "checkpoint": ckpt,
        "policy": policy,
        "seed": int(seed),
        "num_envs": 64,
        "actor_sha256": _sha256_file(ckpt_dir / actor_name),
        "world_model_sha256": _sha256_file(ckpt_dir / "world_model.pt"),
        "clip_json": str(clip_p),
        "clip_sha256": _sha256_file(clip_p),
        "motion_sha256": _sha256_file(motion_p) if motion_p is not None else None,
    }


def run_one_eval(job, clips_map):
    arm, run_dir, ckpt, policy, seed, ep, gpu_id, render_video = job
    out_dir = EVAL_ROOT / ckpt / policy / f"s{seed}" / arm / ep
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / f"{ep}_physics_vs_reference.mp4"
    binding_path = out_dir / "eval_binding.json"
    expected_binding = _cell_binding(Path(run_dir), ckpt, policy, seed, Path(clips_map[ep]))
    binding_ok = False
    if binding_path.is_file():
        try:
            binding_ok = json.loads(binding_path.read_text()) == expected_binding
        except Exception:
            binding_ok = False
    if (
        binding_ok
        and (out_dir / "metrics.json").exists()
        and (out_dir / "rollout.npz").exists()
        and (not render_video or mp4_path.exists())
    ):
        return job, out_dir, 0.0
    if not binding_ok:
        for stale in (out_dir / "metrics.json", out_dir / "rollout.npz", binding_path):
            if stale.exists():
                stale.unlink()

    env = os.environ.copy()
    cache_root = CACHE_ROOT / f"gpu{gpu_id}"
    (cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
    (cache_root / "warp").mkdir(parents=True, exist_ok=True)
    env["PYTHONPATH"] = str(WORKSPACE / "supermimic" / "src")
    env["XDG_CACHE_HOME"] = str(cache_root)
    env["WARP_CACHE_PATH"] = str(cache_root / "warp")
    env["TRITON_CACHE_DIR"] = str(cache_root / "triton")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "inductor")
    env["MPLCONFIGDIR"] = str(cache_root / "matplotlib")
    env["WANDB_MODE"] = "disabled"
    env["MUJOCO_GL"] = "egl"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    cmd = [
        str(PY_SUPERMIMIC),
        "-m", "supermimic.scripts.eval_objwm_a3",
        "--run", str(run_dir),
        "--clip", str(clips_map[ep]),
        "--checkpoint", ckpt,
        "--policy", policy,
        "--seed", str(seed),
        "--num-envs", "64",
        "--device", "cuda:0",
        "--video-mode", "median",
        "--out", str(out_dir),
    ]
    if not render_video:
        cmd.append("--no-video")

    t0 = time.time()
    log_path = out_dir / "eval.log"
    with log_path.open("w") as lf:
        res = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if res.returncode != 0:
        tail = log_path.read_text()[-1500:]
        raise RuntimeError(f"Eval failed for {job} (rc={res.returncode}):\n{tail}")
    binding_path.write_text(json.dumps(expected_binding, indent=2) + "\n")
    return job, out_dir, dt


def run_batch(jobs, gpu_ids, clips_map):
    if not jobs:
        return {}
    results = {}
    gpu_queue = list(gpu_ids)
    idx = 0
    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as ex:
        in_flight = {}
        while idx < len(jobs) and gpu_queue:
            g = gpu_queue.pop(0)
            arm, rdir, ckpt, policy, seed, ep, rv = jobs[idx]
            idx += 1
            fut = ex.submit(run_one_eval, (arm, rdir, ckpt, policy, seed, ep, g, rv), clips_map)
            in_flight[fut] = g
        while in_flight:
            for fut in as_completed(list(in_flight.keys())):
                g = in_flight.pop(fut)
                job, out_dir, dt = fut.result()
                results[job[:6]] = out_dir
                if dt > 0.0:
                    print(f"  [GPU {g}] done {job[0]} {job[2]} s{job[4]} {job[5]} ({dt:.1f}s)", flush=True)
                gpu_queue.append(g)
                while idx < len(jobs) and gpu_queue:
                    ng = gpu_queue.pop(0)
                    arm, rdir, ckpt, policy, seed, ep, rv = jobs[idx]
                    idx += 1
                    nfut = ex.submit(run_one_eval, (arm, rdir, ckpt, policy, seed, ep, ng, rv), clips_map)
                    in_flight[nfut] = ng
                break
    return results


def build_cpu_robot_model(clip_json: Path):
    clip = A3Clip.load(str(clip_json))
    cfg = a3_objwm_env_cfg(clip, play=True)
    robot_cfg = cfg.scene.entities["robot"]
    model = robot_cfg.spec_fn().compile()
    data = mujoco.MjData(model)
    ankle_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in ANKLE_NAMES]
    wrist_bids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in WRIST_NAMES]
    jnames = [model.joint(j).name for j in range(model.njnt) if model.joint(j).type != mujoco.mjtJoint.mjJNT_FREE]
    groups = {
        "legs": [i for i, n in enumerate(jnames) if any(k in n for k in ("hip", "knee", "ankle"))],
        "ankles": [i for i, n in enumerate(jnames) if "ankle" in n],
        "waist": [i for i, n in enumerate(jnames) if "waist" in n],
        "arms": [i for i, n in enumerate(jnames) if any(k in n for k in ("shoulder", "elbow", "wrist"))],
        "fingers": [i for i, n in enumerate(jnames) if is_finger_joint(n) or any(k in n for k in ("hand", "thumb", "index", "middle", "ring", "pinky"))],
    }
    groups["body_all"] = [i for i in range(len(jnames)) if i not in set(groups["fingers"])]
    offsets = sole_center_offsets()
    return model, data, ankle_bids, wrist_bids, offsets, groups, clip


def compute_stage_a_ref(clip_json: Path, fk_ctx):
    model, data, ankle_bids, wrist_bids, offsets, groups, clip = fk_ctx
    m = np.load(clip.motion_file)
    sf = int(clip.start_frame)
    jpos_all = m["joint_pos"]
    pos_all = m["root_pos_w"]
    quat_all = m["root_quat_w"]
    obj_pos_all = m["object_pos_w"]
    obj_quat_all = m["object_quat_w"]
    jpos = jpos_all[sf:]
    pos = pos_all[sf:]
    quat = quat_all[sf:]
    dt = 1.0 / float(m["fps"])

    qn = quat / np.maximum(np.linalg.norm(quat, axis=-1, keepdims=True), 1e-8)
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    up_z = np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    roll_deg = np.rad2deg(np.arctan2(r21, np.hypot(r20, up_z)))

    names = m["body_names"].tolist()
    ankles_all = m["body_pos_w"][:, [names.index(n) for n in ANKLE_NAMES]]
    stance_all = m["stance_phase"] if "stance_phase" in m.files else kinematic_stance_phase(ankles_all, float(m["fps"]))
    stance = stance_all[sf:].astype(np.float64)

    T_all = len(jpos_all)
    soles_all = np.zeros((T_all, 2, 3), dtype=np.float64)
    wrists_all = np.zeros((T_all, 2, 3), dtype=np.float64)
    for t in range(T_all):
        data.qpos[:3] = pos_all[t]
        data.qpos[3:7] = quat_all[t]
        data.qpos[7 : 7 + jpos_all.shape[1]] = jpos_all[t]
        mujoco.mj_fwdPosition(model, data)
        for fi, bid in enumerate(ankle_bids):
            soles_all[t, fi] = data.xpos[bid] + data.xmat[bid].reshape(3, 3) @ offsets[fi]
        for hi, bid in enumerate(wrist_bids):
            wrists_all[t, hi] = data.xpos[bid]
    soles = soles_all[sf:]
    sole_vxy = np.linalg.norm(np.diff(soles[:, :, :2], axis=0) / dt, axis=-1)
    st_mid = stance[:-1]
    slip_mean = float((sole_vxy * st_mid).sum() / max(st_mid.sum(), 1.0))

    # Reference wrist position in reference object local frame: (T_all, 2, 3)
    ref_u_hand_all = quat_rot_inv(obj_quat_all[:, None, :], wrists_all - obj_pos_all[:, None, :])

    jacc = np.diff(jpos, n=2, axis=0) / dt**2
    jjrk = np.diff(jpos, n=3, axis=0) / dt**3
    g_acc = {g: float(np.sqrt(np.mean(jacc[:, idxs] ** 2))) for g, idxs in groups.items()}
    g_jrk = {g: float(np.sqrt(np.mean(jjrk[:, idxs] ** 2))) for g, idxs in groups.items()}

    return {
        "jnt_acc": float(np.sqrt(np.mean(jacc**2))),
        "jnt_jerk": float(np.sqrt(np.mean(jjrk**2))),
        "group_acc": g_acc,
        "group_jerk": g_jrk,
        "pelv_roll_acc": float(np.sqrt(np.mean((np.diff(roll_deg, n=2, axis=0) / dt**2) ** 2))),
        "pelv_xy_acc": float(np.sqrt(np.mean((np.diff(pos[:, :2], n=2, axis=0) / dt**2) ** 2))),
        "sole_slip_ms": slip_mean,
        "stance_all": stance_all,
        "start_frame": sf,
        "ref_root_quat_all": quat_all,
        "ref_root_pos_all": pos_all,
        "ref_u_hand_all": ref_u_hand_all,
    }


def _quat_up_vec(q: np.ndarray) -> np.ndarray:
    """World-frame body +Z unit vector for unit quaternion q (..., 4, wxyz)."""
    qn = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    return np.stack([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)], axis=-1)


def analyze_cell_6axis(out_dir: Path, fk_ctx, ref_info):
    model, data, ankle_bids, wrist_bids, offsets, groups, _ = fk_ctx
    m = json.loads((out_dir / "metrics.json").read_text())
    r = np.load(out_dir / "rollout.npz")
    E, T = r["object_pos"].shape
    dt = 0.02
    ff = r["first_fail"].astype(np.int64)
    succ = r["success"].astype(bool)
    qall = r["qpos_all"]  # (T, E, 77)
    sf = ref_info["start_frame"]
    if "frame" in r.files:
        # eval_objwm_a3 logs motion_times BEFORE env.step and qpos_all AFTER env.step (+1 frame).
        frames = np.clip(np.rint(r["frame"][0, :T]).astype(np.int64) + 1, 0, len(ref_info["ref_root_pos_all"]) - 1)
    else:
        frames = np.clip(np.arange(sf + 1, sf + 1 + T), 0, len(ref_info["ref_root_pos_all"]) - 1)

    q_sim = qall[:, :, 3:7]
    q_sim = q_sim / np.maximum(np.linalg.norm(q_sim, axis=-1, keepdims=True), 1e-8)
    up_sim = _quat_up_vec(q_sim)  # (T, E, 3)
    gz_sim = up_sim[..., 2]
    q_ref = ref_info["ref_root_quat_all"][frames]
    q_ref = q_ref / np.maximum(np.linalg.norm(q_ref, axis=-1, keepdims=True), 1e-8)
    up_ref = _quat_up_vec(q_ref)[:, None, :]  # (T, 1, 3)
    gz_ref = up_ref[..., 2]
    anc_ori_err = np.abs(gz_sim - gz_ref).max(axis=0)
    ref_pos_seq = ref_info["ref_root_pos_all"][frames]  # (T, 3)
    anc_z_err = np.abs(qall[:, :, 2] - ref_pos_seq[:, 2:3]).max(axis=0)
    obj_pos_max = r["object_pos"].max(axis=1)
    obj_ori_max = r["object_rot"].max(axis=1)

    max_ratio = np.maximum.reduce([
        anc_z_err / LIMIT_ANCHOR_POS,
        anc_ori_err / LIMIT_ANCHOR_ORI,
        obj_pos_max / LIMIT_OBJ_POS,
        obj_ori_max / LIMIT_OBJ_ORI,
    ])
    safe_succ = succ & (max_ratio <= SAFE_MARGIN)

    pos = qall[:, :, 0:3]
    tilt_err_deg = np.rad2deg(np.arccos(np.clip(np.sum(up_sim * up_ref, axis=-1), -1.0, 1.0)))  # (T, E)
    pelv_tilt_err_p95 = np.percentile(tilt_err_deg, 95, axis=0)
    pelv_pos_err_m = np.linalg.norm(pos - ref_pos_seq[:, None, :], axis=-1)  # (T, E)
    pelv_pos_err_p95_cm = np.percentile(pelv_pos_err_m, 95, axis=0) * 100.0

    w, x, y, z = q_sim[..., 0], q_sim[..., 1], q_sim[..., 2], q_sim[..., 3]
    up_z = np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    roll_deg = np.rad2deg(np.arctan2(r21, np.hypot(r20, up_z)))
    pelv_roll_max = np.max(np.abs(roll_deg), axis=0)
    jpos = qall[:, :, 7:70]

    jacc = np.diff(jpos, n=2, axis=0) / dt**2
    jjrk = np.diff(jpos, n=3, axis=0) / dt**3
    jnt_acc = np.sqrt(np.mean(jacc**2, axis=(0, 2)))
    jnt_jerk = np.sqrt(np.mean(jjrk**2, axis=(0, 2)))
    g_acc = {g: np.sqrt(np.mean(jacc[:, :, idxs] ** 2, axis=(0, 2))) for g, idxs in groups.items()}
    g_jrk = {g: np.sqrt(np.mean(jjrk[:, :, idxs] ** 2, axis=(0, 2))) for g, idxs in groups.items()}

    racc_seq = np.diff(roll_deg, n=2, axis=0) / dt**2
    pelv_roll_acc = np.sqrt(np.mean(racc_seq**2, axis=0))
    pelv_xy_acc = np.sqrt(np.mean((np.diff(pos[:, :, :2], n=2, axis=0) / dt**2) ** 2, axis=(0, 2)))

    # Axis 4: Hand-object contact & mimic (per-world)
    cl, cr = r["contact_left"][:, :T], r["contact_right"][:, :T]
    pl, pr = r["phase_left"][:, :T], r["phase_right"][:, :T]
    cm = 1.0 - 0.5 * (np.abs(cl - pl) + np.abs(cr - pr))
    grasp_mask = (pl + pr) > 0.5
    grasp_match = np.array([float(cm[e, grasp_mask[e]].mean()) if grasp_mask[e].any() else float(cm[e].mean()) for e in range(E)])
    req_hands = (pl > 0.5).astype(np.float64) + (pr > 0.5).astype(np.float64)
    hit_hands = ((pl > 0.5) & (cl > 0.5)).astype(np.float64) + ((pr > 0.5) & (cr > 0.5)).astype(np.float64)
    grasp_recall = np.array([
        float(hit_hands[e].sum() / req_hands[e].sum()) if req_hands[e].sum() > 0 else 1.0
        for e in range(E)
    ])
    unsup_grasp = np.array([
        float(((cl[e] < 0.5) & (cr[e] < 0.5))[grasp_mask[e]].mean()) if grasp_mask[e].any() else 0.0
        for e in range(E)
    ])
    mimic_mean = r["mimic"][:, :T].mean(axis=1) if "mimic" in r.files else np.full(E, np.nan)

    # Axis 5: Clip-ending final 20% stability & contact (per-world)
    split = max(1, int(T * 0.80))
    end_roll_acc = np.sqrt(np.mean(racc_seq[min(split, len(racc_seq) - 1) :] ** 2, axis=0))
    end_anc_pos = r["anchor_pos"][:, split:T].mean(axis=1) * 100.0
    end_obj_pos = r["object_pos"][:, split:T].mean(axis=1) * 100.0
    end_obj_rot = np.rad2deg(r["object_rot"][:, split:T].mean(axis=1))
    end_cm = cm[:, split:T].mean(axis=1)
    end_g = grasp_mask[:, split:T]
    end_unsup = np.array([
        float(((cl[e, split:T] < 0.5) & (cr[e, split:T] < 0.5))[end_g[e]].mean()) if end_g[e].any() else 0.0
        for e in range(E)
    ])

    # Exact SoleSlip + Stance Foot Tilt + Wrist-to-Object local-frame error via MuJoCo FK on succeeding worlds
    stance = ref_info["stance_all"][frames].astype(np.float64)
    st_mid = stance[:-1]
    st_denom = max(float(st_mid.sum()), 1.0)
    ref_u_hand = ref_info["ref_u_hand_all"][frames]
    sole_slip = np.full(E, np.nan, dtype=np.float64)
    stance_foot_tilt_p95 = np.full(E, np.nan, dtype=np.float64)
    wrist_obj_err = np.full(E, np.nan, dtype=np.float64)

    for e in np.where(succ)[0]:
        soles = np.empty((T, 2, 3), dtype=np.float64)
        ftilt = np.empty((T, 2), dtype=np.float64)
        wrists = np.empty((T, 2, 3), dtype=np.float64)
        for t in range(T):
            data.qpos[:70] = qall[t, e, :70]
            mujoco.mj_fwdPosition(model, data)
            for fi, bid in enumerate(ankle_bids):
                R = data.xmat[bid].reshape(3, 3)
                soles[t, fi] = data.xpos[bid] + R @ offsets[fi]
                ftilt[t, fi] = np.rad2deg(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))
            for hi, bid in enumerate(wrist_bids):
                wrists[t, hi] = data.xpos[bid]
        vxy = np.linalg.norm(np.diff(soles[:, :, :2], axis=0) / dt, axis=-1)
        sole_slip[e] = float((vxy * st_mid).sum() / st_denom)
        st_mask = stance > 0.5
        stance_foot_tilt_p95[e] = float(np.percentile(ftilt[st_mask], 95)) if st_mask.any() else float(np.percentile(ftilt, 95))
        # Wrist error in object local frame during active contact_phase
        if "sim_object_pos_w" in r.files and "sim_object_quat_w" in r.files:
            obj_p = r["sim_object_pos_w"][:T, e]
            obj_q = r["sim_object_quat_w"][:T, e]
        else:
            obj_p = qall[:T, e, 70:73]
            obj_q = qall[:T, e, 73:77]
        u_sim = quat_rot_inv(obj_q[:, None, :], wrists - obj_p[:, None, :])  # (T, 2, 3)
        u_err = np.linalg.norm(u_sim - ref_u_hand[:T], axis=-1) * 100.0  # (T, 2) cm
        ph = np.stack([pl[e], pr[e]], axis=-1) > 0.5
        if ph.any():
            wrist_obj_err[e] = float(u_err[ph].mean())

    stable_succ = (
        safe_succ
        & (pelv_tilt_err_p95 <= 10.0)
        & (pelv_pos_err_p95_cm <= 15.0)
        & np.isfinite(stance_foot_tilt_p95)
        & (stance_foot_tilt_p95 <= 8.0)
        & np.isfinite(sole_slip)
        & (sole_slip <= 0.12)
    )

    return {
        "metrics": m,
        "success": succ,
        "safe_success": safe_succ,
        "stable_success": stable_succ,
        "cf": ff / float(T),
        "qpos_init": r["qpos_init"] if "qpos_init" in r.files else None,
        "jnt_acc": jnt_acc,
        "jnt_jerk": jnt_jerk,
        "group_acc": g_acc,
        "group_jerk": g_jrk,
        "pelv_roll_acc": pelv_roll_acc,
        "pelv_roll_max": pelv_roll_max,
        "pelv_tilt_err_p95": pelv_tilt_err_p95,
        "pelv_pos_err_p95_cm": pelv_pos_err_p95_cm,
        "stance_foot_tilt_p95": stance_foot_tilt_p95,
        "pelv_xy_acc": pelv_xy_acc,
        "sole_slip": sole_slip,
        "grasp_match": grasp_match,
        "grasp_recall": grasp_recall,
        "unsup_grasp": unsup_grasp,
        "wrist_obj_err_cm": wrist_obj_err,
        "mimic_err": mimic_mean,
        "end_roll_acc": end_roll_acc,
        "end_anc_pos_cm": end_anc_pos,
        "end_obj_pos_cm": end_obj_pos,
        "end_obj_rot_deg": end_obj_rot,
        "end_contact_match": end_cm,
        "end_unsup_grasp": end_unsup,
    }


def paired_stratified_bootstrap(cells_a, cells_b, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    diffs = [b.astype(np.float64) - a.astype(np.float64) for a, b in zip(cells_a, cells_b)]
    obs = float(np.mean([d.mean() for d in diffs]))
    boot = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        s = 0.0
        for d in diffs:
            idx = rng.integers(0, len(d), size=len(d))
            s += float(d[idx].mean())
        boot[k] = s / len(diffs)
    return obs, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def summarize_6axis(cells, eps, ref_map, parent_cells=None, seeds=(2, 3)):
    sr_all = np.concatenate([cells[(s, ep)]["success"] for s in seeds for ep in eps])
    safe_all = np.concatenate([cells[(s, ep)]["safe_success"] for s in seeds for ep in eps])
    stable_all = np.concatenate([cells[(s, ep)]["stable_success"] for s in seeds for ep in eps])
    cf_all = np.concatenate([cells[(s, ep)]["cf"] for s in seeds for ep in eps])

    def agg(use_paired: bool):
        keys = [
            "jnt_acc", "jnt_jerk", "pelv_roll_acc", "pelv_roll_max", "pelv_tilt_err_p95",
            "pelv_pos_err_p95_cm", "stance_foot_tilt_p95", "pelv_xy_acc", "sole_slip",
            "grasp_match", "grasp_recall", "unsup_grasp", "wrist_obj_err_cm", "mimic_err",
            "end_roll_acc", "end_anc_pos_cm", "end_obj_pos_cm", "end_obj_rot_deg",
            "end_contact_match", "end_unsup_grasp",
        ]
        acc = {k: [] for k in keys}
        ratios = {k: [] for k in ("body_acc_x", "body_jrk_x", "legs_jrk_x", "ankles_jrk_x", "waist_jrk_x", "arms_jrk_x", "fingers_jrk_x", "roll_x")}
        g_jrk_raw = {g: [] for g in ("body_all", "legs", "ankles", "waist", "arms", "fingers")}
        g_acc_raw = {g: [] for g in ("body_all", "fingers")}
        n_w = 0
        for s in seeds:
            for ep in eps:
                c = cells[(s, ep)]
                mask = c["success"]
                if use_paired and parent_cells is not None:
                    mask = mask & parent_cells[(s, ep)]["success"]
                if not np.any(mask):
                    continue
                n_w += int(mask.sum())
                ref = ref_map[ep]
                for k in keys:
                    v = c[k][mask]
                    if np.isfinite(v).any():
                        acc[k].append(float(np.nanmean(v)))
                for g in g_jrk_raw:
                    g_jrk_raw[g].append(float(c["group_jerk"][g][mask].mean()))
                for g in g_acc_raw:
                    g_acc_raw[g].append(float(c["group_acc"][g][mask].mean()))
                ratios["body_acc_x"].append(float(c["group_acc"]["body_all"][mask].mean() / ref["group_acc"]["body_all"]))
                ratios["body_jrk_x"].append(float(c["group_jerk"]["body_all"][mask].mean() / ref["group_jerk"]["body_all"]))
                ratios["legs_jrk_x"].append(float(c["group_jerk"]["legs"][mask].mean() / ref["group_jerk"]["legs"]))
                ratios["ankles_jrk_x"].append(float(c["group_jerk"]["ankles"][mask].mean() / ref["group_jerk"]["ankles"]))
                ratios["waist_jrk_x"].append(float(c["group_jerk"]["waist"][mask].mean() / ref["group_jerk"]["waist"]))
                ratios["arms_jrk_x"].append(float(c["group_jerk"]["arms"][mask].mean() / ref["group_jerk"]["arms"]))
                ratios["fingers_jrk_x"].append(float(c["group_jerk"]["fingers"][mask].mean() / ref["group_jerk"]["fingers"]))
                ratios["roll_x"].append(float(c["pelv_roll_acc"][mask].mean() / ref["pelv_roll_acc"]))
        if n_w == 0:
            return None
        return {
            "n_worlds": n_w,
            "body_acc": round(float(np.mean(g_acc_raw["body_all"])), 2),
            "body_acc_x_ref": round(float(np.mean(ratios["body_acc_x"])), 3),
            "body_jerk": round(float(np.mean(g_jrk_raw["body_all"])), 1),
            "body_jerk_x_ref": round(float(np.mean(ratios["body_jrk_x"])), 3),
            "legs_jerk": round(float(np.mean(g_jrk_raw["legs"])), 1),
            "legs_jerk_x_ref": round(float(np.mean(ratios["legs_jrk_x"])), 2),
            "ankles_jerk": round(float(np.mean(g_jrk_raw["ankles"])), 1),
            "waist_jerk": round(float(np.mean(g_jrk_raw["waist"])), 1),
            "arms_jerk": round(float(np.mean(g_jrk_raw["arms"])), 1),
            "fingers_acc": round(float(np.mean(g_acc_raw["fingers"])), 2),
            "fingers_jerk": round(float(np.mean(g_jrk_raw["fingers"])), 1),
            "fingers_jerk_x_ref": round(float(np.mean(ratios["fingers_jrk_x"])), 2),
            "pelv_roll_acc": round(float(np.mean(acc["pelv_roll_acc"])), 1),
            "pelv_roll_acc_x_ref": round(float(np.mean(ratios["roll_x"])), 3),
            "pelv_roll_max_deg": round(float(np.mean(acc["pelv_roll_max"])), 2),
            "pelv_tilt_err_p95_deg": round(float(np.mean(acc["pelv_tilt_err_p95"])), 2),
            "pelv_pos_err_p95_cm": round(float(np.mean(acc["pelv_pos_err_p95_cm"])), 2),
            "stance_foot_tilt_p95_deg": round(float(np.mean(acc["stance_foot_tilt_p95"])), 2),
            "sole_slip_ms": round(float(np.mean(acc["sole_slip"])), 4),
            "grasp_match_pct": round(float(np.mean(acc["grasp_match"])) * 100, 2),
            "grasp_recall_pct": round(float(np.mean(acc["grasp_recall"])) * 100, 2),
            "unsup_grasp_pct": round(float(np.mean(acc["unsup_grasp"])) * 100, 3),
            "wrist_obj_err_cm": round(float(np.mean(acc["wrist_obj_err_cm"])), 2) if acc["wrist_obj_err_cm"] else None,
            "mimic_err_rad": round(float(np.mean(acc["mimic_err"])), 4) if acc["mimic_err"] else None,
            "end_roll_acc": round(float(np.mean(acc["end_roll_acc"])), 1),
            "end_anc_pos_cm": round(float(np.mean(acc["end_anc_pos_cm"])), 2),
            "end_obj_pos_cm": round(float(np.mean(acc["end_obj_pos_cm"])), 2),
            "end_obj_rot_deg": round(float(np.mean(acc["end_obj_rot_deg"])), 2),
            "end_contact_match_pct": round(float(np.mean(acc["end_contact_match"])) * 100, 2),
            "end_unsup_grasp_pct": round(float(np.mean(acc["end_unsup_grasp"])) * 100, 3),
        }

    by_ep = {}
    for ep in eps:
        sr_e = np.concatenate([cells[(s, ep)]["success"] for s in seeds])
        safe_e = np.concatenate([cells[(s, ep)]["safe_success"] for s in seeds])
        stable_e = np.concatenate([cells[(s, ep)]["stable_success"] for s in seeds])
        cf_e = np.concatenate([cells[(s, ep)]["cf"] for s in seeds])
        masks = [(s, cells[(s, ep)]["success"]) for s in seeds]
        def ep_mean(key):
            vals = [cells[(s, ep)][key][m] for s, m in masks if np.any(m)]
            if not vals: return None
            arr = np.concatenate(vals)
            return round(float(np.nanmean(arr)), 4) if np.isfinite(arr).any() else None
        by_ep[ep] = {
            "sr": round(float(sr_e.mean()), 4),
            "safe_sr": round(float(safe_e.mean()), 4),
            "stable_sr": round(float(stable_e.mean()), 4),
            "cf": round(float(cf_e.mean()), 4),
            "pelv_tilt_err_p95_deg": round(ep_mean("pelv_tilt_err_p95"), 2) if ep_mean("pelv_tilt_err_p95") is not None else None,
            "pelv_roll_max_deg": round(ep_mean("pelv_roll_max"), 2) if ep_mean("pelv_roll_max") is not None else None,
            "stance_foot_tilt_p95_deg": round(ep_mean("stance_foot_tilt_p95"), 2) if ep_mean("stance_foot_tilt_p95") is not None else None,
            "pelv_pos_err_p95_cm": round(ep_mean("pelv_pos_err_p95_cm"), 2) if ep_mean("pelv_pos_err_p95_cm") is not None else None,
            "grasp_match_pct": round(ep_mean("grasp_match") * 100, 2) if ep_mean("grasp_match") is not None else None,
            "grasp_recall_pct": round(ep_mean("grasp_recall") * 100, 2) if ep_mean("grasp_recall") is not None else None,
            "unsup_grasp_pct": round(ep_mean("unsup_grasp") * 100, 3) if ep_mean("unsup_grasp") is not None else None,
            "wrist_obj_err_cm": round(ep_mean("wrist_obj_err_cm"), 2) if ep_mean("wrist_obj_err_cm") is not None else None,
            "end_roll_acc": round(ep_mean("end_roll_acc"), 1) if ep_mean("end_roll_acc") is not None else None,
            "end_anc_pos_cm": round(ep_mean("end_anc_pos_cm"), 2) if ep_mean("end_anc_pos_cm") is not None else None,
            "sole_slip_ms": ep_mean("sole_slip"),
        }

    return {
        "sr": round(float(sr_all.mean()), 4),
        "sr_n": int(sr_all.sum()),
        "safe_sr": round(float(safe_all.mean()), 4),
        "safe_sr_n": int(safe_all.sum()),
        "stable_sr": round(float(stable_all.mean()), 4),
        "stable_sr_n": int(stable_all.sum()),
        "total": int(len(sr_all)),
        "cf": round(float(cf_all.mean()), 4),
        "quality_all_succ": agg(False),
        "quality_paired_succ": agg(True) if parent_cells is not None else None,
        "by_ep": by_ep,
    }


def compare_pair(cells_ref, cells_new, eps, seeds=(2, 3)):
    max_init_diff = 0.0
    sr_r, sr_n, ss_r, ss_n, cf_r, cf_n = [], [], [], [], [], []
    for s in seeds:
        for ep in eps:
            a, b = cells_ref[(s, ep)], cells_new[(s, ep)]
            if a["qpos_init"] is not None and b["qpos_init"] is not None:
                max_init_diff = max(max_init_diff, float(np.max(np.abs(a["qpos_init"] - b["qpos_init"]))))
            sr_r.append(a["success"]); sr_n.append(b["success"])
            ss_r.append(a["safe_success"]); ss_n.append(b["safe_success"])
            cf_r.append(a["cf"]); cf_n.append(b["cf"])
    ds, ls, hs = paired_stratified_bootstrap(sr_r, sr_n)
    dss, lss, hss = paired_stratified_bootstrap(ss_r, ss_n)
    dc, lc, hc = paired_stratified_bootstrap(cf_r, cf_n)
    return {
        "max_paired_init_qpos_diff": max_init_diff,
        "sr_diff_pp": round(ds * 100, 2), "sr_ci95_pp": [round(ls * 100, 2), round(hs * 100, 2)],
        "safe_sr_diff_pp": round(dss * 100, 2), "safe_sr_ci95_pp": [round(lss * 100, 2), round(hss * 100, 2)],
        "cf_diff_pp": round(dc * 100, 2), "cf_ci95_pp": [round(lc * 100, 2), round(hc * 100, 2)],
    }


def run_wall_clock_min(run_dir: Path):
    mp = run_dir / "metrics.jsonl"
    if not mp.exists():
        return None
    rows = [json.loads(x) for x in mp.read_text().splitlines() if x.strip()]
    if len(rows) < 2:
        return None
    return round((rows[-1]["time"] - rows[0]["time"]) / 60.0, 1)


def _load_clips_manifest(path: Path) -> dict[str, Path]:
    doc = json.loads(path.read_text())
    if isinstance(doc, dict) and doc.get("schema") == "supermimic-objwm-a3-suite/v1":
        out = {}
        for cp in doc["clips"]:
            p = (path.parent / cp).resolve() if not Path(cp).is_absolute() else Path(cp).resolve()
            ep = json.loads(p.read_text()).get("episode", p.parent.name)
            out[ep] = p
        return out
    if isinstance(doc, dict) and "episodes" in doc and isinstance(doc["episodes"], dict):
        return {ep: Path(row["clip_json"]).resolve() for ep, row in sorted(doc["episodes"].items()) if row.get("clip_json")}
    if isinstance(doc, dict):
        return {str(k): Path(v).resolve() for k, v in sorted(doc.items())}
    raise ValueError(f"Unsupported clips manifest format in {path}")


def _export_strict_worlds(
    cells_arm: dict,
    eps: tuple[str, ...],
    eval_root: Path,
    arm: str,
    ckpt: str,
    run_dir: Path,
    clips_map: dict[str, Path],
    export_dir: Path,
    seeds: tuple[int, ...] = (2, 3),
) -> dict:
    """Deterministically export the median-object-error strict-stable world per clip from eval seeds."""
    export_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for ep in eps:
        candidates = []
        for s in seeds:
            c = cells_arm[(s, ep)]
            d_cell = eval_root / ckpt / "learned_ema" / f"s{s}" / arm / ep
            r = np.load(d_cell / "rollout.npz")
            obj_err_mean = np.mean(r["object_pos"], axis=1)  # (E,)
            for w in np.flatnonzero(c["stable_success"]):
                candidates.append((float(obj_err_mean[int(w)]), int(s), int(w), d_cell))
        if not candidates:
            summary[ep] = {"qualified": False, "strict_world_count": 0}
            continue
        candidates.sort(key=lambda x: (x[0], x[1], x[2]))
        med = candidates[len(candidates) // 2]
        obj_err_m, seed, world_id, d_cell = med
        r = np.load(d_cell / "rollout.npz")
        T = r["object_pos"].shape[1]
        qpos_traj = np.asarray(r["qpos_all"][:T, world_id], dtype=np.float64)
        qpos_init = np.asarray(r["qpos_init"][world_id], dtype=np.float64) if "qpos_init" in r.files else qpos_traj[0]
        frames = np.asarray(r["frame"][world_id, :T], dtype=np.int64) if "frame" in r.files else np.arange(T, dtype=np.int64)
        out_npz = export_dir / f"{ep}_strict_trajectory.npz"
        np.savez_compressed(
            out_npz,
            qpos_init=qpos_init,
            qpos_all=qpos_traj,
            frames=frames,
            fps=np.array(50.0, dtype=np.float64),
            seed=np.array(seed, dtype=np.int64),
            world_id=np.array(world_id, dtype=np.int64),
        )
        binding = _cell_binding(run_dir, ckpt, "learned_ema", seed, clips_map[ep])
        meta = {
            "episode": ep,
            "qualified": True,
            "strict_world_count": len(candidates),
            "selected_seed": seed,
            "selected_world_id": world_id,
            "selected_obj_pos_err_mean_m": round(obj_err_m, 5),
            "trajectory_npz": str(out_npz.resolve()),
            "trajectory_sha256": _sha256_file(out_npz),
            "rollout_npz": str((d_cell / "rollout.npz").resolve()),
            "metrics_json": str((d_cell / "metrics.json").resolve()),
            "clip_json": str(clips_map[ep].resolve()),
            "producer": {
                "run_dir": str(run_dir.resolve()),
                "checkpoint": ckpt,
                "policy": "learned_ema",
                "actor_sha256": binding["actor_sha256"],
                "world_model_sha256": binding["world_model_sha256"],
            },
            "eval_binding": binding,
        }
        (export_dir / f"{ep}_strict_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        summary[ep] = meta
    (export_dir / "strict_export_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    global EVAL_ROOT, CACHE_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["t2", "t3", "c1_sol", "c1_neon", "c1", "custom"], default="custom")
    parser.add_argument("--clips-manifest", type=Path, default=None, help="JSON suite or {ep: clip.json} mapping")
    parser.add_argument("--eval-root", type=Path, default=None, help="Override evaluation output root")
    parser.add_argument("--cache-root", type=Path, default=None, help="Override Warp/Triton/Inductor cache root")
    parser.add_argument("--export-strict-dir", type=Path, default=None, help="Export deterministic strict-stable trajectories here")
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--parent", default=None)
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--seeds", default="2,3", help="Comma-separated evaluation seeds (default: held-out 2,3; use 1 for validation probe)")
    parser.add_argument("--no-videos", action="store_true")
    parser.add_argument("--select-by", choices=["mean_sr", "worst_clip_sr", "worst_clip_strict_sr"], default="worst_clip_strict_sr")
    args = parser.parse_args()
    eval_seeds = tuple(int(x) for x in args.seeds.split(",") if x.strip() != "")
    if not eval_seeds:
        parser.error("--seeds must specify at least one integer seed")

    if args.eval_root is not None:
        EVAL_ROOT = args.eval_root.resolve()
    if args.cache_root is not None:
        CACHE_ROOT = args.cache_root.resolve()

    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip() != ""]
    if args.clips_manifest is not None:
        clips_map = _load_clips_manifest(args.clips_manifest.resolve())
    elif args.suite in SUITE_CLIPS:
        clips_map = SUITE_CLIPS[args.suite]
    else:
        parser.error("Pass --clips-manifest or a named --suite (t2, t3, c1_sol, c1_neon, c1)")
    eps = tuple(clips_map.keys())

    parsed_arms = []
    for spec in args.arms:
        parts = spec.split(":")
        name, rdir, cspec = parts[0], Path(parts[1]), parts[2]
        if cspec.startswith("FIXED="):
            parsed_arms.append((name, rdir, None, cspec.split("=", 1)[1]))
        else:
            parsed_arms.append((name, rdir, tuple(cspec.split(",")), None))
    parent_name = args.parent if args.parent is not None else parsed_arms[0][0]

    s1_jobs = [
        (name, rdir, ck, "learned_ema", 1, ep, False)
        for name, rdir, sweep_cks, _ in parsed_arms if sweep_cks is not None
        for ck in sweep_cks for ep in eps
    ]
    if s1_jobs:
        print(f"=== Stage 1 ({args.suite}): Ensuring {len(s1_jobs)} s1 sweep jobs on GPUs {gpu_ids} ===", flush=True)
        run_batch(s1_jobs, gpu_ids, clips_map)

    fk_map = {ep: build_cpu_robot_model(clips_map[ep]) for ep in eps}
    ref_map = {ep: compute_stage_a_ref(clips_map[ep], fk_map[ep]) for ep in eps}

    selected_ckpt, sweep_s1 = {}, {}
    for name, rdir, sweep_cks, fixed_ck in parsed_arms:
        if fixed_ck is not None:
            selected_ckpt[name] = fixed_ck
            continue
        sweep_s1[name] = {}
        best = None
        for idx_ck, ck in enumerate(sweep_cks):
            srs, cfs, stabs, proxs, by_ep_s1 = [], [], [], [], {}
            for ep in eps:
                cell_dir = EVAL_ROOT / ck / "learned_ema" / "s1" / name / ep
                m = json.loads((cell_dir / "metrics.json").read_text())
                sr = float(m["success_rate"])
                cf = float(m["completion_fraction_mean"])
                srs.append(sr); cfs.append(cf)
                prox = -1e6
                s1_gait: dict[str, float] = {}
                if args.select_by == "worst_clip_strict_sr":
                    c1 = analyze_cell_6axis(cell_dir, fk_map[ep], ref_map[ep])
                    st = float(c1["stable_success"].mean())
                    sf_m = c1["safe_success"]
                    if np.any(sf_m):
                        ratios = np.maximum.reduce([
                            c1["pelv_tilt_err_p95"][sf_m] / 10.0,
                            c1["pelv_pos_err_p95_cm"][sf_m] / 15.0,
                            np.where(np.isfinite(c1["stance_foot_tilt_p95"][sf_m]), c1["stance_foot_tilt_p95"][sf_m] / 8.0, 99.0),
                            np.where(np.isfinite(c1["sole_slip"][sf_m]), c1["sole_slip"][sf_m] / 0.12, 99.0),
                        ])
                        prox = -float(np.min(ratios))
                    ok_m = c1["success"]
                    if np.any(ok_m):
                        def _nanmean_ok(arr: np.ndarray, default: float) -> float:
                            vals = arr[ok_m]
                            fin = vals[np.isfinite(vals)]
                            return round(float(np.mean(fin)), 4) if len(fin) else default
                        s1_gait = {
                            "pelv_tilt_err_p95_deg": _nanmean_ok(c1["pelv_tilt_err_p95"], 90.0),
                            "stance_foot_tilt_p95_deg": _nanmean_ok(c1["stance_foot_tilt_p95"], 90.0),
                            "sole_slip_ms": _nanmean_ok(c1["sole_slip"], 10.0),
                        }
                else:
                    st = 0.0
                stabs.append(st)
                proxs.append(prox)
                by_ep_s1[ep] = {
                    "sr": round(sr, 4),
                    "cf": round(cf, 4),
                    "stable_sr": round(st, 4),
                    "strict_prox": round(prox, 4),
                    **s1_gait,
                }
            ms, mc, mst = float(np.mean(srs)), float(np.mean(cfs)), float(np.mean(stabs))
            ws, wc, wst = float(np.min(srs)), float(np.min(cfs)), float(np.min(stabs))
            wprox = float(np.min(proxs))
            sweep_s1[name][ck] = {
                "mean_sr": ms, "mean_cf": mc, "worst_sr": ws, "worst_cf": wc,
                "mean_stable_sr": mst, "worst_stable_sr": wst, "worst_strict_prox": wprox,
                "by_ep": by_ep_s1,
            }
            if args.select_by == "worst_clip_strict_sr":
                key = (round(wst, 10), round(mst, 10), round(ws, 10), round(wprox, 6), round(wc, 10), round(ms, 10), -idx_ck)
            elif args.select_by == "worst_clip_sr":
                key = (round(ws, 10), round(wc, 10), round(ms, 10), -idx_ck)
            else:
                key = (round(ms, 10), round(mc, 10), -idx_ck)
            if best is None or key > best:
                best = key; selected_ckpt[name] = ck
        sel_info = sweep_s1[name][selected_ckpt[name]]
        print(
            f"  s1 selected ({args.select_by}) {name:24s}: {selected_ckpt[name]} "
            f"(worstStab={sel_info['worst_stable_sr']*100:.1f}%, worstSR={sel_info['worst_sr']*100:.1f}%, "
            f"meanSR={sel_info['mean_sr']*100:.2f}%, CF={sel_info['mean_cf']*100:.2f}%)",
            flush=True,
        )

    held_jobs = [
        (name, rdir, selected_ckpt[name], "learned_ema", seed, ep, (seed == eval_seeds[0]) and (not args.no_videos))
        for name, rdir, _, _ in parsed_arms for seed in eval_seeds for ep in eps
    ]
    print(f"\n=== Stage 2 ({args.suite}): Ensuring {len(held_jobs)} eval seeds={list(eval_seeds)} jobs on GPUs {gpu_ids} ===", flush=True)
    run_batch(held_jobs, gpu_ids, clips_map)

    print("\n=== Stage 3: Computing 6-Axis + Strict Stability Audit ===", flush=True)
    cells_by_arm = {
        name: {
            (s, ep): analyze_cell_6axis(EVAL_ROOT / selected_ckpt[name] / "learned_ema" / f"s{s}" / name / ep, fk_map[ep], ref_map[ep])
            for s in eval_seeds for ep in eps
        }
        for name, _, _, _ in parsed_arms
    }

    parent_cells = cells_by_arm[parent_name]
    arms_summary = {
        name: {
            "ckpt": selected_ckpt[name],
            "wall_min": run_wall_clock_min(rdir),
            **summarize_6axis(cells_by_arm[name], eps, ref_map, parent_cells=parent_cells if name != parent_name else None, seeds=eval_seeds),
        }
        for name, rdir, _, _ in parsed_arms
    }
    paired_vs_parent = {
        name: compare_pair(parent_cells, cells_by_arm[name], eps, seeds=eval_seeds)
        for name, _, _, _ in parsed_arms if name != parent_name
    }
    strict_exports = {}
    if args.export_strict_dir is not None:
        for name, rdir, _, _ in parsed_arms:
            ed = args.export_strict_dir / name if len(parsed_arms) > 1 else args.export_strict_dir
            strict_exports[name] = _export_strict_worlds(
                cells_by_arm[name], eps, EVAL_ROOT, name, selected_ckpt[name], rdir, clips_map, ed, seeds=eval_seeds
            )

    report = {
        "suite": args.suite,
        "seeds": list(eval_seeds),
        "parent": parent_name,
        "eval_root": str(EVAL_ROOT),
        "sweep_s1": sweep_s1,
        "selected_ckpt": selected_ckpt,
        "arms": arms_summary,
        "paired_vs_parent": paired_vs_parent,
        "strict_exports": strict_exports,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSAVED 6-AXIS REPORT -> {args.out_json}")

    print("=" * 174)
    print(
        f"{'Arm':16s} | {'Min':4s} | {'Ckpt':5s} | {'SR%':6s} | {'Safe%':6s} | {'Stab%':6s} | "
        f"{'BodyA/J':11s} | {'FingJ':6s} | {'Tilt/Foot':10s} | {'Slip':5s} | {'Grasp/Rec':11s} | {'Unsup':6s} | {'WrObj':5s} | {'EndR/Anc':11s}"
    )
    print("-" * 174)
    for name, _, _, _ in parsed_arms:
        a = arms_summary[name]
        q = a["quality_all_succ"]
        wm = f"{a['wall_min']:.0f}m" if a["wall_min"] else "  -"
        if q is None:
            print(f"{name:16s} | {wm:4s} | {a['ckpt'][-5:]:5s} | {a['sr']*100:5.2f}% | {a['safe_sr']*100:5.2f}% | {a['stable_sr']*100:5.2f}% | NO SUCCEEDING WORLDS")
            continue
        wro = f"{q['wrist_obj_err_cm']:4.1f}" if q["wrist_obj_err_cm"] is not None else "  - "
        print(
            f"{name:16s} | {wm:4s} | {a['ckpt'][-5:]:5s} | {a['sr']*100:5.2f}% | {a['safe_sr']*100:5.2f}% | {a['stable_sr']*100:5.2f}% | "
            f"{q['body_acc_x_ref']:.2f}x/{q['body_jerk_x_ref']:.2f}x | {q['fingers_jerk']:6.0f} | "
            f"{q['pelv_tilt_err_p95_deg']:4.1f}/{q['stance_foot_tilt_p95_deg']:4.1f}d | {q['sole_slip_ms']:.3f} | "
            f"{q['grasp_match_pct']:4.1f}/{q['grasp_recall_pct']:4.1f}% | {q['unsup_grasp_pct']:5.2f}% | {wro:4s}c | "
            f"{q['end_roll_acc']:4.0f}/{q['end_anc_pos_cm']:4.1f}c"
        )
        print("  Per-clip:")
        for ep, e in a["by_ep"].items():
            print(
                f"    {ep:6s}: SR={e['sr']*100:5.1f}% Safe={e['safe_sr']*100:5.1f}% Stab={e['stable_sr']*100:5.1f}% CF={e['cf']*100:5.1f}% | "
                f"tilt95={e['pelv_tilt_err_p95_deg']}d foot95={e['stance_foot_tilt_p95_deg']}d slip={e['sole_slip_ms']} | "
                f"grasp={e['grasp_match_pct']}% rec={e['grasp_recall_pct']}% unsup={e['unsup_grasp_pct']}% wro={e['wrist_obj_err_cm']}cm | "
                f"endR={e['end_roll_acc']} endAnc={e['end_anc_pos_cm']}cm"
            )
    if paired_vs_parent:
        print("\nPAIRED vs PARENT (" + parent_name + "):")
        for name, _, _, _ in parsed_arms:
            if name == parent_name:
                continue
            pv = paired_vs_parent[name]
            print(f"  {name:16s}: SR {pv['sr_diff_pp']:+6.2f}pp {pv['sr_ci95_pp']} | SafeSR {pv['safe_sr_diff_pp']:+6.2f}pp {pv['safe_sr_ci95_pp']} | init_diff={pv['max_paired_init_qpos_diff']:.1e}")


if __name__ == "__main__":
    main()
