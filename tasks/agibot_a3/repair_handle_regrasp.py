"""Regrasp a hand about a cylindrical handle axis when its arm cannot reach the target.

A power grasp on a cylindrical handle is invariant to rotating the hand about the
handle axis, but the arm configuration that reaches it is not. When the native A3
forearm/elbow (bulkier than the human's) intersects the handle at the human's grasp
orientation, the hard wrist target and the arm-object avoidance are jointly
infeasible and the body solve stalls (t3_01: left elbow through the mop handle).

This module, for one hand and one conflict window:
  1. takes the handle axis = the long axis of the object's longest convex part,
  2. at the window's peak frame solves a damped arm IK (7 arm joints, body fixed at
     the solved candidate) to the hand pose rotated about the handle axis by each
     candidate angle, scoring wrist error and arm-object clearance with the audit's
     FCL oracle,
  3. applies the best angle with a raised-cosine envelope (flat over the window) to
     the hand's world pose; fingers keep their hand-frame configuration, so the
     finger-handle relation is preserved (cylinder symmetry).
Run ``repair_hand_clearance`` afterwards, then ``run --continue-from --updated-hands``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from human2robot.data.contracts import load_task
from human2robot.scene.constraints import load_model
from tasks.shared_trajectory.collision import ConvexOracle

from .assets import save

ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
ARM_LINKS = ("shoulder_yaw_link", "elbow_link", "wrist_roll_link", "wrist_pitch_link")


def raised_cosine(distance, half_width):
  x = np.clip(np.abs(distance) / half_width, 0, 1)
  return 0.5 * (1 + np.cos(np.pi * x))


def handle_axis(model, obj_prefix):
  """(point, direction) of the longest convex object part, in the object body frame."""
  best = None
  for g in range(model.ngeom):
    name = model.geom(g).name
    if not name.startswith(obj_prefix) or not (model.geom_contype[g] or model.geom_conaffinity[g]):
      continue
    if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
      continue
    mid = model.geom_dataid[g]
    v = model.mesh_vert[model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.geom_quat[g])
    vb = v @ rot.reshape(3, 3).T + model.geom_pos[g]
    centered = vb - vb.mean(0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    length = np.ptp(centered @ vt[0])
    if best is None or length > best[0]:
      best = (length, vb.mean(0), vt[0], g)
  return best[1], best[2] / np.linalg.norm(best[2]), best[3]


def rotate_about_axis(pose, point_w, axis_w, angle):
  r = Rotation.from_rotvec(axis_w * angle)
  pos = point_w + r.apply(pose[:3] - point_w)
  quat = (r * Rotation.from_quat(pose[3:7], scalar_first=True)).as_quat(scalar_first=True)
  return np.r_[pos, quat]


def repair(body_dir, hands_path, output, side, frames, angles_deg, pad=15):
  task = load_task(body_dir / "task.json")
  model = load_model(task.inputs.source_scene)
  data = mujoco.MjData(model)
  qpos = np.load(body_dir / "gait/candidate.npz")["qpos"]
  traj = dict(np.load(hands_path))
  obj = task.object.name + "/"
  local_point, local_axis, handle_geom = handle_axis(model, obj)
  joints = [model.joint(f"robot/{side}_{j}_joint") for j in ARM]
  qadr = np.array([j.qposadr[0] for j in joints])
  lo = np.array([j.range[0] for j in joints])
  hi = np.array([j.range[1] for j in joints])
  wrist = model.body(f"robot/{side}_wrist_yaw_link").id
  arm_geoms = [
    g for g in range(model.ngeom)
    if (model.geom_contype[g] or model.geom_conaffinity[g])
    and model.body(model.geom_bodyid[g]).name.removeprefix("robot/").replace(f"{side}_", "", 1) in ARM_LINKS
    and model.body(model.geom_bodyid[g]).name.startswith(f"robot/{side}_")
  ]
  obj_geoms = [
    g for g in range(model.ngeom)
    if model.geom(g).name.startswith(obj) and (model.geom_contype[g] or model.geom_conaffinity[g])
  ]
  pairs = [(a, b) for a in arm_geoms for b in obj_geoms]
  oracle = ConvexOracle(model, pairs)

  def axis_world(t):
    pose = traj["object_qpos"][t]
    r = Rotation.from_quat(pose[3:7], scalar_first=True)
    return pose[:3] + r.apply(local_point), r.apply(local_axis)

  def evaluate(t, target):
    data.qpos[:] = qpos[t]
    q0 = qpos[t][qadr].copy()
    rt = Rotation.from_quat(target[3:7], scalar_first=True)

    def residual(x):
      data.qpos[qadr] = x
      mujoco.mj_kinematics(model, data)
      pos_err = (data.xpos[wrist] - target[:3]) / 0.003
      rot_err = (Rotation.from_matrix(data.xmat[wrist].reshape(3, 3)) * rt.inv()).as_rotvec() / 0.03
      oracle.update(data)
      dist = np.array([oracle.distance(a, b)[0] for a, b in pairs])
      return np.r_[pos_err, rot_err, np.maximum(0.004 - dist, 0) / 0.001, (x - q0) / 2.0]

    res = least_squares(residual, np.clip(q0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi),
                        diff_step=1e-4, max_nfev=120)
    data.qpos[qadr] = res.x
    mujoco.mj_kinematics(model, data)
    oracle.update(data)
    dist = min(oracle.distance(a, b)[0] for a, b in pairs)
    pos = float(np.linalg.norm(data.xpos[wrist] - target[:3]))
    rot = float(np.linalg.norm((Rotation.from_matrix(data.xmat[wrist].reshape(3, 3)) * rt.inv()).as_rotvec()))
    return {"wrist_pos_err_m": pos, "wrist_rot_err_rad": rot, "arm_object_min_dist_m": float(dist)}

  key = side + "_qpos"
  w0, w1 = frames
  # Peak frame: the window frame whose current arm-object distance is smallest.
  peak, worst = w0, np.inf
  for t in range(w0, w1 + 1):
    data.qpos[:] = qpos[t]
    mujoco.mj_kinematics(model, data)
    oracle.update(data)
    d = min(oracle.distance(a, b)[0] for a, b in pairs)
    if d < worst:
      peak, worst = t, d
  point, axis = axis_world(peak)
  scores = []
  for deg in angles_deg:
    target = rotate_about_axis(traj[key][peak, :7], point, axis, np.radians(deg))
    s = evaluate(peak, target)
    s["angle_deg"] = deg
    s["score"] = s["wrist_pos_err_m"] / 0.002 + s["wrist_rot_err_rad"] / 0.02 + max(0.004 - s["arm_object_min_dist_m"], 0) / 0.001 + abs(deg) / 90
    scores.append(s)
    print(json.dumps(s), flush=True)
  best = min(scores, key=lambda s: s["score"])
  angle = np.radians(best["angle_deg"])
  n = len(traj["frames"])
  envelope = np.zeros(n)
  for t in range(n):
    if w0 <= t <= w1:
      envelope[t] = 1.0
    else:
      envelope[t] = raised_cosine(min(abs(t - w0), abs(t - w1)), pad)
  result = dict(traj)
  full = traj[key].copy()
  for t in np.flatnonzero(envelope > 1e-6):
    p, a = axis_world(int(t))
    full[t, :7] = rotate_about_axis(full[t, :7], p, a, angle * envelope[t])
  result[key] = full
  objq = traj["object_qpos"]
  r_obj = Rotation.from_quat(objq[:, 3:7], scalar_first=True)
  local = full.copy()
  local[:, :3] = r_obj.inv().apply(full[:, :3] - objq[:, :3])
  local[:, 3:7] = (r_obj.inv() * Rotation.from_quat(full[:, 3:7], scalar_first=True)).as_quat(scalar_first=True)
  result[side + "_object_local_qpos"] = local
  output.mkdir(parents=True, exist_ok=False)
  np.savez_compressed(output / "hand_trajectory.npz", **result)
  lineage = json.loads((hands_path.parent / "lineage.json").read_text())
  report = {
    "side": side, "window": [w0, w1], "peak_frame": int(peak), "peak_arm_object_dist_m": float(worst),
    "handle_geom": model.geom(handle_geom).name, "angle_scores": scores, "chosen_angle_deg": best["angle_deg"],
    "envelope_pad_frames": pad, "max_wrist_shift_m": float(np.linalg.norm(full[:, :3] - traj[key][:, :3], axis=1).max()),
  }
  save(output / "lineage.json", {**lineage, "repaired_from": str(hands_path),
                                  "repair": "handle-axis regrasp (repair_handle_regrasp)", "regrasp": report})
  save(output / "regrasp_report.json", report)
  return report


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("body", type=Path)
  p.add_argument("hands", type=Path)
  p.add_argument("output", type=Path)
  p.add_argument("--side", default="left")
  p.add_argument("--frames", type=int, nargs=2, required=True)
  p.add_argument("--angles", type=float, nargs="+", default=[-75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 75])
  a = p.parse_args()
  print(json.dumps(repair(a.body, a.hands, a.output, a.side, tuple(a.frames), a.angles)), flush=True)
