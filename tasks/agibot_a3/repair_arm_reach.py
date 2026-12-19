"""Make wrist targets reachable when the native A3 arms cannot follow the human's grasp.

Why: on a cylindrical handle a power grasp is invariant to sliding the hand along the
handle axis and (approximately, for a convex-hull handle) to small rotations about it, but
the A3 arm configuration that reaches it is not. With two hands close together on a mop
handle, the A3's bulkier forearm and elbow (and its shoulder-roll limits) can make the
human's grasp unreachable without the elbow passing through the handle or the other hand.
The body solve then stalls with centimetre wrist errors (t3_01).

What: for each conflict window (one side), a sequential collision-aware IK over
  x_t = [q_left_arm(7), q_right_arm(7), q_waist(3), theta_t, slide_t]
with the pelvis and legs held at the body candidate (the body solver moves them later).
The objective is:
  * both wrists on their targets; the repaired side's target is the original rotated by
    theta_t about the handle axis and shifted by slide_t along it,
  * clearances at the body solver's / review's margins (+0.5 mm safety): arm and hand vs.
    the other arm/hand 2 mm (self-collision margin), arm vs. object and arm or hand vs.
    scene 3 mm (review default clearance), a hand clear of the object outside its grasp
    phase (review clearance 0). A grasping hand vs. the object is left to the handle
    symmetry and to the finger-level clearance repair; torso/pelvis/leg pairs are left to
    the body solver (its own self-pair list, with the pelvis and legs free),
  * small, temporally smooth theta/slide (sliding is preferred), smooth joints, close to
    the candidate.
The per-frame (theta, slide) profile is then smoothed and blended to zero outside the
window with a raised cosine, and applied to that hand's world pose. The fingers keep their
hand-frame configuration, so the grip on the handle is unchanged.
Run ``repair_hand_clearance`` afterwards (fingers vs. everything at exact FCL distances),
then ``run --continue-from BODY --updated-hands``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from human2robot.data.contracts import load_task
from human2robot.scene.constraints import load_model
from tasks.shared_trajectory.collision import ConvexOracle

from .assets import save
from .repair_handle_regrasp import handle_axis, raised_cosine

ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
WAIST = ("waist_yaw", "waist_roll", "waist_pitch")
HAND_ROOT = "wrist_yaw_link"
LEG_PARTS = ("hip_", "knee_", "ankle_", "foot")
SAFETY = 0.0005
SELF_MARGIN = 0.002  # backend collision_margin_m
THETA_MAX, SLIDE_MAX = 0.44, 0.12
THETA_SCALE, SLIDE_SCALE = 0.15, 0.03


def descendants(model, root):
  out = set()
  for b in range(model.nbody):
    x = b
    while x > 0:
      if x == root:
        out.add(b)
        break
      x = model.body_parentid[x]
  return out


def grasp_frames(review: dict, side: str, count: int) -> np.ndarray:
  """Boolean mask of the frames whose phase allows ``side`` hand-object contact."""
  phases = {p["id"]: (p["start"], p["end"]) for p in review["phases"]}
  mask = np.zeros(count, bool)
  for c in review["contacts"]:
    if c["a"] == f"{side}_hand" and c["b"] == "object" and c["mode"] == "allow":
      for ph in c["phases"]:
        a, b = phases[ph]
        mask[a:b] = True
      tolerance = float(c.get("penetration_tolerance_m", 0.002))
  return mask, tolerance


class Problem:
  def __init__(self, body_dir: Path, hands_path: Path, review_path: Path):
    task = load_task(body_dir / "task.json")
    self.model = model = load_model(task.inputs.source_scene)
    self.data = mujoco.MjData(model)
    self.qpos = np.load(body_dir / "gait/candidate.npz")["qpos"]
    wt = np.load(body_dir / "wrist_targets.npz")
    self.targets = {s: wt[s + "_transform"] for s in ("left", "right")}
    self.hands = dict(np.load(hands_path))
    count = len(self.hands["frames"])
    review = json.loads(review_path.read_text())
    self.clearance = float(review.get("default_clearance_m", 0.003))
    self.grasp = {}
    for s in ("left", "right"):
      mask, tol = grasp_frames(review, s, count)
      self.grasp[s] = (mask, tol)
    self.obj = task.object.name + "/"
    self.local_point, self.local_axis, self.handle_geom = handle_axis(model, self.obj)
    joints = [f"robot/left_{j}_joint" for j in ARM] + [f"robot/right_{j}_joint" for j in ARM]
    joints += [f"robot/{j}_joint" for j in WAIST]
    self.joint_names = joints
    self.qadr = np.array([model.joint(j).qposadr[0] for j in joints])
    self.lo = np.array([model.joint(j).range[0] for j in joints])
    self.hi = np.array([model.joint(j).range[1] for j in joints])
    self.wrist = {s: model.body(f"robot/{s}_{HAND_ROOT}").id for s in ("left", "right")}
    colliding = [g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
    arm = {s: descendants(model, model.body(f"robot/{s}_shoulder_pitch_link").id) for s in ("left", "right")}
    hand = {s: descendants(model, self.wrist[s]) for s in ("left", "right")}
    robot = {b for b in range(model.nbody) if model.body(b).name.startswith("robot/")}
    exclude = {(int(sig) >> 16, int(sig) & 0xFFFF) for sig in model.exclude_signature}
    self.group = {}
    for g in colliding:
      b = int(model.geom_bodyid[g])
      name = model.body(b).name
      if model.geom(g).name.startswith(self.obj):
        self.group[g] = "object"
      elif b in hand["left"]:
        self.group[g] = "left_hand"
      elif b in hand["right"]:
        self.group[g] = "right_hand"
      elif b in arm["left"]:
        self.group[g] = "left_arm"
      elif b in arm["right"]:
        self.group[g] = "right_arm"
      elif b in robot:
        self.group[g] = "legs" if any(p in name for p in LEG_PARTS) else "body"
      else:
        self.group[g] = "scene"
    moving = ("left_arm", "left_hand", "right_arm", "right_hand")
    pairs = []
    for i, ga in enumerate(colliding):
      for gb in colliding[i + 1 :]:
        A, B = self.group[ga], self.group[gb]
        if A not in moving and B not in moving:
          continue
        if "legs" in (A, B) or "body" in (A, B):
          continue  # torso/pelvis/legs: the body solver handles these with its own self-pair list
        if A in moving and B in moving and A.split("_")[0] == B.split("_")[0]:
          continue  # same arm chain: self pairs handled by the body solver
        ba, bb = int(model.geom_bodyid[ga]), int(model.geom_bodyid[gb])
        if (ba, bb) in exclude or (bb, ba) in exclude:
          continue
        if model.body_parentid[ba] == bb or model.body_parentid[bb] == ba:
          continue
        pairs.append((ga, gb))
    self.pairs = pairs
    self.oracle = ConvexOracle(model, pairs)

  def _partner(self, ga, gb, kind):
    """The other group of a pair that contains ``kind`` (None if it does not)."""
    A, B = self.group[ga], self.group[gb]
    if A == kind:
      return B
    if B == kind:
      return A
    return None

  def pair_margin(self, t, ga, gb):
    other = self._partner(ga, gb, "object")
    if other is not None:
      if other.endswith("_hand"):
        mask, tol = self.grasp[other.split("_")[0]]
        return -np.inf if mask[t] else 0.0
      return self.clearance + SAFETY
    if self._partner(ga, gb, "scene") is not None:
      return self.clearance + SAFETY
    return SELF_MARGIN + SAFETY

  def category(self, ga, gb):
    other = self._partner(ga, gb, "object")
    if other is not None:
      return "hand_object" if other.endswith("_hand") else "arm_object"
    if self._partner(ga, gb, "scene") is not None:
      return "scene"
    return "self"

  def axis_world(self, t):
    pose = self.hands["object_qpos"][t]
    r = Rotation.from_quat(pose[3:7], scalar_first=True)
    return pose[:3] + r.apply(self.local_point), r.apply(self.local_axis)

  def away_sign(self, side, t):
    """+1 if +axis points from the other hand's wrist target towards this side's."""
    other = "right" if side == "left" else "left"
    _, axis = self.axis_world(t)
    d = self.targets[side][t][:3, 3] - self.targets[other][t][:3, 3]
    return float(np.sign(axis @ d) or 1.0)

  def modified_target(self, side, t, theta, slide):
    T = self.targets[side][t]
    point, axis = self.axis_world(t)
    r = Rotation.from_rotvec(axis * theta)
    pos = point + r.apply(T[:3, 3] - point) + axis * slide
    rot = r.as_matrix() @ T[:3, :3]
    return pos, rot

  def set(self, t, q):
    self.data.qpos[:] = self.qpos[t]
    self.data.qpos[self.qadr] = q
    mujoco.mj_kinematics(self.model, self.data)

  def distances(self, pairs):
    self.oracle.update(self.data)
    return np.array([self.oracle.distance(a, b)[0] for a, b in pairs])

  @staticmethod
  def mods(side, theta, slide):
    """{hand: (theta, slide)}; ``theta``/``slide`` are scalars, or (L, R) pairs for side 'both'."""
    if side == "both":
      return {"left": (theta[0], slide[0]), "right": (theta[1], slide[1])}
    return {side: (theta, slide)}

  def wrist_residuals(self, t, side, theta, slide):
    res = []
    mods = self.mods(side, theta, slide)
    for s in ("left", "right"):
      if s in mods:
        pos, rot = self.modified_target(s, t, *mods[s])
      else:
        pos, rot = self.targets[s][t][:3, 3], self.targets[s][t][:3, :3]
      res.append(self.data.xpos[self.wrist[s]] - pos)
      res.append(Rotation.from_matrix(rot @ self.data.xmat[self.wrist[s]].reshape(3, 3).T).as_rotvec())
    return res

  def solve_frame(self, t, side, x0, x_prev, active):
    n = len(self.qadr)
    q_cand = self.qpos[t][self.qadr]
    margins = np.array([self.pair_margin(t, a, b) for a, b in active])
    keep = np.isfinite(margins)
    active = [pr for pr, k in zip(active, keep) if k]
    margins = margins[keep]

    m = (len(x0) - n) // 2  # modified hands

    def residual(x):
      q = x[:n]
      th, sl = x[n::2], x[n + 1 :: 2]
      theta, slide = (th, sl) if m == 2 else (th[0], sl[0])
      self.set(t, q)
      w = self.wrist_residuals(t, side, theta, slide)
      res = [w[0] / 0.0005, w[1] / 0.002, w[2] / 0.0005, w[3] / 0.002]
      d = self.distances(active) if active else np.zeros(0)
      res.append(np.maximum(margins - d, 0) / 0.0005)
      res.append(np.r_[th / THETA_SCALE, sl / SLIDE_SCALE])
      res.append(np.r_[(th - x_prev[n::2]) / 0.03, (sl - x_prev[n + 1 :: 2]) / 0.005])
      # weak branch continuity only: a strong joint-smoothness term makes the optimiser
      # rotate/slide the *target* to follow the previous arm pose (drift)
      res.append((q - x_prev[:n]) / 0.3)
      res.append((q - q_cand) / 1.0)
      return np.concatenate([np.ravel(r) for r in res])

    lo = np.r_[self.lo, np.tile([-THETA_MAX, -SLIDE_MAX], m)]
    hi = np.r_[self.hi, np.tile([THETA_MAX, SLIDE_MAX], m)]
    sol = least_squares(residual, np.clip(x0, lo + 1e-7, hi - 1e-7), bounds=(lo, hi), diff_step=1e-4,
                        max_nfev=400, x_scale="jac")
    return sol.x

  def evaluate(self, t, side, x):
    n = len(self.qadr)
    self.set(t, x[:n])
    th, sl = x[n::2], x[n + 1 :: 2]
    w = self.wrist_residuals(t, side, *((th, sl) if side == "both" else (th[0], sl[0])))
    out = {
      "left_pos_err_m": float(np.linalg.norm(w[0])), "left_rot_err_rad": float(np.linalg.norm(w[1])),
      "right_pos_err_m": float(np.linalg.norm(w[2])), "right_rot_err_rad": float(np.linalg.norm(w[3])),
    }
    d = self.distances(self.pairs)
    # violation of the solver's / review's own margins (without the IK's safety offset)
    def solver_margin(a, b):
      m = self.pair_margin(t, a, b)
      if m == -np.inf:
        return -self.grasp[self._partner(a, b, "object").split("_")[0]][1]
      return m - SAFETY if m > 0 else m
    viol = np.array([solver_margin(a, b) for a, b in self.pairs]) - d
    cats = np.array([self.category(a, b) for a, b in self.pairs])
    for c in ("self", "arm_object", "hand_object", "scene"):
      m = cats == c
      if m.any():
        k = int(np.flatnonzero(m)[np.argmax(viol[m])])
        out[c + "_violation_m"] = float(max(viol[k], 0.0))
        if viol[k] > 0:
          out[c + "_pair"] = [self.model.geom(g).name.removeprefix("robot/") for g in self.pairs[k]]
    return out


def repair(body_dir, hands_path, review_path, output, windows, pad=8, blend=15):
  prob = Problem(body_dir, hands_path, review_path)
  n = len(prob.qadr)
  count = len(prob.hands["frames"])
  profiles = {s: np.zeros((count, 2)) for s in ("left", "right")}
  solved = {s: np.zeros(count, bool) for s in ("left", "right")}
  report = {"windows": [], "self_margin_m": SELF_MARGIN, "default_clearance_m": prob.clearance,
            "safety_m": SAFETY, "theta_max_rad": THETA_MAX, "slide_max_m": SLIDE_MAX,
            "theta_scale_rad": THETA_SCALE, "slide_scale_m": SLIDE_SCALE,
            "handle_geom": prob.model.geom(prob.handle_geom).name, "joints": prob.joint_names}
  for side, t0, t1, direction in windows:
    a, b = max(t0 - pad, 0), min(t1 + pad, count - 1)
    # backward: start on the arm branch the candidate uses *after* the conflict
    order = range(a, b + 1) if direction == "forward" else range(b, a - 1, -1)
    hands = ("left", "right") if side == "both" else (side,)
    x = np.r_[prob.qpos[order[0]][prob.qadr], np.zeros(2 * len(hands))]
    frames = []
    for t in order:
      near = set()
      for q in (x[:n], prob.qpos[t][prob.qadr]):
        prob.set(t, q)
        near |= set(np.flatnonzero(prob.distances(prob.pairs) < 0.06).tolist())
      active = [prob.pairs[i] for i in sorted(near)]
      x = prob.solve_frame(t, side, x, x.copy(), active)
      ev = prob.evaluate(t, side, x)
      ev.update({"frame": t, "q": x[:n].tolist()})
      for k, h in enumerate(hands):
        th, sl = float(x[n + 2 * k]), float(x[n + 2 * k + 1])
        ev.update({f"{h}_theta_rad": th, f"{h}_slide_m": sl,
                   f"{h}_slide_away_from_other_hand_m": float(prob.away_sign(h, t) * sl)})
        profiles[h][t] = (th, sl)
        solved[h][t] = True
      if len(hands) == 1:
        ev["theta_rad"], ev["slide_m"] = ev[f"{side}_theta_rad"], ev[f"{side}_slide_m"]
      print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in ev.items() if k != "q"}), flush=True)
    frames.sort(key=lambda f: f["frame"])
    report["windows"].append({"side": side, "window": [t0, t1], "direction": direction, "solved_range": [a, b],
                              "frames": frames})
  result = dict(prob.hands)
  for side in ("left", "right"):
    inside = solved[side]
    if not inside.any():
      continue
    idx = np.flatnonzero(inside)
    prof = profiles[side].copy()
    env = np.ones(count)
    for t in range(count):
      if not inside[t]:
        near = idx[np.argmin(np.abs(idx - t))]
        prof[t] = prof[near]
        env[t] = raised_cosine(abs(near - t), blend)
    prof = gaussian_filter1d(prof, sigma=1.5, axis=0, mode="nearest") * env[:, None]
    key = side + "_qpos"
    full = prob.hands[key].copy()
    changed = np.flatnonzero(np.abs(prof).sum(1) > 1e-7)
    for t in changed:
      point, axis = prob.axis_world(int(t))
      r = Rotation.from_rotvec(axis * prof[t, 0])
      full[t, :3] = point + r.apply(full[t, :3] - point) + axis * prof[t, 1]
      full[t, 3:7] = (r * Rotation.from_quat(full[t, 3:7], scalar_first=True)).as_quat(scalar_first=True)
    result[key] = full
    objq = prob.hands["object_qpos"]
    r_obj = Rotation.from_quat(objq[:, 3:7], scalar_first=True)
    local = full.copy()
    local[:, :3] = r_obj.inv().apply(full[:, :3] - objq[:, :3])
    local[:, 3:7] = (r_obj.inv() * Rotation.from_quat(full[:, 3:7], scalar_first=True)).as_quat(scalar_first=True)
    result[side + "_object_local_qpos"] = local
    report[side + "_profile"] = {
      "theta_rad_max": float(np.abs(prof[:, 0]).max()), "slide_m_max": float(np.abs(prof[:, 1]).max()),
      "wrist_shift_m_max": float(np.linalg.norm(full[:, :3] - prob.hands[key][:, :3], axis=1).max()),
      "modified_frames": [int(changed[0]), int(changed[-1])] if len(changed) else [],
      "theta_rad": prof[:, 0].tolist(), "slide_m": prof[:, 1].tolist(),
    }
  output.mkdir(parents=True, exist_ok=False)
  np.savez_compressed(output / "hand_trajectory.npz", **result)
  lineage = json.loads((hands_path.parent / "lineage.json").read_text())
  summary = {k: v for k, v in report.items() if k not in ("windows",)}
  for s in ("left", "right"):
    if s + "_profile" in summary:
      summary[s + "_profile"] = {k: v for k, v in summary[s + "_profile"].items() if k not in ("theta_rad", "slide_m")}
  save(output / "lineage.json", {**lineage, "repaired_from": str(hands_path),
                                  "repair": "arm-reach handle-symmetry repair (repair_arm_reach)",
                                  "arm_reach": summary})
  save(output / "arm_reach_report.json", report)
  return summary


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("body", type=Path)
  p.add_argument("hands", type=Path)
  p.add_argument("output", type=Path)
  p.add_argument("--review", type=Path, required=True)
  p.add_argument("--window", nargs="+", action="append", required=True,
                 help="SIDE START END [forward|backward]")
  p.add_argument("--theta-max", type=float, default=THETA_MAX)
  p.add_argument("--theta-scale", type=float, default=THETA_SCALE)
  p.add_argument("--slide-max", type=float, default=SLIDE_MAX)
  a = p.parse_args()
  THETA_MAX, THETA_SCALE, SLIDE_MAX = a.theta_max, a.theta_scale, a.slide_max
  wins = [(w[0], int(w[1]), int(w[2]), w[3] if len(w) > 3 else "forward") for w in a.window]
  r = repair(a.body, a.hands, a.review, a.output, wins)
  print(json.dumps({k: v for k, v in r.items() if k != "joints"}), flush=True)
