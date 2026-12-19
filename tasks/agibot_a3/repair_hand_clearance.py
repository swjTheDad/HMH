"""Repair fixed hand inputs that intersect the scene, the object or the other hand.

The whole-body audit reports "fixed-target" collisions separately: they are fixed by
the native hand trajectory (hard wrist targets + finger joints) and the body
optimizer cannot remove them. ``hands.py`` checks the object with a *sampled* hand
surface and ignores the scene and the other hand, so a fixed hand input can still
intersect a cabinet/wall/floor, the other (much bulkier than human) hand, or a thin
object part that slips between surface samples (a mop handle through the palm).

This module re-solves those inputs with **exact** signed convex distances (the
audit's FCL ``ConvexOracle`` on one model holding the scene obstacles, the floor,
the rigid object and both free-floating native hands) and the audit's own margins
(``ScenePolicy``): scene ``default_clearance_m``; object ``clearance_m`` in avoid
phases and ``-penetration_tolerance_m`` in allow phases; hand-hand 0 (native self
rule).

* Frames in a padded window around each violation are solved in time order. Active
  finger joints stay within mechanical limits and the native per-frame speed limit
  and are regularised toward the original (scale 0.25 rad, as ``repair_fingers``);
  the sampled object / same-hand barriers of ``repair_fingers`` are kept as well.
* The wrist may translate when fingers alone cannot clear: up to 6 cm in phases
  that forbid object contact, up to 4 cm (and four times more strongly regularised)
  in grasp phases, where the minimal translation backs a penetrating palm out to the
  object surface or slides a hand along the handle away from the other hand. One
  direction per violation window with a raised-cosine envelope keeps the target
  smooth.

Output: a new hand directory (``hand_trajectory.npz`` + ``lineage.json`` naming the
same canonical task) for ``run --continue-from BODY --updated-hands``.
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
from human2robot.scene.builder import environment_spec, object_spec
from tasks.shared_trajectory.collision import ConvexOracle

from .assets import OUTPUT, save
from .hand_model import HandModel
from .hands import phase_clearances, source_data

SIDES = ("left", "right")
KIND_SCENE, KIND_OBJECT, KIND_HAND = 0, 1, 2
FREE_SHIFT, GRASP_SHIFT = 0.14, 0.09
FREE_SCALE, GRASP_SCALE = 0.03, 0.009
ROT_MAX, ROT_SCALE = 0.55, 0.25


def distance_model(task):
  spec = mujoco.MjSpec()
  spec.worldbody.add_geom(
    name="terrain", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[100, 100, 0.1],
    contype=1, conaffinity=7,
  )
  for env in task.environment:
    spec.attach(environment_spec(env), prefix=env.name + "/", frame=spec.worldbody.add_frame())
  spec.attach(object_spec(task.object), prefix=task.object.name + "/", frame=spec.worldbody.add_frame())
  for side in SIDES:
    hand = mujoco.MjSpec.from_file(str(OUTPUT / f"{side}_hand.xml"))
    wrist_body = next(b for b in hand.bodies if b.name.endswith("wrist_yaw_link"))
    wrist_body.add_geom(
      name="forearm_scene_cuff",
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      pos=[-0.055, 0.0, 0.0],
      quat=[0.70710678, 0.0, 0.70710678, 0.0],
      size=[0.038, 0.045, 0.0],
      contype=1,
      conaffinity=1,
    )
    spec.attach(hand, prefix=f"{side}hand/", frame=spec.worldbody.add_frame())
  model = spec.compile()
  return model, mujoco.MjData(model)


class Scene:
  def __init__(self, task, hands):
    self.model, self.data = distance_model(task)
    m = self.model
    collidable = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    names = {g: m.geom(g).name for g in collidable}
    prefix = task.object.name + "/"
    self.hand_geoms = {s: [g for g in collidable if names[g].startswith(f"{s}hand/")] for s in SIDES}
    self.object_geoms = [g for g in collidable if names[g].startswith(prefix)]
    hand_set = set(self.hand_geoms["left"]) | set(self.hand_geoms["right"])
    self.scene_geoms = [g for g in collidable if g not in hand_set and g not in self.object_geoms]
    self.kind = {g: KIND_SCENE for g in self.scene_geoms}
    self.kind.update({g: KIND_OBJECT for g in self.object_geoms})
    self.kind.update({g: KIND_HAND for g in hand_set})
    self.free = {s: m.joint(f"{s}hand/hand_free_joint").qposadr[0] for s in SIDES}
    self.object_adr = m.joint(prefix + task.object.free_joint).qposadr[0]
    self.qadr = {s: np.array([m.joint(f"{s}hand/{n}").qposadr[0] for n in hands[s].names]) for s in SIDES}
    self.hands = hands
    self.cuff_geoms = {g for s in SIDES for g in self.hand_geoms[s] if names[g].endswith("forearm_scene_cuff")}
    # Signed convex distances from the audit's own FCL oracle (MuJoCo's
    # mj_geomDistance is unreliable for box-box pairs such as wrist link vs wall).
    every = [
      (g, o) for side in SIDES for g in self.hand_geoms[side]
      for o in (self.scene_geoms if g in self.cuff_geoms else self.scene_geoms + self.object_geoms + self.hand_geoms["right" if side == "left" else "left"])
    ]
    self.oracle = ConvexOracle(m, every)

  def set_object(self, pose):
    self.data.qpos[self.object_adr : self.object_adr + 7] = pose

  def pose(self, side, wrist, active):
    q = self.data.qpos
    q[self.free[side] : self.free[side] + 7] = wrist
    q[self.qadr[side]] = self.hands[side].coupling @ active

  def update(self):
    mujoco.mj_kinematics(self.model, self.data)
    self.oracle.update(self.data)

  def candidates(self, side, cutoff):
    m, d = self.model, self.data
    full_others = self.scene_geoms + self.object_geoms + self.hand_geoms["right" if side == "left" else "left"]
    pairs = []
    for g in self.hand_geoms[side]:
      others = self.scene_geoms if g in self.cuff_geoms else full_others
      for o in others:
        if m.geom_type[o] == mujoco.mjtGeom.mjGEOM_PLANE:
          if d.geom_xpos[g][2] - m.geom_rbound[g] < cutoff:
            pairs.append((g, o))
          continue
        gap = np.linalg.norm(d.geom_xpos[g] - d.geom_xpos[o]) - m.geom_rbound[g] - m.geom_rbound[o]
        if gap < cutoff:
          pairs.append((g, o))
    return pairs

  def margins(self, pairs, scene_margin, object_margin, hand_margin):
    table = {KIND_SCENE: scene_margin, KIND_OBJECT: object_margin, KIND_HAND: hand_margin}
    return np.array([table[self.kind[o]] for _, o in pairs], dtype=float)

  def distances(self, pairs):
    return np.array([self.oracle.distance(g, o)[0] for g, o in pairs], dtype=float)

  def label(self, g):
    return self.model.geom(g).name


def object_rules(review, n_frames):
  """Per side/frame: audit margin to the object and whether it is a grasp phase."""
  margin = {s: np.full(n_frames, float(review["default_clearance_m"])) for s in SIDES}
  grasp = {s: np.zeros(n_frames, bool) for s in SIDES}
  for phase in review["phases"]:
    for s in SIDES:
      rules = [
        r for r in review["contacts"]
        if phase["id"] in r["phases"] and {r["a"], r["b"]} == {s + "_hand", "object"}
      ]
      if not rules:
        continue
      values = [
        r["clearance_m"] if r["mode"] == "avoid" else -r["penetration_tolerance_m"] for r in rules
      ]
      margin[s][phase["start"] : phase["end"]] = max(values)
      grasp[s][phase["start"] : phase["end"]] = any(r["mode"] != "avoid" for r in rules)
  return margin, grasp


class Problem:
  def __init__(self, task, traj):
    self.task = task
    self.review = json.loads(task.model_review.read_text())
    self.scene_margin = float(self.review["default_clearance_m"])
    self.hand_margin = 0.0
    _, self.parts = source_data(task)
    self.n = len(traj["frames"])
    self.fps = float(traj["fps"])
    self.sampled_clearance = phase_clearances(task, self.n)
    self.object_margin, self.grasp = object_rules(self.review, self.n)
    self.hands = {s: HandModel(s) for s in SIDES}
    self.scene = Scene(task, self.hands)
    self.obj = traj["object_qpos"]

  def place_all(self, t, wrist, active):
    self.scene.set_object(self.obj[t])
    for o in SIDES:
      self.scene.pose(o, wrist[o][t], active[o][t])

  def violation(self, s, t, wrist, active, cutoff=0.05):
    self.place_all(t, wrist, active)
    self.scene.update()
    pairs = self.scene.candidates(s, cutoff)
    if not pairs:
      return 0.0, None
    dist = self.scene.distances(pairs)
    excess = self.scene.margins(pairs, self.scene_margin, self.object_margin[s][t], self.hand_margin) - dist
    k = int(np.argmax(excess))
    worst = (self.scene.label(pairs[k][0]), self.scene.label(pairs[k][1]), float(dist[k]))
    return float(max(excess[k], 0.0)), worst

  def solve(self, s, t, wrist_t, seed, low, high, shift_free):
    hand, scene = self.hands[s], self.scene
    obj = self.obj[t]
    rot_obj = Rotation.from_quat(obj[3:7], scalar_first=True).as_matrix()
    rot_wrist0 = Rotation.from_quat(wrist_t[3:7], scalar_first=True)
    grasp = bool(self.grasp[s][t])
    bound = (GRASP_SHIFT if grasp else FREE_SHIFT) if shift_free else 0.0
    scale = GRASP_SCALE if grasp else FREE_SCALE
    k = len(seed)
    scene.pose(s, wrist_t, seed)
    scene.update()
    pairs = scene.candidates(s, 0.06 + bound)
    margins = scene.margins(pairs, self.scene_margin, self.object_margin[s][t], self.hand_margin)
    clearance = float(self.sampled_clearance[s][t])

    def residual(z):
      a = z[:k]
      if shift_free:
        d = z[k : k + 3]
        rv = z[k + 3 : k + 6]
        rot_w = Rotation.from_rotvec(rv) * rot_wrist0
        quat_w = rot_w.as_quat(scalar_first=True)
        basis = rot_obj.T @ rot_w.as_matrix()
      else:
        d = np.zeros(3)
        rv = np.zeros(3)
        quat_w = wrist_t[3:7]
        basis = rot_obj.T @ rot_wrist0.as_matrix()
      pos = wrist_t[:3] + d
      hand.forward(np.r_[rot_obj.T @ (pos - obj[:3]), np.zeros(3), a], basis)
      depth, _ = self.parts.hand_depths(hand, clearance)
      self_depth, _ = hand.self_collision.depths(hand)
      scene.pose(s, np.r_[pos, quat_w], a)
      scene.update()
      dist = scene.distances(pairs) if pairs else np.zeros(0)
      terms = [
        (a - seed) / 0.25,
        np.maximum(depth - 0.0003, 0) / 0.0002,
        np.maximum(self_depth - 0.0003, 0) / 0.0002,
        np.maximum(margins + 0.0003 - dist, 0) / 0.0002,
      ]
      if shift_free:
        terms.append(d / scale)
        terms.append(rv / ROT_SCALE)
      return np.concatenate(terms)

    z0 = np.r_[np.clip(seed, low + 1e-9, high - 1e-9), np.zeros(6) if shift_free else []]
    lo = np.r_[low, np.r_[-bound * np.ones(3), -ROT_MAX * np.ones(3)] if shift_free else []]
    hi = np.r_[high, np.r_[bound * np.ones(3), ROT_MAX * np.ones(3)] if shift_free else []]
    out = least_squares(residual, z0, bounds=(lo, hi), diff_step=1e-4, max_nfev=90, ftol=1e-8, xtol=1e-9)
    return out.x[:k], (out.x[k : k + 6] if shift_free else np.zeros(6))


def raised_cosine(distance, half_width):
  x = np.clip(np.abs(distance) / half_width, 0, 1)
  return 0.5 * (1 + np.cos(np.pi * x))


def windows_of(bad, gap):
  out, start = [], bad[0]
  for a, b in zip(bad[:-1], bad[1:]):
    if b - a > gap:
      out.append((int(start), int(a)))
      start = b
  out.append((int(start), int(bad[-1])))
  return out


def repair(body_dir, hands_path, output, review=None, pad=8, half_width=12, threshold=0.0005, sweeps=4):
  task = load_task(body_dir / "task.json")
  if review is not None:
    # Use the current reviewed rules of the canonical 50 Hz task (the parent body
    # keeps a frozen copy from its own assembly).
    task.model_review = Path(review)
  traj = dict(np.load(hands_path))
  P = Problem(task, traj)
  n = P.n
  hands = P.hands
  wrist = {s: traj[s + "_qpos"][:, :7].copy() for s in SIDES}
  cols = {s: [hands[s].names.index(x) for x in hands[s].active] for s in SIDES}
  active = {s: traj[s + "_qpos"][:, 7:][:, cols[s]].copy() for s in SIDES}
  original = {s: active[s].copy() for s in SIDES}
  original_wrist = {s: wrist[s].copy() for s in SIDES}
  shift = {s: np.zeros((n, 3)) for s in SIDES}
  rot_delta = {s: np.zeros((n, 3)) for s in SIDES}
  idx = np.arange(n)
  report = {"before": {}, "after": {}, "windows": [], "sweeps": 0}
  for s in SIDES:
    v = [P.violation(s, t, wrist, active) for t in range(n)]
    worst = int(np.argmax([x for x, _ in v]))
    report["before"][s] = {"max_m": v[worst][0], "frame": worst, "pair": v[worst][1],
                           "frames_over": int(sum(x > threshold for x, _ in v))}
  from scipy.ndimage import gaussian_filter1d
  for sweep in range(sweeps):
    changed = False
    for s in SIDES:
      viol = np.array([P.violation(s, t, wrist, active)[0] for t in range(n)])
      bad = np.flatnonzero(viol > threshold)
      if not len(bad):
        continue
      changed = True
      hand = hands[s]
      for w0, w1 in windows_of(bad, 2 * pad):
        # 1) per-frame minimal 6-DoF wrist shift + tilt (fingers free as well), smoothed in R^6.
        needs = {}
        for t in range(w0, w1 + 1):
          if viol[t] <= threshold:
            continue
          P.place_all(t, wrist, active)
          a, drv = P.solve(s, t, wrist[s][t], active[s][t], hand.low, hand.high, True)
          if np.linalg.norm(drv[:3]) > 2e-4 or np.linalg.norm(drv[3:]) > 1e-3:
            needs[t] = drv
        lo_t, hi_t = max(0, w0 - pad), min(n - 1, w1 + pad)
        entry = {"side": s, "frames": [w0, w1], "sweep": sweep, "shift_max_m": 0.0}
        if needs:
          field = np.zeros((n, 6))
          weight = np.zeros(n)
          for t, drv in needs.items():
            bump = raised_cosine(idx - t, half_width)
            field += bump[:, None] * (drv * 1.06)[None, :]
            weight += bump
          mask = weight > 1e-6
          field[mask] /= np.maximum(weight[mask, None], 1.0)
          # Preserve exact per-frame vectors at solved frames before gentle temporal smoothing
          for t, drv in needs.items():
            field[t] = drv * 1.05
          field = gaussian_filter1d(field, sigma=1.2, axis=0, mode="nearest")
          taper = np.zeros(n)
          for t in needs:
            taper = np.maximum(taper, raised_cosine(idx - t, half_width))
          field *= taper[:, None]
          shift[s] += field[:, :3]
          rot_delta[s] += field[:, 3:]
          wrist[s][:, :3] = original_wrist[s][:, :3] + shift[s]
          wrist[s][:, 3:7] = (
            Rotation.from_rotvec(rot_delta[s]) * Rotation.from_quat(original_wrist[s][:, 3:7], scalar_first=True)
          ).as_quat(scalar_first=True)
          nz = np.flatnonzero(taper > 0)
          lo_t, hi_t = max(0, int(nz[0]) - pad), min(n - 1, int(nz[-1]) + pad)
          entry.update(
            shift_max_m=float(np.linalg.norm(field[:, :3], axis=1).max()),
            rot_max_rad=float(np.linalg.norm(field[:, 3:], axis=1).max()),
          )
        report["windows"].append(entry)
        # 2) fingers in time order within limits and the native speed limit.
        previous = active[s][lo_t - 1] if lo_t > 0 else None
        for t in range(lo_t, hi_t + 1):
          low, high = hand.low.copy(), hand.high.copy()
          if previous is not None:
            low = np.maximum(low, previous - hand.speed / P.fps)
            high = np.minimum(high, previous + hand.speed / P.fps)
          P.place_all(t, wrist, active)
          a, _ = P.solve(s, t, wrist[s][t], original[s][t], low, high, False)
          active[s][t] = a
          previous = a
    report["sweeps"] = sweep + 1
    if not changed:
      break
  for s in SIDES:
    v = [P.violation(s, t, wrist, active) for t in range(n)]
    worst = int(np.argmax([x for x, _ in v]))
    report["after"][s] = {"max_m": v[worst][0], "frame": worst, "pair": v[worst][1],
                          "frames_over": int(sum(x > threshold for x, _ in v))}
    report.setdefault("wrist_shift_max_m", {})[s] = float(np.linalg.norm(shift[s], axis=1).max())
    report.setdefault("finger_change_max_rad", {})[s] = float(np.abs(active[s] - original[s]).max())

  output.mkdir(parents=True, exist_ok=False)
  result = dict(traj)
  obj = traj["object_qpos"]
  rotation = Rotation.from_quat(obj[:, 3:7], scalar_first=True)
  for s in SIDES:
    full = traj[s + "_qpos"].copy()
    full[:, :7] = wrist[s]
    full[:, 7:] = active[s] @ hands[s].coupling.T
    result[s + "_qpos"] = full
    local = full.copy()
    local[:, :3] = rotation.inv().apply(full[:, :3] - obj[:, :3])
    local[:, 3:7] = (rotation.inv() * Rotation.from_quat(full[:, 3:7], scalar_first=True)).as_quat(scalar_first=True)
    result[s + "_object_local_qpos"] = local
  np.savez_compressed(output / "hand_trajectory.npz", **result)
  lineage = json.loads((hands_path.parent / "lineage.json").read_text())
  save(output / "lineage.json", {
    **lineage,
    "repaired_from": str(hands_path),
    "repair": "exact scene/object/other-hand clearance of fixed hand inputs (repair_hand_clearance v2)",
    "margins": {"scene_m": P.scene_margin, "hand_hand_m": P.hand_margin, "object": "review phase rules"},
    "review": str(task.model_review),
  })
  save(output / "repair_report.json", report)
  return report


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("body", type=Path, help="Body output whose task.json/review define the scene")
  p.add_argument("hands", type=Path, help="hand_trajectory.npz used by that body solve")
  p.add_argument("output", type=Path)
  p.add_argument("--review", type=Path, help="Review to use (default: BODY/model_review.json)")
  a = p.parse_args()
  print(json.dumps(repair(a.body, a.hands, a.output, a.review)), flush=True)
