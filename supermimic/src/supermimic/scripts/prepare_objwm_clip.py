"""Convert an accepted Stage A 50 Hz A3 reference into a universal SuperMimic-ObjWM clip.

Writes ``<out>/motion_objwm.npz`` (mjlab MotionLoader fields + object track +
contact phase) and ``<out>/clip.json`` (scene/object/material description used by
``supermimic.tasks.a3.env_cfg``).

100% general across rigid objects & scenes (no object-family special-casing):
- Uses uniform density by default unless ``task["object"]`` explicitly provides
  ``part_mass_fractions``.
- Automatically runs a 0.5 s hands-free MuJoCo static-equilibrium precheck at
  frame 0 (``floor`` + ``environment`` obstacles + free rigid object under
  ``9.81 m/s^2`` gravity): if frame 0 is before first hand contact and the
  upstream monocular rest pose drifts > 8 cm or tilts > 0.25 rad without hands,
  ``start_frame`` automatically advances to ``first_contact_frame + 5``;
  otherwise ``start_frame = 0``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from supermimic.tasks.a3.assets import (
  A3_DERIVED_DIR,
  ObjectAsset,
  a3_actuated_joint_names,
  a3_native_spec,
  environment_spec,
  object_spec,
)
from supermimic.tasks.a3.env_cfg import A3_TRACKED_BODIES, clip_initial_state

DEFAULT_MATERIALS = str(
  Path(__file__).resolve().parents[4] / "configs" / "materials.indoor_v1.json"
)


def sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def robot_joint_order() -> list[str]:
  model = a3_native_spec().compile()
  hinges = [
    j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
  ]
  hinges.sort(key=lambda j: model.jnt_qposadr[j])
  return [model.joint(j).name for j in hinges]


def fk_check(motion: dict, joint_names: list[str], frames: np.ndarray) -> dict:
  """Max world-position error of the tracked bodies, native FK vs Stage A export."""
  model = mujoco.MjModel.from_xml_path(str(A3_DERIVED_DIR / "robot.xml"))
  data = mujoco.MjData(model)
  qadr = [model.joint(n).qposadr[0] for n in joint_names]
  free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
  fadr = model.jnt_qposadr[free[0]]
  body_names = [str(b) for b in motion["body_names"]]
  ids = [body_names.index(b) for b in A3_TRACKED_BODIES]
  bids = [model.body(b).id for b in A3_TRACKED_BODIES]
  worst = 0.0
  for t in frames:
    data.qpos[:] = model.qpos0
    data.qpos[fadr : fadr + 3] = motion["root_pos_w"][t]
    data.qpos[fadr + 3 : fadr + 7] = motion["root_quat_w"][t]
    data.qpos[qadr] = motion["joint_pos"][t]
    mujoco.mj_kinematics(model, data)
    err = np.abs(data.xpos[bids] - motion["body_pos_w"][t][ids]).max()
    worst = max(worst, float(err))
  return {"frames_checked": len(frames), "max_body_pos_error_m": worst}


def auto_detect_stable_start_frame(
  motion: dict,
  asset: ObjectAsset,
  environment: list[dict],
  settle_seconds: float = 0.8,
  max_pos_drift_m: float = 0.008,
  max_rot_drift_rad: float = 0.05,
) -> tuple[int, dict]:
  """Physics-driven precheck: if frame 0 is pre-contact and unstable under gravity,
  advance ``start_frame`` to ``first_contact_frame + 5``; else return ``0``."""
  active = motion["contact_phase"].max(axis=1) > 0
  if not active.any() or bool(active[0]):
    return 0, {"checked": False, "reason": "contact active at frame 0 or never active"}

  first_contact = int(np.argmax(active))
  spec = mujoco.MjSpec()
  spec.option.timestep = 0.002
  spec.option.gravity = [0.0, 0.0, -9.81]
  spec.worldbody.add_geom(
    name="floor",
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=[10.0, 10.0, 0.1],
    friction=[0.8, 0.005, 0.0001],
  )
  spec.attach(object_spec(asset), prefix="obj/", frame=spec.worldbody.add_frame())
  for e in environment:
    f = spec.worldbody.add_frame()
    f.pos = e["position"]
    yaw = float(e.get("yaw", 0.0))
    f.quat = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    spec.attach(environment_spec(e["xml"], e["name"]), prefix=e["name"] + "/", frame=f)

  model = spec.compile()
  data = mujoco.MjData(model)
  p0 = np.asarray(motion["object_pos_w"][0], dtype=float)
  q0 = np.asarray(motion["object_quat_w"][0], dtype=float)  # wxyz
  bid = model.body("obj/" + asset.body).id
  if asset.free_joint:
    adr = model.joint("obj/" + asset.free_joint).qposadr[0]
    data.qpos[adr : adr + 7] = np.r_[p0, q0]
  elif asset.articulated_joint_names and "object_joint_pos" in motion:
    for j_i, jn in enumerate(asset.articulated_joint_names):
      jadr = model.joint("obj/" + jn).qposadr[0]
      data.qpos[jadr] = float(motion["object_joint_pos"][0, j_i])
  mujoco.mj_forward(model, data)
  steps = max(1, int(round(settle_seconds / 0.002)))
  for _ in range(steps):
    mujoco.mj_step(model, data)

  p1 = np.asarray(data.xpos[bid], dtype=float)
  q1 = np.asarray(data.xquat[bid], dtype=float)
  pos_drift = float(np.linalg.norm(p1 - p0))
  r0 = Rotation.from_quat([q0[1], q0[2], q0[3], q0[0]]).as_matrix()
  r1 = Rotation.from_quat([q1[1], q1[2], q1[3], q1[0]]).as_matrix()
  rot_drift = float(Rotation.from_matrix(r1 @ r0.T).magnitude())
  stable = (pos_drift <= max_pos_drift_m) and (rot_drift <= max_rot_drift_rad)
  start = 0 if stable else min(first_contact + 5, len(active) - 1)
  return start, {
    "checked": True,
    "stable_at_frame0": stable,
    "pos_drift_m_after_0p5s": round(pos_drift, 5),
    "rot_drift_rad_after_0p5s": round(rot_drift, 5),
    "first_contact_frame": first_contact,
    "selected_start_frame": start,
  }


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--episode", required=True)
  p.add_argument("--family", default="generic", help="Optional descriptive tag (no special-casing)")
  p.add_argument("--stage-a", required=True, type=Path)
  p.add_argument("--task", required=True, type=Path)
  p.add_argument("--out", required=True, type=Path)
  p.add_argument("--materials", default=DEFAULT_MATERIALS)
  p.add_argument("--reference", type=Path, help="Accepted reference dir (default STAGE_A/reference_50hz)")
  p.add_argument("--start-frame", type=int, default=None, help="Explicit start_frame override; default: physics auto-detect")
  p.add_argument("--mass-kg", type=float, default=None, help="Optional visual-prior object mass override [kg]")
  p.add_argument("--object-friction", type=float, nargs=3, default=None, help="Optional [sliding, torsional, rolling] friction override")
  p.add_argument("--part-mass-fractions", type=float, nargs="*", default=None, help="Optional mass share per CoACD part")
  p.add_argument("--soft-parts", type=int, nargs="*", default=None, help="Optional compliant part indices")
  a = p.parse_args()

  ref_dir = a.reference or a.stage_a / "reference_50hz"
  src = dict(np.load(ref_dir / "motion_50hz.npz"))
  validation = json.loads((ref_dir / "validation.json").read_text())
  task = json.loads(a.task.read_text())

  joint_names = robot_joint_order()
  physical = [str(n) for n in src["physical_joint_names"]]
  if sorted(physical) != sorted(joint_names):
    raise ValueError("Stage A physical joints differ from the native robot joints")
  cols = [physical.index(n) for n in joint_names]
  bodies = [str(n) for n in src["body_names"]]
  root = bodies.index("pelvis")
  fps = float(np.asarray(src["fps"]).reshape(-1)[0])

  motion = {
    "fps": np.array(fps),
    "joint_names": np.array(joint_names),
    "joint_pos": src["physical_joint_pos"][:, cols].astype(np.float32),
    "joint_vel": src["physical_joint_vel"][:, cols].astype(np.float32),
    "root_pos_w": src["body_pos_w"][:, root].astype(np.float32),
    "root_quat_w": src["body_quat_w"][:, root].astype(np.float32),
    "root_lin_vel_w": src["body_lin_vel_w"][:, root].astype(np.float32),
    "root_ang_vel_w": src["body_ang_vel_w"][:, root].astype(np.float32),
    "object_pos_w": src["object_pos_w"].astype(np.float32),
    "object_quat_w": src["object_quat_w"].astype(np.float32),
    "object_lin_vel_w": src["object_lin_vel_w"].astype(np.float32),
    "object_ang_vel_w": src["object_ang_vel_w"].astype(np.float32),
    "contact_phase": np.stack(
      [src["left_active"].astype(np.float32), src["right_active"].astype(np.float32)],
      axis=-1,
    ),
    "body_names": np.array(bodies),
    "body_pos_w": src["body_pos_w"].astype(np.float32),
    "actuated_joint_names": np.array(a3_actuated_joint_names()),
    "source_frame": np.asarray(src["source_frame"]),
    "original_source_frame": np.asarray(src["original_source_frame"]),
  }
  if "preload_offset" in src:
    motion["preload_offset"] = src["preload_offset"][:, cols].astype(np.float32)
  if "stance_phase" in src:
    motion["stance_phase"] = np.asarray(src["stance_phase"], dtype=np.float32)
  if "frame_kind" in src:
    motion["frame_kind"] = np.asarray(src["frame_kind"])
  if "object_joint_names" in src and "object_joint_pos" in src and "object_joint_vel" in src:
    motion["object_joint_names"] = np.asarray(src["object_joint_names"])
    motion["object_joint_pos"] = np.asarray(src["object_joint_pos"], dtype=np.float32)
    motion["object_joint_vel"] = np.asarray(src["object_joint_vel"], dtype=np.float32)
  frames = len(motion["joint_pos"])
  for key, value in motion.items():
    if value.dtype.kind in "fc" and not np.isfinite(value).all():
      raise ValueError(f"Non-finite reference array {key}")
  check = fk_check(motion, joint_names, np.linspace(0, frames - 1, 25).astype(int))
  if check["max_body_pos_error_m"] > 2e-4:
    raise ValueError(f"Joint mapping FK check failed: {check}")

  a.out.mkdir(parents=True, exist_ok=True)
  motion_path = a.out / "motion_objwm.npz"
  np.savez_compressed(motion_path, **motion)

  prov_path = a.task.parent / "input_provenance.json"
  trim = json.loads(prov_path.read_text()).get("trim") if prov_path.is_file() else None
  obj = task["object"]
  mass_kg = float(a.mass_kg) if a.mass_kg is not None else float(obj["mass_kg"])
  obj_friction = (
    tuple(float(x) for x in a.object_friction)
    if a.object_friction is not None
    else tuple(obj.get("friction", [0.9, 0.015, 0.001]))
  )
  fractions = (
    tuple(float(x) for x in a.part_mass_fractions)
    if a.part_mass_fractions is not None
    else tuple(float(x) for x in obj.get("part_mass_fractions", ()))
  )
  soft_parts = (
    tuple(int(x) for x in a.soft_parts)
    if a.soft_parts is not None
    else tuple(int(x) for x in obj.get("soft_parts", ()))
  )
  mass_model = (
    {"model": "explicit part_mass_fractions"}
    if fractions
    else {"model": "uniform density (settotalmass)"}
  )
  env_entries = [
    {
      "name": e["name"],
      "xml": e["xml"],
      "position": e["position"],
      "yaw": e.get("yaw", 0.0),
    }
    for e in task["environment"]
  ]
  asset_obj = ObjectAsset(
    name=obj["name"],
    body=obj["body"],
    free_joint=obj.get("free_joint"),
    visual_mesh=obj["visual_mesh"],
    collision_meshes=tuple(obj["collision_meshes"]),
    mass_kg=mass_kg,
    friction=obj_friction,
    part_mass_fractions=fractions,
    soft_parts=soft_parts,
    xml=obj.get("xml"),
    articulated_joint_names=tuple(obj.get("articulated_joint_names") or ()),
  )
  if a.start_frame is not None:
    start_frame = int(a.start_frame)
    stability_audit = {"checked": False, "override": start_frame}
  else:
    start_frame, stability_audit = auto_detect_stable_start_frame(
      motion, asset_obj, env_entries
    )

  clip = {
    "schema": "supermimic-objwm-a3-clip/v1",
    "episode": a.episode,
    "family": a.family,
    "motion_file": str(motion_path.resolve()),
    "frames": frames,
    "fps": fps,
    "object": {
      "name": obj["name"],
      "body": obj["body"],
      "free_joint": obj.get("free_joint"),
      "visual_mesh": obj["visual_mesh"],
      "collision_meshes": obj["collision_meshes"],
      **({"xml": obj["xml"]} if obj.get("xml") else {}),
      **({"articulated_joint_names": list(obj["articulated_joint_names"])} if obj.get("articulated_joint_names") else {}),
      "mass_kg": mass_kg,
      "friction": list(obj_friction),
      "part_mass_fractions": list(fractions),
      "soft_parts": list(soft_parts),
      "mass_model": mass_model,
    },
    "environment": env_entries,
    "materials": str(Path(a.materials).resolve()),
    "start_frame": start_frame,
    "static_stability_precheck": stability_audit,
    **clip_initial_state(motion, joint_names, start_frame),
    "provenance": {
      "task": str(a.task.resolve()),
      "stage_a_reference": str(ref_dir.resolve()),
      "motion_50hz_sha256": sha256(ref_dir / "motion_50hz.npz"),
      "stage_a_validation": {
        k: validation.get(k)
        for k in (
          "kinematic_scene_passed",
          "mimic_error_max_rad",
          "joint_limit_violation_max_rad",
          "scene_violation_max_m",
          "native_self_penetration_max_m",
          "hand_object_penetration_max_m",
        )
      },
      "fk_check": check,
      "trim": trim,
    },
  }
  (a.out / "clip.json").write_text(json.dumps(clip, indent=2) + "\n")
  print(json.dumps({"clip": str(a.out / "clip.json"), "frames": frames, "start_frame": start_frame, **check}))


if __name__ == "__main__":
  main()
