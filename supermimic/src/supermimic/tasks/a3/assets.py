"""AgiBot A3 Ultra T3.0 + rigid object + scene obstacles as mjlab entities.

Everything here mirrors the accepted human2robot A3 adapter
(``human2robot/tasks/agibot_a3/rl/{robot,materials}.py`` and
``human2robot/scene/builder.py``) so that SuperMimic trains on exactly the physical
model Stage A retargeted to:

* native vendor geometry, masses, joint limits, vendor ``<exclude>`` pairs and the 12
  passive finger mimic ``<equality>`` constraints (the native MJCF is loaded as-is;
  only its actuators/keyframes/sensors are removed so mjlab can add its own),
* effort-bounded position actuators on all 51 native actuated joints
  (``kp = effort / 0.5 rad`` body, ``effort / 0.15 rad`` fingers, critical damping
  from the native free-body inertia — the documented engineering initialisation, not
  vendor gains; no invented armature),
* the free-floating rigid object with its CoACD convex collision parts and a
  ``settotalmass`` inertial model,
* the reviewed indoor contact-material profile (``materials.indoor_v1.json``), and
* an explicit runtime strip of the CPU-only libccd selection bit before the model is
  handed to MuJoCo-Warp (``smoke_gpu.py`` does the same on its in-memory model).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from supermimic.control_profile import apply_pd_damping_floor
from supermimic.tasks.a3.joint_groups import (
  NAMED_CONTROL_PROFILES,
  a3_joint_group,
  body_or_fingers,
  is_finger_joint,
  uniform_body,
)
from supermimic.tasks.a3.joint_groups import (
  NECK_JOINTS as NECK_JOINTS,
)

_DEFAULT_DATA_ROOT = Path(os.environ.get("HMH_DATA_ROOT", str(Path(__file__).resolve().parents[5] / "data")))
A3_DERIVED_DIR = Path(
  os.environ.get("A3_DERIVED_DIR", str(_DEFAULT_DATA_ROOT / "assets/agibot_a3/derived_v1"))
)

# Native hand bodies that carry the 12 hand-object contact slots (palm + 5 distal
# phalanges per hand, left first), identical to the A3 RL adapter's HAND_BODIES.
HAND_CONTACT_BODIES: tuple[str, ...] = tuple(
  body
  for side, prefix in (("left", "L"), ("right", "R"))
  for body in (
    f"{side}_wrist_yaw_link",
    *(f"{prefix}_{f}_dip_link" for f in ("thumb", "index", "middle", "ring", "pinky")),
  )
)
NUM_HAND_CONTACT_SLOTS = len(HAND_CONTACT_BODIES)
PD_MODES = ("default", "damped_tau04", *NAMED_CONTROL_PROFILES)


def is_body_joint(name: str) -> bool:
  return not name.startswith(("L_", "R_", "head_", "ultra_head_"))


# ---------------------------------------------------------------------------
# Robot
# ---------------------------------------------------------------------------


def _inline_meshes(spec: mujoco.MjSpec, xml_path: Path) -> None:
  """Embed mesh bytes so ``MjSpec.attach`` never depends on ``meshdir``."""
  meshdir = Path(spec.meshdir) if spec.meshdir else Path(".")
  if not meshdir.is_absolute():
    meshdir = xml_path.parent / meshdir
  assets = dict(spec.assets) if spec.assets else {}
  for m in spec.meshes:
    if not m.file or m.file in assets:
      continue
    p = Path(m.file)
    if not p.is_absolute():
      p = meshdir / p
    assets[m.file] = p.resolve().read_bytes()
  spec.assets = assets
  spec.meshdir = ""


def a3_native_spec(xml: str | os.PathLike | None = None) -> mujoco.MjSpec:
  """Native A3 MJCF without vendor actuators/keys/sensors, plus torso IMU sensors."""
  path = Path(xml) if xml is not None else A3_DERIVED_DIR / "robot.xml"
  spec = mujoco.MjSpec.from_file(str(path))
  for item in list(spec.actuators) + list(spec.keys) + list(spec.sensors):
    spec.delete(item)
  _inline_meshes(spec, path)
  # Scene options come from MujocoCfg; the vendor's 1 ms / noslip <option> is not
  # propagated by attach() anyway, so reset it to avoid a misleading warning.
  spec.option.timestep = 0.002
  spec.option.noslip_iterations = 0
  spec.option.noslip_tolerance = 1e-6
  # Vendor robot.xml sets `<equality solref="0.005"/>` for its 1 ms option, which is
  # Nyquist-marginal (`timeconst == 1 * dt`) at PHYSICS_DT = 5 ms and lets passive DIP
  # phalanges buckle by 0.4-0.8 rad under grasp contact. Make the 12 four-bar finger
  # mimic equalities 5 ms-safe (`>= 2.4 * dt`) and stiff, with micro-linkage inertia.
  for eq in spec.equalities:
    eq.solref = [0.012, 1.0]
    eq.solimp = [0.97, 0.995, 0.001, 0.5, 2.0]
  for name, sensor_type in (
    ("imu_lin_vel", mujoco.mjtSensor.mjSENS_VELOCIMETER),
    ("imu_ang_vel", mujoco.mjtSensor.mjSENS_GYRO),
  ):
    spec.add_sensor(
      name=name,
      type=sensor_type,
      objtype=mujoco.mjtObj.mjOBJ_SITE,
      objname="imu_in_torso",
    )
  return spec


@lru_cache
def a3_manifest(derived_dir: str | None = None) -> dict:
  root = Path(derived_dir) if derived_dir else A3_DERIVED_DIR
  return json.loads((root / "manifest.json").read_text())


def sole_center_offsets() -> np.ndarray:
  """Left and right sole centers in their ankle-roll link frames."""
  feet = a3_manifest()["feet"]
  offsets = []
  for side in ("left", "right"):
    foot = feet[side]
    xy = np.mean(foot["support_points"], axis=0)[:2]
    offsets.append((*xy, -foot["ankle_height"]))
  return np.array(offsets)


PHYSICS_DT = 0.005
"""MuJoCo-Warp physics timestep of the ObjWM env (decimation 4 -> 50 Hz control)."""
PD_STABILITY = 0.8
"""Target explicit-PD margin ``sqrt(kp / (I_eff + armature)) * dt``."""


@lru_cache
def a3_controller_parameters(
  xml: str | None = None, dt: float = PHYSICS_DT, stability: float = PD_STABILITY,
  pd_mode: str = "default",
) -> dict[str, dict[str, float]]:
  """Per-actuated-joint ``{stiffness, damping, effort_limit, armature}`` (native order).

  Stiffness is the engineering initialisation of ``tasks.agibot_a3.rl.robot``
  (torque saturates at 0.5 rad body error / 0.15 rad finger error).

  The vendor MJCF has no rotor inertia, so with these gains the finger position
  loops have ``sqrt(kp / I_eff) * dt ~ 6.5`` at the 5 ms step — beyond the explicit
  stability limit (2): the fingers chatter at their effort limits and drag the soft
  passive mimic linkage by 0.1-3 rad (measured; CPU MuJoCo and MuJoCo-Warp agree).
  Each actuated joint therefore gets the reflected rotor inertia (armature) needed
  for ``sqrt(kp / (I_eff + armature)) * dt <= stability``:
  ``armature = max(0, kp * dt^2 / stability^2 - I_eff)``. For the fingers this is
  2e-4..9e-4 kg m^2 (geared micro-motors reflect 1e-4..1e-3 kg m^2); most body
  joints need none and the ankles ~2-5e-3 kg m^2 (G1 ankles: ~7e-3). Damping is
  critical for the *total* inertia. An engineering assumption, not vendor data.
  """
  if pd_mode not in PD_MODES:
    raise ValueError(f"Unknown pd_mode={pd_mode!r}, expected one of {PD_MODES}")
  path = Path(xml) if xml else A3_DERIVED_DIR / "robot.xml"
  model = mujoco.MjModel.from_xml_path(str(path))
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  mass = np.zeros((model.nv, model.nv))
  try:  # MuJoCo >= 4: mj_fullM(m, d, dst)
    mujoco.mj_fullM(model, data, mass)
  except TypeError:  # MuJoCo 3.x: mj_fullM(m, dst, qM)
    mujoco.mj_fullM(model, mass, data.qM)
  inertia = 1.0 / np.diag(np.linalg.inv(mass))
  limits = a3_manifest()["joint_limits"]
  result: dict[str, dict[str, float]] = {}
  for actuator in range(model.nu):
    joint = int(model.actuator_trnid[actuator, 0])
    name = model.joint(joint).name
    effort = float(limits[name]["effort"])
    kp = effort / (0.15 if is_finger_joint(name) else 0.5)
    i_eff = float(inertia[model.jnt_dofadr[joint]])
    armature = max(0.0, kp * dt**2 / stability**2 - i_eff)
    kd = 2.0 * float(np.sqrt(kp * (i_eff + armature)))
    result[name] = {
      "stiffness": kp,
      "damping": kd,
      "effort_limit": effort,
      "armature": armature,
    }
  if pd_mode == "default":
    return result
  if pd_mode in NAMED_CONTROL_PROFILES:
    return apply_pd_damping_floor(result, a3_joint_group, NAMED_CONTROL_PROFILES[pd_mode])
  return apply_pd_damping_floor(result, body_or_fingers, uniform_body(1.0))


def a3_actuated_joint_names() -> tuple[str, ...]:
  return tuple(a3_controller_parameters().keys())


# ---------------------------------------------------------------------------
# Object and scene obstacles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ObjectAsset:
  name: str
  body: str
  free_joint: str | None
  visual_mesh: str
  collision_meshes: tuple[str, ...]
  mass_kg: float
  friction: tuple[float, float, float] = (0.9, 0.015, 0.001)
  part_mass_fractions: tuple[float, ...] = ()
  """Optional mass share per collision part (sums to 1). Empty = uniform density,
  exactly the ``settotalmass`` model of ``human2robot.scene.builder.object_spec``."""
  soft_parts: tuple[int, ...] = ()
  """Collision parts with compliant (sponge-like) contact, see SPONGE_SOLREF/SOLIMP."""
  xml: str | None = None
  """Optional self-contained MJCF for articulated/hinged objects."""
  articulated_joint_names: tuple[str, ...] = ()
  """Passive articulated object joint names when ``xml`` defines joints."""


# Compliant sponge-head contact: 30 ms time constant and impedance rising from 0.5 at
# contact to 0.9 at 2 cm compression, so a slightly tilted sponge head settles onto
# its face instead of balancing on a rigid edge.
SPONGE_SOLREF = (0.03, 1.0)
SPONGE_SOLIMP = (0.5, 0.9, 0.02, 0.5, 2.0)


def _hull_volume(path: str) -> float:
  spec = mujoco.MjSpec()
  spec.assets = {path: Path(path).read_bytes()}
  spec.add_mesh(name="m", file=path, maxhullvert=64)
  body = spec.worldbody.add_body(name="b")
  body.add_freejoint()
  body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m", density=1.0)
  return float(spec.compile().body_mass[1])


def object_spec(asset: ObjectAsset) -> mujoco.MjSpec:
  """Free rigid body or self-contained articulated object XML.

  Uniform density + ``settotalmass`` by default (same construction as
  ``human2robot.scene.builder.object_spec``; condim 4 so the palm/finger pads can
  resist torsion). With ``part_mass_fractions`` each convex part gets the density
  that gives it its share of ``mass_kg`` (e.g. a head-heavy sponge mop). When
  ``asset.xml`` is provided, loads the articulated MJCF directly, embeds meshes,
  applies ``asset.friction``, and verifies total mass.
  """
  if asset.xml:
    xml_path = Path(asset.xml).resolve()
    spec = mujoco.MjSpec.from_file(str(xml_path))
    for item in list(spec.keys) + list(spec.sensors):
      spec.delete(item)
    if len(spec.actuators):
      raise ValueError("Articulated object XML actuators are unsupported; passive joints only")
    _inline_meshes(spec, xml_path)
    for g in spec.geoms:
      if g.contype != 0 or g.conaffinity != 0:
        g.condim = 4
        g.friction = asset.friction
    model = spec.compile()
    if not np.isclose(model.body_mass.sum(), asset.mass_kg, rtol=1e-4):
      raise ValueError(f"Articulated object mass {model.body_mass.sum()} != {asset.mass_kg}")
    return spec

  spec = mujoco.MjSpec()
  paths = [Path(asset.visual_mesh), *(Path(p) for p in asset.collision_meshes)]
  spec.assets = {str(p): p.read_bytes() for p in paths}
  spec.add_mesh(
    name=f"{asset.name}_visual_mesh", file=str(asset.visual_mesh), maxhullvert=128
  )
  body = spec.worldbody.add_body(name=asset.body)
  body.add_freejoint(name=asset.free_joint)
  body.add_geom(
    name=f"{asset.name}_visual",
    type=mujoco.mjtGeom.mjGEOM_MESH,
    meshname=f"{asset.name}_visual_mesh",
    density=0,
    contype=0,
    conaffinity=0,
    group=2,
    rgba=(0.83, 0.62, 0.36, 1) if asset.name == "box" else (0.25, 0.55, 0.85, 1),
  )
  fractions = asset.part_mass_fractions
  if fractions and len(fractions) != len(asset.collision_meshes):
    raise ValueError("part_mass_fractions needs one entry per collision mesh")
  for i, path in enumerate(asset.collision_meshes):
    hull = f"{asset.name}_hull_{i:03d}"
    spec.add_mesh(name=hull, file=str(path), maxhullvert=64)
    density = 1.0
    if fractions:
      density = fractions[i] * asset.mass_kg / _hull_volume(str(path))
    soft = i in asset.soft_parts
    body.add_geom(
      name=f"{asset.name}_collision_{i:03d}",
      type=mujoco.mjtGeom.mjGEOM_MESH,
      meshname=hull,
      density=density,
      **({"solref": SPONGE_SOLREF, "solimp": SPONGE_SOLIMP} if soft else {}),
      contype=1,
      conaffinity=3,
      condim=4,
      friction=asset.friction,
      group=3,
      rgba=(0.7, 0.75, 0.8, 0),
    )
  if not fractions:
    spec.compiler.settotalmass = asset.mass_kg
  model = spec.compile()
  if not np.isclose(model.body_mass[1], asset.mass_kg, rtol=1e-4):
    raise ValueError(f"Object mass {model.body_mass[1]} != {asset.mass_kg}")
  body.explicitinertial = True
  body.mass = float(model.body_mass[1])
  body.inertia = model.body_inertia[1]
  body.ipos = model.body_ipos[1]
  body.iquat = model.body_iquat[1]
  spec.compiler.settotalmass = -1
  return spec


def extract_hinge_kinematics_tensors(
  model: mujoco.MjModel,
  object_name: str,
  body_name: str,
  joint_name: str,
  device: str | object = "cpu",
) -> dict:
  """Extract exact 1-DOF hinge kinematics tensors from a compiled MuJoCo model."""
  import torch

  full_body = f"{object_name}/{body_name}"
  full_joint = f"{object_name}/{joint_name}"
  try:
    bid = model.body(full_body).id
  except KeyError:
    bid = model.body(body_name).id
  try:
    jid = model.joint(full_joint).id
  except KeyError:
    jid = model.joint(joint_name).id
  if int(model.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_HINGE):
    raise ValueError(f"Joint {full_joint!r} is not mjJNT_HINGE")

  data = mujoco.MjData(model)
  data.qpos[:] = model.qpos0
  data.qpos[int(model.jnt_qposadr[jid])] = 0.0
  mujoco.mj_forward(model, data)
  axis = np.asarray(data.xaxis[jid], dtype=np.float64)
  axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
  q0 = np.asarray(data.xquat[bid], dtype=np.float64)
  if q0[0] < 0.0:
    q0 = -q0
  q0 = q0 / max(float(np.linalg.norm(q0)), 1e-12)
  if bool(model.jnt_limited[jid]):
    q_min, q_max = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
  else:
    q_min, q_max = -float(np.pi), float(np.pi)
  return {
    "anchor_w": torch.tensor(data.xanchor[jid], dtype=torch.float32, device=device),
    "axis_w": torch.tensor(axis, dtype=torch.float32, device=device),
    "p0_w": torch.tensor(data.xpos[bid], dtype=torch.float32, device=device),
    "q0_wxyz": torch.tensor(q0, dtype=torch.float32, device=device),
    "q_min": torch.tensor(q_min, dtype=torch.float32, device=device),
    "q_max": torch.tensor(q_max, dtype=torch.float32, device=device),
  }


def hinge_fk_torch(
  theta,
  omega,
  anchor_w,
  axis_w,
  p0_w,
  q0_wxyz,
):
  """Differentiable vectorized 1-DOF hinge FK returning ``(pos_w, quat_wxyz, lin_vel_w, ang_vel_w)``."""
  import torch
  from mjlab.utils.lab_api.math import quat_apply, quat_mul

  lead = theta.shape[:-1]
  ones = (1,) * len(lead)
  anchor_b = anchor_w.view(*ones, 3)
  axis_b = axis_w.view(*ones, 3)
  p0_b = p0_w.view(*ones, 3)
  q0_b = q0_wxyz.view(*ones, 4)

  half = 0.5 * theta
  q_rot = torch.cat([torch.cos(half), torch.sin(half) * axis_b], dim=-1)
  r0 = (p0_b - anchor_b).expand(*lead, 3)
  pos_w = anchor_b + quat_apply(q_rot, r0)
  quat_w = quat_mul(q_rot, q0_b.expand(*lead, 4))
  quat_w = quat_w / torch.linalg.norm(quat_w, dim=-1, keepdim=True).clamp(min=1e-8)
  ang_vel_w = omega * axis_b
  lin_vel_w = torch.cross(ang_vel_w, pos_w - anchor_b, dim=-1)
  return pos_w, quat_w, lin_vel_w, ang_vel_w


def hinge_angle_from_quat_torch(obj_quat, q0_wxyz, axis_w, q_min=None, q_max=None):
  """Recover continuous 1-DOF hinge angle ``theta`` (..., 1) from world leaf quaternion."""
  import torch
  from mjlab.utils.lab_api.math import quat_conjugate, quat_mul

  lead = obj_quat.shape[:-1]
  ones = (1,) * len(lead)
  axis_b = axis_w.view(*ones, 3)
  q0_b = q0_wxyz.view(*ones, 4).expand(*lead, 4)
  q_rel = quat_mul(obj_quat, quat_conjugate(q0_b))
  sin_h = (q_rel[..., 1:4] * axis_b).sum(dim=-1, keepdim=True)
  cos_h = q_rel[..., 0:1]
  theta = 2.0 * torch.atan2(sin_h, cos_h)
  if q_min is not None and q_max is not None:
    mid = 0.5 * (q_min + q_max)
    theta = mid + torch.atan2(torch.sin(theta - mid), torch.cos(theta - mid))
  return theta


def environment_spec(xml: str, name: str) -> mujoco.MjSpec:
  """Rigid obstacle (cabinet/door/wall) from the packaged task XML.

  The root body stays at the XML origin; mjlab positions fixed-base entities from
  ``EntityCfg.init_state`` (it wraps them in a mocap body).
  """
  spec = mujoco.MjSpec.from_file(xml)
  if len(spec.joints) or len(spec.actuators):
    raise ValueError(f"Environment XML {xml} must be rigid")
  bodies = list(spec.worldbody.bodies)
  if len(bodies) != 1:
    raise ValueError(f"Environment XML {xml} needs exactly one root body")
  bodies[0].name = name
  return spec


# ---------------------------------------------------------------------------
# Contact materials (reviewed indoor profile) and Warp compatibility
# ---------------------------------------------------------------------------


FRICTION_GROUPS: tuple[str, ...] = (
  "foot_ground",
  "hand_object",
  "hard_shell_external",
  "object_support",
)


@dataclass(frozen=True)
class Materials:
  foot_ground: float
  hand_object: float
  hard_shell_external: float
  object_support: float
  hand_pad_solref: tuple[float, float] | None = None
  hand_pad_solimp: tuple[float, float, float, float, float] | None = None
  object_support_solref: tuple[float, float] | None = None
  object_support_solimp: tuple[float, float, float, float, float] | None = None


def load_materials(path: str | os.PathLike) -> Materials:
  data = json.loads(Path(path).read_text())
  if data["schema_version"] != "a3-contact-materials/v1":
    raise ValueError("Unsupported contact material profile")
  solref_raw = data.get("hand_pad_solref")
  solimp_raw = data.get("hand_pad_solimp")
  solref = tuple(float(x) for x in solref_raw) if solref_raw is not None else None
  solimp = tuple(float(x) for x in solimp_raw) if solimp_raw is not None else None
  if solref is not None and len(solref) != 2:
    raise ValueError("hand_pad_solref must have length 2")
  if solimp is not None and len(solimp) != 5:
    raise ValueError("hand_pad_solimp must have length 5")
  obj_solref_raw = data.get("object_support_solref")
  obj_solimp_raw = data.get("object_support_solimp")
  obj_solref = tuple(float(x) for x in obj_solref_raw) if obj_solref_raw is not None else None
  obj_solimp = tuple(float(x) for x in obj_solimp_raw) if obj_solimp_raw is not None else None
  if obj_solref is not None and len(obj_solref) != 2:
    raise ValueError("object_support_solref must have length 2")
  if obj_solimp is not None and len(obj_solimp) != 5:
    raise ValueError("object_support_solimp must have length 5")
  values = Materials(
    **data["sliding_friction"],
    hand_pad_solref=solref,
    hand_pad_solimp=solimp,
    object_support_solref=obj_solref,
    object_support_solimp=obj_solimp,
  )
  frictions = {k: getattr(values, k) for k in FRICTION_GROUPS}
  if not all(np.isfinite(v) and v > 0 for v in frictions.values()):
    raise ValueError("Sliding coefficients must be positive and finite")
  return values


def material_group(name: str, object_name: str, environment_names: tuple[str, ...]):
  if name.startswith("robot/"):
    local = name.removeprefix("robot/")
    if re.fullmatch(r"(left|right)_foot[0-9]+_collision", local):
      return "foot_ground"
    if local.startswith(("L_", "R_", "left_wrist_yaw_link_", "right_wrist_yaw_link_")):
      return "hand_object"
    return "hard_shell_external"
  if name == "terrain" or name.startswith("terrain/"):
    return "object_support"
  if name.startswith(tuple(n + "/" for n in (object_name, *environment_names))):
    return "object_support"
  raise ValueError(f"Unclassified physical geometry: {name!r}")


def apply_materials(
  spec: mujoco.MjSpec,
  materials: Materials,
  object_name: str,
  environment_names: tuple[str, ...],
) -> dict:
  """Port of ``tasks.agibot_a3.rl.materials.apply_materials`` for the mjlab scene.

  Only sliding friction changes. Explicit robot-shell / support pairs keep MuJoCo's
  max-friction rule from replacing the shell value; everything else (condim,
  solref/solimp mixing, masks, vendor exclusions) is untouched.
  """
  if list(spec.pairs):
    raise ValueError("Existing explicit contact pairs need a reviewed material mapping")
  has_obj_contact = (
    materials.object_support_solref is not None
    or materials.object_support_solimp is not None
  )
  obj_prefix = object_name + "/"
  groups: dict[str, list] = {key: [] for key in FRICTION_GROUPS}
  for geom in spec.geoms:
    if not (geom.contype or geom.conaffinity):
      continue
    key = material_group(geom.name, object_name, environment_names)
    geom.friction[0] = getattr(materials, key)
    if key == "hand_object":
      if materials.hand_pad_solref is not None:
        geom.condim = max(int(geom.condim), 4)
        geom.solref = list(materials.hand_pad_solref)
      if materials.hand_pad_solimp is not None:
        geom.solimp = list(materials.hand_pad_solimp)
      if has_obj_contact:
        # Silicone hand pads strictly override object support restitution/compliance so grasps
        # stay critically damped while preserving torsional/rolling grip friction.
        geom.priority = max(int(geom.priority), 2)
        geom.friction[1] = max(float(geom.friction[1]), 0.02)
        geom.friction[2] = max(float(geom.friction[2]), 0.002)
    elif has_obj_contact and geom.name.startswith(obj_prefix):
      # Priority 1 lets object <-> floor/furniture contacts use identified object restitution &
      # compliance without affecting foot-ground (priority 0) or hand-object (priority 2).
      geom.priority = max(int(geom.priority), 1)
      if materials.object_support_solref is not None:
        geom.solref = list(materials.object_support_solref)
      if materials.object_support_solimp is not None:
        geom.solimp = list(materials.object_support_solimp)
    groups[key].append(geom)
  missing = [k for k, v in groups.items() if not v]
  if missing:
    raise ValueError(f"Material profile failed to match contact groups {missing}")
  pairs = 0
  if materials.hard_shell_external < materials.object_support:
    for shell in groups["hard_shell_external"]:
      for other in groups["object_support"]:
        if not ((shell.contype & other.conaffinity) or (other.contype & shell.conaffinity)):
          continue
        a, b = float(shell.solmix), float(other.solmix)
        mix = a / (a + b) if a + b > 1e-15 else 0.5
        solref = (
          mix * np.asarray(shell.solref) + (1 - mix) * np.asarray(other.solref)
          if shell.solref[0] > 0 and other.solref[0] > 0
          else np.minimum(shell.solref, other.solref)
        )
        friction = np.maximum(shell.friction, other.friction)
        friction[0] = materials.hard_shell_external
        spec.add_pair(
          name=f"material_shell_{pairs}",
          geomname1=shell.name,
          geomname2=other.name,
          condim=max(shell.condim, other.condim),
          friction=friction[[0, 0, 1, 2, 2]],
          solref=solref,
          solreffriction=[0, 0],
          solimp=mix * np.asarray(shell.solimp) + (1 - mix) * np.asarray(other.solimp),
          margin=max(shell.margin, other.margin),
          gap=max(shell.gap, other.gap),
        )
        pairs += 1
  return {
    "sliding_friction": {k: getattr(materials, k) for k in FRICTION_GROUPS},
    "hand_pad_solref": materials.hand_pad_solref,
    "hand_pad_solimp": materials.hand_pad_solimp,
    "object_support_solref": materials.object_support_solref,
    "object_support_solimp": materials.object_support_solimp,
    "physical_geom_counts": {k: len(v) for k, v in groups.items()},
    "shell_contact_pairs": pairs,
  }


LIBCCD_STRIP_RECORD: dict = {}


def strip_libccd_flag(spec: mujoco.MjSpec) -> dict:
  """Warp cannot select CPU libccd: clear ``mjDSBL_NATIVECCD`` before ``put_model``.

  Runs inside the scene ``spec_fn`` (after all entities are attached, before
  compilation and ``mjwarp.put_model``). The saved/source assets are unchanged.
  """
  bit = int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
  source = int(spec.option.disableflags)
  spec.option.disableflags = source & ~bit
  record = {
    "source_disableflags": source,
    "gpu_disableflags": int(spec.option.disableflags),
    "libccd_bit_was_set": bool(source & bit),
    "collision_backend": "Warp native CCD; CPU libccd selection bit removed explicitly",
  }
  LIBCCD_STRIP_RECORD.clear()
  LIBCCD_STRIP_RECORD.update(record)
  return record


def mop_mass_fractions(asset: ObjectAsset) -> tuple[tuple[float, ...], dict]:
  """Head-heavy mass shares for a sponge mop from its CoACD part geometry.

  Uniform density over the convex parts puts the 1 kg mop's CoM 0.31 m up the handle,
  so the reconstructed free-standing mop (7 deg tilt, 25 cm from the wall) topples in
  physics although it stood in the video. A sponge mop is head-heavy (aluminium tube
  ~25 %, head + squeeze frame ~75 %). Parts are classified geometrically (CoACD
  indices are not semantic): along the object's long axis, the *handle* is the part
  with the longest span and the *head* the widest part at one end; remaining parts
  (squeeze frame) share the rest.
  """
  base = ObjectAsset(**{**asdict(asset), "part_mass_fractions": (), "soft_parts": ()})
  model = object_spec(base).compile()
  parts = []
  for g in range(model.ngeom):
    if not model.geom_contype[g]:
      continue
    mid = model.geom_dataid[g]
    verts = model.mesh_vert[model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.geom_quat[g])
    body = verts @ rot.reshape(3, 3).T + model.geom_pos[g]
    parts.append((body.min(0), body.max(0)))
  lo = np.min([p[0] for p in parts], axis=0)
  hi = np.max([p[1] for p in parts], axis=0)
  axis = int(np.argmax(hi - lo))
  others = [k for k in range(3) if k != axis]
  span = [p[1][axis] - p[0][axis] for p in parts]
  width = [max(p[1][o] - p[0][o] for o in others) for p in parts]
  handle = int(np.argmax(span))
  ends = [k for k, p in enumerate(parts) if k != handle and (
    abs(p[0][axis] - lo[axis]) < 0.02 or abs(p[1][axis] - hi[axis]) < 0.02)]
  head = max(ends or [k for k in range(len(parts)) if k != handle], key=lambda k: width[k])
  rest = [k for k in range(len(parts)) if k not in (handle, head)]
  fractions = [0.0] * len(parts)
  fractions[handle] = 0.25
  if rest:
    fractions[head] = 0.55
    for k in rest:
      fractions[k] = 0.20 / len(rest)
  else:
    fractions[head] = 0.75
  return tuple(fractions), {"handle_part": handle, "head_part": head, "frame_parts": rest,
                            "long_axis": axis, "fractions": fractions}
