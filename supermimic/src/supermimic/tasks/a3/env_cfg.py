"""SuperMimic-ObjWM-A3 environment: A3 Ultra T3.0 + rigid object + scene in mjlab."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking import mdp as tracking_mdp
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

from supermimic.tasks.a3 import mdp as a3_mdp
from supermimic.tasks.a3.assets import (
  HAND_CONTACT_BODIES,
  NECK_JOINTS,
  ObjectAsset,
  a3_controller_parameters,
  a3_native_spec,
  apply_materials,
  environment_spec,
  is_finger_joint,
  load_materials,
  object_spec,
  strip_libccd_flag,
)
from supermimic.tasks.a3.joint_groups import ARCHIVED_HAND_BODIES
from supermimic.tasks.a3.motion import ObjectMotionCommandCfg
from supermimic.tasks.env_cfgs import (
  _sensor_actor_group,
  joint_pos,
  joint_vel,
  motion_anchor_ori_b,
  motion_anchor_pos_b,
  root_ang_vel,
  root_lin_vel,
  root_ori,
  root_pos,
)
from supermimic.utils.object_helpers import (
  ARCHIVED_OBJECT_TERMS,
  CONTACT_CONSISTENCY_WEIGHT,
  OBJECT_REWARD_TERMS,
)
from supermimic.utils.tracking_reward import (
  LEG_RATE_WEIGHT,
  PELVIS_SLIP_WEIGHT,
  SMOOTH_MODES,
  SPARSE5_BODY_NAMES,
  STABILITY_SMOOTH_MODES,
  TRACKING_MODES,
  WEIGHTED_TRACKING_MODES,
)

A3_TRACKED_BODIES: tuple[str, ...] = (
  "pelvis",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "torso_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
)
BODY_RESIDUAL_RAD = 0.25
FINGER_RESIDUAL_RAD = 0.15
HAND_CONTACT_SENSOR = "hand_object_contact"
OBJECT_POS_TERMINATION_M = 0.30
OBJECT_ORI_TERMINATION_RAD = 1.0
OBJECT_MASS_DR = (0.9, 1.1)
SOLVER_ITERATIONS = 50
SOLVER_LS_ITERATIONS = 50


@dataclass(frozen=True)
class A3Clip:
  """One Stage A reference clip (or multi-clip suite) and its physical scene."""

  episode: str
  family: str
  motion_file: str | list[str]
  object: ObjectAsset
  environment: tuple[dict, ...]
  materials: str
  frames: int
  fps: float
  initial_root_pose: tuple[float, ...]
  initial_object_pose: tuple[float, ...]
  initial_joint_pos: dict[str, float]
  start_frame: int = 0
  clip_start_offsets: tuple[int, ...] = ()
  max_clip_frames: int | None = None
  clip_paths: tuple[str, ...] = ()
  initial_object_joint_pos: dict[str, float] = field(default_factory=dict)

  @staticmethod
  def _file_digest(path: str | Path) -> str:
    p = Path(path)
    if not p.is_file():
      return f"missing:{p}"
    with p.open("rb") as fh:
      return hashlib.file_digest(fh, "sha256").hexdigest()

  @classmethod
  def _xml_content_digest(cls, path: str | Path | None) -> str:
    """Content-addressed digest of a MuJoCo XML independent of per-episode asset directory paths."""
    if not path:
      return ""
    p = Path(path)
    if not p.is_file():
      return f"missing:{p}"
    import xml.etree.ElementTree as ET

    root = ET.parse(p).getroot()
    base = p.parent
    for elem in root.iter():
      fpath = elem.get("file")
      if fpath:
        resolved = Path(fpath) if Path(fpath).is_absolute() else (base / fpath)
        elem.set("file", f"sha256:{cls._file_digest(resolved)}")
    return hashlib.sha256(ET.tostring(root, encoding="utf-8")).hexdigest()

  def plant_fingerprint(self) -> str:
    """Content-addressed fingerprint of the physical plant (object mesh/hulls/mass/friction,
    materials, ordered static environment XMLs & poses, and FPS)."""
    obj = self.object
    payload = {
      "fps": round(float(self.fps), 4),
      "object": {
        "name": obj.name,
        "body": obj.body,
        "free_joint": obj.free_joint,
        "mass_kg": round(float(obj.mass_kg), 6),
        "friction": [round(float(x), 6) for x in obj.friction],
        "part_mass_fractions": [round(float(x), 6) for x in obj.part_mass_fractions],
        "soft_parts": [int(x) for x in obj.soft_parts],
        "visual_sha256": self._file_digest(obj.visual_mesh),
        "collision_sha256": [self._file_digest(p) for p in obj.collision_meshes],
        **(
          {
            "xml_sha256": self._xml_content_digest(obj.xml) if obj.xml else None,
            "articulated_joint_names": list(obj.articulated_joint_names),
          }
          if (obj.xml or obj.articulated_joint_names)
          else {}
        ),
      },
      "materials_sha256": self._file_digest(self.materials),
      "environment": [
        {
          "name": e.get("name"),
          "kind": e.get("kind"),
          "position": [round(float(x), 5) for x in e.get("position", (0.0, 0.0, 0.0))],
          "yaw": round(float(e.get("yaw", 0.0)), 6),
          "xml_sha256": self._file_digest(e["xml"]) if e.get("xml") else None,
        }
        for e in self.environment
      ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

  @staticmethod
  def load(path: str | Path) -> A3Clip:
    p = Path(path)
    doc = json.loads(p.read_text())
    if doc.get("schema") == "supermimic-objwm-a3-suite/v1":
      sub_paths = [
        str((p.parent / cp).resolve() if not Path(cp).is_absolute() else Path(cp).resolve())
        for cp in doc["clips"]
      ]
      subs = [A3Clip.load(sp) for sp in sub_paths]
      if not subs:
        raise ValueError(f"{p}: suite has no clips")
      first = subs[0]
      env_names0 = tuple(e["name"] for e in first.environment)
      fp0 = first.plant_fingerprint()
      for s in subs[1:]:
        if s.object.name != first.object.name:
          raise ValueError(f"Suite object mismatch: {s.object.name} != {first.object.name}")
        if tuple(e["name"] for e in s.environment) != env_names0:
          raise ValueError(f"Suite environment mismatch in {s.episode}")
        if s.plant_fingerprint() != fp0:
          raise ValueError(
            f"Suite physical plant mismatch in {s.episode} vs {first.episode} "
            f"({s.plant_fingerprint()[:12]} != {fp0[:12]}): incompatible geometry, mass, materials, or room poses"
          )
      motion_files: list[str] = []
      offsets: list[int] = []
      for s in subs:
        if isinstance(s.motion_file, list):
          motion_files.extend(s.motion_file)
          offsets.extend(s.clip_start_offsets or (s.start_frame,) * len(s.motion_file))
        else:
          motion_files.append(s.motion_file)
          offsets.append(s.start_frame)
      return A3Clip(
        episode=doc.get("suite", first.family + "_suite"),
        family=doc.get("family", first.family),
        motion_file=motion_files,
        object=first.object,
        environment=first.environment,
        materials=first.materials,
        frames=sum(s.frames for s in subs),
        fps=first.fps,
        initial_root_pose=first.initial_root_pose,
        initial_object_pose=first.initial_object_pose,
        initial_joint_pos=first.initial_joint_pos,
        start_frame=first.start_frame,
        clip_start_offsets=tuple(offsets),
        max_clip_frames=max(s.max_clip_frames or s.frames for s in subs),
        clip_paths=tuple(sub_paths),
        initial_object_joint_pos=first.initial_object_joint_pos,
      )
    obj = doc["object"]
    motion = Path(doc["motion_file"])
    if not motion.is_absolute():
      if not motion.is_file():
        motion = p.parent / motion
    elif motion.parent.name == p.parent.name and (p.parent / motion.name).is_file():
      # Frozen clip bundles can be moved together with their sibling motion.
      motion = p.parent / motion.name
    return A3Clip(
      episode=doc["episode"],
      family=doc.get("family", "generic"),
      motion_file=str(motion.resolve()),
      object=ObjectAsset(
        name=obj["name"],
        body=obj["body"],
        free_joint=obj.get("free_joint"),
        visual_mesh=obj["visual_mesh"],
        collision_meshes=tuple(obj["collision_meshes"]),
        mass_kg=float(obj["mass_kg"]),
        friction=tuple(obj["friction"]),
        part_mass_fractions=tuple(obj.get("part_mass_fractions", ())),
        soft_parts=tuple(obj.get("soft_parts", ())),
        xml=obj.get("xml"),
        articulated_joint_names=tuple(obj.get("articulated_joint_names") or ()),
      ),
      environment=tuple(doc["environment"]),
      materials=doc["materials"],
      frames=int(doc["frames"]),
      fps=float(doc["fps"]),
      initial_root_pose=tuple(doc["initial_root_pose"]),
      initial_object_pose=tuple(doc["initial_object_pose"]),
      initial_joint_pos=dict(doc["initial_joint_pos"]),
      start_frame=int(doc.get("start_frame", 0)),
      clip_start_offsets=(int(doc.get("start_frame", 0)),),
      max_clip_frames=int(doc["frames"]),
      clip_paths=(str(p.resolve()),),
      initial_object_joint_pos=dict(doc.get("initial_object_joint_pos") or {}),
    )


def controlled_joint_names() -> tuple[str, ...]:
  """29 body + 20 active finger joints, native actuator order (neck excluded)."""
  return tuple(n for n in a3_controller_parameters() if n not in NECK_JOINTS)


def a3_robot_cfg(clip: A3Clip, soft_limit_factor: float = 0.98, pd_mode: str = "default") -> EntityCfg:
  """Soft limits at 98%: the 0.9 RL default clipped the retargeted reference by up to
  0.28 rad at reset (and broke master/passive consistency of the mimic pairs)."""
  params = a3_controller_parameters(pd_mode=pd_mode)
  pose = clip.initial_root_pose
  return EntityCfg(
    spec_fn=a3_native_spec,
    articulation=EntityArticulationInfoCfg(
      actuators=tuple(
        BuiltinPositionActuatorCfg(target_names_expr=(name,), **values)
        for name, values in params.items()
      ),
      soft_joint_pos_limit_factor=soft_limit_factor,
    ),
    init_state=EntityCfg.InitialStateCfg(
      pos=tuple(pose[:3]),
      rot=tuple(pose[3:7]),
      joint_pos={k: float(v) for k, v in clip.initial_joint_pos.items()},
      joint_vel={".*": 0.0},
    ),
  )


def _scene_spec_fn(spec: mujoco.MjSpec, clip: A3Clip) -> None:
  # Free bodies start at their reference poses: MJWarp sizes contacts at qpos0, so
  # an object resting at the origin inside the floor or robot would distort allocation.
  obj_body_name = f"{clip.object.name}/{clip.object.body}"
  for body in spec.worldbody.bodies:
    if not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in body.joints):
      continue
    if body.name == obj_body_name:
      body.pos = clip.initial_object_pose[:3]
      body.quat = clip.initial_object_pose[3:7]
    elif body.name.startswith("robot/"):
      body.pos = clip.initial_root_pose[:3]
      body.quat = clip.initial_root_pose[3:7]
  apply_materials(
    spec,
    load_materials(clip.materials),
    clip.object.name,
    tuple(e["name"] for e in clip.environment),
  )
  strip_libccd_flag(spec)


def a3_objwm_env_cfg(
  clip: A3Clip, play: bool = False, tracking_mode: str = "dense", smooth_mode: str = "none",
  pd_mode: str = "default", contact_consistency_weight: float = CONTACT_CONSISTENCY_WEIGHT,
  grasp_rel_weight: float = 0.0, grasp_rel_std: float = 0.06, archived_room_pose: bool = False,
) -> ManagerBasedRlEnvCfg:
  if smooth_mode not in SMOOTH_MODES:
    raise ValueError(f"Unknown smooth_mode={smooth_mode!r}; expected one of {SMOOTH_MODES}")
  if tracking_mode not in TRACKING_MODES:
    raise ValueError(f"Unknown tracking_mode={tracking_mode!r}; expected one of {TRACKING_MODES}")
  cfg = make_tracking_env_cfg()
  obj = clip.object
  controlled = controlled_joint_names()

  # --- Scene ---------------------------------------------------------------
  is_articulated_fixed = (getattr(obj, "free_joint", "free") is None) and bool(
    getattr(obj, "articulated_joint_names", ())
  )
  if is_articulated_fixed:
    obj_init_state = EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, 0.0),
      rot=(1.0, 0.0, 0.0, 0.0),
      joint_pos={k: float(v) for k, v in getattr(clip, "initial_object_joint_pos", {}).items()},
      joint_vel={".*": 0.0},
    )
  else:
    obj_init_state = EntityCfg.InitialStateCfg(
      pos=tuple(clip.initial_object_pose[:3]),
      rot=tuple(clip.initial_object_pose[3:7]),
    )
  cfg.scene.entities = {
    "robot": a3_robot_cfg(clip, pd_mode=pd_mode),
    obj.name: EntityCfg(
      spec_fn=partial(object_spec, obj),
      init_state=obj_init_state,
    ),
  }
  for item in clip.environment:
    yaw = float(item.get("yaw", 0.0))
    cfg.scene.entities[item["name"]] = EntityCfg(
      spec_fn=partial(environment_spec, item["xml"], item["name"]),
      init_state=EntityCfg.InitialStateCfg(
        pos=tuple(item["position"]),
        rot=(math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)),
      ),
    )
  cfg.scene.sensors = (
    ContactSensorCfg(
      name=HAND_CONTACT_SENSOR,
      primary=ContactMatch(mode="body", pattern=ARCHIVED_HAND_BODIES if archived_room_pose else HAND_CONTACT_BODIES, entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern=obj.body, entity=obj.name),
      fields=("found",),
      reduce="maxforce",
      num_slots=1,
    ),
  )
  cfg.scene.env_spacing = 0.0  # obstacles are static geometry shared by all worlds
  cfg.scene.extent = 5.0
  cfg.scene.spec_fn = partial(_scene_spec_fn, clip=clip)

  # --- Actions: residual around the reference (49 = 29 body + 20 fingers) --
  cfg.actions = {
    "joint_pos": a3_mdp.ReferenceResidualActionCfg(
      entity_name="robot",
      actuator_names=tuple(f"^{n}$" for n in controlled),
      scale={
        f"^{n}$": FINGER_RESIDUAL_RAD if is_finger_joint(n) else BODY_RESIDUAL_RAD
        for n in controlled
      },
      offset={".*": 0.0},
      use_default_offset=False,
      preserve_order=True,
    )
  }

  # --- Command -----------------------------------------------------------
  base = cfg.commands["motion"]
  cfg.commands["motion"] = ObjectMotionCommandCfg(
    entity_name="robot",
    resampling_time_range=base.resampling_time_range,
    debug_vis=False,
    motion_file=clip.motion_file,
    anchor_body_name="pelvis",
    smooth_mode=smooth_mode,
    grasp_enabled=grasp_rel_weight > 0,
    body_names=A3_TRACKED_BODIES,
    pose_range={},
    velocity_range={},
    joint_position_range=(0.0, 0.0),
    # "adaptive" needs cuDNN conv1d (broken in this torch build); training uses
    # SuperMimic's return sampler ("external"), set by the training script.
    sampling_mode="start" if play else "uniform",
    object_name=obj.name,
    object_body=obj.body,
    goal_joint_names=controlled,
    min_reset_frame=clip.start_frame,
    clip_start_offsets=clip.clip_start_offsets,
  )

  # --- Observations ----------------------------------------------------
  robot = SceneEntityCfg("robot")
  cfg.observations = {
    "actor": _sensor_actor_group(),
    "full_state": ObservationGroupCfg(
      terms={
        "root_pos": ObservationTermCfg(func=root_pos, params={"asset_cfg": robot}),
        "root_ori": ObservationTermCfg(func=root_ori, params={"asset_cfg": robot}),
        "joint_pos": ObservationTermCfg(func=joint_pos, params={"asset_cfg": robot}),
        "root_lin_vel": ObservationTermCfg(func=root_lin_vel, params={"asset_cfg": robot}),
        "root_ang_vel": ObservationTermCfg(func=root_ang_vel, params={"asset_cfg": robot}),
        "joint_vel": ObservationTermCfg(func=joint_vel, params={"asset_cfg": robot}),
        "object_state": ObservationTermCfg(
          func=a3_mdp.object_state, params={"object_name": obj.name, "body_name": obj.body}
        ),
        "hand_contact": ObservationTermCfg(
          func=a3_mdp.hand_object_contact, params={"sensor_name": HAND_CONTACT_SENSOR}
        ),
      },
      concatenate_terms=True,
      enable_corruption=False,
    ),
    "goal": ObservationGroupCfg(
      terms={
        "command": ObservationTermCfg(func=a3_mdp.objwm_goal_content),
        "motion_anchor_pos_b": ObservationTermCfg(func=motion_anchor_pos_b),
        "motion_anchor_ori_b": ObservationTermCfg(func=motion_anchor_ori_b),
      },
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }

  # --- Events (DR that also forms the world model's sim context) -------
  cfg.events = {
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
        "operation": "add",
        "ranges": {0: (-0.025, 0.025), 1: (-0.03, 0.03), 2: (-0.03, 0.03)},
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.01, 0.01)},
    ),
    "object_mass": EventTermCfg(
      mode="startup",
      func=dr.pseudo_inertia,
      params={
        "asset_cfg": SceneEntityCfg(obj.name, body_names=(obj.body,)),
        "alpha_range": tuple(0.5 * math.log(s) for s in OBJECT_MASS_DR),
      },
    ),
  }

  # --- Rewards: BeyondMimic tracking + 6D object + contact consistency --
  cfg.rewards.pop("self_collisions", None)
  cfg.rewards["joint_limit"].weight = -2.0
  if tracking_mode == "sparse5":
    for rkey in (
      "motion_body_pos",
      "motion_body_ori",
      "motion_body_lin_vel",
      "motion_body_ang_vel",
    ):
      cfg.rewards[rkey].params["body_names"] = SPARSE5_BODY_NAMES
  elif tracking_mode in WEIGHTED_TRACKING_MODES:
    for name, func in (
      ("motion_body_pos", a3_mdp.weighted_body_position_error_exp),
      ("motion_body_ori", a3_mdp.weighted_body_orientation_error_exp),
      ("motion_body_lin_vel", a3_mdp.weighted_body_linear_velocity_error_exp),
      ("motion_body_ang_vel", a3_mdp.weighted_body_angular_velocity_error_exp),
    ):
      cfg.rewards[name].func = func
      cfg.rewards[name].params["tracking_mode"] = tracking_mode
  object_terms = ARCHIVED_OBJECT_TERMS if archived_room_pose else OBJECT_REWARD_TERMS
  for name, (weight, std) in object_terms.items():
    cfg.rewards[name] = RewardTermCfg(
      func=a3_mdp.object_tracking_exp,
      weight=weight,
      params={"command_name": "motion", "term": name} | ({"std": std} if archived_room_pose else {}),
    )
  cfg.rewards["contact_consistency"] = RewardTermCfg(
    func=a3_mdp.hand_contact_consistency,
    weight=contact_consistency_weight,
    params={"command_name": "motion", "sensor_name": HAND_CONTACT_SENSOR},
  )

  if archived_room_pose:
    cfg.rewards["object_boundary"] = RewardTermCfg(
      func=a3_mdp.room_pose_boundary_cost, weight=-1.0, params={"command_name": "motion"},
    )
  if grasp_rel_weight > 0:
    cfg.rewards["hand_object_grasp"] = RewardTermCfg(
      func=a3_mdp.hand_object_grasp, weight=grasp_rel_weight,
      params={"command_name": "motion", "std": grasp_rel_std},
    )
  if smooth_mode != "none":
    cfg.rewards["smooth_leg_rate"] = RewardTermCfg(func=a3_mdp.smooth_leg_rate, weight=LEG_RATE_WEIGHT)
  if smooth_mode in STABILITY_SMOOTH_MODES:
    cfg.rewards["smooth_pelvis_slip"] = RewardTermCfg(
      func=a3_mdp.smooth_pelvis_slip, weight=PELVIS_SLIP_WEIGHT, params={"command_name": "motion"}
    )

  # --- Terminations ------------------------------------------------------
  cfg.terminations.pop("ee_body_pos", None)
  cfg.terminations["object_pos"] = TerminationTermCfg(
    func=a3_mdp.object_position_divergence,
    params={"command_name": "motion", "threshold": OBJECT_POS_TERMINATION_M},
  )
  cfg.terminations["object_ori"] = TerminationTermCfg(
    func=a3_mdp.object_orientation_divergence,
    params={"command_name": "motion", "threshold": OBJECT_ORI_TERMINATION_RAD},
  )
  assert tracking_mdp.motion_end is cfg.terminations["motion_end"].func

  # --- Simulation ------------------------------------------------------
  # Native self-collision, 12 mimic equalities and convex hand/object contacts need
  # more constraint space than the G1 tracking defaults. Measured with random
  # residuals (falls included): <= 242 constraint rows and ~16 contacts per world,
  # so 800 / 160 keep a >3x margin; the A3 RL adapter's 3000 / 512 made MuJoCo-Warp
  # preallocate ~22 GB for 1024 worlds on a 24 GB 4090.
  cfg.sim.nconmax = 160
  cfg.sim.njmax = 800
  cfg.sim.contact_sensor_maxmatch = 128
  cfg.sim.mujoco.timestep = 0.005
  # 10 Newton iterations do not converge on this contact/equality-rich model
  # (MuJoCo-Warp warns every step); 50 converge and cost little more.
  cfg.sim.mujoco.iterations = SOLVER_ITERATIONS
  cfg.sim.mujoco.ls_iterations = SOLVER_LS_ITERATIONS
  cfg.sim.mujoco.ccd_iterations = 200
  cfg.decimation = 4
  cfg.episode_length_s = (clip.max_clip_frames or clip.frames) / clip.fps + 1.0
  cfg.viewer.body_name = "torso_link"
  cfg.viewer.distance = 4.0

  if play:
    cfg.episode_length_s = 1e9
  return cfg


def clip_has_static_object_contact(clip: A3Clip, contact_margin_m: float = 0.015) -> bool:
  """Return True when the reference rigid object makes contact with (within
  ``contact_margin_m`` of) any non-floor static scene obstacle in ``clip.environment``.

  In such scenes (elevated tables/chairs/shelves, hollow bins/containers, etc.),
  static contact forces depend on world SE(2) pose and break translation/yaw
  invariance of the dynamics, requiring ``gencoord_object_scene``.
  """
  env_items = getattr(clip, "environment", None)
  obj = getattr(clip, "object", None)
  if not env_items or obj is None:
    return False
  if getattr(obj, "free_joint", "free") is None:
    return False
  try:
    spec = mujoco.MjSpec()
    spec.attach(object_spec(clip.object), prefix=clip.object.name + "/", frame=spec.worldbody.add_frame())
    for item in clip.environment:
      yaw = float(item.get("yaw", 0.0))
      frame = spec.worldbody.add_frame()
      frame.pos = list(item["position"])
      frame.quat = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
      spec.attach(environment_spec(item["xml"], item["name"]), prefix=item["name"] + "/", frame=frame)
    model = spec.compile()
  except Exception:
    return False
  data = mujoco.MjData(model)
  obj_prefix = clip.object.name + "/"
  obj_geoms = [
    g for g in range(model.ngeom)
    if model.geom_contype[g] != 0
    and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or "").startswith(obj_prefix)
  ]
  env_geoms = [
    g for g in range(model.ngeom)
    if model.geom_contype[g] != 0
    and model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE
    and not (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or "").startswith(obj_prefix)
  ]
  if not obj_geoms or not env_geoms or model.nq < 7:
    return False
  motion_files = clip.motion_file if isinstance(clip.motion_file, list) else [clip.motion_file]
  for mf in motion_files:
    with np.load(mf) as mot:
      op = np.asarray(mot["object_pos_w"], dtype=np.float64)
      oq = np.asarray(mot["object_quat_w"], dtype=np.float64)
    if len(op) == 0:
      continue
    indices = np.linspace(0, len(op) - 1, min(25, len(op)), dtype=int)
    for idx in indices:
      data.qpos[:3] = op[idx]
      data.qpos[3:7] = oq[idx]
      mujoco.mj_kinematics(model, data)
      for g1 in obj_geoms:
        for g2 in env_geoms:
          dist = mujoco.mj_geomDistance(model, data, g1, g2, contact_margin_m + 0.05, None)
          if dist <= contact_margin_m:
            return True
  return False


def clip_initial_state(motion: dict, joint_names: list[str], frame: int = 0) -> dict:
  """Initial root/object pose and named joint positions from a converted motion."""
  f = int(np.clip(frame, 0, len(motion["joint_pos"]) - 1))
  out = {
    "initial_root_pose": np.r_[motion["root_pos_w"][f], motion["root_quat_w"][f]].tolist(),
    "initial_object_pose": np.r_[
      motion["object_pos_w"][f], motion["object_quat_w"][f]
    ].tolist(),
    "initial_joint_pos": {
      n: float(v) for n, v in zip(joint_names, motion["joint_pos"][f], strict=True)
    },
  }
  if "object_joint_names" in motion and "object_joint_pos" in motion:
    obj_jnames = [str(n) for n in motion["object_joint_names"]]
    out["initial_object_joint_pos"] = {
      n: float(v) for n, v in zip(obj_jnames, motion["object_joint_pos"][f], strict=True)
    }
  return out
