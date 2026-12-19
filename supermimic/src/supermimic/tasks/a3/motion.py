"""Object-aware reference motion for the A3 world-model task.

``ObjectMotionLoader`` extends mjlab's ``MotionLoader`` with the rigid object's world
pose/twist and the per-hand contact phase of the Stage A 50 Hz reference.
``ObjectMotionCommand`` writes the object state **only on reset** (reference state
initialisation, RSI). Episodes end on the clip's last frame (``motion_end``), so a
clip never wraps and the object is never teleported mid-episode;
``object_write_count`` audits every write.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from mjlab.tasks.tracking.mdp.commands import (
  MotionCommand,
  MotionCommandCfg,
  MotionLoader,
  resolve_motion_file,
)
from mjlab.utils.lab_api.math import quat_error_magnitude

from supermimic.tasks.a3.assets import extract_hinge_kinematics_tensors, sole_center_offsets
from supermimic.tasks.a3.joint_groups import A3_ANKLE_BODIES, A3_WRIST_BODIES
from supermimic.utils.tracking_reward import STABILITY_SMOOTH_MODES

OBJECT_FIELDS = (
  "object_pos_w",
  "object_quat_w",
  "object_lin_vel_w",
  "object_ang_vel_w",
  "contact_phase",
)


def kinematic_stance_phase(ankle_pos: np.ndarray, fps: float) -> np.ndarray:
  """Per-foot low and slow mask for one clip, with isolated flips removed."""
  z = ankle_pos[..., 2]
  # Centered velocity at interior frames, one-sided at clip endpoints.
  speed = np.linalg.norm(np.gradient(ankle_pos[..., :2], axis=0) * fps, axis=-1)
  stance = (z <= z.min(axis=0) + 0.025) & (speed <= 0.15)
  stance[1:-1] = np.where(stance[:-2] == stance[2:], stance[:-2], stance[1:-1])
  return stance


class ObjectMotionLoader(MotionLoader):
  """``MotionLoader`` + per-frame object state and contact phase (concatenated clips)."""

  def __init__(self, motion_file, fk, device: str = "cpu", *, load_stance: bool = True) -> None:
    super().__init__(motion_file, fk, device)
    files = resolve_motion_file(motion_file)
    arrays: dict[str, list[np.ndarray]] = {k: [] for k in OBJECT_FIELDS}
    if load_stance:
      arrays["stance_phase"] = []
    preload_chunks: list[np.ndarray] = []
    has_preload_flags: list[bool] = []
    obj_jpos_chunks: list[np.ndarray] = []
    obj_jvel_chunks: list[np.ndarray] = []
    has_obj_j_flags: list[bool] = []
    obj_jnames_ref: tuple[str, ...] | None = None
    clip_lengths = np.diff(self.motion_ends.cpu().numpy(), prepend=0)
    for path, length in zip(files, clip_lengths, strict=True):
      with np.load(path) as data:
        missing = [k for k in OBJECT_FIELDS if k not in data.files]
        if missing:
          raise ValueError(f"{path}: object motion lacks {missing}")
        for key in OBJECT_FIELDS:
          arrays[key].append(np.asarray(data[key], dtype=np.float32))
        if load_stance:
          if "stance_phase" in data:
            stance = data["stance_phase"]
          else:
            names = data["body_names"].tolist()
            ankles = data["body_pos_w"][:, [names.index(n) for n in A3_ANKLE_BODIES]]
            if not np.isfinite(ankles).all():
              raise ValueError(f"{path}: invalid ankle positions")
            stance = kinematic_stance_phase(ankles, self.fps)
          if stance.shape != (length, 2):
            raise ValueError(f"{path}: stance_phase must have shape (frames, 2)")
          arrays["stance_phase"].append(stance)
        has_p = "preload_offset" in data.files
        has_preload_flags.append(has_p)
        if has_p:
          preload_chunks.append(np.asarray(data["preload_offset"], dtype=np.float32))
        has_oj = "object_joint_pos" in data.files and "object_joint_vel" in data.files
        has_obj_j_flags.append(has_oj)
        if has_oj:
          jnames = tuple(str(n) for n in data["object_joint_names"]) if "object_joint_names" in data.files else ()
          if obj_jnames_ref is None:
            obj_jnames_ref = jnames
          elif jnames != obj_jnames_ref:
            raise ValueError(f"{path}: object_joint_names {jnames} != {obj_jnames_ref}")
          obj_jpos_chunks.append(np.asarray(data["object_joint_pos"], dtype=np.float32))
          obj_jvel_chunks.append(np.asarray(data["object_joint_vel"], dtype=np.float32))
    for key, chunks in arrays.items():
      value = torch.tensor(np.concatenate(chunks), dtype=torch.float32, device=device)
      if value.shape[0] != self.time_step_total or not torch.isfinite(value).all():
        raise ValueError(f"Invalid object reference array {key}")
      setattr(self, key, value)
    if any(has_preload_flags) and not all(has_preload_flags):
      raise ValueError("Mixed preload_offset presence across multi-clip suite is unsupported")
    if all(has_preload_flags) and preload_chunks:
      preload = torch.tensor(
        np.concatenate(preload_chunks), dtype=torch.float32, device=device
      )
      if preload.shape != self.joint_pos.shape or not torch.isfinite(preload).all():
        raise ValueError(
          f"Invalid preload_offset shape {tuple(preload.shape)} vs joint_pos {tuple(self.joint_pos.shape)}"
        )
      self.preload_offset: torch.Tensor | None = preload
    else:
      self.preload_offset = None
    if any(has_obj_j_flags) and not all(has_obj_j_flags):
      raise ValueError("Mixed articulated object_joint_pos presence across multi-clip suite is unsupported")
    if all(has_obj_j_flags) and obj_jpos_chunks:
      self.object_joint_names: tuple[str, ...] = obj_jnames_ref or ()
      self.object_joint_pos: torch.Tensor | None = torch.tensor(
        np.concatenate(obj_jpos_chunks), dtype=torch.float32, device=device
      )
      self.object_joint_vel: torch.Tensor | None = torch.tensor(
        np.concatenate(obj_jvel_chunks), dtype=torch.float32, device=device
      )
      if (
        self.object_joint_pos.shape[0] != self.time_step_total
        or self.object_joint_vel.shape != self.object_joint_pos.shape
        or not torch.isfinite(self.object_joint_pos).all()
        or not torch.isfinite(self.object_joint_vel).all()
      ):
        raise ValueError("Invalid object_joint_pos/vel arrays")
    else:
      self.object_joint_names = ()
      self.object_joint_pos = None
      self.object_joint_vel = None
    if self.contact_phase.shape[-1] != 2:
      raise ValueError("contact_phase must be (T, 2): [left_active, right_active]")

  def object_state(
    self, frames: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference ``(pos, quat, lin_vel, ang_vel, contact_phase)`` at ``frames``."""
    return (
      self.object_pos_w[frames],
      self.object_quat_w[frames],
      self.object_lin_vel_w[frames],
      self.object_ang_vel_w[frames],
      self.contact_phase[frames],
    )


class ObjectMotionCommand(MotionCommand):
  cfg: ObjectMotionCommandCfg
  _is_articulated_object: bool = False
  _object_body_idx: int = 0
  hinge_kinematics: dict | None = None

  def __init__(self, cfg: ObjectMotionCommandCfg, env) -> None:
    super().__init__(cfg, env)
    fk = self.motion.fk
    stability = cfg.smooth_mode in STABILITY_SMOOTH_MODES
    self.motion = ObjectMotionLoader(cfg.motion_file, fk, device=self.device, load_stance=stability)
    if stability:
      self.ankle_ids = torch.tensor([cfg.body_names.index(n) for n in A3_ANKLE_BODIES], device=self.device)
      self.sole_offsets = self.motion.root_pos_w.new_tensor(sole_center_offsets())
    if cfg.grasp_enabled:
      self.wrist_ids = tuple(cfg.body_names.index(n) for n in A3_WRIST_BODIES)
    if stability or cfg.grasp_enabled:
      self.stability_fk = torch.compile(fk, disable=not self.device.startswith("cuda"))
    self._body_state = torch.compile(
      self.motion.body_state,
      dynamic=True,
      options={"max_fusion_size": 512},
      disable=not self.device.startswith("cuda"),
    )
    self.object = env.scene[cfg.object_name]
    self._object_body_idx = (
      self.object.body_names.index(cfg.object_body)
      if cfg.object_body and cfg.object_body in self.object.body_names
      else 0
    )
    self._is_articulated_object = bool(self.object.is_fixed_base and self.object.is_articulated)
    self.hinge_kinematics: dict | None = None
    if self._is_articulated_object and len(self.object.joint_names) == 1:
      self.hinge_kinematics = extract_hinge_kinematics_tensors(
        env.sim.mj_model,
        cfg.object_name,
        cfg.object_body or self.object.body_names[self._object_body_idx],
        self.object.joint_names[0],
        device=self.device,
      )
    names = list(self.motion.fk.joint_names)
    self.goal_joint_ids = torch.tensor(
      [names.index(n) for n in cfg.goal_joint_names], dtype=torch.long, device=self.device
    )
    self.object_write_count = torch.zeros(
      self.num_envs, dtype=torch.long, device=self.device
    )
    for key in (
      "error_object_pos",
      "error_object_rot",
      "error_object_lin_vel",
      "error_object_ang_vel",
    ):
      self.metrics[key] = torch.zeros(self.num_envs, device=self.device)

    ends = self.motion.motion_ends.to(device=self.device, dtype=torch.long)
    starts = torch.cat([torch.zeros(1, dtype=torch.long, device=self.device), ends[:-1]])
    if cfg.clip_start_offsets:
      if len(cfg.clip_start_offsets) != ends.numel():
        raise ValueError(
          f"clip_start_offsets length {len(cfg.clip_start_offsets)} != num clips {ends.numel()}"
        )
      offsets = torch.tensor(cfg.clip_start_offsets, dtype=torch.long, device=self.device)
    else:
      offsets = torch.full_like(starts, int(cfg.min_reset_frame))
    self._seg_ends = ends
    self._seg_min_frames = torch.minimum(starts + offsets, ends - 1)
    # Build valid-bin mask so external/uniform reset sampling avoids skipped pre-contact prefixes.
    frame_idx = torch.arange(self.motion.time_step_total, device=self.device)
    frame_clip = torch.searchsorted(self._seg_ends, frame_idx, right=True).clamp(max=ends.numel() - 1)
    valid_frame = frame_idx >= self._seg_min_frames[frame_clip]
    bins_of_frames = frame_idx * self.bin_count // self.motion.time_step_total
    valid_bins_f = torch.zeros(self.bin_count, dtype=torch.float32, device=self.device)
    valid_bins_f.scatter_reduce_(
      0, bins_of_frames, valid_frame.float(), reduce="amax", include_self=False
    )
    valid_bins = valid_bins_f > 0.5
    if not valid_bins.any():
      valid_bins.fill_(True)
    self.valid_bin_mask = valid_bins
    self._apply_valid_bin_mask()

  def _apply_valid_bin_mask(self) -> None:
    if hasattr(self, "_external_probs") and isinstance(self._external_probs, torch.Tensor):
      masked = self._external_probs * self.valid_bin_mask.float()
      total = masked.sum()
      if total > 0:
        self._external_probs = masked / total

  def set_sampling_distribution(self, weights: torch.Tensor) -> None:
    masked = weights.to(self.device) * self.valid_bin_mask.float()
    total = masked.sum()
    if total > 0:
      masked = masked / total
    super().set_sampling_distribution(masked)

  # Reference object state at the current frame (world frame incl. env origins).
  @property
  def object_pos_w(self) -> torch.Tensor:
    return self.motion.object_pos_w[self.time_steps] + self._env.scene.env_origins

  @property
  def object_quat_w(self) -> torch.Tensor:
    return self.motion.object_quat_w[self.time_steps]

  @property
  def object_lin_vel_w(self) -> torch.Tensor:
    return self.motion.object_lin_vel_w[self.time_steps]

  @property
  def object_ang_vel_w(self) -> torch.Tensor:
    return self.motion.object_ang_vel_w[self.time_steps]

  @property
  def contact_phase(self) -> torch.Tensor:
    return self.motion.contact_phase[self.time_steps]

  @property
  def stance_phase(self) -> torch.Tensor:
    return self.motion.stance_phase[self.time_steps]

  # Simulated object state (moving leaf body for both free and fixed-base articulated objects).
  @property
  def sim_object_pos_w(self) -> torch.Tensor:
    if self._is_articulated_object:
      return self.object.data.body_link_pos_w[:, self._object_body_idx]
    return self.object.data.root_link_pos_w

  @property
  def sim_object_quat_w(self) -> torch.Tensor:
    if self._is_articulated_object:
      return self.object.data.body_link_quat_w[:, self._object_body_idx]
    return self.object.data.root_link_quat_w

  @property
  def sim_object_lin_vel_w(self) -> torch.Tensor:
    if self._is_articulated_object:
      return self.object.data.body_link_lin_vel_w[:, self._object_body_idx]
    return self.object.data.root_link_lin_vel_w

  @property
  def sim_object_ang_vel_w(self) -> torch.Tensor:
    if self._is_articulated_object:
      return self.object.data.body_link_ang_vel_w[:, self._object_body_idx]
    return self.object.data.root_link_ang_vel_w

  def set_time_steps(self, env_ids, frames: torch.Tensor) -> None:
    # Episodes never start before each clip's ``seg_min_frame`` (the manipulation
    # segment of clips whose pre-contact object pose is not statically stable).
    # Frames only increase within a clip, so the per-clip clamp only affects (re)starts.
    if hasattr(self, "_seg_ends"):
      clip_idx = torch.searchsorted(self._seg_ends, frames, right=True).clamp(
        max=self._seg_ends.numel() - 1
      )
      frames = torch.maximum(frames, self._seg_min_frames[clip_idx])
    elif self.cfg.min_reset_frame > 0:
      frames = torch.clamp(frames, min=self.cfg.min_reset_frame)
    super().set_time_steps(env_ids, frames)

  def _write_object_reference(self, env_ids: torch.Tensor) -> None:
    frames = self.time_steps[env_ids]
    if self._is_articulated_object:
      if self.motion.object_joint_pos is None or self.motion.object_joint_vel is None:
        raise ValueError("Articulated object reset requires object_joint_pos/vel in motion_objwm.npz")
      mocap_pose = torch.zeros((len(env_ids), 7), dtype=torch.float32, device=self.device)
      mocap_pose[:, :3] = self._env.scene.env_origins[env_ids]
      mocap_pose[:, 3] = 1.0
      self.object.write_mocap_pose_to_sim(mocap_pose, env_ids=env_ids)
      self.object.write_joint_state_to_sim(
        self.motion.object_joint_pos[frames],
        self.motion.object_joint_vel[frames],
        env_ids=env_ids,
      )
      self.object_write_count[env_ids] += 1
      return
    pos = self.motion.object_pos_w[frames] + self._env.scene.env_origins[env_ids]
    state = torch.cat(
      [
        pos,
        self.motion.object_quat_w[frames],
        self.motion.object_lin_vel_w[frames],
        self.motion.object_ang_vel_w[frames],
      ],
      dim=-1,
    )
    self.object.write_root_state_to_sim(state, env_ids=env_ids)
    self.object_write_count[env_ids] += 1

  def _resample_command(self, env_ids: torch.Tensor):
    super()._resample_command(env_ids)
    if self.cfg.write_object_on_reset:
      self._write_object_reference(env_ids)

  def reset_to_frame(self, env_ids: torch.Tensor, frame: int) -> None:
    super().reset_to_frame(env_ids, frame)
    self._write_object_reference(env_ids)

  def _update_metrics(self):
    super()._update_metrics()
    self.metrics["error_object_pos"] = torch.norm(
      self.object_pos_w - self.sim_object_pos_w, dim=-1
    )
    self.metrics["error_object_rot"] = quat_error_magnitude(
      self.object_quat_w, self.sim_object_quat_w
    )
    self.metrics["error_object_lin_vel"] = torch.norm(
      self.object_lin_vel_w - self.sim_object_lin_vel_w, dim=-1
    )
    self.metrics["error_object_ang_vel"] = torch.norm(
      self.object_ang_vel_w - self.sim_object_ang_vel_w, dim=-1
    )


@dataclass(kw_only=True)
class ObjectMotionCommandCfg(MotionCommandCfg):
  object_name: str
  object_body: str = ""
  smooth_mode: str = "none"
  grasp_enabled: bool = False
  goal_joint_names: tuple[str, ...] = field(default_factory=tuple)
  """Joints whose reference window forms the goal content (policy-controlled)."""
  write_object_on_reset: bool = True
  min_reset_frame: int = 0
  """First frame an episode may start at (reset / RSI); 0 = whole clip."""
  clip_start_offsets: tuple[int, ...] = field(default_factory=tuple)
  """Per-clip local start frame offsets when ``motion_file`` concatenates multiple clips."""

  def build(self, env) -> ObjectMotionCommand:
    return ObjectMotionCommand(self, env)
