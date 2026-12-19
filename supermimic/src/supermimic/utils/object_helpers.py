"""Object- and contact-aware helpers shared by the simulator and the world model.

The same pure functions build the object goal window, the object tracking reward
and the object divergence used by both the mjlab environment (observation /
reward / termination terms) and the differentiable world model
(:class:`supermimic.representations.ObjectGenCoordRepresentation` and
:class:`supermimic.envs.world_model_env.WorldModelEnv`), so the imagined MDP and
the real one cannot drift apart.

Conventions
-----------
* Object state (13): ``[pos_w(3), quat_w(4, wxyz), lin_vel_w(3), ang_vel_w(3)]``
  (world frame, env origin removed).
* Root-relative object state (15): ``[pos_b(3), rot6d_b(6), lin_vel_b(3),
  ang_vel_b(3)]`` — the object's pose in the robot-root frame and the object's
  world twist expressed in the robot-root frame.
* Contact state (C): per-slot hand-object contact. The simulator reports binary
  contacts; the representation stores bounded logits ``s = L·tanh(z/L)`` so the
  world model can be trained with a BCE-with-logits loss and the reward can use
  ``sigmoid(s)`` as a differentiable contact probability.
"""

from __future__ import annotations

import math

import torch
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply_inverse,
  quat_inv,
  quat_mul,
)

from supermimic.utils.helpers import quat_to_rot6d, rotation_error_magnitude

OBJECT_STATE_DIM = 13
OBJECT_REL_DIM = 15
CONTACT_LOGIT_LIMIT = 6.0
"""Soft bound of predicted contact logits (``sigmoid(6) = 0.9975``)."""
CONTACT_LOGIT_TARGET = 4.0
"""Logit used to encode a simulator contact bit as a rep-state input."""

# (weight, std) of each Gaussian-kernel object term; see object_tracking_reward.
OBJECT_REWARD_TERMS: dict[str, tuple[float, float]] = {
  "object_pos": (0.5, 0.25),
  "object_pos_rel": (1.0, 0.10),
  "object_ori": (0.65, 0.40),
  "object_ori_rel": (0.50, 0.35),
  "object_lin_vel": (0.5, 0.50),
  "object_ang_vel": (0.25, 1.57),
}
ARCHIVED_OBJECT_TERMS = OBJECT_REWARD_TERMS | {"object_ori": (0.75, 0.30), "object_ori_rel": (1.0, 0.25)}
CONTACT_CONSISTENCY_WEIGHT = 0.5
OBJECT_REWARD_MAX = (
  sum(w for w, _ in OBJECT_REWARD_TERMS.values()) + CONTACT_CONSISTENCY_WEIGHT
)


def encode_contact_bits(contact: torch.Tensor) -> torch.Tensor:
  """Binary contact (0/1, or a count > 0) -> rep-state logit ``±CONTACT_LOGIT_TARGET``."""
  return CONTACT_LOGIT_TARGET * (2.0 * (contact > 0.5).to(contact.dtype) - 1.0)


def bound_contact_logits(raw: torch.Tensor) -> torch.Tensor:
  """Smoothly bound raw network logits to ``(-L, L)`` (keeps gradients alive)."""
  return CONTACT_LOGIT_LIMIT * torch.tanh(raw / CONTACT_LOGIT_LIMIT)


def object_relative_state(
  root_pos: torch.Tensor,
  root_quat: torch.Tensor,
  obj_pos: torch.Tensor,
  obj_quat: torch.Tensor,
  obj_lin_vel_w: torch.Tensor,
  obj_ang_vel_w: torch.Tensor,
) -> torch.Tensor:
  """``[pos_b(3), rot6d_b(6), lin_vel_b(3), ang_vel_b(3)]`` in the robot-root frame."""
  pos_b = quat_apply_inverse(root_quat, obj_pos - root_pos)
  rot6d_b = quat_to_rot6d(quat_mul(quat_inv(root_quat), obj_quat))
  lin_b = quat_apply_inverse(root_quat, obj_lin_vel_w)
  ang_b = quat_apply_inverse(root_quat, obj_ang_vel_w)
  return torch.cat([pos_b, rot6d_b, lin_b, ang_b], dim=-1)


def hand_contact_probability(contact_prob: torch.Tensor) -> torch.Tensor:
  """Per-slot contact probabilities ``(..., 2K)`` (left slots first) -> per-hand
  probability of *any* contact ``(..., 2)``: ``1 - prod(1 - p)``."""
  left, right = contact_prob.chunk(2, dim=-1)
  return torch.stack(
    [1.0 - torch.prod(1.0 - left, dim=-1), 1.0 - torch.prod(1.0 - right, dim=-1)],
    dim=-1,
  )


def object_tracking_errors(
  obj_pos_w: torch.Tensor,
  obj_quat_w: torch.Tensor,
  obj_lin_vel_w: torch.Tensor,
  obj_ang_vel_w: torch.Tensor,
  root_pos: torch.Tensor,
  root_quat: torch.Tensor,
  ref_pos_w: torch.Tensor,
  ref_quat_w: torch.Tensor,
  ref_lin_vel_w: torch.Tensor,
  ref_ang_vel_w: torch.Tensor,
  ref_root_pos: torch.Tensor,
  ref_root_quat: torch.Tensor,
) -> dict[str, torch.Tensor]:
  """Squared 6D object pose / twist errors (keys match ``OBJECT_REWARD_TERMS``).

  ``object_pos_rel`` compares the object position in the robot-root frame with the
  reference object position in the reference-root frame, i.e. where the hands
  hold the object relative to the body, independent of global drift.
  """
  rel = quat_apply_inverse(root_quat, obj_pos_w - root_pos)
  ref_rel = quat_apply_inverse(ref_root_quat, ref_pos_w - ref_root_pos)
  rel_quat = quat_mul(quat_inv(root_quat), obj_quat_w)
  ref_rel_quat = quat_mul(quat_inv(ref_root_quat), ref_quat_w)
  ori = rotation_error_magnitude(matrix_from_quat(obj_quat_w), matrix_from_quat(ref_quat_w))
  ori_rel = rotation_error_magnitude(matrix_from_quat(rel_quat), matrix_from_quat(ref_rel_quat))
  return {
    "object_pos": torch.sum((obj_pos_w - ref_pos_w) ** 2, dim=-1),
    "object_pos_rel": torch.sum((rel - ref_rel) ** 2, dim=-1),
    "object_ori": ori**2,
    "object_ori_rel": ori_rel**2,
    "object_lin_vel": torch.sum((obj_lin_vel_w - ref_lin_vel_w) ** 2, dim=-1),
    "object_ang_vel": torch.sum((obj_ang_vel_w - ref_ang_vel_w) ** 2, dim=-1),
  }


def contact_consistency(hand_prob: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
  """``1 - mean_hand |p_hand - phase_hand|`` in ``[0, 1]`` (differentiable in p)."""
  return 1.0 - torch.mean(torch.abs(hand_prob - phase), dim=-1)


def hand_object_grasp_reward(
  hand_pos_w: torch.Tensor, obj_pos_w: torch.Tensor, obj_quat_w: torch.Tensor,
  ref_hand_pos_w: torch.Tensor, ref_obj_pos_w: torch.Tensor, ref_obj_quat_w: torch.Tensor,
  contact_phase: torch.Tensor, std: float = 0.06,
) -> torch.Tensor:
  """Mean object-frame wrist tracking kernel over the reference's active hands."""
  def relative(hands, pos, quat):
    offsets = hands - pos.unsqueeze(-2)
    rotations = quat.unsqueeze(-2).expand(*offsets.shape[:-1], 4)
    return quat_apply_inverse(rotations, offsets)

  error = relative(hand_pos_w, obj_pos_w, obj_quat_w) - relative(ref_hand_pos_w, ref_obj_pos_w, ref_obj_quat_w)
  per_hand = torch.exp(-error.square().sum(-1) / std**2)
  active = (contact_phase > 0.5).to(per_hand.dtype)
  return (active * per_hand).sum(-1) / active.sum(-1).clamp_min(1)


def archived_object_boundary(errors: dict[str, torch.Tensor]) -> torch.Tensor:
  pos = (errors["object_pos"] + 1e-8).sqrt() / 0.30
  ori = (errors["object_ori"] + 1e-8).sqrt()
  return (pos - 0.45).relu().square() + (ori - 0.45).relu().square()


def object_tracking_reward(
  errors: dict[str, torch.Tensor],
  hand_prob: torch.Tensor,
  phase: torch.Tensor,
  contact_consistency_weight: float = CONTACT_CONSISTENCY_WEIGHT,
  *, archived_room_pose: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
  """Undiscounted, un-dt-scaled object reward and its per-term contributions."""
  parts = {
    name: weight * torch.exp(-errors[name] / std**2)
    for name, (weight, std) in (ARCHIVED_OBJECT_TERMS if archived_room_pose else OBJECT_REWARD_TERMS).items()
  }
  parts["contact_consistency"] = contact_consistency_weight * contact_consistency(
    hand_prob, phase
  )
  if archived_room_pose:
    parts["object_boundary"] = -archived_object_boundary(errors)
  return sum(parts.values()), parts


def object_divergence(
  obj_pos_w: torch.Tensor,
  obj_quat_w: torch.Tensor,
  ref_pos_w: torch.Tensor,
  ref_quat_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """``(position error [m], orientation error [rad])`` of the object vs reference."""
  pos = torch.linalg.norm(obj_pos_w - ref_pos_w, dim=-1)
  ori = rotation_error_magnitude(matrix_from_quat(obj_quat_w), matrix_from_quat(ref_quat_w))
  return pos, ori


# ---------------------------------------------------------------------------
# Goal windows (shared by the env goal group and the WM goal)
# ---------------------------------------------------------------------------


def window_indices(
  motion_ends: torch.Tensor,
  motion_times: torch.Tensor,
  num_frames: int,
  stride: int,
) -> torch.Tensor:
  """Clamped ``[t, t+s, ..., t+(N-1)s]`` frame indices that never leave the clip."""
  clip = torch.searchsorted(motion_ends, motion_times, right=True)
  clip = clip.clamp(max=motion_ends.numel() - 1)
  last_valid = motion_ends[clip] - 1
  offsets = torch.arange(num_frames, device=motion_times.device) * stride
  return torch.minimum(motion_times[:, None] + offsets, last_valid[:, None])


def object_goal_content(
  motion,
  motion_times: torch.Tensor,
  root_pos: torch.Tensor,
  root_quat: torch.Tensor,
  joint_ids: torch.Tensor,
  num_frames: int,
  stride: int,
) -> torch.Tensor:
  """Goal content ``[joint window, object window, contact-phase window]``.

  * joint window: per frame ``[joint_pos(G), joint_vel(G)]`` of the controlled joints,
  * object window: per frame the reference object pose relative to the robot's
    *current* root ``[pos_b(3), rot6d_b(6)]``,
  * contact-phase window: per frame ``[left_active, right_active]``.
  """
  idx = window_indices(motion.motion_ends, motion_times, num_frames, stride)
  num_envs = idx.shape[0]
  joints = torch.cat(
    [motion.joint_pos[idx][..., joint_ids], motion.joint_vel[idx][..., joint_ids]],
    dim=-1,
  ).reshape(num_envs, -1)
  ref_pos = motion.object_pos_w[idx]  # (E, N, 3)
  ref_quat = motion.object_quat_w[idx]  # (E, N, 4)
  rp = root_pos[:, None, :].expand_as(ref_pos)
  rq = root_quat[:, None, :].expand(num_envs, idx.shape[1], 4)
  pos_b = quat_apply_inverse(rq, ref_pos - rp)
  rot_b = quat_to_rot6d(quat_mul(quat_inv(rq), ref_quat))
  obj = torch.cat([pos_b, rot_b], dim=-1).reshape(num_envs, -1)
  phase = motion.contact_phase[idx].reshape(num_envs, -1)
  return torch.cat([joints, obj, phase], dim=-1)


def object_goal_dim(num_goal_joints: int, num_frames: int) -> int:
  return num_frames * (2 * num_goal_joints + 9 + 2)


def rot_loss_block(quat: torch.Tensor) -> torch.Tensor:
  """Rotation as a squared-error channel scaled to radians (see _root_loss_blocks)."""
  return matrix_from_quat(quat).flatten(-2, -1) * math.sqrt(0.5)
