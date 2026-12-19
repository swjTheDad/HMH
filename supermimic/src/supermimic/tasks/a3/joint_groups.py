"""A3 actuator groups and tracked end effectors."""

from supermimic.control_profile import (
  ControlProfile,
  JointGroupControl,
  resolve_group_vector,
)

A3_WRIST_BODIES = ("left_wrist_yaw_link", "right_wrist_yaw_link")
A3_ANKLE_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
# Collision-bearing palm and phalanges in native body order, left hand first.
ARCHIVED_HAND_BODIES = tuple(
  body
  for side, prefix in (("left", "L"), ("right", "R"))
  for body in (
    f"{side}_wrist_yaw_link",
    f"{prefix}_thumb_mcp_link",
    *(
      f"{prefix}_{finger}_{joint}_link"
      for finger in ("thumb", "index", "middle", "ring", "pinky")
      for joint in ("pip", "dip")
    ),
  )
)
NECK_JOINTS = ("head_yaw_joint", "ultra_head_pitch_joint")

GROUP_V2 = ControlProfile(
  "group_v2",
  {
    "locomotion": JointGroupControl(0.040, 0.60),
    "arms": JointGroupControl(0.0, 0.85),
    "fingers": JointGroupControl(0.025, 0.80),
    "neck": JointGroupControl(0.040, 1.0),
  },
)

BODY_FINGER_V2 = ControlProfile(
  "body_finger_v2",
  {
    "locomotion": JointGroupControl(0.040, 0.60),
    "arms": JointGroupControl(0.040, 0.60),
    "fingers": JointGroupControl(0.025, 0.80),
    "neck": JointGroupControl(0.040, 1.0),
  },
)

NAMED_CONTROL_PROFILES: dict[str, ControlProfile] = {
  GROUP_V2.name: GROUP_V2,
  BODY_FINGER_V2.name: BODY_FINGER_V2,
}


def uniform_body(alpha: float) -> ControlProfile:
  return ControlProfile(
    "uniform_body", {"fingers": JointGroupControl()}, JointGroupControl(0.040, alpha)
  )


def is_finger_joint(name: str) -> bool:
  return name.startswith(("L_", "R_"))


def body_or_fingers(name: str) -> str:
  """Historical scalar controls accepted every non-finger actuator as body."""
  return "fingers" if is_finger_joint(name) else "body"


def a3_joint_group(name: str) -> str:
  if is_finger_joint(name):
    return "fingers"
  if name in NECK_JOINTS:
    return "neck"
  tokens = name.split("_")
  if {"hip", "knee", "ankle", "waist"}.intersection(tokens):
    return "locomotion"
  if {"shoulder", "elbow", "wrist"}.intersection(tokens):
    return "arms"
  raise ValueError(f"Unmapped A3 actuator {name!r}")


def action_filter_enabled(profile: str, alpha: float) -> bool:
  if not 0 < alpha <= 1:
    raise ValueError("action_lpf_alpha must be in (0, 1]")
  if profile not in (*NAMED_CONTROL_PROFILES, "uniform_body", "none"):
    raise ValueError(f"Unknown action LPF profile {profile!r}")
  return profile in NAMED_CONTROL_PROFILES or (profile == "uniform_body" and alpha < 1)


def a3_action_lpf_vector(names, profile: str, alpha: float) -> tuple[float, ...]:
  if profile in NAMED_CONTROL_PROFILES:
    return resolve_group_vector(names, a3_joint_group, NAMED_CONTROL_PROFILES[profile], "lpf_alpha")
  return resolve_group_vector(names, body_or_fingers, uniform_body(alpha), "lpf_alpha")
