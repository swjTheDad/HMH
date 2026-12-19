"""Official G1 + X-Hand mounting and actuator definitions."""

from __future__ import annotations

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_ARTICULATION, get_g1_robot_cfg
from mjlab.entity import EntityArticulationInfoCfg

G1_JOINT_PATTERNS = (
    ".*_hip_pitch_joint",
    ".*_hip_roll_joint",
    ".*_hip_yaw_joint",
    ".*_knee_joint",
    ".*_ankle_pitch_joint",
    ".*_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    ".*_shoulder_pitch_joint",
    ".*_shoulder_roll_joint",
    ".*_shoulder_yaw_joint",
    ".*_elbow_joint",
    ".*_wrist_roll_joint",
    ".*_wrist_pitch_joint",
    ".*_wrist_yaw_joint",
)

XHAND_JOINT_PATTERNS = (
    "left_hand_.*",
    "right_hand_.*",
)

HAND_TOPOLOGY_GEOMS = (
    "left_xhand_palm_collision",
    "left_hand_thumb_rota_tip_collision",
    "left_hand_index_rota_tip_collision",
    "left_hand_mid_tip_collision",
    "left_hand_ring_tip_collision",
    "left_hand_pinky_tip_collision",
    "right_xhand_palm_collision",
    "right_hand_thumb_rota_tip_collision",
    "right_hand_index_rota_tip_collision",
    "right_hand_mid_tip_collision",
    "right_hand_ring_tip_collision",
    "right_hand_pinky_tip_collision",
)

HAND_TOPOLOGY_LABELS = (
    "left_palm",
    "left_thumb",
    "left_index",
    "left_middle",
    "left_ring",
    "left_pinky",
    "right_palm",
    "right_thumb",
    "right_index",
    "right_middle",
    "right_ring",
    "right_pinky",
)


XHAND_ACTUATOR = BuiltinPositionActuatorCfg(
    target_names_expr=XHAND_JOINT_PATTERNS,
    stiffness=18.0,
    damping=1.5,
    effort_limit=2.5,
)


def robot_cfg(config):
    from functools import partial

    from human2robot.assets.robot_spec import robot_spec

    cfg = get_g1_robot_cfg()
    cfg.spec_fn = partial(robot_spec, config)
    cfg.collisions = ()
    cfg.articulation = EntityArticulationInfoCfg(
        actuators=G1_ARTICULATION.actuators + (XHAND_ACTUATOR,),
        soft_joint_pos_limit_factor=config.soft_limit_factor,
    )
    return cfg
