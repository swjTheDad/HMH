"""Names of the AgiBot A3 Ultra parts inside a scene model: the one place that spells them out."""

from human2robot.metrics.stage_a import RobotMetricSpec

SIDES = ("left", "right")
LEG_JOINTS = tuple(
    f"{side}_{joint}_joint"
    for side in SIDES
    for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
)
PALM_OFFSETS = ((0.115, -0.020, 0.0), (0.115, 0.020, 0.0))
"""Palm centre in the `wrist_yaw_link` frame (left, right); shared with Stage B."""

A3_METRIC_SPEC = RobotMetricSpec(
    pelvis="pelvis",
    torso="torso_link",
    feet=("left_ankle_roll_link", "right_ankle_roll_link"),
    hands=("left_wrist_yaw_link", "right_wrist_yaw_link"),
    leg_roots=("left_hip_pitch_link", "right_hip_pitch_link"),
    leg_joints=LEG_JOINTS,
    palm_offsets=PALM_OFFSETS,
)
