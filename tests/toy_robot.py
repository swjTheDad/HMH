"""A small floating-base biped with arms, an object and a wall: enough structure for solver and metric tests."""

import mujoco
import numpy as np

from human2robot.metrics.stage_a import RobotMetricSpec


def _leg(side: str, y: float) -> str:
    corners = "".join(
        f'<geom name="robot/{side}_sole{k}" type="sphere" pos="{x} {dy} -0.03" size="0.02" mass="0.05"/>'
        for k, (x, dy) in enumerate(((0.10, 0.03), (0.10, -0.03), (-0.05, 0.03), (-0.05, -0.03)))
    )
    return f"""
    <body name="robot/{side}_leg" pos="0 {y} -0.05">
      <joint name="robot/{side}_hip_pitch" axis="0 1 0" range="-2 2"/>
      <joint name="robot/{side}_hip_roll" axis="1 0 0" range="-1 1"/>
      <geom name="robot/{side}_thigh" type="capsule" fromto="0 0 0 0 0 -0.22" size="0.03" mass="3"/>
      <body name="robot/{side}_shin" pos="0 0 -0.25">
        <joint name="robot/{side}_knee" axis="0 1 0" range="-0.1 2.5"/>
        <geom name="robot/{side}_shin_g" type="capsule" fromto="0 0 0 0 0 -0.22" size="0.025" mass="2"/>
        <body name="robot/{side}_foot" pos="0 0 -0.25">
          <joint name="robot/{side}_ankle_pitch" axis="0 1 0" range="-1.5 1.5"/>
          <joint name="robot/{side}_ankle_roll" axis="1 0 0" range="-0.6 0.6"/>
          {corners}
        </body>
      </body>
    </body>"""


def _arm(side: str, y: float) -> str:
    return f"""
      <body name="robot/{side}_upper_arm" pos="0 {y} 0.08">
        <joint name="robot/{side}_shoulder_pitch" axis="0 1 0" range="-3 3"/>
        <joint name="robot/{side}_shoulder_roll" axis="1 0 0" range="-2 2"/>
        <geom name="robot/{side}_upper_arm_g" type="capsule" fromto="0 0 0 0.2 0 0" size="0.025" mass="1"/>
        <body name="robot/{side}_hand" pos="0.25 0 0">
          <joint name="robot/{side}_elbow" axis="0 1 0" range="-2.5 2.5"/>
          <geom name="robot/{side}_forearm_g" type="capsule" fromto="0 0 0 0.12 0 0" size="0.02" mass="0.5"/>
          <geom name="robot/{side}_palm" type="sphere" pos="0.17 0 0" size="0.03" mass="0.3"/>
        </body>
      </body>"""


XML = f"""
<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.005"/>
  <asset>
    <mesh name="pole" vertex="-0.02 -0.03 -0.45  0.02 -0.03 -0.45  -0.02 0.03 -0.45  0.02 0.03 -0.45
                              -0.02 -0.03 0.45  0.02 -0.03 0.45  -0.02 0.03 0.45  0.02 0.03 0.45"/>
  </asset>
  <worldbody>
    <geom name="terrain" type="plane" size="5 5 0.1"/>
    <body name="robot/pelvis" pos="0 0 0.6">
      <freejoint name="robot/root"/>
      <geom name="robot/pelvis_g" type="box" size="0.07 0.09 0.04" mass="8"/>
      <body name="robot/torso" pos="0 0 0.16">
        <joint name="robot/waist_pitch" axis="0 1 0" range="-1 1.5"/>
        <geom name="robot/torso_g" type="box" size="0.06 0.09 0.1" mass="10"/>
        {_arm("left", 0.16)}
        {_arm("right", -0.16)}
      </body>
      {_leg("left", 0.1)}
      {_leg("right", -0.1)}
    </body>
    <body name="object/box" pos="0.6 0.16 0.8">
      <freejoint name="object/free"/>
      <geom name="object/box_g" type="box" size="0.03 0.03 0.03" mass="0.5"/>
    </body>
    <body name="pole/pole" pos="0.6 -0.6 2.0">
      <freejoint name="pole/free"/>
      <geom name="pole/pole_g" type="mesh" mesh="pole" mass="0.3"/>
    </body>
    <body name="wall/wall" pos="1.5 0 0.5">
      <geom name="wall/wall_g" type="box" size="0.05 1 0.5"/>
    </body>
  </worldbody>
</mujoco>
"""

SPEC = RobotMetricSpec(
    pelvis="pelvis",
    torso="torso",
    feet=("left_foot", "right_foot"),
    hands=("left_hand", "right_hand"),
    leg_roots=("left_leg", "right_leg"),
    leg_joints=tuple(
        f"{s}_{j}" for s in ("left", "right") for j in ("hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll")
    ),
    palm_offsets=((0.17, 0.0, 0.0), (0.17, 0.0, 0.0)),
)
OBJECT_BODIES = ("object/box", "pole/pole")
POLE_HALF_X = 0.02
PALM_X = 0.25 + 0.17  # palm centre ahead of the shoulder at the neutral pose
PALM_RADIUS = 0.03


def build() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(XML)


def standing(model: mujoco.MjModel, frames: int) -> np.ndarray:
    """Neutral standing pose repeated over time (soles exactly on the floor, object out of reach)."""
    return np.tile(model.qpos0, (frames, 1))


# ----- trajectory-solver fixtures ----------------------------------------------------------------
def robot_spec(model: mujoco.MjModel):
    from human2robot.trajopt.robot import RobotSpec

    def joint_names(parts):
        return tuple(f"{s}_{p}" for s in ("left", "right") for p in parts)

    legs = joint_names(("hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll"))
    arms = joint_names(("shoulder_pitch", "shoulder_roll", "elbow"))
    waist = ("waist_pitch",)
    keypoints = {"pelvis": ("pelvis", (0.0, 0.0, 0.0)), "chest": ("torso", (0.0, 0.0, 0.08))}
    for s in ("left", "right"):
        keypoints[f"{s}_shoulder"] = (f"{s}_upper_arm", (0.0, 0.0, 0.0))
        keypoints[f"{s}_elbow"] = (f"{s}_hand", (0.0, 0.0, 0.0))
        keypoints[f"{s}_wrist"] = (f"{s}_hand", (0.17, 0.0, 0.0))
        keypoints[f"{s}_hip"] = (f"{s}_leg", (0.0, 0.0, 0.0))
        keypoints[f"{s}_knee"] = (f"{s}_shin", (0.0, 0.0, 0.0))
        keypoints[f"{s}_ankle"] = (f"{s}_foot", (0.0, 0.0, 0.0))
        keypoints[f"{s}_foot"] = (f"{s}_foot", (0.10, 0.0, -0.05))
    sole = np.array([[0.10, 0.03, -0.03], [0.10, -0.03, -0.03], [-0.05, 0.03, -0.03], [-0.05, -0.03, -0.03]])
    names = waist + arms + legs
    ranges = {n: model.joint("robot/" + n).range for n in names}
    return RobotSpec(
        prefix="robot/",
        pelvis="pelvis",
        torso="torso",
        feet=("left_foot", "right_foot"),
        wrists=("left_hand", "right_hand"),
        leg_joints=legs,
        waist_joints=waist,
        arm_joints=arms,
        keypoints=keypoints,
        sole_points=(sole, sole),
        sole_radii=(np.full(4, 0.02), np.full(4, 0.02)),
        joint_lower={n: float(r[0]) for n, r in ranges.items()},
        joint_upper={n: float(r[1]) for n, r in ranges.items()},
        joint_speed={n: 12.0 for n in names},
    )


def scene_policy(frames: int) -> dict:
    regions = [
        {"id": "ground", "geoms": ["terrain"]},
        {"id": "object", "bodies": list(OBJECT_BODIES)},
        {"id": "left_foot", "subtrees": ["robot/left_foot"]},
        {"id": "right_foot", "subtrees": ["robot/right_foot"]},
    ]
    rule = {"mode": "allow", "clearance_m": 0.0, "penetration_tolerance_m": 0.001, "phases": ["all"]}
    return {
        "task": {"regions": regions, "timeline": {"frames": frames, "fps": 50.0}},
        "program": {
            "phases": [{"id": "all", "start": 0, "end": frames}],
            "default_clearance_m": 0.003,
            "contacts": [
                {"id": "left_foot_ground", "a": "left_foot", "b": "ground", **rule},
                {"id": "right_foot_ground", "a": "right_foot", "b": "ground", **rule},
            ],
        },
    }


def standing_targets(model: mujoco.MjModel, robot, frames: int, fps: float = 50.0, pose: dict | None = None):
    """Targets that a static standing pose satisfies exactly (``pose``: joint name -> angle overrides)."""
    from human2robot.trajopt.robot import KEYPOINTS, LIMBS
    from human2robot.trajopt.terms import Targets

    q = standing(model, frames)
    for name, angle in (pose or {}).items():
        q[:, model.joint("robot/" + name).qposadr[0]] = angle
    sweep = robot.sweep(q, jacobians=False, contacts=False)
    kp = robot.keypoints(q)
    limbs = np.stack(
        [kp[:, KEYPOINTS.index(b)] - kp[:, KEYPOINTS.index(a)] for a, b in LIMBS], axis=1
    )
    limbs /= np.linalg.norm(limbs, axis=2, keepdims=True)
    feet, wrists = list(robot.feet), list(robot.wrists)
    return Targets(
        fps=fps,
        qpos=q,
        wrist_pos=sweep.pos[:, wrists].copy(),
        wrist_rot=sweep.rot[:, wrists].copy(),
        hand_active=np.zeros((frames, 2), bool),
        hand_unreliable=np.zeros((frames, 2), bool),
        hand_source=np.tile(np.arange(frames)[:, None], (1, 2)),
        stance=np.ones((frames, 2), bool),
        foot_pos=sweep.pos[:, feet].copy(),
        foot_yaw=np.zeros((frames, 2)),
        foot_clearance=np.zeros((frames, 2)),
        pelvis_pos=kp[:, 0].copy(),
        pelvis_yaw=np.zeros(frames),
        torso_yaw=np.zeros(frames),
        limb_dir=limbs,
        ankle_height=sweep.pos[0, feet, 2].copy(),
        neutral=q[0, robot.qadr].copy(),
    )
