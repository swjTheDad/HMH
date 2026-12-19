"""One typed configuration for the whole-trajectory solver.

Every weight is written as the scale ``sigma`` of a physical tolerance: a residual is an error
divided by its sigma, so all rows are dimensionless and comparable. Lengths are metres, angles
radians, time seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .collision import CollisionConfig


@dataclass(frozen=True)
class Smoothness:
    """Acceleration and jerk scales per coordinate group."""

    root_lin_acc: float = 4.0
    root_ang_acc: float = 12.0
    leg_acc: float = 14.0
    waist_acc: float = 14.0
    arm_acc: float = 160.0
    root_lin_jerk: float = 60.0
    root_ang_jerk: float = 200.0
    leg_jerk: float = 220.0
    waist_jerk: float = 220.0
    arm_jerk: float = 3500.0
    # Terminal velocity scales (m/s or rad/s) ramped over the final ``terminal_vel_frames`` steps
    # so the trajectory settles calmly without 6-12 rad/s end-of-clip spikes.
    terminal_vel_frames: int = 6
    terminal_vel_root: float = 0.03
    terminal_vel_joint: float = 0.08


@dataclass(frozen=True)
class TrajOptConfig:
    # Hands: wrists follow the hand solution. Tight while the hand holds the object, loose otherwise,
    # blended over `contact_ramp_s`. The pull of a wrist (cost per metre of error) is bounded by
    # `wrist_pull`: a reach the robot cannot make costs millimetres at the hand and never a foot, a
    # joint limit or a clearance. A holding hand reaches the bound after 3 mm, a free hand after 1.2 m.
    wrist_pos_contact: float = 0.001
    wrist_rot_contact: float = 0.004
    wrist_pos_free: float = 0.04
    wrist_rot_free: float = 0.20
    wrist_unreliable_free_scale: float = 3.0
    contact_ramp_s: float = 0.20
    wrist_pull: float = 3000.0
    # A wrist target that accelerates beyond what a limb does while holding something is a jump
    # between two hand solutions, not a target. Around it a holding hand keeps the nearest attainable
    # grasp on the object; the frames are reported.
    wrist_target_max_acc: float = 50.0
    wrist_target_max_ang_acc: float = 400.0
    wrist_target_bridge_s: float = 0.10
    grasp_approach_s: float = 0.30

    # Feet: a stance foot is flat on the floor and does not move between consecutive stance frames.
    # These rows are the stiffest of the problem; nothing with a bounded pull can move them visibly.
    stance_height: float = 0.0003
    stance_flat: float = 0.001
    stance_slip: float = 0.0001
    stance_yaw_slip: float = 0.0005
    # Footholds follow the human's loosely, and count once per stance: the robot's reach is not
    # the human's, so it may stand elsewhere. A swinging foot follows the human's height closely and
    # its path over the floor loosely (the path has to connect the robot's own footholds).
    foothold_pos: float = 0.05
    foothold_yaw: float = 0.30
    swing_pos_xy: float = 0.10
    swing_pos_z: float = 0.015
    swing_flat: float = 0.15
    swing_yaw: float = 0.30
    swing_clearance: float = 0.003
    swing_apex: float = 0.03
    floor: float = 0.001
    # A swing that lands within this distance and turn of its take-off is reconstruction noise, not a step.
    step_min_travel: float = 0.05
    step_min_turn: float = 0.15

    # Posture: follow the human loosely. A low reach is shared between squatting below the human's
    # pelvis height and tilting the torso beyond `torso_tilt_limit`; both are charged quadratically,
    # and the ratio of the two scales sets the split (0.47 m of torso per unit of cosine against
    # metres of pelvis height). Neither is a wall, so the optimum is an interior posture rather
    # than one pressed against a joint limit.
    pelvis_xy: float = 0.10
    pelvis_height: float = 0.05
    pelvis_height_below: float = 0.22
    pelvis_heading: float = 0.25
    pelvis_roll: float = 0.08
    torso_heading: float = 0.35
    torso_upright: float = 0.60
    torso_tilt_limit: float = 0.75  # 43 deg
    torso_tilt: float = 0.018  # cosine units beyond the limit
    limb_direction_leg: float = 0.80
    limb_direction_arm: float = 0.55
    joint_neutral: float = 2.5
    waist_neutral: float = 0.6
    # Anatomical hip-yaw comfort prevents 80-150 deg leg twists when noisy foot headings flip.
    hip_yaw_neutral: float = 0.55
    hip_yaw_comfort_rad: float = 0.6109  # 35 deg onset
    hip_yaw_comfort: float = 0.14
    # Natural relaxed posture for non-holding arms (prevents behind-the-back monocular noise artifacts).
    free_arm_neutral: float = 1.2
    free_shoulder_back_limit: float = 0.55  # ~31.5 deg max backward shoulder pitch when not holding
    free_shoulder_back: float = 0.12

    # Balance is the distance of the motion to a balanced one (see `trajopt.balance`): to the nearest
    # centre-of-mass path whose zero-moment point keeps `zmp_margin` from the sole edge, as the gate
    # metric measures it. `zmp` is the scale of a margin violation in that plan, `com_follow` and
    # `com_acceleration` what a deviation from the plan costs, `balance_weight` the whole term: at
    # 10, being 5 cm from balance pulls with 200 per metre, far below a holding hand's 3000.
    zmp_margin: float = 0.036
    zmp: float = 0.003
    com_follow: float = 0.05
    com_acceleration: float = 0.5
    balance_weight: float = 18.0
    # Quasi-static CoM inward margin during stand, squat dwell, and terminal settle.
    static_com_margin: float = 0.012
    static_com_sigma: float = 0.025
    static_speed_thresh: float = 0.10

    # Limits and collision.
    joint_limit_margin: float = 0.004
    joint_limit: float = 0.0015
    joint_comfort_zone: float = 0.35
    joint_comfort: float = 0.15
    joint_speed_fraction: float = 0.95
    joint_speed: float = 0.05
    collision: float = 0.001
    collision_config: CollisionConfig = field(default_factory=CollisionConfig)
    smoothness: Smoothness = field(default_factory=Smoothness)

    # Solver. Tight tolerances are reached by continuation: each stage relaxes them by a factor, so
    # early iterations take large steps on a well-conditioned problem and late ones only polish.
    continuation: tuple[float, ...] = (30.0, 8.0, 2.5, 1.0)
    stage_iterations: int = 14
    final_iterations: int = 40
    relative_tolerance: float = 1e-4
    initial_damping: float = 1e-2
    stall_damping: float = 1e-4
    maximum_damping: float = 1e6
    max_step: float = 0.2
    # Priorities. The solve above is one compromise between everything. Where it leaves a holding
    # hand off its target by more than `priority_tolerance`, a last stage gives hands, feet, limits and
    # clearances what they need and replaces balance and posture by staying close to that compromise.
    priority_tolerance: float = 0.0015
    priority_iterations: int = 15
    proximity_lin: float = 0.01
    proximity_ang: float = 0.02

    TIGHT = (
        "wrist_pos_contact", "wrist_rot_contact", "stance_height", "stance_flat", "stance_slip",
        "stance_yaw_slip", "floor", "swing_clearance", "joint_limit", "collision",
    )  # fmt: skip

    def relaxed(self, factor: float) -> TrajOptConfig:
        """A copy whose tight tolerances are multiplied by ``factor`` (1 returns the config itself)."""
        if factor == 1.0:
            return self
        return replace(self, **{name: getattr(self, name) * factor for name in self.TIGHT})
