"""Gate metrics on a toy robot with analytically known answers."""

import numpy as np
import pytest
import toy_robot

from human2robot.metrics import gates
from human2robot.metrics.stage_a import StageAClip, evaluate, signed_distance_to_hull

FPS = 50.0
T = 24


def run(model, qpos, stance=None, active=None, **kwargs):
    stance = np.ones((len(qpos), 2)) if stance is None else stance
    active = np.zeros((len(qpos), 2), bool) if active is None else active
    clip = StageAClip(model, qpos, FPS, stance, active, toy_robot.OBJECT_BODIES, **kwargs)
    return evaluate(clip, toy_robot.SPEC)


@pytest.fixture(scope="module")
def model():
    return toy_robot.build()


def object_adr(model):
    return int(model.joint("object/free").qposadr[0])


def test_signed_distance_to_hull():
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    assert signed_distance_to_hull(np.array([0.5, 0.5]), square) == pytest.approx(0.5)
    assert signed_distance_to_hull(np.array([0.5, 0.1]), square) == pytest.approx(0.1)
    assert signed_distance_to_hull(np.array([1.3, 0.5]), square) == pytest.approx(-0.3)
    assert signed_distance_to_hull(np.array([2.0, 2.0]), square) == pytest.approx(-np.sqrt(2))
    assert signed_distance_to_hull(np.array([0.0, 0.0]), np.zeros((0, 2))) == -1.0


def test_static_standing_is_clean(model):
    m = run(model, toy_robot.standing(model, T))
    for key in ("env_pen_max_mm", "self_pen_max_mm", "lb_obj_pen_mm", "floor_pen_max_mm", "hand_pen_max_mm"):
        assert m[key] == 0.0, key
    assert m["slip_cm_s"] == 0.0 and m["slip_grounded_cm_s"] == 0.0
    assert m["foot_tilt_p95_deg"] == pytest.approx(0.0, abs=1e-6)
    assert m["leg_jerk_rms"] == 0.0 and m["pel_roll_max_deg"] == 0.0 and m["tor_max_deg"] == 0.0
    assert m["zmp_med_mm"] > 0.0 and m["zmp_viol_pct"] == 0.0 and m["com_viol_pct"] == 0.0
    assert m["sw_min_m"] == pytest.approx(0.2, abs=1e-3)


def test_floor_penetration_is_the_sink_depth(model):
    q = toy_robot.standing(model, T)
    q[:, 2] -= 0.005
    assert run(model, q)["floor_pen_max_mm"] == pytest.approx(5.0, abs=0.01)


@pytest.mark.parametrize("center", [[.6, .16, .023], [1.427, .16, .8]])
def test_measured_object_overlaps_terrain_or_welded_wall_with_clear_robot(model, center):
    q = toy_robot.standing(model, T)
    adr = object_adr(model)
    q[-1, adr : adr + 3] = center
    scores = run(model, q)
    assert scores["object_static_pen_exact_max_mm"] == pytest.approx(7.0, abs=0.01)
    assert scores["env_pen_exact_max_mm"] == scores["floor_pen_max_mm"] == 0.0


def test_environment_penetration_of_a_palm(model):
    q = toy_robot.standing(model, T)
    wall_face = 1.5 - 0.05
    q[:, 0] = wall_face + 0.004 - toy_robot.PALM_RADIUS - toy_robot.PALM_X
    m = run(model, q)
    assert m["env_pen_max_mm"] == pytest.approx(4.0, abs=0.05)
    assert m["self_pen_max_mm"] == 0.0


def test_grounded_slip_does_not_trust_declared_stance(model):
    q = toy_robot.standing(model, T)
    q[:, 0] = 0.02 * np.arange(T) / FPS  # the whole robot slides forward at 2 cm/s on its soles
    declared_swing = np.zeros((T, 2))
    m = run(model, q, stance=declared_swing)
    assert m["slip_cm_s"] == 0.0  # the declared-stance metric sees nothing
    assert m["slip_grounded_cm_s"] == pytest.approx(2.0, abs=0.01)
    assert m["grounded_frame_pct"] == 100.0


def test_pivoting_on_the_spot_counts_as_grounded_slip(model):
    q = toy_robot.standing(model, T)
    yaw = 0.2 * np.arange(T) / FPS
    q[:, 3], q[:, 6] = np.cos(yaw / 2), np.sin(yaw / 2)
    assert run(model, q)["slip_grounded_cm_s"] > 1.0


def test_hand_object_penetration_and_gap_only_on_active_frames(model):
    q = toy_robot.standing(model, T)
    adr = object_adr(model)
    palm = np.array([toy_robot.PALM_X, 0.16, 0.6 + 0.16 + 0.08])
    q[:, adr : adr + 3] = palm + [toy_robot.PALM_RADIUS + 0.03 - 0.002, 0, 0]  # 2 mm overlap with the box face
    active = np.zeros((T, 2), bool)
    assert run(model, q, active=active)["hand_pen_max_mm"] == 0.0
    active[:, 0] = True
    m = run(model, q, active=active)
    assert m["hand_pen_max_mm"] == pytest.approx(2.0, abs=0.05)
    assert m["hand_gap_med_mm"] == 0.0 and m["bimanual"] is False
    q[:, adr] += 0.007  # now a 5 mm gap
    m = run(model, q, active=active)
    assert m["hand_pen_max_mm"] == 0.0
    assert m["hand_gap_med_mm"] == pytest.approx(5.0, abs=0.05)


def test_exact_depth_on_an_elongated_convex_part(model):
    """A forearm capsule crossing a 0.9 m pole: the exact depth is the 3 mm overlap, whatever MPR reports."""
    q = toy_robot.standing(model, T)
    adr = int(model.joint("pole/free").qposadr[0])
    forearm_radius = 0.02
    shoulder = np.array([0.0, 0.16, 0.6 + 0.16 + 0.08])
    # Pole axis vertical, its +x face 3 mm inside the left forearm capsule (axis along +x from the elbow).
    q[:, adr : adr + 3] = shoulder + [0.25 + 0.06, forearm_radius + toy_robot.POLE_HALF_X + 0.01 - 0.003 - 0.01, 0.2]
    q[:, adr + 3 : adr + 7] = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]  # yaw 90 deg: pole x-face faces -y
    active = np.zeros((T, 2), bool)
    active[:, 0] = True
    m = run(model, q, active=active)
    assert m["hand_pen_exact_max_mm"] == pytest.approx(3.0, abs=0.2)
    assert m["hand_pen_max_mm"] >= m["hand_pen_exact_max_mm"] - 0.2


def test_lower_body_object_penetration(model):
    q = toy_robot.standing(model, T)
    adr = object_adr(model)
    q[:, adr : adr + 3] = [0.03 + 0.03 - 0.003, 0.1, 0.4]  # box face 3 mm inside the left thigh capsule
    m = run(model, q)
    assert m["lb_obj_pen_mm"] == pytest.approx(3.0, abs=0.05)
    assert m["env_pen_max_mm"] == 0.0


def test_leg_jerk_of_a_cubic_joint_trajectory(model):
    q = toy_robot.standing(model, T)
    a = 40.0
    t = np.arange(T) / FPS
    q[:, 2] += 0.2  # lift the robot so the swinging leg does not touch the floor
    q[:, int(model.joint("robot/left_hip_roll").qposadr[0])] = a * t**3
    m = run(model, q, stance=np.zeros((T, 2)))
    assert m["leg_jerk_rms"] == pytest.approx(6 * a / np.sqrt(len(toy_robot.SPEC.leg_joints)), abs=0.05)


def test_pelvis_roll_and_torso_tilt(model):
    q = toy_robot.standing(model, T)
    roll = np.deg2rad(10.0)
    q[:, 2] += 0.3
    q[:, 3], q[:, 4] = np.cos(roll / 2), np.sin(roll / 2)
    m = run(model, q, stance=np.zeros((T, 2)))
    assert m["pel_roll_max_deg"] == pytest.approx(10.0, abs=0.05)
    assert m["tor_max_deg"] == pytest.approx(10.0, abs=0.05)


def passing_metrics(**overrides):
    base = {
        "env_pen_max_mm": 0.0, "lb_obj_pen_mm": 0.0, "self_pen_max_mm": 1.0, "floor_pen_max_mm": 0.4,
        "hand_gap_med_mm": 0.0, "hand_pen_max_mm": 5.0, "slip_cm_s": 0.5, "slip_grounded_cm_s": 0.6,
        "foot_tilt_p95_deg": 0.1, "pel_roll_max_deg": 10.0, "leg_jerk_rms": 150.0, "zmp_med_mm": 35.0,
        "tor_max_deg": 40.0, "bimanual": False,
    }  # fmt: skip
    return {**base, **overrides}


def test_clip_gate_limits():
    assert not gates.failures(gates.check_clip("a", passing_metrics()))
    for key, bad in (
        ("env_pen_max_mm", 2.5), ("lb_obj_pen_mm", 0.01), ("self_pen_max_mm", 3.2), ("slip_grounded_cm_s", 1.2),
        ("foot_tilt_p95_deg", 1.5), ("pel_roll_max_deg", 19.0), ("leg_jerk_rms", 1100.0), ("zmp_med_mm", 0.0),
    ):  # fmt: skip
        failed = gates.failures(gates.check_clip("a", passing_metrics(**{key: bad})))
        assert [c.name for c in failed] == [key], key


def test_hand_penetration_limit_follows_contact_labels_not_names():
    assert gates.failures(gates.check_clip("x", passing_metrics(hand_pen_max_mm=9.0)))
    assert not gates.failures(gates.check_clip("x", passing_metrics(hand_pen_max_mm=9.0, bimanual=True)))
    assert gates.failures(gates.check_clip("x", passing_metrics(hand_pen_max_mm=12.5, bimanual=True)))


def test_suite_gate_means_and_strict_per_clip_zmp():
    clips = {"a": passing_metrics(zmp_med_mm=50.0), "b": passing_metrics(zmp_med_mm=12.0)}
    assert not gates.failures(gates.check_suite(clips))  # mean 31 >= 30 and both strictly positive
    clips["b"] = passing_metrics(zmp_med_mm=8.0)
    assert [c.name for c in gates.failures(gates.check_suite(clips))] == ["mean_zmp_med_mm"]
    clips = {"a": passing_metrics(leg_jerk_rms=100.0), "b": passing_metrics(leg_jerk_rms=300.0)}
    assert [c.name for c in gates.failures(gates.check_suite(clips))] == ["mean_leg_jerk_rms"]
    assert gates.failures(gates.check_suite({}))


def test_promotion_checks_the_unpadded_source_and_physical_reset():
    values = passing_metrics(env_pen_exact_max_mm=0., lb_obj_pen_exact_mm=0., self_pen_exact_max_mm=0.,
                             hand_pen_exact_max_mm=0., foot_tilt_grounded_p95_deg=.2)
    hand = {"position_error_mm": {"max": 1.}, "rotation_error_deg_max": 1.}
    report = {"synthetic_lead_in_frames": 40, "metrics": values, "source_metrics": dict(values, slip_grounded_cm_s=1.4),
              "solver": {"converged": True}, "validation": {"kinematic_scene_passed": True}, "object_preserved": True,
              "lead_in": {"start_frame": None}, "tracking": {"left": hand, "right": hand}}
    del report["source_metrics"]["hand_pen_exact_max_mm"]
    failed = {c.name for c in gates.failures(gates.check_report("new_room", report))}
    assert failed == {"source_slip_grounded_cm_s", "complete_geometry", "start_available"}
