"""The collision world reads the scene policy the way the scene audit does."""

import numpy as np
import toy_robot

from human2robot.trajopt import collision
from human2robot.trajopt.robot import Robot

T = 20
SAFETY = collision.CollisionConfig().safety_m


def world():
    model = toy_robot.build()
    robot = Robot(model, toy_robot.robot_spec(model))
    policy = toy_robot.scene_policy(T)
    policy["task"]["regions"] += [
        {"id": "left_hand", "subtrees": ["robot/left_hand"]},
        {"id": "pelvis", "bodies": ["robot/pelvis"]},
    ]
    policy["program"]["phases"] = [{"id": "reach", "start": 0, "end": 10}, {"id": "hold", "start": 10, "end": T}]
    for rule in policy["program"]["contacts"]:
        rule["phases"] = ["reach", "hold"]
    base = {"clearance_m": 0.0, "penetration_tolerance_m": 0.0}
    policy["program"]["contacts"] += [
        {"id": "free", "a": "left_hand", "b": "object", "mode": "avoid", "phases": ["reach"], **base},
        {"id": "grasp", "a": "left_hand", "b": "object", "mode": "allow", "phases": ["hold"],
         "clearance_m": 0.0, "penetration_tolerance_m": 0.002},
        {"id": "self", "a": "left_hand", "b": "pelvis", "mode": "avoid", "phases": ["reach", "hold"], **base},
    ]  # fmt: skip
    built = collision.attach(robot, policy, toy_robot.OBJECT_BODIES, ("left_leg", "right_leg"))
    return model, robot, built


def test_rules_replace_the_default_clearance_and_allowed_contacts_have_a_depth():
    model, _, built = world()
    geom = {n: model.geom(n).id for n in (
        "robot/left_palm", "robot/right_palm", "robot/pelvis_g", "robot/left_thigh", "robot/left_sole0",
        "object/box_g", "wall/wall_g", "terrain",
    )}  # fmt: skip
    required = built.required_distance
    assert required(geom["robot/pelvis_g"], geom["wall/wall_g"], "reach") == 0.003 + SAFETY  # no rule: default
    assert required(geom["robot/left_palm"], geom["robot/pelvis_g"], "hold") == SAFETY  # rule with zero clearance
    assert required(geom["robot/left_palm"], geom["object/box_g"], "reach") == SAFETY
    assert required(geom["robot/left_palm"], geom["object/box_g"], "hold") == -0.002  # allowed, 2 mm deep
    assert required(geom["robot/right_palm"], geom["object/box_g"], "hold") == 0.003 + SAFETY
    assert required(geom["robot/left_thigh"], geom["object/box_g"], "hold") == 0.02  # legs keep real distance
    assert required(geom["robot/left_sole0"], geom["terrain"], "hold") is None  # stance rows own the soles
    assert required(geom["object/box_g"], geom["wall/wall_g"], "hold") is None  # not the robot's business


def near_box(model, robot):
    """Standing, with the box 5 mm in front of the left palm; returns qpos and the two geom ids."""
    qpos = toy_robot.standing(model, T)
    sweep = robot.sweep(qpos[:1], jacobians=False, contacts=False)
    palm = sweep.pos[0, robot.wrists[0]] + sweep.rot[0, robot.wrists[0]] @ np.array([0.17, 0.0, 0.0])
    adr = int(model.joint("object/free").qposadr[0])
    qpos[:, adr : adr + 3] = palm + [0.03 + 0.03 + 0.005, 0.0, 0.0]
    return qpos, model.geom("robot/left_palm").id, model.geom("object/box_g").id


def test_rows_carry_the_requirement_of_their_phase():
    model, robot, _ = world()
    qpos, left, box = near_box(model, robot)
    sweep = robot.sweep(qpos, jacobians=True, contacts=True)
    rows = (sweep.contact_geoms == left).any(axis=1) & (sweep.contact_geoms == box).any(axis=1)
    assert sorted(sweep.contact_frame[rows].tolist()) == list(range(T))
    assert np.allclose(sweep.contact_distance[rows], 0.005, atol=1e-6)
    reaching = sweep.contact_frame[rows] < 10
    assert np.allclose(sweep.contact_margin[rows][reaching], SAFETY)  # free hand: stay clear
    assert np.allclose(sweep.contact_margin[rows][~reaching], -0.002)  # grasp phase: contact allowed, 2 mm deep


def test_holding_hand_keeps_the_reviewed_penetration_limit():
    model, robot, _ = world()
    qpos, left, box = near_box(model, robot)
    sweep = robot.sweep(qpos, jacobians=True, contacts=True)
    rows = (sweep.contact_geoms == left).any(axis=1) & (sweep.contact_geoms == box).any(axis=1)
    assert rows.sum() == T
    assert np.all(sweep.contact_margin[rows & (sweep.contact_frame >= 10)] == -0.002)
