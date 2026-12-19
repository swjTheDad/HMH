"""Whole-trajectory solver on the toy biped: derivatives, feasibility of the standing pose, and behaviour."""

import numpy as np
import pytest
import toy_robot

from human2robot.metrics.stage_a import StageAClip, evaluate
from human2robot.trajopt import collision
from human2robot.trajopt.config import TrajOptConfig
from human2robot.trajopt.robot import Robot, difference_jacobians
from human2robot.trajopt.solver import balance_lever, solve
from human2robot.trajopt.terms import assemble, assemble_by_group, contact_weight

T = 30


@pytest.fixture
def scene():
    model = toy_robot.build()
    robot = Robot(model, toy_robot.robot_spec(model))
    return model, robot, toy_robot.standing_targets(model, robot, T)


def cost_at(robot, targets, config, qpos, full=False, lever=None):
    sweep = robot.sweep(qpos, jacobians=True, contacts=full)
    return assemble(robot, sweep, targets, config, qpos, lever=lever)


def test_contact_weight_is_one_on_contact_and_fades_smoothly():
    active = np.zeros(40, bool)
    active[15:25] = True
    w = contact_weight(active, ramp_frames=5)
    assert np.all(w[15:25] == 1.0) and w[0] == 0.0 and w[39] == 0.0
    assert np.all(np.diff(w[:16]) >= 0) and np.all(np.diff(w[24:]) <= 0)
    assert np.all(contact_weight(np.zeros(5, bool), 5) == 0.0)


def test_difference_jacobians_match_finite_differences(scene):
    _, robot, targets = scene
    rng = np.random.default_rng(0)
    q = robot.integrate(targets.qpos[:2], 0.2 * rng.normal(size=(2, robot.dim)))
    v = robot.difference(q)
    b, a = difference_jacobians(v)
    eps = 1e-6
    for frame, analytic in ((0, b[0]), (1, a[0])):
        numeric = np.empty((robot.dim, robot.dim))
        for k in range(robot.dim):
            step = np.zeros((2, robot.dim))
            step[frame, k] = eps
            numeric[:, k] = (robot.difference(robot.integrate(q, step))[0] - v[0]) / eps
        assert analytic == pytest.approx(numeric, abs=2e-2)  # first order in the 0.2 rad rotation step


def test_standing_pose_has_zero_cost(scene):
    _, robot, targets = scene
    system, terms = cost_at(robot, targets, TrajOptConfig(), targets.qpos)
    assert system.cost == pytest.approx(0.0, abs=1e-12), terms


BENT = {f"{s}_{j}": a for s in ("left", "right") for j, a in (("hip_pitch", -0.4), ("knee", 0.8), ("ankle_pitch", -0.4))}


def test_gradient_matches_finite_differences_term_by_term():
    """Each term group's gradient is the derivative of its own cost.

    Checked group by group: a stiff group would otherwise hide an error in a soft one. The
    configuration sits strictly inside the joint ranges (the retraction clips at the limits) and
    the targets activate the hinges, the speed limit, the Huber regions, balance and collision rows.
    """
    model = toy_robot.build()
    robot = Robot(model, toy_robot.robot_spec(model))
    targets = toy_robot.standing_targets(model, robot, T, pose=BENT)
    collision.attach(robot, toy_robot.scene_policy(T), toy_robot.OBJECT_BODIES, ("left_leg", "right_leg"))
    rng = np.random.default_rng(1)
    config = TrajOptConfig()
    q = robot.integrate(targets.qpos, 0.03 * rng.normal(size=(T, robot.dim)))
    q[:, 2] -= 0.004  # soles below the floor
    q[12, 6 + 3] += 0.3  # one fast elbow frame: joint speed row
    q[:, model.joint("robot/waist_pitch").qposadr[0]] += 0.9  # torso beyond its tilt limit
    targets.stance[10:20, 0] = False
    targets.hand_active[5:15, 1] = True
    targets.wrist_pos[:, 1, 0] += 0.02
    targets.pelvis_pos[:, 1] += 0.01
    adr = int(model.joint("object/free").qposadr[0])
    q[:, adr : adr + 3] = [0.07 + 0.03 + 0.004, 0.0, 0.57]  # box 4 mm in front of the pelvis: inside the margin
    targets.qpos = q.copy()

    q[:, 0] += 0.07 * np.sin(np.arange(T) / 3.0)  # the body sways: the zero-moment point leaves its margin
    targets.qpos = q.copy()
    lever = balance_lever(robot, targets, q)

    def groups(qpos):
        sweep = robot.sweep(qpos, jacobians=True, contacts=True)
        return assemble_by_group(robot, sweep, targets, config, qpos, lever=lever)

    base = groups(q)
    _, terms = cost_at(robot, targets, config, q, full=True, lever=lever)
    assert all(terms[k] > 0 for k in ("wrists", "stance", "slip", "swing", "floor", "pelvis", "limbs", "torso_tilt",
                                      "joint_speed", "acceleration", "jerk", "balance", "collision"))  # fmt: skip
    assert sum(g.cost for g in base.values()) == pytest.approx(sum(terms.values()), rel=1e-12)
    eps = 1e-6
    # Smoothness is first order in the frame-to-frame base rotation; balance is exact up to the
    # convergence of its plan; everything else is exact.
    tolerance = {"smoothness": 2e-2, "balance": 2e-3}
    for _ in range(3):
        direction = rng.normal(size=(T, robot.dim))
        plus, minus = groups(robot.integrate(q, eps * direction)), groups(robot.integrate(q, -eps * direction))
        for name, group in base.items():
            numeric = (plus[name].cost - minus[name].cost) / (2 * eps)
            analytic = float(np.sum(group.gradient * direction))
            assert analytic == pytest.approx(numeric, rel=tolerance.get(name, 1e-4), abs=1e-3), name


def test_solver_recovers_standing_from_a_perturbed_start(scene):
    model, robot, targets = scene
    rng = np.random.default_rng(2)
    targets.qpos = robot.integrate(targets.qpos, 0.05 * rng.normal(size=(T, robot.dim)))
    result = solve(robot, targets)
    assert result.converged and result.cost < 1e-6
    costs = [h["cost"] for h in result.history if h["phase"] == "full"]
    assert all(b <= a + 1e-12 for a, b in zip(costs, costs[1:]))
    clip = StageAClip(model, result.qpos, 50.0, targets.stance, targets.hand_active, toy_robot.OBJECT_BODIES)
    metrics = evaluate(clip, toy_robot.SPEC)
    assert metrics["slip_grounded_cm_s"] < 0.05 and metrics["floor_pen_max_mm"] < 0.05
    assert metrics["foot_tilt_grounded_p95_deg"] < 0.05 and metrics["leg_jerk_rms"] < 5.0


def test_squat_reach_keeps_feet_planted_and_hands_on_target(scene):
    model, robot, targets = scene
    phase = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(T) / (T - 1))
    targets.pelvis_pos[:, 2] -= 0.06 * phase
    targets.wrist_pos[:, :, 2] -= 0.15 * phase[:, None]
    targets.hand_active[:] = True
    result = solve(robot, targets)
    sweep = robot.sweep(result.qpos, jacobians=False, contacts=False)
    wrist_error = np.linalg.norm(sweep.pos[:, list(robot.wrists)] - targets.wrist_pos, axis=2)
    assert wrist_error.max() < 0.002
    clip = StageAClip(model, result.qpos, 50.0, targets.stance, targets.hand_active, toy_robot.OBJECT_BODIES)
    metrics = evaluate(clip, toy_robot.SPEC)
    assert metrics["slip_grounded_cm_s"] < 0.1 and metrics["floor_pen_max_mm"] < 0.3
    assert metrics["foot_tilt_grounded_p95_deg"] < 0.2
    assert metrics["zmp_viol_pct"] == 0.0


def test_collision_rows_keep_the_pelvis_off_the_wall():
    """Feet planted short of a wall; the pelvis is asked to lean 2 cm into it and must stop in front."""
    model = toy_robot.build()
    robot = Robot(model, toy_robot.robot_spec(model))
    pose = {f"{s}_shoulder_pitch": np.pi / 2 for s in ("left", "right")}  # arms down, clear of the wall
    pose.update(BENT)
    targets = toy_robot.standing_targets(model, robot, T, pose=pose)
    collision.attach(robot, toy_robot.scene_policy(T), toy_robot.OBJECT_BODIES, ("left_leg", "right_leg"))
    sweep = robot.sweep(targets.qpos[:1], jacobians=False, contacts=False)
    toes = sweep.pos[0, robot.feet[0], 0] + 0.10 + 0.02  # front of the front sole spheres
    wall_face = 1.5 - 0.05
    shift = wall_face - 0.03 - toes  # toes 3 cm short of the wall
    targets.qpos[:, 0] += shift
    for array in (targets.pelvis_pos, targets.wrist_pos, targets.foot_pos):
        array[..., 0] += shift
    pelvis_front = targets.qpos[0, 0] + 0.07
    targets.pelvis_pos[:, 0] += (wall_face - pelvis_front) + 0.02
    config = TrajOptConfig()
    result = solve(robot, targets, config)
    clip = StageAClip(model, result.qpos, 50.0, targets.stance, targets.hand_active, toy_robot.OBJECT_BODIES)
    metrics = evaluate(clip, toy_robot.SPEC)
    assert metrics["env_pen_exact_max_mm"] == 0.0 and metrics["slip_grounded_cm_s"] < 0.1
    sweep = robot.sweep(result.qpos, jacobians=False, contacts=True)
    pelvis, wall = model.geom("robot/pelvis_g").id, model.geom("wall/wall_g").id
    rows = (sweep.contact_geoms == pelvis).any(axis=1) & (sweep.contact_geoms == wall).any(axis=1)
    assert rows.any()
    required = 0.003 + config.collision_config.safety_m
    assert sweep.contact_distance[rows].min() > required - 0.002
    assert result.terms["collision"] > 0.0  # the lean is not met exactly, and that is reported


def test_a_joint_on_its_limit_is_a_bound_and_does_not_stall_the_solve():
    """Knee limits that exclude the straight standing pose: the knees end on the limit, the rest adapts."""
    model = toy_robot.build()
    spec = toy_robot.robot_spec(model)
    for knee in ("left_knee", "right_knee"):
        spec.joint_lower[knee] = 0.3
    robot = Robot(model, spec)
    targets = toy_robot.standing_targets(model, robot, T)  # asks for straight knees
    config = TrajOptConfig()
    result = solve(robot, targets, config)
    knees = result.qpos[:, [model.joint(f"robot/{k}").qposadr[0] for k in ("left_knee", "right_knee")]]
    assert result.converged
    assert knees.min() >= 0.3 and knees.max() < 0.3 + 0.02
    costs = [h["cost"] for h in result.history if h["phase"] == "full"]
    assert all(b <= a + 1e-9 for a, b in zip(costs, costs[1:]))
    clip = StageAClip(model, result.qpos, 50.0, targets.stance, targets.hand_active, toy_robot.OBJECT_BODIES)
    metrics = evaluate(clip, toy_robot.SPEC)
    assert metrics["slip_grounded_cm_s"] < 0.1 and metrics["foot_tilt_grounded_p95_deg"] < 0.2
    # Blocked coordinates are exactly those on the limit that the cost still pushes outward.
    system, _ = cost_at(robot, targets, config, result.qpos, full=True, lever=balance_lever(robot, targets, result.qpos))
    blocked = robot.blocked(result.qpos, system.gradient)
    assert not blocked[:, :6].any()
    assert blocked.any() == bool((knees <= 0.3).any())


def test_retraction_keeps_pinned_end_effectors_on_their_first_order_pose():
    model = toy_robot.build()
    robot = Robot(model, toy_robot.robot_spec(model))
    targets = toy_robot.standing_targets(model, robot, 6, pose=BENT)
    rng = np.random.default_rng(5)
    q = targets.qpos
    sweep = robot.sweep(q, jacobians=True, contacts=False)
    step = np.zeros((6, robot.dim))
    step[:, :3] = 0.03 * rng.normal(size=(6, 3))  # the pelvis moves and turns,
    step[:, 3:6] = 0.08 * rng.normal(size=(6, 3))
    step[:, robot.columns["legs"]] = 0.08 * rng.normal(size=(6, len(robot.columns["legs"])))  # the legs follow
    foot = robot.feet[0]
    predicted = sweep.pos[:, foot] + np.einsum("tij,tj->ti", sweep.jacp[:, foot], step)
    mask = np.array([True, True, True, False, False, False])

    def error(qpos):
        return np.linalg.norm(robot.sweep(qpos, jacobians=False, contacts=False).pos[:, foot] - predicted, axis=1)

    plain = error(robot.integrate(q, step))
    pinned = error(robot.retract(q, step, sweep, [(foot, mask)]))
    assert plain[:3].min() > 1e-3  # second-order drift: millimetres
    assert np.all(pinned[:3] < 0.05 * plain[:3])  # put back on the predicted position
    assert pinned[3:] == pytest.approx(plain[3:], abs=1e-12)  # unpinned frames are plain integration
