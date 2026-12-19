"""Geometry and hard-bound regressions independent of any task name."""

from types import SimpleNamespace

import mujoco
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

from human2robot.retarget.gait.optimizer import Rows

from .collision import ConvexOracle, ConvexScenePolicy
from .geometry import project_initial_joint_velocity, select_continuous_branches
from .joint_bounds import arm_bounds
from .qp import constraint_correction, elastic_problem, solve_qp


def test_constraint_correction_recovers_descent_on_a_curved_feasible_surface():
    # A tangent step improves the objective on the unit circle, but a plain
    # large-penalty line search rejects its second-order constraint error.
    start, target = np.array([1.0, 0]), np.array([1.0, 1.0])
    trial = np.array([1.0, 0.1])
    penalty = 1000.0

    def merit(point):
        return 0.5 * np.sum((point - target) ** 2) + penalty * abs(point @ point - 1)

    assert merit(trial) > merit(start)
    con, hard = Rows(2), Rows(2)
    con.add([(0, 2 * trial[None])], [1 - trial @ trial])
    correction = constraint_correction(con, hard, [-0.1, -0.1], [0.1, 0.1], 2, penalty, 0.05)
    corrected = trial + correction
    assert np.max(abs(correction)) <= 0.05 + 1e-8
    assert abs(corrected @ corrected - 1) < 1e-4
    assert merit(corrected) < merit(start)


def test_anatomical_elbow_bounds_follow_robot_sign_and_configuration():
    joints = [
        SimpleNamespace(name="left_elbow_joint", qpos_address=0, lower=-1.0, upper=2.0),
        SimpleNamespace(name="right_elbow_joint", qpos_address=1, lower=-2.0, upper=1.0),
    ]
    backend = SimpleNamespace(
        model=SimpleNamespace(qpos0=np.zeros(2)),
        config=SimpleNamespace(
            enforce_arm_elbow_hyperextension_constraint=True, arm_elbow_hyperextension_limit_rad=0.1
        ),
    )
    lo, hi = arm_bounds(backend, joints)
    np.testing.assert_allclose(lo, [-0.1, -2.0])
    np.testing.assert_allclose(hi, [2.0, 0.1])
    backend.config.enforce_arm_elbow_hyperextension_constraint = False
    lo, hi = arm_bounds(backend, joints)
    np.testing.assert_allclose(lo, [-1.0, -2.0])
    np.testing.assert_allclose(hi, [2.0, 1.0])


def test_exact_restoration_satisfies_bound_without_quadratic_penalty_bias():
    # Minimize (x-1)^2 / 2 with x <= 0. Finite L2 penalty buys a residual;
    # an L1 penalty above the multiplier recovers the actual constraint.
    one = sparse.eye(1, format="csc")
    empty = sparse.csc_matrix((0, 1))
    values = []
    for exact in (False, True):
        problem = elastic_problem(
            one,
            np.ones(1),
            one,
            [-np.inf],
            [0],
            empty,
            [],
            [],
            [-2],
            [2],
            0.1 * one,
            10,
            exact=exact,
        )
        values.append(solve_qp(*problem).x[0])
    assert values[0] > 0.08
    assert abs(values[1]) < 1e-7


def test_signed_distance_and_witness_gradient_in_and_out_of_collision():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="box" size=".5 .5 .5"/>'
        '<body pos=".9 0 0"><freejoint/><geom type="box" size=".5 .5 .5"/>'
        "</body></worldbody></mujoco>"
    )
    data = mujoco.MjData(model)
    oracle = ConvexOracle(model, [(0, 1)])
    for x in (0.9, 1.1):
        distances = []
        for offset in (0, 1e-5):
            data.qpos[0] = x + offset
            mujoco.mj_forward(model, data)
            oracle.update(data)
            distance, witness = oracle.distance(0, 1)
            distances.append(distance)
            if offset == 0:
                normal = (
                    np.sign(distance)
                    * (witness[:3] - witness[3:])
                    / np.linalg.norm(witness[:3] - witness[3:])
                )
                derivative = normal @ np.array([-1, 0, 0])
        np.testing.assert_allclose(distances[0], x - 1, atol=1e-8)
        np.testing.assert_allclose((distances[1] - distances[0]) / 1e-5, derivative, atol=1e-8)


def test_floor_support_is_exact_for_a_tilted_box():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="plane" size="0 0 .1"/>'
        '<body pos="0 0 .3" quat=".9238795325 .3826834324 0 0">'
        '<freejoint/><geom type="box" size=".1 .2 .3"/></body></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    oracle = ConvexOracle(model, [(0, 1)])
    oracle.update(data)
    distance, _ = oracle.distance(0, 1)
    expected = 0.3 - np.abs(data.geom_xmat[1].reshape(3, 3)[2]) @ model.geom_size[1]
    np.testing.assert_allclose(distance, expected, atol=1e-12)


def test_qp_respects_hard_velocity_even_when_target_requests_a_jump():
    # Two adjacent joint positions, a target requesting a 2-rad jump, and a
    # 4 rad/s physical bound. The time step changes the allowed displacement.
    for fps in (24, 48):
        P = sparse.eye(2, format="csc")
        q = np.array([0, -2.0])
        A = sparse.csc_matrix([[1.0, 0], [-1.0, 1]])
        result = solve_qp(P, q, A, [0, -4 / fps], [0, 4 / fps])
        assert abs(result.x[0]) < 1e-8
        assert abs(result.x[1] - result.x[0]) * fps <= 4 + 1e-6


def test_initial_projection_repairs_an_ik_branch_jump_and_preserves_feasible_seed():
    joint = SimpleNamespace(name="hinge", qpos_address=7, lower=-2.0, upper=2.0)
    backend = SimpleNamespace(joints=[joint])
    seed = np.zeros((30, 8))
    seed[:, 7] = np.r_[np.ones(15), -np.ones(15)]
    result = project_initial_joint_velocity(backend, seed, 24, 4)
    assert np.max(np.abs(np.diff(result[:, 7]))) * 24 < 4.00001
    assert np.all(np.abs(result[:, 7]) <= 2)
    np.testing.assert_array_equal(seed[:, :7], result[:, :7])
    again = project_initial_joint_velocity(backend, result, 24, 4.00001)
    np.testing.assert_array_equal(result, again)


def test_initial_root_projection_repairs_hard_velocity_infeasibility():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>'
    )
    source = np.tile(model.qpos0, (30, 1))
    source[15:, :3] = [1, -2, 0.4]
    source[15:, 3:7] = Rotation.from_euler("xyz", [1.2, -0.7, 2.8]).as_quat(scalar_first=True)
    result = project_initial_joint_velocity(
        SimpleNamespace(joints=[]), source, 50, 25, root_linear_limit=8, root_angular_limit=15
    )
    velocities = np.zeros((29, 6))
    for t in range(29):
        mujoco.mj_differentiatePos(model, velocities[t], 0.02, result[t], result[t + 1])
    assert abs(velocities[:, :3]).max() <= 8 / np.sqrt(3) + 1e-5
    assert abs(velocities[:, 3:]).max() <= 15 / np.sqrt(3) + 1e-8
    np.testing.assert_allclose(np.linalg.norm(result[:, 3:7], axis=1), 1, atol=1e-14)
    # A feasible source is unchanged, including quaternion representation.
    again = project_initial_joint_velocity(
        SimpleNamespace(joints=[]), result, 50, 25, root_linear_limit=8.00002, root_angular_limit=15.00002
    )
    np.testing.assert_array_equal(result, again)


def test_aabb_broadphase_keeps_nearby_rotated_geometry():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="box" size=".2 .3 .4"/>'
        '<body><freejoint/><geom type="box" size=".1 .4 .2"/></body>'
        "</worldbody></mujoco>"
    )
    data = mujoco.MjData(model)
    original = SimpleNamespace(
        model=model,
        data=data,
        pairs=[(0, 1)],
        pair_array=np.array([[0, 1]]),
        program={"default_clearance_m": 0, "contacts": [], "phases": [{"id": "all", "start": 0, "end": 100}]},
        rules={},
        regions={},
        frame=0,
    )
    policy = ConvexScenePolicy(original)
    rng = np.random.default_rng(123)
    for _ in range(50):
        q = model.qpos0.copy()
        q[:3] = rng.uniform(-0.8, 0.8, 3)
        q[3:] = rng.normal(size=4)
        q[3:] /= np.linalg.norm(q[3:])
        policy.set_state(q, 0)
        distance, _ = policy.oracle.distance(0, 1)
        actual = policy.samples()
        assert bool(actual) == (distance < 0.08)


def test_branch_selection_uses_future_continuity_and_not_candidate_order():
    candidates = np.tile(np.array([[[0.0], [2.0]]]), (3, 1, 1))
    unary = np.array([[0, 10], [1, 0], [0, 10]], float)
    selected = select_continuous_branches(candidates, unary, 1)
    np.testing.assert_array_equal(selected, np.zeros((3, 1)))
    reordered = select_continuous_branches(candidates[:, ::-1], unary[:, ::-1], 1)
    np.testing.assert_array_equal(selected, reordered)
