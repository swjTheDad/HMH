"""Regression checks for rotation continuity and the analytic task Jacobian."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .footsteps import anchor_prior_sigma, width_bounds, width_system
from .geometry import difference_system, integrate, orientation_system, world_difference_system


def test_stance_prior_does_not_weaken_when_the_same_motion_is_sampled_more_densely():
    targets = np.array([0.1, 0.15, 0.2, 0.3])
    solutions = []
    for repeat in (1, 2, 5):
        samples = np.repeat(targets, repeat)
        sigma = anchor_prior_sigma(np.array([0.06]), len(samples))[0]
        matrix = np.r_[np.ones(len(samples)) / 0.04, 1 / sigma][:, None]
        rhs = np.r_[samples / 0.04, 0]
        solutions.append(np.linalg.lstsq(matrix, rhs, rcond=None)[0][0])
    np.testing.assert_allclose(solutions, solutions[0], atol=1e-14)


def test_signed_step_width_is_world_invariant_and_has_correct_derivative():
    points = np.array([[0, 0.1, 1], [0, -0.1, 1], [0.2, 0.07, 0], [-0.2, -0.07, 0]])
    rng = np.random.default_rng(81)
    jac = rng.normal(size=(4, 3, 7))
    value, gradient = width_system(points, jac)
    direction = rng.normal(size=7) * 1e-7
    moved = points + np.einsum("ijk,k->ij", jac, direction)
    np.testing.assert_allclose(width_system(moved), value + gradient @ direction, atol=1e-12)
    rotation = Rotation.from_euler("z", 1.3).as_matrix()
    np.testing.assert_allclose(width_system(points @ rotation.T + [3, 4, 2]), value, atol=1e-12)


def test_step_width_reference_allows_source_crossing_without_inventing_it():
    human = np.zeros((2, 16, 3))
    human[:, 8, 1] = 0.1
    human[:, 9, 1] = -0.1
    human[:, 12, 1] = [0.08, -0.08]
    human[:, 13, 1] = [-0.08, 0.08]
    target, lower = width_bounds(human, 0.09, 0.005)
    np.testing.assert_allclose(target, [0.16, -0.16])
    np.testing.assert_allclose(lower, [0.085, -0.165])


def test_source_frame_prevents_pelvis_rotation_from_hiding_a_cross_step():
    points = np.array([[0.1, 0, 1], [-0.1, 0, 1], [0.2, -0.1, 0], [-0.2, 0.1, 0]])
    axis = np.array([0, 1.0])
    assert width_system(points) > 0
    assert width_system(points, reference_axis=axis) < 0
    rng = np.random.default_rng(37)
    jac = rng.normal(size=(4, 3, 7))
    value, gradient = width_system(points, jac, reference_axis=axis)
    direction = rng.normal(size=7) * 1e-7
    moved = points + np.einsum("ijk,k->ij", jac, direction)
    np.testing.assert_allclose(width_system(moved, reference_axis=axis), value + gradient @ direction)
    rotation = Rotation.from_euler("z", 1.3).as_matrix()
    np.testing.assert_allclose(
        width_system(points @ rotation.T + [3, 4, 2], reference_axis=rotation[:2, :2] @ axis), value
    )


def test_rotation_residual_has_no_pi_branch_jump():
    target = np.eye(3)
    rotations = Rotation.from_euler("z", np.deg2rad([[179.9], [180.1]])).as_matrix()
    errors = [orientation_system(r, target, np.eye(3))[1] for r in rotations]
    # The old principal rotation vector jumps by almost 2*pi here.
    old = [Rotation.from_matrix(target @ r.T).as_rotvec() for r in rotations]
    assert np.linalg.norm(old[1] - old[0]) > 6
    assert np.linalg.norm(errors[1] - errors[0]) < 0.004


def test_orientation_jacobian_matches_actual_world_rotation():
    rng = np.random.default_rng(20260924)
    for _ in range(20):
        current, target = Rotation.random(2, random_state=rng).as_matrix()
        jacobian, error = orientation_system(current, target, np.eye(3))
        step = rng.normal(size=3) * 1e-6
        after = Rotation.from_rotvec(step).as_matrix() @ current
        new_error = orientation_system(after, target, np.eye(3))[1]
        np.testing.assert_allclose(new_error, error - jacobian @ step, atol=2e-11)


def test_orientation_objective_is_invariant_to_world_rotation():
    rng = np.random.default_rng(123)
    for _ in range(10):
        current, target, world = Rotation.random(3, random_state=rng).as_matrix()
        jacobian = rng.normal(size=(3, 8))
        a, e = orientation_system(current, target, jacobian)
        b, f = orientation_system(world @ current, world @ target, world @ jacobian)
        np.testing.assert_allclose(e @ e, f @ f, atol=1e-12)
        np.testing.assert_allclose(a.T @ a, b.T @ b, atol=1e-12)
        np.testing.assert_allclose(a.T @ e, b.T @ f, atol=1e-12)


def test_temporal_rotation_derivative_matches_mujoco_integration():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
    )
    rng = np.random.default_rng(5)
    dofs = np.arange(model.nv)
    for _ in range(20):
        q = np.tile(model.qpos0, (2, 1))
        q[:, 3:7] = Rotation.random(2, random_state=rng).as_quat(scalar_first=True)
        delta, first, second = difference_system(model, dofs, *q)
        step = rng.normal(size=(2, model.nv)) * 1e-7
        moved = integrate(model, dofs, q, step)
        expected = delta + first @ step[0] + second @ step[1]
        actual = difference_system(model, dofs, *moved)[0]
        np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_world_angular_increment_jacobian_and_coordinate_invariance():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
    )
    rng = np.random.default_rng(78)
    dofs = np.arange(model.nv)
    for _ in range(20):
        q = np.tile(model.qpos0, (2, 1))
        q[:, 3:7] = Rotation.random(2, random_state=rng).as_quat(scalar_first=True)
        delta, first, second = world_difference_system(model, dofs, *q)
        step = rng.normal(size=(2, model.nv)) * 1e-7
        moved = integrate(model, dofs, q, step)
        actual = world_difference_system(model, dofs, *moved)[0]
        np.testing.assert_allclose(actual, delta + first @ step[0] + second @ step[1], atol=1e-12)
        world = Rotation.random(random_state=rng)
        q[:, 3:7] = (world * Rotation.from_quat(q[:, 3:7], scalar_first=True)).as_quat(scalar_first=True)
        rotated = world_difference_system(model, dofs, *q)[0]
        np.testing.assert_allclose(rotated[3:6], world.apply(delta[3:6]), atol=1e-12)
