"""Dynamic support derivatives and the static/dynamic distinction."""

import numpy as np
from scipy import sparse

from .balance import anchor_polygon, polygon_system, support_wrench_system, zmp_system
from .qp import solve_qp


def test_accelerating_com_can_be_outside_its_foot_while_zmp_is_inside():
    t = (np.arange(5) - 2) / 24
    centers = np.column_stack([0.12 + 0.5 * (0.12 * 9.81 / 0.8) * t**2, t * 0, t * 0 + 0.8])
    point, _ = zmp_system(centers, np.tile(np.eye(3), (5, 1, 1)), 2, 24)
    np.testing.assert_allclose(point, [0, 0], atol=1e-12)
    assert centers[2, 0] > 0.1


def test_zmp_derivatives_include_neighbor_frames_and_changing_height():
    rng = np.random.default_rng(10)
    centers = rng.normal(scale=0.02, size=(7, 3)) + [0, 0, 0.8]
    jac = rng.normal(size=(7, 3, 4))
    delta = rng.normal(size=(7, 4)) * 1e-7
    moved = centers + np.einsum("tij,tj->ti", jac, delta)
    for t in (0, 3, 6):
        point, derivatives = zmp_system(centers, jac, t, 24)
        after, _ = zmp_system(moved, jac, t, 24)
        prediction = sum(j @ delta[i] for i, j in derivatives.items())
        np.testing.assert_allclose(after - point, prediction, atol=1e-10)


def test_rotating_and_translating_support_anchor_jacobian():
    anchors = np.array([[0, 0.12, 0.2], [0.2, -0.1, -0.1]])
    point = np.array([0.04, 0.02])
    polygon, jac = anchor_polygon(anchors, [0, 1])
    distance, _, derivative = polygon_system(point, polygon, jac)
    step = np.array([[0.3, -0.2, 0.5], [-0.1, 0.1, -0.4]]) * 1e-7
    other, other_jac = anchor_polygon(anchors + step, [0, 1])
    after, _, _ = polygon_system(point, other, other_jac)
    np.testing.assert_allclose(after - distance, derivative @ step.ravel(), atol=1e-12)


def test_variable_height_support_wrench_derivatives():
    rng = np.random.default_rng(123)
    centers = rng.normal(scale=0.02, size=(7, 3)) + [0, 0, 0.8]
    jac = rng.normal(size=(7, 3, 4))
    anchors = np.array([[0, 0.12, 0.2], [0.2, -0.1, -0.1]])
    dq = rng.normal(size=(7, 4)) * 1e-8
    da = rng.normal(size=(2, 3)) * 1e-8
    polygon, aj = anchor_polygon(anchors, [0, 1])
    moved, mj = anchor_polygon(anchors + da, [0, 1])
    next_centers = centers + np.einsum("tij,tj->ti", jac, dq)
    for t in (0, 3, 6):
        value, rows, anchor_rows, _ = support_wrench_system(centers, jac, t, 24, polygon, aj, -0.06)
        after, _, _, _ = support_wrench_system(next_centers, jac, t, 24, moved, mj, -0.06)
        prediction = sum(row @ dq[i] for i, row in rows.items()) + anchor_rows @ da.ravel()
        np.testing.assert_allclose(after - value, prediction, atol=1e-10)


def test_lifted_com_qp_has_the_same_body_solution():
    rng = np.random.default_rng(1)
    mapping = rng.normal(size=(6, 10))
    temporal = rng.normal(size=(4, 6))
    target = rng.normal(size=4)
    original_P = sparse.csc_matrix(np.eye(10) + mapping.T @ temporal.T @ temporal @ mapping)
    original_q = -mapping.T @ temporal.T @ target
    original = solve_qp(original_P, original_q, sparse.eye(10, format="csc"), -np.ones(10), np.ones(10))
    lifted_P = sparse.block_diag([np.eye(10), temporal.T @ temporal], format="csc")
    lifted_q = np.r_[np.zeros(10), -temporal.T @ target]
    links = sparse.csc_matrix(np.column_stack([-mapping, np.eye(6)]))
    bounds = sparse.csc_matrix(np.column_stack([np.eye(10), np.zeros((10, 6))]))
    lifted = solve_qp(
        lifted_P,
        lifted_q,
        sparse.vstack([links, bounds], format="csc"),
        np.r_[np.zeros(6), -np.ones(10)],
        np.r_[np.zeros(6), np.ones(10)],
    )
    np.testing.assert_allclose(original.x, lifted.x[:10], atol=1e-6)
    np.testing.assert_allclose(lifted.x[10:], mapping @ lifted.x[:10], atol=1e-8)
