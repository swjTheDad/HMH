"""Block-banded normal equations agree with a dense reference."""

import numpy as np
import pytest

from human2robot.trajopt.banded import BlockBandedSystem


def random_system(rng, frames=9, dim=4, reach=3):
    system = BlockBandedSystem(frames, dim, reach)
    rows = []
    for width in range(1, reach + 2):
        n = frames - width + 1
        first = rng.permutation(n)[: max(2, n // 2)]
        jacobians = [rng.normal(size=(len(first), 3, dim)) for _ in range(width)]
        residual = rng.normal(size=(len(first), 3))
        system.add(first, jacobians, residual)
        for g, f in enumerate(first):
            for m in range(3):
                row = np.zeros(frames * dim)
                for i in range(width):
                    row[(f + i) * dim : (f + i + 1) * dim] = jacobians[i][g, m]
                rows.append((row, residual[g, m]))
    # A local term on every frame keeps the system positive definite.
    jac = rng.normal(size=(frames, dim + 1, dim))
    res = rng.normal(size=(frames, dim + 1))
    system.add(np.arange(frames), [jac], res)
    for t in range(frames):
        for m in range(dim + 1):
            row = np.zeros(frames * dim)
            row[t * dim : (t + 1) * dim] = jac[t, m]
            rows.append((row, res[t, m]))
    big_j = np.array([r for r, _ in rows])
    big_r = np.array([v for _, v in rows])
    return system, big_j, big_r


def test_matches_dense_normal_equations():
    rng = np.random.default_rng(0)
    system, big_j, big_r = random_system(rng)
    assert system.dense() == pytest.approx(big_j.T @ big_j)
    assert system.gradient.reshape(-1) == pytest.approx(big_j.T @ big_r)
    assert system.cost == pytest.approx(0.5 * big_r @ big_r)
    x = system.solve()
    expected = np.linalg.lstsq(big_j, -big_r, rcond=None)[0]
    assert x.reshape(-1) == pytest.approx(expected, abs=1e-9)
    assert system.quadratic(x) == pytest.approx(0.5 * x.reshape(-1) @ big_j.T @ big_j @ x.reshape(-1))


def test_damping_is_added_to_the_diagonal():
    rng = np.random.default_rng(1)
    system, big_j, big_r = random_system(rng, frames=6, dim=3, reach=2)
    damping = rng.uniform(0.1, 2.0, size=(6, 3))
    x = system.solve(damping)
    h = big_j.T @ big_j + np.diag(damping.reshape(-1))
    assert x.reshape(-1) == pytest.approx(np.linalg.solve(h, -big_j.T @ big_r), abs=1e-9)


def test_rejects_groups_wider_than_the_reach():
    system = BlockBandedSystem(5, 2, 1)
    with pytest.raises(ValueError):
        system.add(np.array([0]), [np.zeros((1, 1, 2))] * 3, np.zeros((1, 1)))


def test_diagonal_groups_equal_dense_groups():
    rng = np.random.default_rng(2)
    frames, dim = 8, 5
    first = np.arange(frames - 3)
    coefficients = [rng.normal(size=(len(first), dim)) for _ in range(4)]
    residual = rng.normal(size=(len(first), dim))
    fast, slow = BlockBandedSystem(frames, dim, 3), BlockBandedSystem(frames, dim, 3)
    fast.add_diagonal(first, coefficients, residual)
    slow.add(first, [np.einsum("nd,de->nde", c, np.eye(dim)) for c in coefficients], residual)
    assert fast.dense() == pytest.approx(slow.dense())
    assert fast.gradient == pytest.approx(slow.gradient)
    assert fast.cost == pytest.approx(slow.cost)
    with pytest.raises(ValueError):
        fast.add_diagonal(np.array([1, 1]), [coefficients[0][:2]], residual[:2])


def test_repeated_frames_accumulate():
    rng = np.random.default_rng(3)
    system = BlockBandedSystem(4, 3, 1)
    jac = rng.normal(size=(3, 2, 3))
    res = rng.normal(size=(3, 2))
    system.add(np.array([1, 1, 2]), [jac], res)
    expected = np.zeros((4, 3, 3))
    for g, t in enumerate((1, 1, 2)):
        expected[t] += jac[g].T @ jac[g]
    assert system.blocks[0] == pytest.approx(expected)


def test_freeze_solves_only_for_the_free_unknowns():
    rng = np.random.default_rng(4)
    system, big_j, big_r = random_system(rng)
    frozen = rng.random((system.frames, system.dim)) < 0.25
    cost = system.cost
    system.freeze(frozen)
    x = system.solve()
    free = ~frozen.reshape(-1)
    reduced = np.linalg.solve(big_j[:, free].T @ big_j[:, free], -big_j[:, free].T @ big_r)
    assert system.cost == cost
    assert np.all(x[frozen] == 0.0)
    assert x.reshape(-1)[free] == pytest.approx(reduced, rel=1e-8, abs=1e-10)


def test_rows_that_skip_frames_match_dense_normal_equations():
    rng = np.random.default_rng(6)
    frames, dim, reach = 12, 3, 6
    system = BlockBandedSystem(frames, dim, reach)
    first = np.arange(frames - 6)
    blocks = [rng.normal(size=(len(first), 2, dim)) for _ in range(3)]
    residual = rng.normal(size=(len(first), 2))
    system.add(first, blocks, residual, offsets=(0, 3, 6))
    big_j = np.zeros((len(first) * 2, frames * dim))
    for g, f in enumerate(first):
        for i, offset in enumerate((0, 3, 6)):
            big_j[2 * g : 2 * g + 2, (f + offset) * dim : (f + offset + 1) * dim] = blocks[i][g]
    assert system.dense() == pytest.approx(big_j.T @ big_j)
    assert system.gradient.reshape(-1) == pytest.approx(big_j.T @ residual.reshape(-1))
    with pytest.raises(ValueError):
        system.add(first[:1], blocks[:2], residual[:1], offsets=(0, 7))
