"""Convex subproblem solver with an independently measured primal residual."""

from types import SimpleNamespace

import clarabel
import numpy as np
from scipy import sparse


def elastic_problem(
    J,
    rhs,
    C,
    lower,
    upper,
    H,
    hard_lower,
    hard_upper,
    step_lower,
    step_upper,
    damping,
    penalty,
    *,
    exact=False,
):
    """Build elastic constraints; L1 avoids the finite quadratic-penalty bias.

    A single nonnegative slack bounds both sides of each interval. It is an
    explicit diagnostic, never interpreted as satisfying the original bound.
    """
    n, m = J.shape[1], C.shape[0]
    identity = sparse.eye(m, format="csc")
    zero = sparse.csc_matrix((H.shape[0], m))
    if exact:
        P = sparse.block_diag([J.T @ J + damping, 1e-8 * identity], format="csc")
        gradient = np.r_[-J.T @ rhs, np.full(m, penalty)]
        A = sparse.vstack(
            [
                sparse.hstack([C, identity]),
                sparse.hstack([C, -identity]),
                sparse.hstack([H, zero]),
                sparse.eye(n + m),
            ],
            format="csc",
        )
        lo = np.r_[lower, np.full(m, -np.inf), hard_lower, step_lower, np.zeros(m)]
        hi = np.r_[np.full(m, np.inf), upper, hard_upper, step_upper, np.full(m, np.inf)]
    else:
        P = sparse.block_diag([J.T @ J + damping, penalty * identity], format="csc")
        gradient = np.r_[-J.T @ rhs, np.zeros(m)]
        A = sparse.vstack(
            [
                sparse.hstack([C, identity]),
                sparse.hstack([H, zero]),
                sparse.hstack([sparse.eye(n), sparse.csc_matrix((n, m))]),
            ],
            format="csc",
        )
        lo, hi = np.r_[lower, hard_lower, step_lower], np.r_[upper, hard_upper, step_upper]
    return P, gradient, A, lo, hi


def solve_qp(
    P,
    q,
    A,
    lower,
    upper,
    *,
    threads=1,
    method="qdldl",
    tol_gap_abs=1e-6,
    tol_gap_rel=1e-6,
    tol_feas=1e-8,
):
    lower, upper = np.asarray(lower), np.asarray(upper)
    equality = np.isfinite(lower) & np.isfinite(upper) & (lower == upper)
    below, above = np.isfinite(lower) & ~equality, np.isfinite(upper) & ~equality
    matrix = A.tocsr()
    blocks = [matrix[equality], -matrix[below], matrix[above]]
    rhs = np.r_[lower[equality], -lower[below], upper[above]]
    cones = [
        clarabel.ZeroConeT(int(equality.sum())),
        clarabel.NonnegativeConeT(int(below.sum() + above.sum())),
    ]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = threads
    settings.direct_solve_method = method
    settings.max_iter = 100
    settings.tol_gap_abs = tol_gap_abs
    settings.tol_gap_rel = tol_gap_rel
    settings.tol_feas = tol_feas
    solver = clarabel.DefaultSolver(
        sparse.triu(P, format="csc"), np.asarray(q), sparse.vstack(blocks, format="csc"), rhs, cones, settings
    )
    solution = solver.solve()
    x = np.asarray(solution.x)
    value = A @ x
    violation = np.maximum(np.maximum(lower - value, value - upper), 0).max(initial=0)
    if str(solution.status) not in {"Solved", "AlmostSolved"} or not np.isfinite(x).all() or violation > 1e-4:
        raise RuntimeError(f"QP {solution.status}: primal violation {violation}")
    return SimpleNamespace(
        x=x,
        info=SimpleNamespace(
            status=str(solution.status),
            status_val=1,
            iter=solution.iterations,
            primal_violation=float(violation),
        ),
    )


def constraint_correction(constraints, hard, lower, upper, physical_variables, penalty, radius):
    """Small minimum-norm correction for nonlinear SQP constraint curvature.

    Keep every constraint and hard bound. Auxiliary COM increments retain
    their exact kinematic links rather than becoming independent states.
    """
    n = len(lower)
    lower, upper = np.array(lower, copy=True), np.array(upper, copy=True)
    lower[:physical_variables] = np.maximum(lower[:physical_variables], -radius)
    upper[:physical_variables] = np.minimum(upper[:physical_variables], radius)
    identity = sparse.eye(physical_variables, n, format="csc")
    problem = elastic_problem(
        identity,
        np.zeros(physical_variables),
        constraints.matrix(),
        constraints.lower,
        constraints.upper,
        hard.matrix(),
        hard.lower,
        hard.upper,
        lower,
        upper,
        1e-6 * identity.T @ identity,
        penalty,
        exact=True,
    )
    return solve_qp(*problem).x[:n]
