"""Levenberg-Marquardt on the whole trajectory.

Each iteration sweeps the trajectory once (forward kinematics, Jacobians, near-contact distances),
assembles the block-banded normal equations and solves them with a banded Cholesky factorisation.
A step is accepted only if the true cost decreases, so the result never gets worse than the start
and a requirement that cannot be met shows up as a remaining cost, not as a failure. Joint limits are
bounds: a coordinate on its limit that the gradient pushes outward is left out of the step.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from . import balance
from .config import TrajOptConfig
from .robot import Robot
from .terms import Targets, assemble


@dataclass
class SolveResult:
    qpos: np.ndarray
    cost: float
    terms: dict[str, float]
    iterations: int
    converged: bool
    elapsed_s: float
    history: list[dict] = field(default_factory=list)


def _linearise(robot, targets, config, qpos, full: bool, lever=None, anchor=None):
    sweep = robot.sweep(qpos, jacobians=True, contacts=full)
    system, terms = assemble(robot, sweep, targets, config, qpos, lever=lever, anchor=anchor)
    return system, terms, sweep


def _descend(
    robot: Robot,
    targets: Targets,
    config: TrajOptConfig,
    qpos: np.ndarray,
    full: bool,
    max_iterations: int,
    history: list[dict],
    log: Callable[[str], None] | None,
    lever: np.ndarray | None = None,
    anchor: np.ndarray | None = None,
    damping: float | None = None,
) -> tuple[np.ndarray, float, dict[str, float], bool, float]:
    system, terms, sweep = _linearise(robot, targets, config, qpos, full, lever, anchor)
    # End effectors held by the stiffest rows: stance feet and holding wrists (see ``Robot.retract``).
    pins = [(robot.feet[f], targets.stance[:, f]) for f in range(2)]
    pins += [(robot.wrists[h], targets.hand_active[:, h]) for h in range(2)]
    damping = config.initial_damping if damping is None else damping
    converged = False
    stalled = 0
    for iteration in range(max_iterations):
        system.freeze(robot.blocked(qpos, system.gradient))  # joint limits are bounds, not only penalties
        scale = np.maximum(system.diagonal(), 1e-6)
        accepted = False
        while damping <= config.maximum_damping:
            used = damping
            step = system.solve(damping * scale)
            largest = float(np.abs(step).max())
            if largest > config.max_step:
                step *= config.max_step / largest
            candidate = robot.retract(qpos, step, sweep, pins)
            new_system, new_terms, new_sweep = _linearise(robot, targets, config, candidate, full, lever, anchor)
            predicted = -float(np.sum(system.gradient * step)) - system.quadratic(step)
            actual = system.cost - new_system.cost
            if actual > 0.0:
                ratio = actual / max(predicted, 1e-12)
                damping = max(damping / 3.0, 1e-9) if ratio > 0.6 else (damping * 2.0 if ratio < 0.2 else damping)
                accepted = True
                break
            damping *= 10.0
        entry = {
            "phase": "priority" if anchor is not None else "full" if full else "tracking",
            "iteration": len(history),
            "cost": new_system.cost if accepted else system.cost,
            "decrease": actual if accepted else 0.0,
            "step": largest if accepted else 0.0,
            "damping": damping,
        }
        history.append(entry)
        if log is not None:
            log(
                f"[{entry['phase']:8s} {entry['iteration']:3d}] cost {entry['cost']:.6g} "
                f"decrease {entry['decrease']:.3g} step {entry['step']:.3g} damping {damping:.2g}"
            )
        if not accepted:
            # Exhausting the trust region is not a stationarity test. Measure the
            # projected gradient in the local diagonal metric before damping.
            projected = np.abs(system.gradient) / np.sqrt(scale)
            converged = bool(projected.max(initial=0.) <= config.relative_tolerance)
            entry["projected_gradient_max"] = float(projected.max(initial=0.))
            break
        relative = actual / max(system.cost, 1e-12)
        qpos, system, terms, sweep = candidate, new_system, new_terms, new_sweep
        # Little progress means convergence only for a step that was free to be large: a heavily
        # damped step is small by construction, and the damping comes down after it.
        stalled = stalled + 1 if relative < config.relative_tolerance and used <= config.stall_damping else 0
        if stalled >= 2:
            converged = True
            break
    return qpos, system.cost, terms, converged, damping


def refine_contact_seed(
    robot: Robot,
    targets: Targets,
    config: TrajOptConfig,
    seed: np.ndarray,
    *,
    log: Callable[[str], None] | None = None,
) -> SolveResult:
    """Re-solve the priority problem around a contact-informed feasible posture."""
    start = time.perf_counter()
    history: list[dict] = []
    qpos, cost, terms, converged, _ = _descend(
        robot,
        targets,
        config,
        seed.copy(),
        True,
        config.final_iterations,
        history,
        log,
        anchor=seed.copy(),
    )
    return SolveResult(qpos, cost, terms, len(history), converged, time.perf_counter() - start, history)


def solve(
    robot: Robot,
    targets: Targets,
    config: TrajOptConfig = TrajOptConfig(),
    log: Callable[[str], None] | None = None,
) -> SolveResult:
    """Solve the whole-trajectory problem starting from ``targets.qpos``.

    One formulation throughout. The first stage runs without contact queries to get near the answer
    cheaply; every stage after that solves the full problem with the tight tolerances relaxed by the
    stage's continuation factor, ending at the configured tolerances. Balance enters once the
    footholds exist. If a holding hand is then still off its target, a priority stage follows (see
    ``TrajOptConfig.priority_tolerance``).
    """
    start = time.perf_counter()
    history: list[dict] = []
    qpos = robot.integrate(targets.qpos, np.zeros((targets.frames, robot.dim)))  # clips hinges into range
    first = config.relaxed(config.continuation[0])
    qpos, _, _, _, damping = _descend(robot, targets, first, qpos, False, config.stage_iterations, history, log)
    cost, terms, converged = 0.0, {}, False
    for stage, factor in enumerate(config.continuation):
        last = stage == len(config.continuation) - 1
        # The first stage settles where the feet stand; from then on balance is part of the problem,
        # with the lever of the height and vertical acceleration the motion has when a stage begins.
        lever = balance_lever(robot, targets, qpos) if stage else None
        # A stage starts a little more cautiously than the last one ended, not from scratch.
        damping = min(config.initial_damping, 10.0 * damping)
        qpos, cost, terms, converged, damping = _descend(
            robot, targets, config.relaxed(factor), qpos, True,
            config.final_iterations if last else config.stage_iterations, history, log, lever=lever, damping=damping,
        )  # fmt: skip
    if _worst_holding_error(robot, targets, qpos) > config.priority_tolerance:
        qpos, cost, terms, converged, _ = _descend(
            robot, targets, config, qpos, True, config.priority_iterations, history, log, anchor=qpos.copy(),
            damping=min(config.initial_damping, 10.0 * damping),
        )  # fmt: skip
    return SolveResult(qpos, cost, terms, len(history), converged, time.perf_counter() - start, history)


def balance_lever(robot: Robot, targets: Targets, qpos: np.ndarray) -> np.ndarray:
    """Lever ``(T,)`` of the centre-of-mass height and vertical acceleration of ``qpos`` (see ``trajopt.balance``)."""
    return balance.lever_arm(robot.sweep(qpos, jacobians=False, contacts=False).com, targets.fps)


def _worst_holding_error(robot: Robot, targets: Targets, qpos: np.ndarray) -> float:
    """Largest distance of a holding wrist from its target."""
    if not targets.hand_active.any():
        return 0.0
    sweep = robot.sweep(qpos, jacobians=False, contacts=False)
    error = np.linalg.norm(sweep.pos[:, list(robot.wrists)] - targets.wrist_pos, axis=2)
    return float(error[targets.hand_active].max())
