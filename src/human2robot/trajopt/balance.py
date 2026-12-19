"""Balance as a distance: how far a motion is from one whose zero-moment point stays supported.

The zero-moment point of frame ``t`` is ``c_t - L_t * (c_{t+1} - 2 c_t + c_{t-1})`` with ``c`` the
horizontal centre of mass and ``L = h / (g + a) * fps^2`` the lever of its height ``h`` and vertical
acceleration ``a``. Given footholds, height and timing it is linear in ``c``, so "inside the support
polygon with a margin" is a convex problem in two unknowns per frame. ``plan`` solves it: the path
``c*`` nearest to the motion's own centre-of-mass path ``x`` that keeps the margin,

    V(x, polygons) = min_c  |c - x|^2 / follow^2  +  |acc(c - x)|^2 / acceleration^2  +  support(c, polygons).

``V`` is the balance cost of the whole-body problem. It is zero for a balanced motion, grows with the
distance to the nearest balanced one, and its derivative needs no derivative of the plan: at the
minimiser, ``dV`` is the derivative of the three terms with ``c*`` held fixed (envelope theorem).

Working on the plan instead of putting zero-moment-point rows into the whole-body problem keeps two
things out of that problem: the lever (about 250 at 50 Hz, so a row would react to micrometres of
frame-to-frame motion) and rows that switch on and off with the support polygon.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .banded import BlockBandedSystem

GRAVITY = 9.81


@dataclass(frozen=True)
class Support:
    """Edges of the support polygon per frame: ``normal @ x + offset <= 0`` inside (outward normals)."""

    normal: np.ndarray  # (T, E, 2), zero where a frame has fewer edges
    offset: np.ndarray  # (T, E), 0 where a frame has fewer edges
    exists: np.ndarray  # (T, E) bool
    ends: np.ndarray  # (T, E, 2) indices of the two corners of each edge in the frame's corner list
    corners: list[np.ndarray | None]

    @classmethod
    def from_corners(cls, corners: list[np.ndarray | None]) -> Support:
        """``corners[t]`` are the grounded sole points ``(n, 2)`` of frame ``t`` (``None``: no support)."""
        hulls = []
        for points in corners:
            try:
                hulls.append(None if points is None or len(points) < 3 else ConvexHull(points))
            except QhullError:
                hulls.append(None)
        width = max([len(h.equations) for h in hulls if h is not None], default=1)
        frames = len(corners)
        normal, offset = np.zeros((frames, width, 2)), np.zeros((frames, width))
        exists, ends = np.zeros((frames, width), dtype=bool), np.zeros((frames, width, 2), dtype=int)
        for t, hull in enumerate(hulls):
            if hull is not None:
                n = len(hull.equations)
                normal[t, :n], offset[t, :n] = hull.equations[:, :2], hull.equations[:, 2]
                exists[t, :n], ends[t, :n] = True, hull.simplices
        return cls(normal, offset, exists, ends, corners)

    def inside(self, point: np.ndarray) -> np.ndarray:
        """Distance ``(T, E)`` of ``point`` ``(T, 2)`` behind each edge (``+inf`` for missing edges)."""
        value = -(np.einsum("tej,tj->te", self.normal, point) + self.offset)
        return np.where(self.exists, value, np.inf)

    def margin(self, point: np.ndarray) -> np.ndarray:
        """Signed distance ``(T,)`` of ``point`` ``(T, 2)`` to the polygon boundary, positive inside."""
        return self.inside(point).min(axis=1)


@dataclass(frozen=True)
class Plan:
    path: np.ndarray  # (T, 2) planned horizontal centre of mass
    zmp: np.ndarray  # (T, 2) its zero-moment point
    support_cost: float  # what is left of the support term at the plan
    residual: np.ndarray  # (T, E) support residuals at the plan (zero where the margin holds)
    slope: np.ndarray  # (T, E) d residual / d (distance behind the edge)


def lever_arm(com: np.ndarray, fps: float) -> np.ndarray:
    """``h / (g + a) * fps^2`` per frame from a centre-of-mass trajectory ``(T, 3)``."""
    vertical = np.zeros(len(com))
    if len(com) >= 3:
        vertical[1:-1] = (com[2:, 2] - 2.0 * com[1:-1, 2] + com[:-2, 2]) * fps**2
        vertical[0], vertical[-1] = vertical[1], vertical[-2]
    return np.maximum(com[:, 2], 0.1) / np.maximum(GRAVITY + vertical, 1.0) * fps**2


def zero_moment_point(path: np.ndarray, lever: np.ndarray) -> np.ndarray:
    """Zero-moment point ``(T, 2)`` of a horizontal path; the end frames take their neighbour's acceleration."""
    bend = np.zeros_like(path)
    if len(path) >= 3:
        bend[1:-1] = path[2:] - 2.0 * path[1:-1] + path[:-2]
        bend[0], bend[-1] = bend[1], bend[-2]
    return path - lever[:, None] * bend


def support_rows(support: Support, zmp: np.ndarray, margin: float, tolerance: float):
    """Residual ``(T, E)`` of "``margin`` behind every edge" and its slope against that distance."""
    u = (margin - support.inside(zmp)) / tolerance
    near = u > -30.0
    safe = np.where(near, u, 0.0)
    residual = np.where(near, np.logaddexp(0.0, safe), 0.0)
    slope = np.where(near, -1.0 / (1.0 + np.exp(-safe)) / tolerance, 0.0)
    return residual, slope


def plan(
    reference: np.ndarray,
    lever: np.ndarray,
    support: Support,
    fps: float,
    margin: float,
    tolerance: float,
    follow: float,
    acceleration: float,
    iterations: int = 30,
) -> Plan:
    """The horizontal path nearest to ``reference`` whose zero-moment point keeps ``margin``.

    Args:
        reference: ``(T, 2)`` horizontal centre of mass of the motion.
        lever: ``(T,)`` lever of the motion's height and vertical acceleration (``lever_arm``).
        support: support polygon per frame.
        margin: required distance of the zero-moment point behind every edge. Where a polygon is
            narrower than twice the margin the point settles on its centre line.
        tolerance: scale of a margin violation (metres); small makes the margin close to hard.
        follow: scale of the deviation from ``reference`` (metres).
        acceleration: scale of the deviation from the acceleration of ``reference`` (m/s^2). A plan
            may not buy support with a swing the motion does not have.
    """
    frames = len(reference)
    if frames < 4:
        zmp = zero_moment_point(reference, lever)
        residual, slope = support_rows(support, zmp, margin, tolerance)
        return Plan(reference.copy(), zmp, 0.5 * float(np.sum(residual**2)), residual, slope)
    smooth = fps**2 / acceleration
    k = lever[1:-1, None, None]
    normal = support.normal[1:-1]

    def evaluate(path):
        zmp = zero_moment_point(path, lever)
        residual, slope = support_rows(support, zmp, margin, tolerance)
        residual[[0, -1]], slope[[0, -1]] = 0.0, 0.0  # the end frames have no acceleration of their own
        offset = path - reference
        bend = (offset[2:] - 2.0 * offset[1:-1] + offset[:-2]) * smooth
        cost = 0.5 * (np.sum(residual**2) + np.sum((offset / follow) ** 2) + np.sum(bend**2))
        return zmp, residual, slope, offset, bend, float(cost)

    path = reference.copy()
    zmp, residual, slope, offset, bend, current = evaluate(path)
    for _ in range(iterations):
        system = BlockBandedSystem(frames, 2, reach=2)
        system.add_diagonal(np.arange(frames), [np.full((frames, 2), 1.0 / follow)], offset / follow)
        ones = np.full((frames - 2, 2), smooth)
        system.add_diagonal(np.arange(frames - 2), [ones, -2.0 * ones, ones], bend)
        active = np.any(residual[1:-1] > 0.0, axis=1)
        if active.any():
            # d residual / d zmp = -slope * normal (the distance behind an edge falls along its normal).
            along = -slope[1:-1][active][:, :, None] * normal[active]
            ka = k[active]
            system.add(np.flatnonzero(active), [-ka * along, (1.0 + 2.0 * ka) * along, -ka * along], residual[1:-1][active])
        step = system.solve(1e-10 * np.maximum(system.diagonal(), 1e-12))
        scale = 1.0
        while True:
            trial = evaluate(path + scale * step)
            if trial[-1] < current or scale < 1e-4:
                break
            scale *= 0.5
        if trial[-1] >= current:
            break
        improvement = current - trial[-1]
        path = path + scale * step
        zmp, residual, slope, offset, bend, current = trial
        if improvement < 1e-12 * max(current, 1.0) or scale * np.abs(step).max() < 1e-8:
            break
    return Plan(path, zmp, 0.5 * float(np.sum(residual**2)), residual, slope)
