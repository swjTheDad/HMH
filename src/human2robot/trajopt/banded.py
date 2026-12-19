"""Symmetric block-banded systems for whole-trajectory Gauss-Newton.

Unknowns are ``frames`` blocks of ``dim`` tangent coordinates. A row of the least-squares problem
touches at most ``reach + 1`` consecutive frames (smoothness, no-slip and balance rows couple
neighbours), so the normal matrix is block-banded and is factorised by LAPACK's banded Cholesky in
``O(frames * dim^3 * reach^2)``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.linalg import solveh_banded


class BlockBandedSystem:
    """Accumulates ``H = sum J^T J`` and ``g = sum J^T r`` and solves ``(H + damping) x = -g``."""

    def __init__(self, frames: int, dim: int, reach: int):
        if frames <= reach:
            raise ValueError("Need more frames than the coupling reach")
        self.frames, self.dim, self.reach = frames, dim, reach
        self.blocks = [np.zeros((frames - k, dim, dim)) for k in range(reach + 1)]
        self.gradient = np.zeros((frames, dim))
        self.cost = 0.0
        upper = (reach + 1) * dim - 1
        a, b = np.meshgrid(np.arange(dim), np.arange(dim), indexing="ij")
        self._upper = upper
        self._fill = []
        for k in range(reach + 1):
            keep = (a <= b) if k == 0 else np.ones_like(a, dtype=bool)
            rows = (upper - k * dim + a - b)[keep]
            cols = (np.arange(frames - k)[:, None] + k) * dim + b[keep][None, :]
            self._fill.append((keep, rows, cols))

    @staticmethod
    def _accumulate(target: np.ndarray, index: np.ndarray, values: np.ndarray, unique: bool) -> None:
        if unique:
            target[index] += values
        else:
            np.add.at(target, index, values)

    def add(
        self,
        first: np.ndarray,
        jacobians: Sequence[np.ndarray],
        residual: np.ndarray,
        offsets: Sequence[int] | None = None,
    ) -> None:
        """Add row groups.

        Args:
            first: ``(n,)`` index of the first frame each group touches.
            jacobians: one block ``(n, m, dim)`` per touched frame.
            residual: ``(n, m)`` residuals of the groups.
            offsets: increasing frame offsets of the blocks from ``first``; consecutive frames if omitted.
        """
        first = np.asarray(first, dtype=int)
        if len(first) == 0:
            return
        offsets = tuple(range(len(jacobians))) if offsets is None else tuple(offsets)
        if len(offsets) != len(jacobians) or offsets[0] != 0 or offsets[-1] > self.reach:
            raise ValueError("Row group exceeds the coupling reach")
        unique = len(first) < 2 or bool(np.all(np.diff(first) > 0))
        self.cost += 0.5 * float(np.sum(residual * residual))
        transposed = [np.ascontiguousarray(j.transpose(0, 2, 1)) for j in jacobians]
        for i, jt in enumerate(transposed):
            at = first + offsets[i]
            self._accumulate(self.gradient, at, np.matmul(jt, residual[:, :, None])[:, :, 0], unique)
            for j in range(i, len(jacobians)):
                self._accumulate(self.blocks[offsets[j] - offsets[i]], at, np.matmul(jt, jacobians[j]), unique)

    def add_diagonal(self, first: np.ndarray, coefficients: Sequence[np.ndarray], residual: np.ndarray) -> None:
        """Add row groups whose Jacobian blocks are diagonal (one row per coordinate).

        Args:
            first: ``(n,)`` strictly increasing index of the first frame each group touches.
            coefficients: per consecutive frame, the diagonals ``(n, dim)`` of the Jacobian blocks.
            residual: ``(n, dim)``.
        """
        first = np.asarray(first, dtype=int)
        if len(first) == 0:
            return
        if len(coefficients) > self.reach + 1:
            raise ValueError("Row group exceeds the coupling reach")
        if len(first) > 1 and not np.all(np.diff(first) > 0):
            raise ValueError("Diagonal row groups need strictly increasing frames")
        self.cost += 0.5 * float(np.sum(residual * residual))
        for i, ci in enumerate(coefficients):
            self.gradient[first + i] += ci * residual
            for j in range(i, len(coefficients)):
                np.einsum("taa->ta", self.blocks[j - i])[first + i] += ci * coefficients[j]

    def diagonal(self) -> np.ndarray:
        return np.einsum("taa->ta", self.blocks[0]).copy()

    def freeze(self, frozen: np.ndarray) -> None:
        """Take the unknowns marked in ``frozen`` ``(frames, dim)`` out of the solve: their step is zero.

        Their rows and columns leave the matrix and the gradient; the cost is unchanged.
        """
        if not frozen.any():
            return
        keep = (~frozen).astype(float)
        self.gradient *= keep
        for k, block in enumerate(self.blocks):
            block *= keep[: self.frames - k, :, None] * keep[k:, None, :]
        np.einsum("taa->ta", self.blocks[0])[frozen] = 1.0

    def _lapack(self, damping: np.ndarray | None) -> np.ndarray:
        ab = np.zeros((self._upper + 1, self.frames * self.dim))
        for block, (keep, rows, cols) in zip(self.blocks, self._fill):
            ab[rows[None, :], cols] = block[:, keep]
        if damping is not None:
            ab[self._upper] += damping.reshape(-1)
        return ab

    def solve(self, damping: np.ndarray | None = None) -> np.ndarray:
        """Return ``x`` with ``(H + diag(damping)) x = -g``; ``damping`` has shape ``(frames, dim)``."""
        ab = self._lapack(damping)
        x = solveh_banded(ab, -self.gradient.reshape(-1), lower=False, overwrite_ab=True, check_finite=False)
        return x.reshape(self.frames, self.dim)

    def quadratic(self, x: np.ndarray) -> float:
        """``0.5 x^T H x`` (used for the predicted reduction of a step)."""
        total = 0.5 * float(np.einsum("ta,tab,tb->", x, self.blocks[0], x))
        for k in range(1, self.reach + 1):
            total += float(np.einsum("ta,tab,tb->", x[:-k], self.blocks[k], x[k:]))
        return total

    def dense(self) -> np.ndarray:
        """Dense matrix, for tests."""
        n = self.frames * self.dim
        out = np.zeros((n, n))
        for k, block in enumerate(self.blocks):
            for t in range(self.frames - k):
                i, j = t * self.dim, (t + k) * self.dim
                out[i : i + self.dim, j : j + self.dim] += block[t]
                if k:
                    out[j : j + self.dim, i : i + self.dim] += block[t].T
        return out
