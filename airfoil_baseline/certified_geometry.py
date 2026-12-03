"""Full-chord Bernstein certificate and weighted polyhedral QPs for closed CST."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.optimize import minimize


def _bisect(rows):
    """de Casteljau maps from the parent coefficients to its two halves."""
    left, right = [rows[0]], [rows[-1]]
    while len(rows) > 1:
        rows = (rows[:-1] + rows[1:]) / 2
        left.append(rows[0])
        right.append(rows[-1])
    return np.array(left), np.array(right[::-1])


SUBDIVISION = np.unique(np.vstack([quarter for half in _bisect(np.eye(8))
                                    for quarter in _bisect(half)]), axis=0)
A = np.column_stack((SUBDIVISION, -SUBDIVISION))
THICKNESS_FLOOR = Fraction(1, 50)
B = np.full(len(A), float(THICKNESS_FLOOR))
_ABS_A = np.abs(A)
_EXACT_ROWS = tuple(tuple((i, Fraction(float(w))) for i, w in enumerate(row) if w)
                    for row in A)
for _constant in (SUBDIVISION, A, B, _ABS_A):
    _constant.setflags(write=False)


def closed_cst(a):
    """Append the two exactly zero trailing-edge coefficients."""
    return np.r_[a, 0.0, 0.0]


def bernstein_margins(a):
    """Evaluate each margin, recovering its sign exactly near roundoff."""
    with np.errstate(over="ignore", invalid="ignore"):
        margins = A @ a - B
        # Rows have exactly representable dyadic weights. Bound dot-product and
        # subtraction roundoff, including the rounding of the rational floor.
        eps = np.finfo(float)
        uncertainty = 64 * eps.eps * (_ABS_A @ np.abs(a) + B) + eps.tiny
        unclear = ~np.isfinite(margins) | (np.abs(margins) <= uncertainty)
    if unclear.any():
        exact_a = tuple(Fraction(float(value)) for value in a)
        for i in np.flatnonzero(unclear):
            margin = sum(weight * exact_a[j] for j, weight in _EXACT_ROWS[i]) - THICKNESS_FLOOR
            limit = np.finfo(float).max
            margins[i] = float(max(-limit, min(limit, margin)))
            if not margins[i] and margin:
                margins[i] = np.nextafter(0., -1. if margin < 0 else 1.)
    return margins


def certificate(a):
    """Return (valid, minimum Bernstein margin) for the stored coefficients."""
    a = np.asarray(a, dtype=float)
    if a.shape != (16,) or not np.isfinite(a).all():
        return False, None
    minimum = float(bernstein_margins(a).min())
    return minimum >= 0, minimum


@dataclass(frozen=True)
class QPSolution:
    point: np.ndarray
    status: str
    active: tuple[int, ...] = ()
    gain: np.ndarray | None = None

    def propagate(self, proposed, lower=None):
        """Apply the local KKT map to first or second derivative arrays."""
        if self.status != "regular":
            raise ValueError("QP derivative is unavailable on this branch")
        if not self.active:
            return proposed
        rows = A[list(self.active)]
        flat = proposed.reshape(16, -1)
        residual = -(rows @ flat)
        if lower is not None:
            residual += lower[list(self.active)].reshape(len(rows), -1)
        return (flat + self.gain @ residual).reshape(proposed.shape)


class GeometryQP:
    """Solve min ||(y - proposed)/scale||²/2 subject to Ay >= lower."""

    def __init__(self, scale):
        self.scale = np.array(scale, dtype=float, copy=True)
        if self.scale.shape != (16,) or not np.isfinite(self.scale).all() or np.any(self.scale <= 0):
            raise ValueError("QP requires 16 finite positive CST scales")
        scaled = A * self.scale
        self.row_scale = np.linalg.norm(scaled, axis=1)
        self.normalized = scaled / self.row_scale[:, None]
        self.anchor = np.r_[np.full(8, .1), np.full(8, -.1)]

    def solve(self, proposed, lower, feasible):
        if not np.isfinite(proposed).all() or not np.isfinite(lower).all():
            return QPSolution(feasible, "failed")
        rhs = (lower - A @ proposed) / self.row_scale
        if not np.isfinite(rhs).all():
            return QPSolution(feasible, "failed")
        if np.max(rhs) <= 0:
            status = "regular" if np.max(rhs) < -1e-10 else "weakly_active"
            return QPSolution(proposed, status)
        matrix = self.normalized
        try:
            result = minimize(lambda z: (.5 * (z @ z), z), (feasible - proposed) / self.scale,
                              jac=True, method="SLSQP",
                              constraints={"type": "ineq", "fun": lambda z: matrix @ z - rhs,
                                           "jac": lambda z: matrix},
                              options={"ftol": 1e-12, "maxiter": 100})
        except (RuntimeError, np.linalg.LinAlgError):
            return QPSolution(feasible, "failed")
        z = result.x
        gap = matrix @ z - rhs
        if not np.isfinite(z).all() or np.min(gap) < -2e-9:
            return QPSolution(feasible, "failed")

        indices = np.flatnonzero(gap <= 1e-8)
        active_matrix = matrix[indices]
        active = tuple(indices.tolist())
        gain = None
        status = "degenerate"
        if active:
            multipliers, _, rank, _ = np.linalg.lstsq(active_matrix.T, z, rcond=1e-10)
            stationary = np.linalg.norm(active_matrix.T @ multipliers - z, np.inf) <= 2e-8
            if rank == len(active) and stationary and np.min(multipliers) > 1e-8:
                normals, singular_values, basis = np.linalg.svd(active_matrix, full_matrices=False)
                inverse = (basis.T / singular_values) @ normals.T
                polished = inverse @ rhs[indices]
                if np.min(matrix @ polished - rhs) >= -2e-9:
                    z = polished
                    gain = self.scale[:, None] * inverse / self.row_scale[indices]
                    status = "regular"
            elif rank == len(active) and stationary:
                status = "weakly_active"
        if not result.success and status != "regular":
            return QPSolution(feasible, "failed")
        return QPSolution(proposed + self.scale * z, status, active, gain)

    def retract(self, proposed, feasible=None):
        """Project to the same closed set and check the actual returned CST."""
        start = self.anchor if feasible is None else feasible
        safe, margin = certificate(proposed)
        if safe:
            status = "regular" if margin > 0 else "weakly_active"
            return QPSolution(proposed, status)
        result = self.solve(proposed, B, start)
        if result.status == "failed":
            return result
        if certificate(result.point)[0]:
            return result
        # Repair only roundoff at the exact boundary, and report the distinct branch.
        padded = self.solve(proposed, B + 1e-10, self.anchor)
        if padded.status != "failed" and certificate(padded.point)[0]:
            return QPSolution(padded.point, "repaired", padded.active)
        return QPSolution(start, "failed")
