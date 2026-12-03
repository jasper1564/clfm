"""Geometry, surface coordinates, and admissible starts shared by growth experiments."""

from __future__ import annotations

from math import comb

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from airfoil_baseline.certified_geometry import A, B, bernstein_margins, certificate
from current.multigoal_growth_10k.geometry_pool import METRIC, SHAPE, SPAR, SPAR_AREA, SPAR_THICKNESS, SPAR_X


STEPS = 32
STEP_PEAK = .0015
START_DISTANCE = (.012, .035)
SPAR_ROWS = np.column_stack((SPAR, -SPAR))
ROWS = np.vstack((A, SPAR_ROWS, np.trapezoid(SPAR_ROWS, SPAR_X, axis=0)))
LIMITS = np.r_[B, np.repeat(SPAR_THICKNESS, len(SPAR)), SPAR_AREA]
SURFACE = np.block([[SHAPE, np.zeros_like(SHAPE)], [np.zeros_like(SHAPE), SHAPE]])
BERNSTEIN_POWER = np.zeros((8, 8))
for _i in range(8):
    for _j in range(8 - _i):
        BERNSTEIN_POWER[_i + _j, _i] = comb(7, _i) * comb(7 - _i, _j) * (-1)**_j


def maximum_motion(delta):
    """Find the continuous-chord peak by testing stationarity on each side."""
    peak = 0.
    polynomial = np.polynomial.polynomial
    for surface in delta.reshape(2, 8):
        p = BERNSTEIN_POWER @ surface
        stationary = polynomial.polyadd(polynomial.polymul(p, (1., -3.)),
                                        polynomial.polymul(polynomial.polyder(p), (0., 2., -2.)))
        roots = polynomial.polyroots(stationary)
        chord = roots.real[(np.abs(roots.imag) < 1e-9) & (roots.real > 0.) & (roots.real < 1.)]
        if len(chord):
            values = np.sqrt(chord) * (1. - chord) * polynomial.polyval(chord, p)
            peak = max(peak, float(np.max(np.abs(values))))
    return max(peak, float(np.max(np.abs(SURFACE @ delta))))


def valid(a):
    return certificate(a)[0] and np.all(ROWS[len(B):] @ a >= LIMITS[len(B):] - 1e-12)


def geometric_path(path):
    return all(valid(a) for a in path) and all(maximum_motion(delta) <= STEP_PEAK + 2e-10 for delta in np.diff(path, axis=0))


class Coordinates:
    def __init__(self, a):
        self.center = a.mean(axis=0)
        z = (a - self.center) @ METRIC.T
        _, singular, axes = np.linalg.svd(z, full_matrices=False)
        self.std = singular / np.sqrt(len(a))
        self.scales = np.maximum(self.std, .00012) ** .8 * .010 ** .2
        self.transform = METRIC.T @ (axes.T / self.scales)
        self.inverse = np.linalg.inv(self.transform)

    def to_z(self, a):
        return (a - self.center) @ self.transform

    def to_a(self, z):
        return self.center + z @ self.inverse


class Geometry:
    def __init__(self, transform, feasible):
        self.inverse = np.linalg.inv(transform)
        self.feasible = feasible
        rows = ROWS @ self.inverse.T
        self.scale = np.linalg.norm(rows, axis=1)
        self.rows = rows / self.scale[:, None]
        self.surface = SURFACE @ self.inverse.T
        self.limit_surface = self.surface[1:-1:4]

    def project(self, a):
        if valid(a):
            return a
        bound = (LIMITS + 2e-9 - ROWS @ a) / self.scale
        fit = minimize(lambda u: (.5 * (u @ u), u), np.zeros(16), jac=True, method="SLSQP",
                       constraints={"type": "ineq", "fun": lambda u: self.rows @ u - bound,
                                    "jac": lambda u: self.rows}, options={"ftol": 1e-11, "maxiter": 80})
        result = a + fit.x @ self.inverse
        if not valid(result):
            raise RuntimeError(f"Random start projection failed: {fit.message}")
        return result

    def apply(self, a, change_z, peak=STEP_PEAK):
        """Keep the displacement within geometric bounds by scaling the proposed step."""
        delta = change_z @ self.inverse
        response = ROWS @ delta
        closing = response < 0.
        margin = np.maximum(0., ROWS @ a - LIMITS)
        margin[:len(B)] = bernstein_margins(a)
        alpha = min(1., peak * (1. - 1e-10) / max(1e-30, maximum_motion(delta)))
        if np.any(closing):
            room = float(np.min(margin[closing] / -response[closing]))
            alpha = min(alpha, max(0., room - 1e-10))
        for _ in range(12):
            result = a + alpha * delta
            if valid(result):
                return result
            alpha *= .5
        if not valid(a):
            raise RuntimeError("A growth step started from an invalid geometry")
        return a.copy()

    def project_step(self, a, change_z):
        surface = self.limit_surface / STEP_PEAK
        right = (LIMITS - ROWS @ a) / self.scale
        matrix = np.vstack((self.rows, surface, -surface))
        bound = np.r_[right, np.full(2 * len(surface), -1.)]
        if np.min(matrix @ change_z - bound) >= 0 and np.max(np.abs(self.surface @ change_z)) <= STEP_PEAK:
            return self.apply(a, change_z)
        fit = minimize(lambda u: (.5 * np.sum((u - change_z)**2), u - change_z), np.zeros(16), jac=True,
                       constraints={"type": "ineq", "fun": lambda u: matrix @ u - bound, "jac": lambda u: matrix},
                       method="SLSQP", options={"ftol": 1e-10, "maxiter": 60})
        if np.min(matrix @ fit.x - bound) < -1e-7:
            raise RuntimeError(f"Open-loop velocity projection failed: {fit.message}")
        # A convex pull toward the interior removes numerical residuals at active bounds.
        return self.apply(a, fit.x)


def random_pool(train, coords, geometry, count, seed, spread=1.6):
    rng = np.random.default_rng(seed)
    std_z = coords.std / coords.scales
    proposed = coords.to_a(rng.normal(size=(count, 16)) * std_z * spread)
    tree = cKDTree(train @ METRIC.T)
    starts = []
    for a in proposed:
        start = geometry.project(a)
        if tree.query(start @ METRIC.T)[0] > .00055:
            starts.append(start)
    return np.asarray(starts)
