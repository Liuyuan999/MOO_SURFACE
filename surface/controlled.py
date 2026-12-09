"""Controlled two-objective charts and the faithful 1-D SURFACE loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .transport.inverse_cdf import inverse_cdf, trapezoid_cdf

Array = np.ndarray


class Chart(Protocol):
    name: str

    def objective(self, w: Array) -> Array: ...
    def exact_decision(self, w: Array) -> Array: ...
    def scalar_solve(self, w: Array, warm_start: Array | None, steps: int | None) -> tuple[Array, Array]: ...


@dataclass(frozen=True)
class DTLZ2Chart:
    """Exact reciprocal-ray DTLZ2 chart f(w)=w/||w||_2."""

    name: str = "dtlz2_reciprocal_ray"

    def objective(self, w: Array) -> Array:
        ww = np.column_stack((w, 1.0 - w))
        return ww / np.linalg.norm(ww, axis=1, keepdims=True)

    def exact_decision(self, w: Array) -> Array:
        return np.arctan2(1.0 - w, w)[:, None]

    def scalar_solve(self, w: Array, warm_start: Array | None, steps: int | None) -> tuple[Array, Array]:
        if steps not in (None, 0):
            raise ValueError("DTLZ2 inexact SQP is a separate milestone; use the analytic exact solver.")
        return self.exact_decision(w), self.objective(w)


@dataclass(frozen=True)
class QuadraticLSChart:
    """Strongly-convex linear-scalarization control with analytic optimizer."""

    name: str = "quadratic_linear_scalarization"

    @staticmethod
    def _centers() -> Array:
        return np.array([[0.0], [1.0]])

    def exact_decision(self, w: Array) -> Array:
        return (1.0 - w)[:, None]

    def objective(self, w: Array) -> Array:
        x = self.exact_decision(w)
        return 0.5 * (x - self._centers().T) ** 2

    def scalar_solve(self, w: Array, warm_start: Array | None, steps: int | None) -> tuple[Array, Array]:
        target = self.exact_decision(w)
        if steps is None:
            return target, self.objective(w)
        # A missing warm start means the declared zero initialization, not an
        # accidental exact solve. This matches WeightedQuadraticSolver and
        # makes the fixed-step arm a genuine inexact-inner control.
        x = np.zeros_like(target) if warm_start is None else warm_start.copy()
        for _ in range(steps):
            x -= 0.5 * (x - target)
        return x, 0.5 * (x - self._centers().T) ** 2


@dataclass(frozen=True)
class RadialChart:
    """The manuscript's tunable chart-only distortion control for M=2."""

    kappa: float
    name: str = "tunable_radial_chart"

    def _scale(self, w: Array) -> Array:
        return np.exp(2.0 * self.kappa * (w - 0.5) ** 2)

    def objective(self, w: Array) -> Array:
        return self._scale(w)[:, None] * np.column_stack((w, 1.0 - w))

    def exact_decision(self, w: Array) -> Array:
        return w[:, None]

    def scalar_solve(self, w: Array, warm_start: Array | None, steps: int | None) -> tuple[Array, Array]:
        if steps not in (None, 0):
            raise ValueError("The radial control is chart-only and has no inner scalarized solver.")
        return self.exact_decision(w), self.objective(w)


def make_chart(name: str, kappa: float = 0.0) -> Chart:
    charts: dict[str, Chart] = {"dtlz2": DTLZ2Chart(), "quadratic_ls": QuadraticLSChart(), "radial": RadialChart(kappa)}
    if name not in charts:
        raise ValueError(f"unknown controlled chart: {name}")
    return charts[name]


def chart_speed(chart: Chart, grid: Array) -> Array:
    derivative = np.gradient(chart.objective(grid), grid, axis=0, edge_order=2)
    return np.linalg.norm(derivative, axis=1)


def reconstructed_speed(weights: Array, values: Array, grid: Array) -> Array:
    slopes = np.linalg.norm(np.diff(values, axis=0), axis=1) / np.diff(weights)
    mids = 0.5 * (weights[1:] + weights[:-1])
    return np.interp(grid, mids, slopes, left=slopes[0], right=slopes[-1])


def pf_cell_residual(chart: Chart, weights: Array, grid_size: int = 8193) -> float:
    masses = []
    cells = len(weights) - 1
    for left, right in zip(weights[:-1], weights[1:]):
        cell_grid = np.linspace(left, right, grid_size // cells + 3)
        masses.append(np.trapezoid(chart_speed(chart, cell_grid), cell_grid))
    masses = np.asarray(masses)
    return float(np.max(np.abs(masses / masses.mean() - 1.0)))


@dataclass
class SurfaceTrace:
    rounds: Array
    residual: Array
    density_error: Array
    decision_error: Array
    coupled_error: Array
    final_weights: Array
    final_values: Array
    final_decisions: Array


def run_surface_1d(chart: Chart, *, free_probes: int, rounds: int, alpha: float, delta: float,
                   inner_steps: int | None, grid_size: int = 4097) -> SurfaceTrace:
    """Solve--reconstruct--damp--inverse-CDF transport on a trimmed interval."""
    if free_probes < 1 or rounds < 0 or not 0.0 < alpha <= 1.0 or not 0.0 <= delta < 0.5:
        raise ValueError("invalid SURFACE configuration")
    left, right = delta, 1.0 - delta
    weights = np.linspace(left, right, free_probes + 2)
    grid = np.linspace(left, right, grid_size)
    rho = np.ones_like(grid) / (right - left)
    target = chart_speed(chart, grid)
    target /= np.trapezoid(target, grid)
    warm: Array | None = None
    trace_rows = []

    for t in range(rounds + 1):
        decisions, values = chart.scalar_solve(weights, warm, inner_steps)
        exact = chart.exact_decision(weights)
        decision_error = float(np.max(np.linalg.norm(decisions - exact, axis=1)))
        density_error = float(np.max(np.abs(rho - target)))
        h = 1.0 / free_probes
        coupled = density_error + (1.0 + alpha / h) * decision_error
        trace_rows.append((pf_cell_residual(chart, weights), density_error, decision_error, coupled))
        if t == rounds:
            break
        estimate = reconstructed_speed(weights, values, grid)
        estimate /= np.trapezoid(estimate, grid)
        rho = (1.0 - alpha) * rho + alpha * estimate
        weights = inverse_cdf(grid, rho, np.linspace(0.0, 1.0, free_probes + 2))
        weights[0], weights[-1] = left, right
        warm = decisions

    data = np.asarray(trace_rows)
    return SurfaceTrace(np.arange(rounds + 1), data[:, 0], data[:, 1], data[:, 2], data[:, 3], weights, values, decisions)

