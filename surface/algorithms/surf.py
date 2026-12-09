"""Explicit independent M=2 SURF inverse-chord-CDF implementation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from surface.controlled import chart_speed, pf_cell_residual, reconstructed_speed
from surface.transport.inverse_cdf import inverse_cdf

Array = np.ndarray


@dataclass(frozen=True)
class SURFTrace:
    rounds: Array
    residual: Array
    density_error: Array
    decision_error: Array
    coupled_error: Array
    final_weights: Array
    final_values: Array
    final_decisions: Array


def run_surf_1d(chart, *, free_probes: int, rounds: int, alpha: float, delta: float,
                inner_steps: int | None, grid_size: int = 4097) -> SURFTrace:
    """SURF's ordered chord-length inverse-CDF update on the trimmed interval.

    It is intentionally separate from ``run_surface_1d`` so their traces can
    be tested for equality, while sharing only numerical primitives.
    """
    if free_probes < 1 or rounds < 0 or not 0.0 < alpha <= 1.0 or not 0.0 <= delta < 0.5:
        raise ValueError("invalid SURF configuration")
    left, right = delta, 1.0 - delta
    weights = np.linspace(left, right, free_probes + 2)
    grid = np.linspace(left, right, grid_size)
    density = np.ones_like(grid) / (right - left)
    target = chart_speed(chart, grid)
    target /= np.trapezoid(target, grid)
    warm: Array | None = None
    rows: list[tuple[float, float, float, float]] = []
    for iteration in range(rounds + 1):
        decisions, values = chart.scalar_solve(weights, warm, inner_steps)
        decision_error = float(np.max(np.linalg.norm(decisions - chart.exact_decision(weights), axis=1)))
        density_error = float(np.max(np.abs(density - target)))
        coupled_error = density_error + (1.0 + alpha * free_probes) * decision_error
        rows.append((pf_cell_residual(chart, weights), density_error, decision_error, coupled_error))
        if iteration == rounds:
            break
        chord_density = reconstructed_speed(weights, values, grid)
        chord_density /= np.trapezoid(chord_density, grid)
        density = (1.0 - alpha) * density + alpha * chord_density
        weights = inverse_cdf(grid, density, np.linspace(0.0, 1.0, free_probes + 2))
        weights[0], weights[-1] = left, right
        warm = decisions
    data = np.asarray(rows)
    return SURFTrace(np.arange(rounds + 1), data[:, 0], data[:, 1], data[:, 2], data[:, 3], weights, values, decisions)
