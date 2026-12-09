"""Fixed initialized-grid baseline with no preference adaptation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from surface.geometry.simplex import triangular_lattice, trimmed_barycentric_coordinates
from surface.runtime.work import WorkCounters

Array = np.ndarray


@dataclass(frozen=True)
class UniformResult:
    """The single solve pass on the original, immutable design grid."""

    weights: Array
    decisions: Array
    objectives: Array
    work: WorkCounters


def fixed_grid(weights: Array, solve: Callable[[Array, Array | None], tuple[Array, Array]]) -> UniformResult:
    """Solve once at immutable initialized weights; never adapt them."""
    frozen = np.asarray(weights, dtype=float).copy()
    if frozen.ndim not in (1, 2) or len(frozen) == 0:
        raise ValueError("weights must contain at least one one- or two-dimensional point")
    decisions, objectives = solve(frozen, None)
    return UniformResult(
        frozen, np.asarray(decisions, dtype=float), np.asarray(objectives, dtype=float),
        WorkCounters(scalarized_solves=len(frozen), terminal_solves=len(frozen)),
    )


def fixed_m3_grid(chart, *, mesh_level: int, delta: float = 0.01,
                  inner_steps: int | None = None) -> UniformResult:
    """M=3 Uniform using SURFACE's initial lattice, corners, and trim.

    The three pinned corners are solved to the chart's exact/tight route, as in
    SURFACE.  Every free point remains at its initialized lattice coordinate;
    there is no reconstruction, density update, damping, or transport.
    """
    mesh = triangular_lattice(mesh_level)
    weights = trimmed_barycentric_coordinates(mesh.uv, delta)
    corners = mesh.corner_indices
    free = mesh.free_indices
    corner_decisions, corner_objectives = chart.solve(weights[corners], None, None)
    free_decisions, free_objectives = chart.solve(weights[free], None, inner_steps)
    decisions = np.empty((len(weights), np.asarray(free_decisions).shape[1]), dtype=float)
    objectives = np.empty((len(weights), np.asarray(free_objectives).shape[1]), dtype=float)
    decisions[corners], objectives[corners] = corner_decisions, corner_objectives
    decisions[free], objectives[free] = free_decisions, free_objectives
    return UniformResult(
        weights=weights,
        decisions=decisions,
        objectives=objectives,
        work=WorkCounters(
            scalarized_solves=len(weights), terminal_solves=len(free),
            gradient_steps=len(free) * int(inner_steps or 0),
        ),
    )
