"""Adapter exposing existing analytic controlled charts as scalarized solvers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from surface.api.solver import SolverRequest, SolverResult
from surface.runtime.work import WorkCounters


@dataclass(frozen=True)
class AnalyticChartSolver:
    """No-approximation adapter for a chart's documented analytic solve route."""

    chart: object

    def solve(self, request: SolverRequest) -> SolverResult:
        if hasattr(self.chart, "solve"):
            decisions, objectives = self.chart.solve(request.weights, request.warm_starts, request.inner_steps)
        elif hasattr(self.chart, "scalar_solve"):
            if request.weights.shape[1] != 1:
                raise ValueError("a one-dimensional chart solver needs weights with one coordinate column")
            warm = request.warm_starts
            decisions, objectives = self.chart.scalar_solve(request.weights[:, 0], warm, request.inner_steps)
        else:
            raise TypeError("chart exposes neither solve nor scalar_solve")
        count = len(request.weights)
        return SolverResult(
            decisions=np.asarray(decisions, dtype=float),
            objectives=np.asarray(objectives, dtype=float),
            work=WorkCounters(scalarized_solves=count, terminal_solves=count if request.terminal else 0),
            diagnostics={"solver": "analytic_chart", "terminal": request.terminal},
        )
