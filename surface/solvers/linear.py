"""Strongly-convex weighted quadratic linear-scalarization control solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from surface.api.solver import SolverRequest, SolverResult
from surface.runtime.work import WorkCounters

Array = np.ndarray


@dataclass(frozen=True)
class WeightedQuadraticSolver:
    """Solve ``min_x sum_m w_m ||x-c_m||^2 / 2`` exactly or by gradient steps."""

    centers: Array
    step_size: float = 1.0

    def __post_init__(self) -> None:
        centers = np.asarray(self.centers, dtype=float)
        if centers.ndim != 2 or len(centers) < 2 or not np.all(np.isfinite(centers)):
            raise ValueError("centers must be a finite (objectives, decisions) matrix")
        if not 0.0 < self.step_size <= 1.0:
            raise ValueError("step_size must lie in (0, 1]")
        object.__setattr__(self, "centers", centers)

    def exact_decision(self, weights: Array) -> Array:
        values = np.asarray(weights, dtype=float)
        if values.ndim != 2 or values.shape[1] != len(self.centers) or np.any(values < 0.0):
            raise ValueError("weights must be nonnegative and align with centers")
        totals = values.sum(axis=1, keepdims=True)
        if np.any(totals <= 0.0):
            raise ValueError("each scalarization must have positive total weight")
        return values @ self.centers / totals

    def objectives(self, decisions: Array) -> Array:
        points = np.asarray(decisions, dtype=float)
        return 0.5 * np.sum((points[:, None, :] - self.centers[None, :, :]) ** 2, axis=2)

    def solve(self, request: SolverRequest) -> SolverResult:
        target = self.exact_decision(request.weights)
        if request.inner_steps is None:
            decisions = target
            steps = 0
        else:
            if request.warm_starts is None:
                decisions = np.zeros_like(target)
            else:
                decisions = request.warm_starts.copy()
                if decisions.shape != target.shape:
                    raise ValueError("warm starts must match the decision dimension")
            curvature = request.weights.sum(axis=1, keepdims=True)
            for _ in range(request.inner_steps):
                decisions -= self.step_size * curvature * (decisions - target)
            steps = request.inner_steps * len(decisions)
        count = len(request.weights)
        return SolverResult(
            decisions=decisions,
            objectives=self.objectives(decisions),
            work=WorkCounters(
                scalarized_solves=count,
                terminal_solves=count if request.terminal else 0,
                gradient_steps=steps,
            ),
            diagnostics={"solver": "weighted_quadratic", "max_decision_error": float(np.max(np.abs(decisions - target)))},
        )
