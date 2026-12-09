"""Contracts for scalarized solver calls and their measured work."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from surface.runtime.work import WorkCounters

Array = np.ndarray


@dataclass(frozen=True)
class SolverRequest:
    weights: Array
    warm_starts: Array | None = None
    inner_steps: int | None = None
    terminal: bool = False

    def __post_init__(self) -> None:
        weights = np.asarray(self.weights, dtype=float)
        if weights.ndim != 2 or weights.shape[0] == 0:
            raise ValueError("weights must have shape (n_points, objectives)")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("weights must be finite and non-negative")
        if self.warm_starts is not None and len(self.warm_starts) != len(weights):
            raise ValueError("warm_starts must align with weights")
        if self.inner_steps is not None and self.inner_steps < 0:
            raise ValueError("inner_steps must be non-negative or None")
        object.__setattr__(self, "weights", weights)
        if self.warm_starts is not None:
            object.__setattr__(self, "warm_starts", np.asarray(self.warm_starts, dtype=float))


@dataclass(frozen=True)
class SolverResult:
    decisions: Array
    objectives: Array
    work: WorkCounters
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        decisions = np.asarray(self.decisions, dtype=float)
        objectives = np.asarray(self.objectives, dtype=float)
        if decisions.ndim != 2 or objectives.ndim != 2:
            raise ValueError("decisions and objectives must be two-dimensional")
        if len(decisions) != len(objectives):
            raise ValueError("decisions and objectives must have equal point counts")
        if not np.all(np.isfinite(decisions)) or not np.all(np.isfinite(objectives)):
            raise ValueError("solver outputs must be finite")
        object.__setattr__(self, "decisions", decisions)
        object.__setattr__(self, "objectives", objectives)


@runtime_checkable
class ScalarizedSolver(Protocol):
    """Batched minimization scalarization solver with explicit accounting."""

    def solve(self, request: SolverRequest) -> SolverResult: ...
