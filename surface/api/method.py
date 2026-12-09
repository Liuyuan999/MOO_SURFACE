"""Common contract for SURFACE, Uniform, and faithful baseline adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from surface.api.problem import ObjectiveProblem
from surface.runtime.work import WorkCounters

Array = np.ndarray


@dataclass(frozen=True)
class MethodResult:
    weights: Array
    decisions: Array
    objectives: Array
    work: WorkCounters
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        weights = np.asarray(self.weights, dtype=float)
        decisions = np.asarray(self.decisions, dtype=float)
        objectives = np.asarray(self.objectives, dtype=float)
        if weights.ndim != 2 or decisions.ndim != 2 or objectives.ndim != 2:
            raise ValueError("weights, decisions, and objectives must be two-dimensional")
        if not (len(weights) == len(decisions) == len(objectives)):
            raise ValueError("all result arrays must contain the same number of points")
        if not np.all(np.isfinite(weights)) or not np.all(np.isfinite(decisions)) or not np.all(np.isfinite(objectives)):
            raise ValueError("method result arrays must be finite")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "decisions", decisions)
        object.__setattr__(self, "objectives", objectives)


@runtime_checkable
class DesignMethod(Protocol):
    name: str

    def run(self, problem: ObjectiveProblem) -> MethodResult: ...
