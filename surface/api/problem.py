"""Problem-level contracts shared by controlled and external benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import numpy as np

Array = np.ndarray
ObjectiveSense = Literal["min", "max"]


@dataclass(frozen=True)
class ProblemSpec:
    """Immutable declaration of a benchmark, not a claim that it has run."""

    name: str
    family: str
    objective_senses: tuple[ObjectiveSense, ...]
    formulation_source: str
    implementation_status: str
    reference_source: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.family:
            raise ValueError("name and family must be non-empty")
        if not self.objective_senses:
            raise ValueError("at least one objective is required")

    @property
    def objectives(self) -> int:
        return len(self.objective_senses)


@runtime_checkable
class ObjectiveProblem(Protocol):
    """A minimization-normalized objective problem.

    Adapters must transform maximization objectives before exposing this
    protocol and record that transformation in their manifest.
    """

    spec: ProblemSpec

    def evaluate(self, decisions: Array) -> Array:
        """Return shape ``(n_points, spec.objectives)`` objective values."""
