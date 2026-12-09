"""Faithful full-ray Tchebysheff solver interface; no generic optimizer is assumed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from surface.api.solver import SolverRequest, SolverResult

Array = np.ndarray


@dataclass(frozen=True)
class FullRayTchebysheffSpec:
    reference_point: Array
    weight_margin: float
    local_solver_name: str
    tolerance: float

    def __post_init__(self) -> None:
        reference = np.asarray(self.reference_point, dtype=float)
        if reference.ndim != 1 or len(reference) < 2 or not np.all(np.isfinite(reference)):
            raise ValueError("reference_point must be a finite objective vector")
        if not 0.0 <= self.weight_margin < 1.0 / len(reference):
            raise ValueError("weight_margin is incompatible with the objective dimension")
        if not self.local_solver_name or self.tolerance <= 0.0:
            raise ValueError("a named local solver and positive tolerance are required")
        object.__setattr__(self, "reference_point", reference)


@runtime_checkable
class FullRayTchebysheffSolver(Protocol):
    """A task adapter must implement the documented epigraph/full-ray solve."""

    specification: FullRayTchebysheffSpec

    def solve(self, request: SolverRequest) -> SolverResult: ...
