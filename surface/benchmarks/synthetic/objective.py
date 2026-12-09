"""ObjectiveProblem adapter around pinned Pymoo ZDT/DTLZ problems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from surface.api.problem import ProblemSpec
from surface.benchmarks.catalog import benchmark

from .pymoo_adapter import OFFICIAL_VERSION, make_problem

Array = np.ndarray


@dataclass(frozen=True)
class PymooObjectiveProblem:
    """Expose a pinned Pymoo problem through SURFACE's problem contract."""

    raw_problem: Any
    spec: ProblemSpec

    @property
    def n_var(self) -> int:
        return int(self.raw_problem.n_var)

    @property
    def lower_bounds(self) -> Array:
        return np.asarray(self.raw_problem.xl, dtype=float)

    @property
    def upper_bounds(self) -> Array:
        return np.asarray(self.raw_problem.xu, dtype=float)

    def evaluate(self, decisions: Array) -> Array:
        points = np.asarray(decisions, dtype=float)
        if points.ndim != 2 or points.shape[1] != self.n_var:
            raise ValueError(f"decisions must have shape (n, {self.n_var})")
        if not np.all(np.isfinite(points)):
            raise ValueError("decisions must be finite")
        if np.any(points < self.lower_bounds) or np.any(points > self.upper_bounds):
            raise ValueError("decisions fall outside the benchmark bounds")
        objectives = np.asarray(self.raw_problem.evaluate(points), dtype=float)
        expected = (len(points), self.spec.objectives)
        if objectives.shape != expected or not np.all(np.isfinite(objectives)):
            raise RuntimeError(f"Pymoo returned invalid objective array; expected {expected}")
        return objectives


def make_objective_problem(
    name: str, *, n_obj: int | None = None, n_var: int | None = None,
) -> PymooObjectiveProblem:
    """Construct one explicitly dimensioned canonical ZDT/DTLZ problem."""
    canonical = name.lower()
    catalog_spec = benchmark(canonical)
    kwargs: dict[str, int] = {}
    if canonical.startswith("zdt"):
        if n_obj not in (None, 2):
            raise ValueError(f"{canonical} has exactly two objectives")
    elif canonical.startswith("dtlz"):
        if n_obj is None or n_obj < 2:
            raise ValueError("DTLZ problems require an explicit n_obj >= 2")
        kwargs["n_obj"] = n_obj
    else:
        raise KeyError(f"not a configured Pymoo synthetic benchmark: {name}")
    if n_var is not None:
        if n_var < 1:
            raise ValueError("n_var must be positive")
        kwargs["n_var"] = n_var
    raw = make_problem(canonical, **kwargs)
    objectives = int(raw.n_obj)
    compatibility = catalog_spec.status
    if canonical in {"dtlz5", "dtlz6"} and objectives == 2:
        # Their PF is one-dimensional only when M>2; for M=2 it has full M-1 rank.
        compatibility = "candidate"
    return PymooObjectiveProblem(
        raw_problem=raw,
        spec=ProblemSpec(
            name=canonical,
            family="synthetic",
            objective_senses=("min",) * objectives,
            formulation_source=f"pymoo=={OFFICIAL_VERSION}",
            implementation_status="official_dependency_available",
            reference_source="Pymoo canonical problem implementation",
            notes=f"Compatibility classification: {compatibility}.",
        ),
    )
