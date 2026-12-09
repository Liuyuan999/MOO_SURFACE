"""Family-dispatched construction of bounded objective problems."""

from __future__ import annotations

from pathlib import Path

from surface.benchmarks.engineering.reproblem import make_reproblem
from surface.benchmarks.engineering.reproblem_extended import (
    EXTENDED_REPROBLEMS,
    make_extended_reproblem,
)
from surface.benchmarks.synthetic.objective import PymooObjectiveProblem
from surface.benchmarks.synthetic.objective import make_objective_problem as make_synthetic_problem


def make_objective_problem(
    name: str, *, n_obj: int | None = None, n_var: int | None = None,
    reproblems_root: str | Path | None = None,
) -> PymooObjectiveProblem:
    canonical = name.lower()
    if canonical in {"re21", "re37"}:
        if reproblems_root is None:
            raise ValueError(f"{canonical} requires an explicit pinned reproblems_root")
        return make_reproblem(
            canonical, source_root=reproblems_root, n_obj=n_obj, n_var=n_var,
        )
    if canonical in EXTENDED_REPROBLEMS:
        if reproblems_root is None:
            raise ValueError(f"{canonical} requires an explicit pinned reproblems_root")
        return make_extended_reproblem(
            canonical, source_root=reproblems_root, n_obj=n_obj, n_var=n_var,
        )
    return make_synthetic_problem(canonical, n_obj=n_obj, n_var=n_var)
