"""Isolated adapters for the remaining manuscript RE stress benchmarks.

This module is intentionally separate from the active RE21/RE37 campaign code
while source-frozen jobs are running.  The official Tanabe--Ishibuchi Python
implementation defines constraint violation as the final minimization
objective for each problem listed here; the adapter preserves that convention.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pymoo.core.problem import Problem

from surface.api.problem import ProblemSpec
from surface.baselines.source_lock import require_git_revision
from surface.benchmarks.engineering.reproblem import (
    REPROBLEMS_REVISION,
    REPROBLEMS_URL,
    _load_official_module,
)
from surface.benchmarks.synthetic.objective import PymooObjectiveProblem

Array = np.ndarray

EXTENDED_REPROBLEMS = {
    "re22": {"objectives": 2, "variables": 3, "violation_objective": 1},
    "re33": {"objectives": 3, "variables": 4, "violation_objective": 2},
    "re41": {"objectives": 4, "variables": 7, "violation_objective": 3},
    "re42": {"objectives": 4, "variables": 6, "violation_objective": 3},
}


class OfficialExtendedREProblem(Problem):
    """Pymoo wrapper around a pinned official RE stress formulation."""

    def __init__(self, name: str, source_root: str | Path) -> None:
        canonical = name.lower()
        if canonical not in EXTENDED_REPROBLEMS:
            raise KeyError(f"unsupported extended RE problem: {name}")
        specification = EXTENDED_REPROBLEMS[canonical]
        root = Path(source_root).resolve()
        revision = require_git_revision(root, REPROBLEMS_REVISION)
        implementation = getattr(_load_official_module(root), canonical.upper())()
        dimensions = (implementation.n_objectives, implementation.n_variables)
        expected = (specification["objectives"], specification["variables"])
        if dimensions != expected:
            raise RuntimeError(f"official {canonical.upper()} dimensions changed: {dimensions}")
        if int(implementation.n_original_constraints) < 1:
            raise RuntimeError(f"{canonical.upper()} no longer exposes a violation objective")
        self.canonical_name = canonical
        self.official_implementation = implementation
        self.reproblem_source_root = root
        self.reproblem_revision = revision
        self.violation_objective = int(specification["violation_objective"])
        self.reference_front_path = (
            root / "approximated_Pareto_fronts" / f"reference_points_{canonical.upper()}.dat"
        )
        self.ideal_point_path = (
            root / "ideal_nadir_points" / f"ideal_point_{canonical.upper()}.dat"
        )
        self.nadir_point_path = (
            root / "ideal_nadir_points" / f"nadir_point_{canonical.upper()}.dat"
        )
        for path in (
            self.reference_front_path, self.ideal_point_path, self.nadir_point_path,
        ):
            if not path.is_file():
                raise FileNotFoundError(f"canonical reproblems artifact is missing: {path}")
        self.official_ideal_point = np.atleast_1d(
            np.loadtxt(self.ideal_point_path),
        ).astype(float)
        self.official_nadir_point = np.atleast_1d(
            np.loadtxt(self.nadir_point_path),
        ).astype(float)
        super().__init__(
            n_var=expected[1],
            n_obj=expected[0],
            xl=np.asarray(implementation.lbound, dtype=float),
            xu=np.asarray(implementation.ubound, dtype=float),
        )

    def _evaluate(self, decisions: Array, out: dict, *args, **kwargs) -> None:
        points = np.atleast_2d(np.asarray(decisions, dtype=float))
        values = np.vstack([
            np.asarray(self.official_implementation.evaluate(point), dtype=float)
            for point in points
        ])
        if np.any(values[:, self.violation_objective] < -1e-12):
            raise RuntimeError("official constraint-violation objective became negative")
        out["F"] = values


def make_extended_reproblem(
    name: str,
    *,
    source_root: str | Path,
    n_obj: int | None = None,
    n_var: int | None = None,
) -> PymooObjectiveProblem:
    """Construct RE22/33/41/42 with an explicit violation-objective label."""
    canonical = name.lower()
    if canonical not in EXTENDED_REPROBLEMS:
        raise KeyError(f"unsupported extended RE problem: {name}")
    specification = EXTENDED_REPROBLEMS[canonical]
    if n_obj not in (None, specification["objectives"]):
        raise ValueError(f"{canonical} has exactly {specification['objectives']} objectives")
    if n_var not in (None, specification["variables"]):
        raise ValueError(f"{canonical} has exactly {specification['variables']} variables")
    raw = OfficialExtendedREProblem(canonical, source_root)
    violation = int(specification["violation_objective"])
    return PymooObjectiveProblem(
        raw_problem=raw,
        spec=ProblemSpec(
            name=canonical,
            family="engineering",
            objective_senses=("min",) * int(specification["objectives"]),
            formulation_source=f"{REPROBLEMS_URL}@{REPROBLEMS_REVISION}",
            implementation_status="official_dependency_integrated_stress_adapter",
            reference_source=f"official approximated Pareto front at {REPROBLEMS_REVISION}",
            notes=(
                f"Stress benchmark. Objective index {violation} is the official summed "
                "constraint-violation objective; retain it as an objective and do not "
                "reinterpret it as a feasibility filter."
            ),
        ),
    )
