"""Pinned adapters for the canonical Tanabe--Ishibuchi RE problems.

The objective formulas are executed from the authors' checkout rather than
copied into SURFACE. This keeps Python and MATLAB tied to one revision.
"""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

import numpy as np
from pymoo.core.problem import Problem

from surface.api.problem import ProblemSpec
from surface.baselines.source_lock import require_git_revision
from surface.benchmarks.synthetic.objective import PymooObjectiveProblem

Array = np.ndarray
REPROBLEMS_REVISION = "7876b4e465eac381a256e461d1310b8bb2b92846"
REPROBLEMS_URL = "https://github.com/ryojitanabe/reproblems"
SUPPORTED_REPROBLEMS = {"re21": (2, 4), "re37": (3, 4)}


def _load_official_module(source_root: Path) -> ModuleType:
    source = source_root / "reproblem_python_ver" / "reproblem.py"
    if not source.is_file():
        raise FileNotFoundError(f"canonical reproblems Python source is missing: {source}")
    module_spec = spec_from_file_location("surface_pinned_reproblem", source)
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(f"cannot load canonical reproblems source: {source}")
    module = module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


class OfficialREProblem(Problem):
    """Pymoo problem whose values come from the pinned official code."""

    def __init__(self, name: str, source_root: str | Path) -> None:
        canonical = name.lower()
        if canonical not in SUPPORTED_REPROBLEMS:
            raise KeyError(f"unsupported canonical RE problem: {name}")
        root = Path(source_root).resolve()
        revision = require_git_revision(root, REPROBLEMS_REVISION)
        implementation = getattr(_load_official_module(root), canonical.upper())()
        expected_objectives, expected_variables = SUPPORTED_REPROBLEMS[canonical]
        if (implementation.n_objectives, implementation.n_variables) != (
            expected_objectives, expected_variables,
        ):
            raise RuntimeError(f"official {canonical.upper()} dimensions changed unexpectedly")
        self.canonical_name = canonical
        self.official_implementation = implementation
        self.reproblem_source_root = root
        self.reproblem_revision = revision
        self.reference_front_path = root / "approximated_Pareto_fronts" / f"reference_points_{canonical.upper()}.dat"
        self.ideal_point_path = root / "ideal_nadir_points" / f"ideal_point_{canonical.upper()}.dat"
        self.nadir_point_path = root / "ideal_nadir_points" / f"nadir_point_{canonical.upper()}.dat"
        for path in (self.reference_front_path, self.ideal_point_path, self.nadir_point_path):
            if not path.is_file():
                raise FileNotFoundError(f"canonical reproblems data are missing: {path}")
        self.official_ideal_point = np.atleast_1d(np.loadtxt(self.ideal_point_path)).astype(float)
        self.official_nadir_point = np.atleast_1d(np.loadtxt(self.nadir_point_path)).astype(float)
        super().__init__(
            n_var=expected_variables,
            n_obj=expected_objectives,
            xl=np.asarray(implementation.lbound, dtype=float),
            xu=np.asarray(implementation.ubound, dtype=float),
        )

    def _evaluate(self, decisions: Array, out: dict, *args, **kwargs) -> None:
        points = np.atleast_2d(np.asarray(decisions, dtype=float))
        out["F"] = np.vstack([
            np.asarray(self.official_implementation.evaluate(point), dtype=float)
            for point in points
        ])


def make_reproblem(
    name: str, *, source_root: str | Path,
    n_obj: int | None = None, n_var: int | None = None,
) -> PymooObjectiveProblem:
    """Construct RE21 or RE37 from the immutable authors' checkout."""
    canonical = name.lower()
    if canonical not in SUPPORTED_REPROBLEMS:
        raise KeyError(f"unsupported canonical RE problem: {name}")
    expected_objectives, expected_variables = SUPPORTED_REPROBLEMS[canonical]
    if n_obj not in (None, expected_objectives):
        raise ValueError(f"{canonical} has exactly {expected_objectives} objectives")
    if n_var not in (None, expected_variables):
        raise ValueError(f"{canonical} has exactly {expected_variables} decision variables")
    raw = OfficialREProblem(canonical, source_root)
    return PymooObjectiveProblem(
        raw_problem=raw,
        spec=ProblemSpec(
            name=canonical,
            family="engineering",
            objective_senses=("min",) * expected_objectives,
            formulation_source=f"{REPROBLEMS_URL}@{REPROBLEMS_REVISION}",
            implementation_status="official_dependency_available",
            reference_source=f"official approximated Pareto front at {REPROBLEMS_REVISION}",
            notes=("Compatibility classification: candidate. All objectives use the "
                   "canonical all-minimization orientation; no constraint objective is appended."),
        ),
    )
