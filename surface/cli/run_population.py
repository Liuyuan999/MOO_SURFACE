"""Run the pinned Pymoo ZDT/DTLZ baseline smoke matrix."""

from __future__ import annotations

import argparse
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from surface.baselines.pymoo_population import (
    PYMOO_DEPENDENCY,
    PymooPopulationBaseline,
    PymooPopulationSettings,
)
from surface.benchmarks.synthetic.objective import make_objective_problem
from surface.runtime.artifacts import (
    write_json_atomic,
    write_npz_atomic,
    write_text_atomic,
    write_yaml_atomic,
)
from surface.runtime.config import config_digest, load_and_resolve, resolve_config
from surface.runtime.manifest import RunManifest

SOURCE_PATHS = (
    "surface/api/method.py",
    "surface/api/problem.py",
    "surface/baselines/external.py",
    "surface/baselines/population.py",
    "surface/baselines/pymoo_population.py",
    "surface/benchmarks/catalog.py",
    "surface/benchmarks/synthetic/pymoo_adapter.py",
    "surface/benchmarks/synthetic/objective.py",
    "surface/cli/run_population.py",
    "surface/runtime/artifacts.py",
    "surface/runtime/config.py",
    "surface/runtime/manifest.py",
    "surface/runtime/work.py",
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _positive_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _dimension_value(mapping: Mapping[str, Any], n_obj: int, name: str) -> int:
    if not isinstance(mapping, Mapping) or str(n_obj) not in mapping:
        raise ValueError(f"{name} must explicitly define objective dimension {n_obj}")
    return _positive_int(mapping[str(n_obj)], f"{name}.{n_obj}")


def _problem_matrix(config: Mapping[str, Any]) -> list[tuple[str, int, int]]:
    problems = config.get("problems")
    if not isinstance(problems, list) or not problems:
        raise ValueError("problems must be a non-empty list")
    matrix: list[tuple[str, int, int]] = []
    for index, entry in enumerate(problems):
        if not isinstance(entry, Mapping):
            raise ValueError(f"problems[{index}] must be a mapping")
        name = entry.get("name")
        dimensions = entry.get("objectives")
        n_var = _positive_int(entry.get("decision_variables"), f"problems[{index}].decision_variables")
        if not isinstance(name, str) or not name:
            raise ValueError(f"problems[{index}].name must be non-empty")
        if not isinstance(dimensions, list) or not dimensions:
            raise ValueError(f"problems[{index}].objectives must be non-empty")
        for n_obj in dimensions:
            matrix.append((name.lower(), _positive_int(n_obj, "objective count"), n_var))
    if len(matrix) != len(set(matrix)):
        raise ValueError("problem matrix contains duplicate cells")
    return matrix


def _validate_complete_catalog(matrix: list[tuple[str, int, int]]) -> None:
    names = {name for name, _, _ in matrix}
    expected = {
        "zdt1", "zdt2", "zdt3", "zdt4", "zdt6",
        "dtlz1", "dtlz2", "dtlz3", "dtlz4", "dtlz5", "dtlz6", "dtlz7",
    }
    if names != expected:
        raise ValueError(
            f"complete smoke catalog mismatch: missing={sorted(expected - names)}, "
            f"extra={sorted(names - expected)}"
        )


def _run_dir(output_root: Path, name: str, n_obj: int, algorithm: str, seed: int) -> Path:
    path = (
        output_root / "baseline_smoke" / name / f"m{n_obj}" / algorithm
        / f"{_timestamp()}-seed{seed}"
    )
    path.mkdir(parents=True, exist_ok=False)
    return path


def _metrics(result, problem, elapsed: float) -> dict[str, Any]:
    objectives = result.objectives
    nondominated = NonDominatedSorting().do(objectives, only_non_dominated_front=True)
    unique_objectives = len(np.unique(objectives, axis=0))
    return {
        "status": "smoke_passed_not_reportable",
        "benchmark": problem.spec.name,
        "compatibility_label": problem.spec.notes.removeprefix(
            "Compatibility classification: "
        ).removesuffix("."),
        "objectives": problem.spec.objectives,
        "decision_variables": problem.n_var,
        "returned_population": len(objectives),
        "nondominated_population": int(len(nondominated)),
        "duplicate_objective_vectors": int(len(objectives) - unique_objectives),
        "objective_minima": np.min(objectives, axis=0).tolist(),
        "objective_maxima": np.max(objectives, axis=0).tolist(),
        "work": result.work.as_dict(),
        "wall_time_seconds": elapsed,
        "note": "Execution/integration smoke only; shared reference metrics and final protocol remain gated.",
    }


def _write_run_inputs(run_dir: Path, child: Mapping[str, Any], root: Path) -> None:
    resolved = resolve_config(child)
    manifest = RunManifest.create(resolved, root=root, source_paths=SOURCE_PATHS)
    write_yaml_atomic(run_dir / "config.yaml", resolved)
    write_yaml_atomic(run_dir / "config.resolved.yaml", resolved)
    write_text_atomic(run_dir / "config.sha256", config_digest(resolved) + "\n")
    write_json_atomic(run_dir / "manifest.json", manifest.as_dict())
    write_json_atomic(run_dir / "environment.json", manifest.as_dict())
    write_json_atomic(run_dir / "environment.lock.json", manifest.as_dict())


def run_suite(config: Mapping[str, Any], *, root: str | Path = ".") -> Path:
    resolved = resolve_config(config)
    root_path = Path(root).resolve()
    output_root = Path(resolved.get("output_root", "results"))
    if not output_root.is_absolute():
        output_root = root_path / output_root
    matrix = _problem_matrix(resolved)
    if resolved.get("require_complete_catalog", False):
        _validate_complete_catalog(matrix)
    methods = resolved.get("methods")
    if (
        not isinstance(methods, list)
        or not methods
        or any(method not in {"moead", "nsga3", "smsemoa"} for method in methods)
        or len(set(methods)) != len(methods)
    ):
        raise ValueError("methods must be a unique non-empty subset of moead/nsga3/smsemoa")
    seeds = resolved.get("seeds")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("seeds must be unique non-negative integers")
    partitions = resolved.get("reference_partitions")
    budgets = resolved.get("evaluation_budgets")
    tag = str(resolved.get("tag", "pymoo-population-smoke"))
    suite_dir = output_root / "baseline_smoke" / "_suites" / f"{_timestamp()}-{tag}"
    suite_dir.mkdir(parents=True, exist_ok=False)
    write_yaml_atomic(suite_dir / "config.resolved.yaml", resolved)
    rows: list[dict[str, Any]] = []
    for name, n_obj, n_var in matrix:
        partition = _dimension_value(partitions, n_obj, "reference_partitions")
        population_size = math.comb(partition + n_obj - 1, n_obj - 1)
        budget = _dimension_value(budgets, n_obj, "evaluation_budgets")
        for method in methods:
            for seed in seeds:
                run_dir = _run_dir(output_root, name, n_obj, method, seed)
                child = {
                    "benchmark": name,
                    "implementation_status": "official_dependency_available_smoke_only",
                    "method": method,
                    "objectives": n_obj,
                    "decision_variables": n_var,
                    "population_size": population_size,
                    "evaluation_budget": budget,
                    "seed": seed,
                    "reference_partitions": partition,
                    "operators": resolved.get("operators"),
                    "source_suite": tag,
                }
                _write_run_inputs(run_dir, child, root_path)
                row = {
                    "benchmark": name,
                    "objectives": n_obj,
                    "method": method,
                    "seed": seed,
                    "run_dir": str(run_dir),
                }
                try:
                    problem = make_objective_problem(name, n_obj=n_obj, n_var=n_var)
                    operator_config = resolved.get("operators")
                    if not isinstance(operator_config, Mapping):
                        raise ValueError("operators must be an explicit mapping")
                    settings = PymooPopulationSettings(
                        algorithm=method,
                        population_size=population_size,
                        evaluation_budget=budget,
                        seed=seed,
                        reference_partitions=partition,
                        n_neighbors=_positive_int(
                            operator_config.get("moead_neighbors"), "operators.moead_neighbors"
                        ),
                        neighbor_mating_probability=float(
                            operator_config.get("moead_neighbor_mating_probability")
                        ),
                        crossover_probability=float(operator_config.get("sbx_probability")),
                        crossover_eta=float(operator_config.get("sbx_eta")),
                        crossover_offspring=_positive_int(
                            operator_config.get("offspring"), "operators.offspring"
                        ),
                        mutation_probability=float(operator_config.get("pm_probability")),
                        mutation_eta=float(operator_config.get("pm_eta")),
                    )
                    baseline = PymooPopulationBaseline(settings, n_obj=n_obj)
                    started = time.perf_counter()
                    result = baseline.run(problem)
                    elapsed = time.perf_counter() - started
                    write_npz_atomic(
                        run_dir / "trace.npz",
                        weights=result.weights,
                        decisions=result.decisions,
                        objectives=result.objectives,
                        reference_directions=baseline.reference_directions,
                    )
                    metrics = _metrics(result, problem, elapsed)
                    write_json_atomic(run_dir / "metrics.json", metrics)
                    write_json_atomic(run_dir / "method_metadata.json", result.metadata)
                    row.update(
                        status=metrics["status"],
                        objective_evaluations=result.work.objective_evaluations,
                    )
                except Exception as error:
                    failure = {
                        "status": "smoke_failed",
                        "error_type": type(error).__name__,
                        "message": str(error),
                    }
                    write_json_atomic(run_dir / "failure.json", failure)
                    row.update(failure)
                rows.append(row)
                write_json_atomic(suite_dir / "matrix_status.json", rows)
    failures = sum(row["status"] == "smoke_failed" for row in rows)
    summary = {
        "status": "smoke_passed_not_reportable" if failures == 0 else "smoke_failed",
        "cells": len(rows),
        "failures": failures,
        "dependency": PYMOO_DEPENDENCY.as_dict(),
        "runs": rows,
    }
    write_json_atomic(suite_dir / "summary.json", summary)
    if failures:
        raise RuntimeError(f"{failures} baseline smoke cells failed; see {suite_dir}")
    return suite_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    config = load_and_resolve(args.config)
    suite_dir = run_suite(config, root=Path.cwd())
    print(suite_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
