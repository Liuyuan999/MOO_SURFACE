"""Parallel, resumable true-PF-area analysis for analytic DTLZ point sets.

This preserves the registered point-set certificate and replaces only the
47,905-point sampled-front hypervolume normalization by the exact full-front
hypervolume of the positive-orthant DTLZ sphere.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

from surface.cli.analyze_pf_area_pointsets import (
    _aggregate, _cardinality_analysis, _figures, _load, _matrix, _report, _write_csv,
)
from surface.evaluation.synthetic_pf_area import PFMetricUnavailable, pf_area_pointset_certificate
from surface.runtime.artifacts import write_json_atomic


def _analytic_dtlz_sphere_hv(reference: np.ndarray, objectives: int) -> float:
    reference = np.asarray(reference, dtype=float)
    if reference.shape != (objectives,) or np.any(reference < 1.0):
        raise ValueError("analytic DTLZ sphere HV requires every reference coordinate >= 1")
    orthant_ball = math.pi ** (0.5 * objectives) / (
        2.0 ** objectives * math.gamma(0.5 * objectives + 1.0)
    )
    return float(np.prod(reference) - orthant_ball)


def _evaluate(task: tuple[int, str, dict[str, Any], int, int]) -> tuple[int, dict[str, Any]]:
    index, suite_text, source, low_samples, high_samples = task
    suite = Path(suite_text)
    row: dict[str, Any] = {
        "suite": str(suite), "benchmark": str(source["benchmark"]),
        "objectives": int(source["objectives"]), "method": str(source["method"]),
        "seed": int(source["seed"]), "run_dir": str(source["run_dir"]),
        "source_status": str(source["status"]),
    }
    run_dir = Path(row["run_dir"])
    metrics_path, trace_path = run_dir / "metrics.json", run_dir / "trace.npz"
    if not metrics_path.is_file() or not trace_path.is_file():
        row["status"] = "source_incomplete"
        return index, row
    metrics = _load(metrics_path)
    with np.load(trace_path) as trace:
        objectives = np.asarray(trace["objectives"], dtype=float)
    row.update(
        status="evaluated", returned_points=int(len(objectives)),
        nondominated_points=int(metrics.get("nondominated_points", 0)),
        duplicate_objective_vectors=int(metrics.get("duplicate_objective_vectors", 0)),
        hypervolume=float(metrics["hypervolume"]),
    )
    try:
        certificate = pf_area_pointset_certificate(
            row["benchmark"], objectives, low_samples=low_samples, high_samples=high_samples,
        )
        row["pointset_certificate"] = certificate
        row.update(certificate["high"])
        row["uniformity"] = certificate["uniformity"]
        row["smooth_uniformity_eta20"] = certificate["smooth_uniformity_eta20"]
        row["maximum_refinement_difference"] = max(
            certificate["refinement_absolute_differences"].values()
        )
        if row["benchmark"].lower() not in {"dtlz2", "dtlz3", "dtlz4"}:
            raise PFMetricUnavailable(f"exact sphere hypervolume unavailable for {row['benchmark']}")
        dense_hv = _analytic_dtlz_sphere_hv(
            np.asarray(metrics["hypervolume_reference_point"], dtype=float), row["objectives"]
        )
        row["dense_pf_hypervolume"] = dense_hv
        row["dense_pf_hypervolume_source"] = "exact_positive_orthant_unit_sphere_full_front"
        row["normalized_hypervolume_gap"] = (
            dense_hv - row["hypervolume"]
        ) / max(abs(dense_hv), 1.0e-15)
        native = metrics.get("native_pf_area", {})
        row["native_r_pf"] = (
            float(native["residual"])
            if native.get("status") == "independently_evaluated" else None
        )
    except PFMetricUnavailable as error:
        row.update(status="not_applicable", reason=str(error))
    return index, row


def analyze(suites: list[Path], output: Path, *, low_samples: int, high_samples: int, workers: int) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / "row_checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    tasks = []
    for suite_input in suites:
        suite = suite_input.resolve()
        for source in _matrix(suite / "matrix_status.json"):
            tasks.append((len(tasks), str(suite), source, low_samples, high_samples))
    rows: list[dict[str, Any] | None] = [None] * len(tasks)
    pending = []
    for task in tasks:
        checkpoint = checkpoints / f"row-{task[0]:04d}.json"
        if checkpoint.is_file():
            rows[task[0]] = _load(checkpoint)
        else:
            pending.append(task)
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_evaluate, task) for task in pending]
            completed = len(tasks) - len(pending)
            for future in as_completed(futures):
                row_index, row = future.result()
                rows[row_index] = row
                write_json_atomic(checkpoints / f"row-{row_index:04d}.json", row)
                completed += 1
                print(f"completed {completed}/{len(tasks)}", flush=True)
    complete_rows = [row for row in rows if row is not None]
    if len(complete_rows) != len(tasks):
        raise RuntimeError("parallel analysis ended with missing rows")
    aggregate = _aggregate(complete_rows)
    payload = {
        "schema_version": "true-pf-area-pointset-analysis-parallel-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "suites": [str(path.resolve()) for path in suites],
        "low_samples": low_samples, "high_samples": high_samples,
        "workers": workers,
        "dense_pf_hypervolume_source": "exact_positive_orthant_unit_sphere_full_front",
        "evaluated_runs": sum(row.get("status") == "evaluated" for row in complete_rows),
        "not_applicable_runs": sum(row.get("status") == "not_applicable" for row in complete_rows),
        "incomplete_runs": sum(row.get("status") == "source_incomplete" for row in complete_rows),
        "individual_rows": complete_rows, "aggregate_rows": aggregate,
    }
    write_json_atomic(output / "summary.json", payload)
    _write_csv(output / "individual_metrics.csv", complete_rows)
    _write_csv(output / "aggregate_metrics.csv", aggregate)
    _report(output / "REPORT.md", suites, aggregate)
    _figures(aggregate, output)
    _cardinality_analysis(aggregate, output)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--low-samples", type=int, default=8192)
    parser.add_argument("--high-samples", type=int, default=32768)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.low_samples < 2 or args.high_samples <= args.low_samples:
        parser.error("require 2 <= low-samples < high-samples")
    if args.workers < 1:
        parser.error("workers must be positive")
    print(analyze(args.suite, args.output, low_samples=args.low_samples,
                  high_samples=args.high_samples, workers=args.workers))
    return 0


if __name__ == "__main__":
    sys.exit(main())
