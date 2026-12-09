"""Post-process common true-PF-area point-set metrics for completed suites."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymoo.indicators.hv import HV

from surface.evaluation.synthetic_pf_area import (
    PFMetricUnavailable,
    pf_area_pointset_certificate,
)
from surface.runtime.artifacts import write_json_atomic, write_text_atomic

FIELDS = (
    "mass_max_relative_deviation",
    "mass_mean_absolute_relative_deviation",
    "mass_rms_relative_deviation",
    "mass_entropy_evenness",
    "area_weighted_igd",
    "pf_area_fill_distance",
    "pf_area_distance_p95",
    "generational_distance_to_pf",
    "maximum_distance_to_pf",
)


def _load(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def _matrix(path: Path) -> list[dict[str, Any]]:
    payload = _load(path)
    if isinstance(payload, dict):
        payload = payload.get("rows", payload.get("runs", payload))
    if not isinstance(payload, list):
        raise ValueError(f"matrix status is not a row list: {path}")
    return payload


def _dense_hv(suite: Path, row: dict[str, Any], metrics: dict[str, Any]) -> float:
    name = str(row["benchmark"])
    objectives = int(row["objectives"])
    reference_path = suite / "references" / f"{name}-m{objectives}.npz"
    if not reference_path.is_file():
        raise FileNotFoundError(f"independent reference artifact missing: {reference_path}")
    with np.load(reference_path) as reference:
        points = np.asarray(
            reference["metric_objectives"]
            if "metric_objectives" in reference else reference["objectives"],
            dtype=float,
        )
    ref_point = np.asarray(metrics["hypervolume_reference_point"], dtype=float)
    return float(HV(ref_point=ref_point)(points))


def _rows(
    suites: list[Path], *, low_samples: int, high_samples: int,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    dense_cache: dict[tuple[str, str, int], float] = {}
    for suite_input in suites:
        suite = suite_input.resolve()
        for source in _matrix(suite / "matrix_status.json"):
            row = {
                "suite": str(suite),
                "benchmark": str(source["benchmark"]),
                "objectives": int(source["objectives"]),
                "method": str(source["method"]),
                "seed": int(source["seed"]),
                "run_dir": str(source["run_dir"]),
                "source_status": str(source["status"]),
            }
            run_dir = Path(row["run_dir"])
            metrics_path = run_dir / "metrics.json"
            trace_path = run_dir / "trace.npz"
            if not metrics_path.is_file() or not trace_path.is_file():
                row.update(status="source_incomplete")
                output.append(row)
                continue
            metrics = _load(metrics_path)
            with np.load(trace_path) as trace:
                objectives = np.asarray(trace["objectives"], dtype=float)
            row.update(
                status="evaluated",
                returned_points=int(len(objectives)),
                nondominated_points=int(metrics.get("nondominated_points", 0)),
                duplicate_objective_vectors=int(metrics.get("duplicate_objective_vectors", 0)),
                hypervolume=float(metrics["hypervolume"]),
            )
            try:
                certificate = pf_area_pointset_certificate(
                    row["benchmark"], objectives,
                    low_samples=low_samples, high_samples=high_samples,
                )
                row["pointset_certificate"] = certificate
                row.update(certificate["high"])
                row["uniformity"] = certificate["uniformity"]
                row["smooth_uniformity_eta20"] = certificate["smooth_uniformity_eta20"]
                row["maximum_refinement_difference"] = max(
                    certificate["refinement_absolute_differences"].values()
                )
                key = (str(suite), row["benchmark"], row["objectives"])
                if key not in dense_cache:
                    dense_cache[key] = _dense_hv(suite, source, metrics)
                row["dense_pf_hypervolume"] = dense_cache[key]
                row["normalized_hypervolume_gap"] = (
                    dense_cache[key] - row["hypervolume"]
                ) / max(abs(dense_cache[key]), 1e-15)
                native = metrics.get("native_pf_area", {})
                row["native_r_pf"] = (
                    float(native["residual"])
                    if native.get("status") == "independently_evaluated"
                    else None
                )
            except PFMetricUnavailable as error:
                row.update(status="not_applicable", reason=str(error))
            output.append(row)
    return output


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("status") == "evaluated":
            groups[(
                row["benchmark"], row["objectives"],
                row["returned_points"], row["method"],
            )].append(row)
    aggregate = []
    scalar_fields = (
        *FIELDS, "uniformity", "smooth_uniformity_eta20",
        "hypervolume", "normalized_hypervolume_gap",
    )
    for (benchmark, objectives, returned, method), group in sorted(groups.items()):
        item: dict[str, Any] = {
            "benchmark": benchmark,
            "objectives": objectives,
            "returned_points": returned,
            "method": method,
            "runs": len(group),
            "seeds": sorted(row["seed"] for row in group),
            "duplicate_runs": sum(row["duplicate_objective_vectors"] > 0 for row in group),
            "minimum_nondominated_points": min(row["nondominated_points"] for row in group),
        }
        for field in scalar_fields:
            values = [float(row[field]) for row in group]
            item[f"{field}_mean"] = mean(values)
            item[f"{field}_sample_std"] = stdev(values) if len(values) > 1 else 0.0
        native = [float(row["native_r_pf"]) for row in group if row["native_r_pf"] is not None]
        item["native_r_pf_mean"] = mean(native) if native else None
        item["native_r_pf_sample_std"] = stdev(native) if len(native) > 1 else (0.0 if native else None)
        aggregate.append(item)

    by_task: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in aggregate:
        by_task[(row["benchmark"], row["objectives"], row["returned_points"])].append(row)
    for group in by_task.values():
        ranked = sorted(group, key=lambda row: (
            row["mass_max_relative_deviation_mean"],
            row["area_weighted_igd_mean"],
            row["method"],
        ))
        for rank, row in enumerate(ranked, 1):
            row["rank_by_pf_mass_max"] = rank
        for row in group:
            x = row["mass_max_relative_deviation_mean"]
            y = row["normalized_hypervolume_gap_mean"]
            row["residual_hv_pareto_efficient"] = not any(
                other is not row
                and other["mass_max_relative_deviation_mean"] <= x
                and other["normalized_hypervolume_gap_mean"] <= y
                and (
                    other["mass_max_relative_deviation_mean"] < x
                    or other["normalized_hypervolume_gap_mean"] < y
                )
                for other in group
            )
    return aggregate


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row if key != "pointset_certificate"})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _show(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return f"{float(value):.6g}"


def _report(path: Path, suites: list[Path], rows: list[dict[str, Any]]) -> None:
    lines = [
        "# All-method true-PF-area point-set analysis", "",
        "Sources:", *[f"- `{suite.resolve()}`" for suite in suites], "",
        "The reference is an independently generated approximately equal-area sample "
        "of the analytic PF. Smaller is better for mass residuals, PF-area IGD, "
        "fill distance, PF distance, and normalized HV gap; entropy evenness is "
        "best at one. Native R_PF is shown only where connected cells exist.", "",
        "| task | M | N | method | runs | R_inf | R_1 | R_2 | evenness | "
        "IGD_A | fill p95 | fill max | GD-to-PF | Uniformity | Smooth Uniformity | "
        "HV gap | native R_PF | PF/HV Pareto | rank |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['benchmark']} | {row['objectives']} | {row['returned_points']} | "
            f"{row['method']} | {row['runs']} | "
            f"{_show(row['mass_max_relative_deviation_mean'])} | "
            f"{_show(row['mass_mean_absolute_relative_deviation_mean'])} | "
            f"{_show(row['mass_rms_relative_deviation_mean'])} | "
            f"{_show(row['mass_entropy_evenness_mean'])} | "
            f"{_show(row['area_weighted_igd_mean'])} | "
            f"{_show(row['pf_area_distance_p95_mean'])} | "
            f"{_show(row['pf_area_fill_distance_mean'])} | "
            f"{_show(row['generational_distance_to_pf_mean'])} | "
            f"{_show(row['uniformity_mean'])} | "
            f"{_show(row['smooth_uniformity_eta20_mean'])} | "
            f"{_show(row['normalized_hypervolume_gap_mean'])} | "
            f"{_show(row['native_r_pf_mean'])} | "
            f"{_show(row['residual_hv_pareto_efficient'])} | "
            f"{row['rank_by_pf_mass_max']} |"
        )
    write_text_atomic(path, "\n".join(lines) + "\n")


def _figures(rows: list[dict[str, Any]], output: Path) -> None:
    groups = sorted({
        (row["benchmark"], row["objectives"], row["returned_points"]) for row in rows
    })
    if not groups:
        return
    columns = min(3, len(groups))
    row_count = math.ceil(len(groups) / columns)
    figure, axes = plt.subplots(
        row_count, columns, figsize=(5.2 * columns, 4.2 * row_count),
        squeeze=False, constrained_layout=True,
    )
    for axis, key in zip(axes.ravel(), groups):
        group = [
            row for row in rows
            if (row["benchmark"], row["objectives"], row["returned_points"]) == key
        ]
        for row in group:
            axis.scatter(
                row["mass_max_relative_deviation_mean"],
                row["normalized_hypervolume_gap_mean"],
                marker="o" if row["residual_hv_pareto_efficient"] else "x",
            )
            axis.annotate(
                row["method"],
                (row["mass_max_relative_deviation_mean"],
                 row["normalized_hypervolume_gap_mean"]),
                fontsize=7, xytext=(3, 3), textcoords="offset points",
            )
        axis.set_title(f"{key[0]} M={key[1]} N={key[2]}")
        axis.set_xlabel("PF mass max residual")
        axis.set_ylabel("normalized HV gap")
        axis.grid(alpha=0.25)
    for axis in axes.ravel()[len(groups):]:
        axis.set_visible(False)
    figure.savefig(output / "residual_vs_hv_gap.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(
        row_count, columns, figsize=(5.2 * columns, 4.2 * row_count),
        squeeze=False, constrained_layout=True,
    )
    for axis, key in zip(axes.ravel(), groups):
        group = [
            row for row in rows
            if (row["benchmark"], row["objectives"], row["returned_points"]) == key
        ]
        for row in group:
            axis.scatter(row["area_weighted_igd_mean"], row["pf_area_fill_distance_mean"])
            axis.annotate(
                row["method"],
                (row["area_weighted_igd_mean"], row["pf_area_fill_distance_mean"]),
                fontsize=7, xytext=(3, 3), textcoords="offset points",
            )
        axis.set_title(f"{key[0]} M={key[1]} N={key[2]}")
        axis.set_xlabel("true-PF-area IGD")
        axis.set_ylabel("PF-area fill distance")
        axis.grid(alpha=0.25)
    for axis in axes.ravel()[len(groups):]:
        axis.set_visible(False)
    figure.savefig(output / "mean_vs_worst_coverage.png", dpi=180)
    plt.close(figure)


def _cardinality_analysis(rows: list[dict[str, Any]], output: Path) -> None:
    """Report within-method metric trends when a task has multiple cardinalities."""
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["benchmark"], row["objectives"])].append(row)
    grouped = {key: group for key, group in grouped.items()
               if len({row["returned_points"] for row in group}) >= 2}
    if not grouped:
        return
    fields = (
        ("mass_max_relative_deviation_mean", r"PF mass $R_\infty$"),
        ("area_weighted_igd_mean", "true-PF-area IGD"),
        ("pf_area_fill_distance_mean", "PF-area fill distance"),
        ("normalized_hypervolume_gap_mean", "normalized HV gap"),
    )
    findings = [
        "# Matched-cardinality findings", "",
        "Within-method comparisons; smaller is better. An HV improvement means "
        "the normalized gap to the dense analytic PF decreased.", "",
        "| task | M | method | N low | N high | R_inf low | R_inf high | "
        "IGD_A low | IGD_A high | fill low | fill high | HV gap low | HV gap high |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (benchmark, objectives), group in sorted(grouped.items()):
        methods = sorted({row["method"] for row in group})
        figure, axes = plt.subplots(2, 2, figsize=(10, 7.4), constrained_layout=True)
        for axis, (field, label) in zip(axes.ravel(), fields):
            for method in methods:
                series = sorted((row for row in group if row["method"] == method),
                                key=lambda row: row["returned_points"])
                if len(series) >= 2:
                    axis.plot([row["returned_points"] for row in series],
                              [row[field] for row in series], "o-", label=method)
            axis.set(xlabel="returned points N", ylabel=label)
            axis.grid(alpha=0.25)
        axes[0, 0].legend(fontsize=7, ncol=2)
        figure.suptitle(f"{benchmark} M={objectives}: matched-cardinality trends")
        figure.savefig(output / f"cardinality_{benchmark}_m{objectives}.png", dpi=180)
        plt.close(figure)
        for method in methods:
            series = sorted((row for row in group if row["method"] == method),
                            key=lambda row: row["returned_points"])
            if len(series) < 2:
                continue
            low, high = series[0], series[-1]
            findings.append(
                f"| {benchmark} | {objectives} | {method} | {low['returned_points']} | {high['returned_points']} | "
                f"{low['mass_max_relative_deviation_mean']:.6g} | {high['mass_max_relative_deviation_mean']:.6g} | "
                f"{low['area_weighted_igd_mean']:.6g} | {high['area_weighted_igd_mean']:.6g} | "
                f"{low['pf_area_fill_distance_mean']:.6g} | {high['pf_area_fill_distance_mean']:.6g} | "
                f"{low['normalized_hypervolume_gap_mean']:.6g} | {high['normalized_hypervolume_gap_mean']:.6g} |"
            )
    write_text_atomic(output / "CARDINALITY_FINDINGS.md", "\n".join(findings) + "\n")


def analyze(
    suites: list[Path], output: Path, *, low_samples: int, high_samples: int,
) -> Path:
    rows = _rows(suites, low_samples=low_samples, high_samples=high_samples)
    aggregate = _aggregate(rows)
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "true-pf-area-pointset-analysis-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "suites": [str(path.resolve()) for path in suites],
        "low_samples": low_samples,
        "high_samples": high_samples,
        "evaluated_runs": sum(row.get("status") == "evaluated" for row in rows),
        "not_applicable_runs": sum(row.get("status") == "not_applicable" for row in rows),
        "incomplete_runs": sum(row.get("status") == "source_incomplete" for row in rows),
        "individual_rows": rows,
        "aggregate_rows": aggregate,
    }
    write_json_atomic(output / "summary.json", payload)
    _write_csv(output / "individual_metrics.csv", rows)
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
    args = parser.parse_args(argv)
    if args.low_samples < 2 or args.high_samples <= args.low_samples:
        parser.error("require 2 <= low-samples < high-samples")
    print(analyze(
        args.suite, args.output,
        low_samples=args.low_samples, high_samples=args.high_samples,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())

