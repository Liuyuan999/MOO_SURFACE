"""Incremental aggregation and admission reports for development comparison suites."""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import dataclass
from io import StringIO
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
import yaml

from surface.runtime.artifacts import write_json_atomic, write_text_atomic

METRICS = ("igd", "hypervolume", "fill_distance", "spacing", "wall_time_seconds")


def _load(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def _scalarized_checks(run_dir: Path, objectives: int, *, require_transport: bool) -> dict[str, bool]:
    metadata = _load(run_dir / "method_metadata.json")
    terminal = metadata.get("terminal_solver_diagnostics")
    if terminal is None and metadata.get("solver_diagnostics"):
        terminal = metadata["solver_diagnostics"][-1]
    slots = terminal.get("slots", []) if isinstance(terminal, dict) else []
    checks = {
        "finite_metrics": True,
        "terminal_solver_diagnostics_present": bool(slots),
        "terminal_solution_success": bool(slots) and all(
            bool(slot.get("solution_success", slot.get("local_success"))) for slot in slots
        ),
        "terminal_epigraph_feasible": bool(slots) and all(abs(float(slot.get("epigraph_violation", np.inf))) <= 1e-6 for slot in slots),
        "terminal_ray_activity": bool(slots) and all(abs(float(slot.get("ray_activity_spread", np.inf))) <= 1e-4 for slot in slots),
    }
    if objectives == 3 and require_transport:
        certificates = metadata.get("transport_certificates", [])
        checks.update({
            "transport_certificates_present": bool(certificates),
            "positive_orientation": bool(certificates) and all(float(c["min_orientation_ratio"]) > 0.0 for c in certificates),
            "face_preservation": bool(certificates) and all(float(c["face_drift"]) <= 1e-10 for c in certificates),
            "heldout_divergence": bool(certificates) and all(float(c["heldout_divergence_error"]) <= 0.75 for c in certificates),
            "mass_defect": bool(certificates) and all(float(c["mass_defect"]) <= 0.1 for c in certificates),
            "cell_condition": bool(certificates) and all(float(c["max_cell_condition"]) <= 25.0 for c in certificates),
        })
    elif objectives == 4 and require_transport:
        certificates = metadata.get("transport_certificates", [])
        checks.update({
            "transport_certificates_present": bool(certificates),
            "positive_orientation": bool(certificates) and all(float(c["minimum_orientation_ratio"]) >= 0.01 for c in certificates),
            "face_preservation": bool(certificates) and all(float(c["maximum_face_drift"]) <= 1e-9 for c in certificates),
            "mass_defect": bool(certificates) and all(float(c["independent_mass_residual_high"]) <= 0.25 for c in certificates),
            "evaluator_agreement": bool(certificates) and all(float(c["mass_refinement_disagreement"]) <= 0.15 for c in certificates),
            "cell_condition": bool(certificates) and all(float(c["maximum_cell_condition"]) <= 30.0 for c in certificates),
            "heldout_divergence": bool(certificates) and all(float(c["heldout_divergence_error"]) <= 0.75 for c in certificates),
        })
    return checks


def build_development_report(suite: str | Path) -> Path:
    """Write an idempotent report from the latest incremental matrix status."""
    suite = Path(suite)
    config = yaml.safe_load((suite / "config.resolved.yaml").read_text())
    matrix = _load(suite / "matrix_status.json")
    expected_seeds = tuple(config["seeds"])
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    admissions: list[dict[str, Any]] = []
    for row in matrix:
        key = (str(row["benchmark"]), int(row["objectives"]), str(row["method"]))
        enriched = dict(row)
        run_dir = Path(row["run_dir"])
        if row["status"] == config["cell_status"]:
            metrics = _load(run_dir / "metrics.json")
            finite = all(np.isfinite(float(metrics[name])) for name in METRICS)
            checks = {"finite_metrics": bool(finite)}
            if row["method"] in {"surface", "uniform"}:
                checks.update(_scalarized_checks(
                    run_dir, int(row["objectives"]), require_transport=row["method"] == "surface",
                ))
            metadata_path = run_dir / "method_metadata.json"
            if metadata_path.exists():
                method_metadata = _load(metadata_path)
                if "independent_objective_max_abs_error" in method_metadata:
                    checks["independent_objective_agreement"] = float(
                        method_metadata["independent_objective_max_abs_error"]) <= 1e-8
            enriched["metrics"] = metrics
            enriched["checks"] = checks
            enriched["admitted"] = all(checks.values())
        else:
            enriched["checks"] = {"completed_successfully": False}
            enriched["admitted"] = False
        grouped[key].append(enriched)
        admissions.append({
            "benchmark": key[0], "objectives": key[1], "method": key[2],
            "seed": row["seed"], "status": row["status"],
            "admitted": enriched["admitted"], "checks": enriched["checks"],
            "run_dir": row["run_dir"],
        })

    aggregates = []
    for (benchmark, objectives, method), rows in sorted(grouped.items()):
        successful = [row for row in rows if row.get("admitted") and "metrics" in row]
        complete = len(rows) == len(expected_seeds) and {row["seed"] for row in rows} == set(expected_seeds)
        entry: dict[str, Any] = {
            "benchmark": benchmark, "objectives": objectives, "method": method,
            "observed_seeds": len(rows), "successful_seeds": len(successful),
            "expected_seeds": len(expected_seeds),
            "complete": complete,
            "admitted": complete and len(successful) == len(expected_seeds),
        }
        for metric in METRICS:
            values = [float(row["metrics"][metric]) for row in successful]
            entry[f"{metric}_mean"] = mean(values) if values else None
            entry[f"{metric}_std"] = stdev(values) if len(values) > 1 else (0.0 if values else None)
        for field in ("pf_area_voronoi", "native_pf_area"):
            values = [
                float(row["metrics"][field]["residual"])
                for row in successful
                if row["metrics"].get(field, {}).get("status")
                == "independently_evaluated"
            ]
            entry[f"{field}_successful_seeds"] = len(values)
            entry[f"{field}_residual_mean"] = mean(values) if values else None
            entry[f"{field}_residual_std"] = (
                stdev(values) if len(values) > 1 else (0.0 if values else None)
            )
            entry[f"{field}_residual_max"] = max(values) if values else None
        aggregates.append(entry)

    by_task: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in aggregates:
        by_task[(row["benchmark"], row["objectives"])].append(row)
    for candidates in by_task.values():
        ranked = sorted(
            (row for row in candidates if row["admitted"] and row["igd_mean"] is not None),
            key=lambda row: (row["igd_mean"], -row["hypervolume_mean"], row["method"]),
        )
        for rank, row in enumerate(ranked, 1):
            row["rank_by_igd"] = rank

    surface_diagnostics = []
    for (benchmark, objectives, method), rows in sorted(grouped.items()):
        if method != "surface":
            continue
        metadata, metric_records = [], []
        for row in rows:
            run_dir = Path(row["run_dir"])
            metadata_path = run_dir / "method_metadata.json"
            if row["status"] == config["cell_status"] and metadata_path.exists():
                metadata.append(_load(metadata_path))
                metrics_path = run_dir / "metrics.json"
                if metrics_path.exists():
                    metric_records.append(_load(metrics_path))
        slots = [
            slot for item in metadata
            for slot in item.get("terminal_solver_diagnostics", {}).get("slots", [])
        ]
        certificates = [
            certificate for item in metadata
            for certificate in item.get("transport_certificates", [])
        ]
        terminal_updates = [
            item["update_diagnostics"][-1]
            for item in metadata if item.get("update_diagnostics")
        ]

        def values(*names: str) -> list[float]:
            output = []
            for certificate in certificates:
                for name in names:
                    if name in certificate:
                        output.append(float(certificate[name]))
                        break
            return output

        def maximum(items: list[float]) -> float | None:
            return max(items) if items else None

        def minimum(items: list[float]) -> float | None:
            return min(items) if items else None

        mass = values("mass_defect", "independent_mass_residual_high")
        divergence = values("heldout_divergence_error")
        orientation = values("min_orientation_ratio", "minimum_orientation_ratio")
        face = values("face_drift", "maximum_face_drift")
        condition = values("max_cell_condition", "maximum_cell_condition")
        shift = [abs(value) for value in values("compatibility_shift")]
        disagreement = values("mass_refinement_disagreement")
        native_pf = [
            item["native_pf_area"] for item in metric_records
            if item.get("native_pf_area", {}).get("status")
            == "independently_evaluated"
        ]
        voronoi_pf = [
            item["pf_area_voronoi"] for item in metric_records
            if item.get("pf_area_voronoi", {}).get("status")
            == "independently_evaluated"
        ]
        pf_status = "independently_evaluated" if len(native_pf) == len(metadata) and metadata else "not_independently_evaluated_for_every_seed"
        aggregate = next(
            item for item in aggregates
            if item["benchmark"] == benchmark
            and item["objectives"] == objectives
            and item["method"] == method
        )
        surface_diagnostics.append({
            "benchmark": benchmark,
            "objectives": objectives,
            "seeds_with_metadata": len(metadata),
            "admitted": aggregate["admitted"],
            "pf_area_residual": maximum([float(item["residual"]) for item in native_pf]),
            "pf_area_residual_status": pf_status,
            "pf_area_refinement_disagreement_max": maximum([
                float(item["mass_refinement_disagreement"]) for item in native_pf
            ]),
            "pf_area_voronoi_residual_max": maximum([
                float(item["residual"]) for item in voronoi_pf
            ]),
            "transport_mass_defect_max": maximum(mass),
            "mass_refinement_disagreement_max": maximum(disagreement),
            "heldout_divergence_error_max": maximum(divergence),
            "minimum_orientation_ratio": minimum(orientation),
            "maximum_face_drift": maximum(face),
            "maximum_cell_condition": maximum(condition),
            "maximum_abs_compatibility_shift": maximum(shift),
            "terminal_epigraph_violation_max": maximum([
                abs(float(slot.get("epigraph_violation", np.inf))) for slot in slots
            ]),
            "terminal_ray_activity_spread_max": maximum([
                abs(float(slot.get("ray_activity_spread", np.inf))) for slot in slots
            ]),
            "terminal_density_change_sup_max": maximum([
                float(item["density_change_sup"]) for item in terminal_updates
            ]),
            "terminal_weight_displacement_max": maximum([
                float(item["weight_displacement_max"]) for item in terminal_updates
            ]),
        })

    analysis = suite / "analysis"
    analysis.mkdir(exist_ok=True)
    write_json_atomic(analysis / "admission.json", admissions)
    write_json_atomic(analysis / "aggregate.json", aggregates)

    columns = (
        "benchmark", "objectives", "method", "observed_seeds",
        "successful_seeds", "expected_seeds", "complete", "admitted",
        "rank_by_igd",
        *(f"{metric}_{statistic}" for metric in METRICS for statistic in ("mean", "std")),
        *(f"{field}_{statistic}"
          for field in ("pf_area_voronoi", "native_pf_area")
          for statistic in ("successful_seeds", "residual_mean", "residual_std", "residual_max")),
    )
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(aggregates)
    write_text_atomic(analysis / "aggregate.csv", stream.getvalue())
    write_json_atomic(analysis / "surface_diagnostics.json", surface_diagnostics)
    diagnostic_columns = (
        "benchmark", "objectives", "seeds_with_metadata", "admitted",
        "pf_area_residual", "pf_area_residual_status",
        "pf_area_refinement_disagreement_max", "pf_area_voronoi_residual_max",
        "transport_mass_defect_max", "mass_refinement_disagreement_max",
        "heldout_divergence_error_max", "minimum_orientation_ratio",
        "maximum_face_drift", "maximum_cell_condition",
        "maximum_abs_compatibility_shift", "terminal_epigraph_violation_max",
        "terminal_ray_activity_spread_max", "terminal_density_change_sup_max",
        "terminal_weight_displacement_max",
    )
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=diagnostic_columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(surface_diagnostics)
    write_text_atomic(analysis / "surface_diagnostics.csv", stream.getvalue())


    expected_keys = {
        (str(problem["name"]).lower(), int(objectives), str(method))
        for problem in config["problems"]
        for objectives in problem["objectives"]
        for method in config["methods"]
    }
    aggregates_by_key = {
        (row["benchmark"], row["objectives"], row["method"]): row
        for row in aggregates
    }
    launch_blockers = []
    for key in sorted(expected_keys):
        row = aggregates_by_key.get(key)
        if row is None:
            launch_blockers.append({"benchmark": key[0], "objectives": key[1], "method": key[2], "reason": "missing"})
        elif not row["admitted"]:
            launch_blockers.append({"benchmark": key[0], "objectives": key[1], "method": key[2], "reason": "not_admitted"})
    launch_decision = {
        "status": "approved" if not launch_blockers and expected_keys else "blocked",
        "suite": str(suite.resolve()),
        "expected_groups": len(expected_keys),
        "admitted_groups": len(expected_keys) - len(launch_blockers),
        "blockers": launch_blockers,
    }
    write_json_atomic(analysis / "launch_decision.json", launch_decision)


    def formatted(value: float | None) -> str:
        return "—" if value is None else f"{value:.6g}"

    lines = [
        "# Development comparison report", "",
        f"Suite: `{suite}`", "",
        "Incomplete, blocked, and failed cells are not ranked.", "",
        "| task | M | method | seeds | admitted | IGD mean | HV mean | fill mean | spacing mean | PF Voronoi mean | time mean (s) | rank |",
        "| --- | ---: | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in aggregates:
        rank = row.get("rank_by_igd", "—")
        lines.append(
            f"| {row['benchmark']} | {row['objectives']} | {row['method']} | "
            f"{row['successful_seeds']}/{row['expected_seeds']} | {row['admitted']} | "
            f"{formatted(row['igd_mean'])} | {formatted(row['hypervolume_mean'])} | "
            f"{formatted(row['fill_distance_mean'])} | {formatted(row['spacing_mean'])} | "
            f"{formatted(row['pf_area_voronoi_residual_mean'])} | "
            f"{formatted(row['wall_time_seconds_mean'])} | {rank} |"
        )

    lines.extend([
        "", "## SURFACE numerical diagnostics", "",
        "The transport mass defect checks equal mass for the finite numerical transport "
        "against the reconstructed density. It is not the independent true-PF "
        "`R_PF`. New reproduction artifacts evaluate `R_PF` with independent low/high "
        "true-PF quadrature and retain the continuous terminal map. A dash means that "
        "the older trace predates that instrumentation or the metric is not valid for "
        "the task.", "",
        "| task | M | admitted | R_PF | PF refinement disagreement | PF Voronoi | transport mass | transport evaluator disagreement | held-out divergence | min orientation | max face drift | max condition | max epigraph residual | max ray spread | terminal density change | terminal weight move |",
        "| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in surface_diagnostics:
        lines.append(
            f"| {row['benchmark']} | {row['objectives']} | {row['admitted']} | "
            f"{formatted(row['pf_area_residual'])} | "
            f"{formatted(row['pf_area_refinement_disagreement_max'])} | "
            f"{formatted(row['pf_area_voronoi_residual_max'])} | "
            f"{formatted(row['transport_mass_defect_max'])} | "
            f"{formatted(row['mass_refinement_disagreement_max'])} | "
            f"{formatted(row['heldout_divergence_error_max'])} | "
            f"{formatted(row['minimum_orientation_ratio'])} | "
            f"{formatted(row['maximum_face_drift'])} | "
            f"{formatted(row['maximum_cell_condition'])} | "
            f"{formatted(row['terminal_epigraph_violation_max'])} | "
            f"{formatted(row['terminal_ray_activity_spread_max'])} | "
            f"{formatted(row['terminal_density_change_sup_max'])} | "
            f"{formatted(row['terminal_weight_displacement_max'])} |"
        )

    write_text_atomic(analysis / "REPORT.md", "\n".join(lines) + "\n")
    return analysis
