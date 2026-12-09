"""Aggregate completed MO-Gym v35 runs and retain certificate warnings."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml

from surface.benchmarks.mogym.tabular import make_tabular_momdp
from surface.evaluation.mogym_pf_area import environment_normalized_hypervolume
from surface.runtime.artifacts import write_json_atomic, write_text_atomic

METHOD_ORDER = [
    "surface", "uniform", "umod", "moead", "nsga3", "smsemoa", "moead_awa",
]
ENV_ORDER = ["deep_sea_treasure", "resource_gathering", "fruit_tree"]


def _read_row(run_dir: Path) -> dict[str, Any] | None:
    metrics_path = run_dir / "metrics.json"
    diagnostics_path = run_dir / "diagnostics.json"
    admission_path = run_dir / "admission.json"
    config_path = run_dir / "config.resolved.yaml"
    trace_path = run_dir / "trace.npz"
    if not (metrics_path.is_file() and config_path.is_file() and trace_path.is_file()):
        return None
    metrics = json.loads(metrics_path.read_text())
    if diagnostics_path.is_file():
        diagnostics = json.loads(diagnostics_path.read_text())
    elif admission_path.is_file():
        legacy = json.loads(admission_path.read_text())
        checks = dict(legacy.get("checks", {}))
        diagnostics = {
            "certificate_warnings": [
                name for name, satisfied in checks.items() if not satisfied
            ],
            "all_checks_satisfied": bool(legacy.get("admitted", all(checks.values()))),
        }
    else:
        diagnostics = {"certificate_warnings": [], "all_checks_satisfied": True}
    config = yaml.safe_load(config_path.read_text())
    with np.load(trace_path) as trace:
        returns = np.asarray(trace["vector_returns"], dtype=float)
        masses = np.asarray(trace["voronoi_masses"], dtype=float)
    pooled_mass = masses.mean(axis=0)
    relative = len(pooled_mass) * pooled_mass - 1.0
    mass_l1 = float(np.mean(np.abs(relative)))
    mass_rms = float(np.sqrt(np.mean(relative * relative)))
    model = make_tabular_momdp(
        str(metrics["environment"]), discount=float(config["gamma"]),
    )
    hv = environment_normalized_hypervolume(returns, model)
    return {
        "environment": str(metrics["environment"]),
        "method": str(metrics["method"]),
        "seed": int(config["seed"]),
        "status": "completed",
        "warning_only": True,
        "certificate_warnings": list(diagnostics.get("certificate_warnings", [])),
        "all_checks_satisfied": bool(diagnostics.get("all_checks_satisfied", True)),
        "run_dir": str(run_dir),
        "pf_area_mass_l1_residual": mass_l1,
        "pf_area_mass_rms_residual": mass_rms,
        "pf_area_voronoi_residual": float(metrics["pf_area_voronoi_residual"]),
        "pf_area_voronoi_residual_se": float(
            metrics["pf_area_voronoi_residual_standard_error"]
        ),
        "area_weighted_igd": float(metrics["area_weighted_igd"]),
        "area_weighted_igd_se": float(metrics["area_weighted_igd_standard_error"]),
        "hypervolume": float(hv["hypervolume_normalized_environment_returns"]),
        "hypervolume_gap_to_known_front": float(
            hv["normalized_hypervolume_gap_to_known_front"]),
        "wall_time_seconds": float(metrics["wall_time_seconds"]),
        "actual_objective_evaluations": int(metrics["work"]["objective_evaluations"]),
        "scalarized_solves": int(metrics["work"]["scalarized_solves"]),
        "transport": metrics.get("transport"),
        "true_pf_connected_cell_r_pf": None,
        "true_pf_connected_cell_r_pf_status": "not_available_not_certified",
        "transport_mass_residual": (
            float(metrics["transport"]["maximum_mass_defect"])
            if metrics.get("transport") and "maximum_mass_defect" in metrics["transport"]
            else None
        ),
        "transport_mass_residual_status": "reconstructed_density_diagnostic_not_true_pf_r_pf" if metrics.get("transport") else "not_applicable",
    }


def _rows(root: Path, *, seed: int) -> list[dict[str, Any]]:
    latest: dict[tuple[str, str, int], tuple[str, dict[str, Any]]] = {}
    for metrics_path in root.glob("*/m*/*/*/metrics.json"):
        row = _read_row(metrics_path.parent)
        if row is None or row["seed"] != seed:
            continue
        key = (row["environment"], row["method"], row["seed"])
        stamp = metrics_path.parent.name
        if key not in latest or stamp > latest[key][0]:
            latest[key] = (stamp, row)
    return sorted(
        (value[1] for value in latest.values()),
        key=lambda row: (
            ENV_ORDER.index(row["environment"]),
            METHOD_ORDER.index(row["method"]),
            row["seed"],
        ),
    )


def _common_figure(rows: list[dict[str, Any]], output: Path) -> None:
    figure, axes = plt.subplots(3, 3, figsize=(13, 10), constrained_layout=True)
    fields = [
        ("pf_area_voronoi_residual", "PF-area Voronoi residual", False),
        ("area_weighted_igd", "Area-weighted IGD", False),
        ("hypervolume", "Normalized HV", True),
    ]
    for row_index, environment in enumerate(ENV_ORDER):
        subset = [row for row in rows if row["environment"] == environment]
        display_fields = list(fields)
        if environment == "fruit_tree":
            display_fields[0] = ("pf_area_mass_rms_residual", r"$\mathcal R_{{\rm PF},2}^{\rm Vor}$", False)
        for column, (field, label, _) in enumerate(display_fields):
            axis = axes[row_index, column]
            names = [row["method"] for row in subset]
            values = [row[field] for row in subset]
            colors = ["#0072B2" if not row["certificate_warnings"] else "#CC79A7" for row in subset]
            axis.bar(np.arange(len(values)), values, color=colors)
            axis.set_xticks(np.arange(len(names)), names, rotation=40, ha="right")
            axis.set_ylabel(label)
            axis.grid(axis="y", alpha=0.25)
            if column == 0:
                axis.set_title(environment.replace("_", " ").title(), loc="left")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _transport_figure(rows: list[dict[str, Any]], output: Path) -> None:
    surface = [row for row in rows if row["method"] == "surface" and row["transport"]]
    if not surface:
        return
    fields = [
        ("minimum_orientation_ratio", "min orientation"),
        ("maximum_face_drift", "max face drift"),
        ("maximum_mass_defect", "max mass defect"),
        ("maximum_condition", "max condition"),
        ("maximum_low_high_mass_disagreement", "low/high disagreement"),
    ]
    figure, axes = plt.subplots(1, len(fields), figsize=(16, 3.8), constrained_layout=True)
    names = [row["environment"].replace("_", " ") for row in surface]
    for axis, (field, label) in zip(axes, fields):
        values = [float(row["transport"][field]) for row in surface]
        axis.bar(np.arange(len(values)), values, color="#009E73")
        axis.set_xticks(np.arange(len(names)), names, rotation=35, ha="right")
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.25)
        if field == "maximum_face_drift":
            axis.set_yscale("log")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _resolve_methods_root(root: Path) -> Path:
    resolved = root.resolve()
    candidates = (
        resolved,
        resolved / "methods",
        resolved / "results" / "mogym_v35" / "methods",
    )
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*/m*/*/*/metrics.json")):
            return candidate
    return resolved

def analyze(root: Path, output: Path, *, seed: int = 7) -> Path:
    rows = _rows(_resolve_methods_root(root), seed=seed)
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output / "summary.json", {
        "rows": rows,
        "environments": ENV_ORDER,
        "methods": METHOD_ORDER,
        "complete_expected_cells": len(ENV_ORDER) * len(METHOD_ORDER),
        "observed_cells": len(rows),
        "warning_only": True,
        "cells_with_certificate_warnings": sum(bool(row["certificate_warnings"]) for row in rows),
    })
    columns = [
        "environment", "method", "seed", "status", "certificate_warnings",
        "pf_area_mass_l1_residual", "pf_area_mass_rms_residual",
        "pf_area_voronoi_residual", "pf_area_voronoi_residual_se",
        "true_pf_connected_cell_r_pf", "true_pf_connected_cell_r_pf_status", "transport_mass_residual", "transport_mass_residual_status",
        "area_weighted_igd", "area_weighted_igd_se", "hypervolume",
        "wall_time_seconds", "actual_objective_evaluations", "scalarized_solves",
        "run_dir",
    ]
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# MO-Gym v35 comparison", "",
        f"Observed: {len(rows)}/21 completed method-task cells; certificate warnings: {sum(bool(row['certificate_warnings']) for row in rows)}.", "",
        "SURFACE/Uniform are common exact-soft-value comparisons. Population methods are end-to-end policy-logit comparisons and are not matched-compute controls. HV uses exact componentwise feasible policy-return bounds from the environment, not the narrower KL-soft-chart box.", "",
        "Fruit Tree's worst-cell Voronoi maximum is excluded because it is sampling-limited. R_PF,1^Vor and R_PF,2^Vor are derived from saved per-scramble Voronoi masses. Transport mass is against reconstructed density and is not connected-cell true-PF R_PF; the latter is marked not available/not certified.", "",
        "| environment | method | certificate warnings | R_PF,1^Vor | R_PF,2^Vor | R_PF,infinity^Vor diagnostic | connected-cell R_PF | reconstructed-density transport residual | area-weighted IGD | HV |",
        "| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        r_inf = "--" if row["environment"] == "fruit_tree" else f"{row['pf_area_voronoi_residual']:.6g}"
        connected = "not available/not certified"
        transport = "--" if row["transport_mass_residual"] is None else f"{row['transport_mass_residual']:.6g} (reconstructed-density diagnostic)"
        warning_text = ", ".join(row["certificate_warnings"]) or "none"
        lines.append(
            f"| {row['environment']} | {row['method']} | {warning_text} | "
            f"{row['pf_area_mass_l1_residual']:.6g} | {row['pf_area_mass_rms_residual']:.6g} | "
            f"{r_inf} | {connected} | {transport} | {row['area_weighted_igd']:.6g} | {row['hypervolume']:.6g} |"
        )
    write_text_atomic(output / "REPORT.md", "\n".join(lines) + "\n")
    _common_figure(rows, output / "common_metrics.png")
    _transport_figure(rows, output / "surface_transport_diagnostics.png")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/mogym_v35/methods"))
    parser.add_argument("--output", type=Path, default=Path("results/mogym_v35/analysis/latest"))
    parser.add_argument("--seed", type=int, default=7)
    arguments = parser.parse_args(argv)
    print(analyze(arguments.root, arguments.output, seed=arguments.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
