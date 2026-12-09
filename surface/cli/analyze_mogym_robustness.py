"""Aggregate five-seed MO-Gym robustness campaigns with deterministic anchors."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from surface.benchmarks.mogym.tabular import make_tabular_momdp
from surface.evaluation.mogym_pf_area import environment_normalized_hypervolume
from surface.runtime.artifacts import write_json_atomic, write_text_atomic

FIELDS = (
    "pf_area_mass_l1_residual", "pf_area_mass_rms_residual", "area_weighted_igd",
    "hypervolume_normalized_environment_returns",
)
METHOD_ORDER = ("surface", "uniform", "umod", "moead", "nsga3", "smsemoa", "moead_awa")
ENV_ORDER = ("deep_sea_treasure", "resource_gathering", "fruit_tree")


def _load(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


def _environment_hv(run_dir: Path) -> dict:
    config = yaml.safe_load((run_dir / "config.resolved.yaml").read_text())
    with np.load(run_dir / "trace.npz") as trace:
        returns = np.asarray(trace["vector_returns"], dtype=float)
    model = make_tabular_momdp(
        str(config["environment"]), discount=float(config["gamma"]),
    )
    return environment_normalized_hypervolume(returns, model)


def _mass_metrics(run_dir: Path) -> dict[str, float]:
    """Recover robust PF-area residuals from immutable saved Voronoi masses."""
    with np.load(run_dir / "trace.npz") as trace:
        masses = np.asarray(trace["voronoi_masses"], dtype=float)
    pooled = masses.mean(axis=0)
    relative = len(pooled) * pooled - 1.0
    return {
        "pf_area_mass_l1_residual": float(np.mean(np.abs(relative))),
        "pf_area_mass_rms_residual": float(np.sqrt(np.mean(relative * relative))),
    }


def _diagnostics(run_dir: Path) -> dict[str, Any]:
    diagnostics_path = run_dir / "diagnostics.json"
    admission_path = run_dir / "admission.json"
    if diagnostics_path.is_file():
        diagnostics = _load(diagnostics_path)
        warnings_list = list(diagnostics.get("certificate_warnings", []))
        return {
            "certificate_warnings": warnings_list,
            "all_checks_satisfied": bool(
                diagnostics.get("all_checks_satisfied", not warnings_list)
            ),
        }
    if admission_path.is_file():
        legacy = _load(admission_path)
        checks = dict(legacy.get("checks", {}))
        warnings_list = [name for name, passed in checks.items() if not passed]
        return {
            "certificate_warnings": warnings_list,
            "all_checks_satisfied": bool(legacy.get("admitted", not warnings_list)),
        }
    return {"certificate_warnings": [], "all_checks_satisfied": True}


def _campaign_rows(campaign: Path) -> list[dict[str, Any]]:
    status = campaign / "summary.json"
    if not status.is_file():
        status = campaign / "matrix_status.json"
    if not status.is_file():
        raise FileNotFoundError(f"campaign status is missing: {campaign}")
    payload = _load(status)
    records = payload.get("rows", payload) if isinstance(payload, dict) else payload
    rows = []
    for record in records:
        row = {**record, "campaign": str(campaign.resolve()), "deterministic_anchor": False}
        run_dir = Path(str(record.get("run_dir", "")))
        metrics_path = run_dir / "metrics.json"
        if metrics_path.is_file():
            metrics = _load(metrics_path)
            diagnostics = _diagnostics(run_dir)
            hv = _environment_hv(run_dir)
            robust = _mass_metrics(run_dir)
            row.update(
                environment=metrics["environment"],
                status="completed",
                warning_only=True,
                certificate_warnings=diagnostics["certificate_warnings"],
                all_checks_satisfied=diagnostics["all_checks_satisfied"],
                pf_area_voronoi_residual=float(metrics["pf_area_voronoi_residual"]),
                area_weighted_igd=float(metrics["area_weighted_igd"]),
                hypervolume_normalized_environment_returns=float(hv[FIELDS[3]]),
                wall_time_seconds=float(metrics["wall_time_seconds"]),
                objective_evaluations=int(metrics["work"]["objective_evaluations"]),
                **robust,
            )
            metadata_path = run_dir / "method_metadata.json"
            if metadata_path.is_file() and record.get("method") == "umod":
                metadata = _load(metadata_path)
                row["stopped_by_wall_limit"] = bool(
                    metadata.get("history", {}).get("stopped_by_wall_limit", False)
                )
            else:
                row["stopped_by_wall_limit"] = False
        rows.append(row)
    return rows


def _anchors(seed7_summary: Path) -> list[dict[str, Any]]:
    payload = _load(seed7_summary)
    rows = []
    for source in payload.get("rows", []):
        if source["method"] not in {"surface", "uniform"}:
            continue
        run_dir = Path(source["run_dir"])
        diagnostics = _diagnostics(run_dir)
        hv = _environment_hv(run_dir)
        robust = _mass_metrics(run_dir)
        rows.append({
            "environment": source["environment"],
            "method": source["method"],
            "seed": source["seed"],
            "status": "completed",
            "warning_only": True,
            "certificate_warnings": list(
                source.get("certificate_warnings", diagnostics["certificate_warnings"])
            ),
            "all_checks_satisfied": bool(
                source.get("all_checks_satisfied", diagnostics["all_checks_satisfied"])
            ),
            "run_dir": source["run_dir"],
            "deterministic_anchor": True,
            "stopped_by_wall_limit": False,
            "pf_area_voronoi_residual": source["pf_area_voronoi_residual"],
            "area_weighted_igd": source["area_weighted_igd"],
            "hypervolume_normalized_environment_returns": hv[FIELDS[3]],
            "wall_time_seconds": source["wall_time_seconds"],
            "objective_evaluations": source["actual_objective_evaluations"],
            **robust,
        })
    return rows


def _summaries(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for environment in ENV_ORDER:
        for method in METHOD_ORDER:
            group = [
                row for row in rows
                if row.get("environment") == environment
                and row.get("method") == method
                and all(field in row for field in FIELDS)
            ]
            if not group:
                continue
            result = {
                "environment": environment,
                "method": method,
                "runs": len(group),
                "warning_runs": sum(bool(row.get("certificate_warnings")) for row in group),
                "deterministic_anchor": all(bool(row.get("deterministic_anchor")) for row in group),
                "wall_capped_runs": sum(bool(row.get("stopped_by_wall_limit")) for row in group),
            }
            for field in FIELDS:
                values = np.asarray([row[field] for row in group], dtype=float)
                result[f"{field}_mean"] = float(np.mean(values))
                result[f"{field}_sample_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            output.append(result)
    return output


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _figure(summary: list[dict[str, Any]], output: Path) -> None:
    figure, axes = plt.subplots(3, 3, figsize=(14, 10), constrained_layout=True)
    labels = (
        (FIELDS[1], r"$\mathcal R_{{\rm PF},2}^{\rm Vor}$"),
        (FIELDS[2], "Area-weighted IGD"),
        (FIELDS[3], "HV"),
    )
    for row_index, environment in enumerate(ENV_ORDER):
        group = [row for row in summary if row["environment"] == environment]
        for column, (field, title) in enumerate(labels):
            axis = axes[row_index, column]
            names = [row["method"] for row in group]
            means = [row[f"{field}_mean"] for row in group]
            errors = [row[f"{field}_sample_std"] for row in group]
            colors = ["#0072B2" if row["deterministic_anchor"] else "#E69F00" for row in group]
            axis.bar(np.arange(len(group)), means, yerr=errors, color=colors, capsize=3)
            axis.set_xticks(np.arange(len(group)), names, rotation=40, ha="right")
            axis.set_ylabel(title)
            axis.grid(axis="y", alpha=0.25)
            if column == 0:
                axis.set_title(environment.replace("_", " ").title(), loc="left")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def analyze(campaigns: list[Path], seed7_summary: Path, output: Path) -> Path:
    rows = [row for campaign in campaigns for row in _campaign_rows(campaign)]
    rows.extend(_anchors(seed7_summary))
    summary_rows = _summaries(rows)
    stochastic = [row for row in rows if not row.get("deterministic_anchor")]
    expected_stochastic = len(ENV_ORDER) * 5 * 5
    payload = {
        "schema_version": "mogym-v35-heldout-five-seed-analysis-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "campaigns": [str(path.resolve()) for path in campaigns],
        "seed7_anchor_summary": str(seed7_summary.resolve()),
        "expected_stochastic_cells": expected_stochastic,
        "observed_stochastic_cells": sum(all(field in row for field in FIELDS) for row in stochastic),
        "stochastic_cells_with_certificate_warnings": sum(
            bool(row.get("certificate_warnings")) for row in stochastic
        ),
        "warning_only": True,
        "wall_capped_umod_cells": sum(bool(row.get("stopped_by_wall_limit")) for row in stochastic),
        "complete": sum(all(field in row for field in FIELDS) for row in stochastic) == expected_stochastic,
        "individual_rows": rows,
        "method_summaries": summary_rows,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output / "summary.json", payload)
    _write_csv(output / "individual_metrics.csv", rows)
    _write_csv(output / "method_summary.csv", summary_rows)
    lines = [
        "# MO-Gym v35 held-out five-seed robustness", "",
        f"Observed stochastic cells: {payload['observed_stochastic_cells']}/{expected_stochastic}; certificate warnings: {payload['stochastic_cells_with_certificate_warnings']}; UMOD wall-capped: {payload['wall_capped_umod_cells']}.", "",
        "SURFACE and Uniform are deterministic exact-soft-value anchors from the frozen seed-7 table. Error bars apply only to stochastic population optimizers and show sample standard deviation across seeds 401, 503, 607, 709, and 811. HV uses exact componentwise feasible environment-return bounds, not the KL-soft-chart box.", "",
        "| environment | method | runs | warnings | capped | R_PF,1^Vor mean ± sd | R_PF,2^Vor mean ± sd | IGD_area mean ± sd | HV mean ± sd |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        def value(field):
            return f"{row[field + '_mean']:.6g} ± {row[field + '_sample_std']:.3g}"
        lines.append(
            f"| {row['environment']} | {row['method']} | {row['runs']} | {row['warning_runs']} | {row['wall_capped_runs']} | "
            f"{value(FIELDS[0])} | {value(FIELDS[1])} | {value(FIELDS[2])} | {value(FIELDS[3])} |"
        )
    write_text_atomic(output / "REPORT.md", "\n".join(lines) + "\n")
    _figure(summary_rows, output / "robustness_metrics.png")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", action="append", required=True, type=Path)
    parser.add_argument("--seed7-summary", type=Path, default=Path("results/mogym_v35/analysis/20260917-seed7-final/summary.json"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    print(analyze(args.campaign, args.seed7_summary, args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
