"""Create a source-aware decision report for finite-MDP policy-update suites."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
import json
import math
from pathlib import Path
from typing import Any

import yaml

from surface.runtime.artifacts import write_json_atomic, write_text_atomic

PINNED_DST_COMMIT = "23d24620a38f3bb2246d4480cda87efb5fec0ccf"
EXPECTED_SOLVER = "linked_dst_policy_logit_adam"


def _json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected a mapping in {path}")
    return value


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _transport_summary(metadata: dict[str, Any]) -> dict[str, float | int | None]:
    certificates = metadata.get("transport_certificates", [])
    if not certificates:
        return {
            "transport_rounds": 0,
            "minimum_orientation_ratio": None,
            "maximum_face_drift": None,
            "maximum_mass_defect": None,
            "maximum_cell_condition": None,
        }
    return {
        "transport_rounds": len(certificates),
        "minimum_orientation_ratio": min(
            float(item["min_orientation_ratio"]) for item in certificates
        ),
        "maximum_face_drift": max(float(item["face_drift"]) for item in certificates),
        "maximum_mass_defect": max(float(item["mass_defect"]) for item in certificates),
        "maximum_cell_condition": max(
            float(item.get("max_cell_condition", math.nan)) for item in certificates
        ),
    }


def _run_row(record: dict[str, Any]) -> dict[str, Any]:
    run_dir = Path(record["run_dir"])
    metrics = _json(run_dir / "metrics.json")
    admission = _json(run_dir / "admission.json")
    metadata = _json(run_dir / "method_metadata.json")
    protocol = metadata.get("solver_protocol", {})
    work = metrics.get("work", {})
    chart = metrics.get("chart", {})
    transport = _transport_summary(metadata)
    numerical_fields = (
        "igd_normalized_return",
        "fill_distance_normalized_return",
        "spacing_normalized_return",
        "hypervolume_normalized_return",
        "maximum_regularized_value_discrepancy",
        "maximum_policy_return_re_evaluation_discrepancy",
        "maximum_policy_evaluation_linear_residual",
        "maximum_policy_gradient_norm",
    )
    checks = {
        "artifact_admitted": bool(admission.get("admitted")),
        "linked_solver": metrics.get("solver") == EXPECTED_SOLVER,
        "pinned_source_commit": protocol.get("source_commit") == PINNED_DST_COMMIT,
        "finite_reported_metrics": all(_finite(metrics.get(name)) for name in numerical_fields),
        "policy_chart_injective": int(
            chart.get("duplicate_return_vectors_tolerance_1e-10", -1)
        ) == 0,
        "independent_return_agreement": float(
            metrics.get("maximum_policy_return_re_evaluation_discrepancy", math.inf)
        ) <= 1e-10,
        "independent_scalar_agreement": float(
            metrics.get("maximum_regularized_value_discrepancy", math.inf)
        ) <= 5e-5,
    }
    return {
        "method": str(record["method"]),
        "seed": int(record["seed"]),
        "run_dir": str(run_dir.resolve()),
        "returned_points": int(metrics["returned_points"]),
        "gradient_steps": int(work.get("gradient_steps", 0)),
        "scalarized_solves": int(work.get("scalarized_solves", 0)),
        "igd_normalized_return": float(metrics["igd_normalized_return"]),
        "fill_distance_normalized_return": float(metrics["fill_distance_normalized_return"]),
        "spacing_normalized_return": float(metrics["spacing_normalized_return"]),
        "hypervolume_normalized_return": float(metrics["hypervolume_normalized_return"]),
        "reference_coverage_at_0p05": float(metrics["evaluation_reference_coverage_at_0p05"]),
        "maximum_policy_gradient_norm": float(metrics["maximum_policy_gradient_norm"]),
        "maximum_regularized_value_discrepancy": float(
            metrics["maximum_regularized_value_discrepancy"]
        ),
        "minimum_chart_rank": float(chart.get(
            "minimum_chart_speed",
            chart.get("minimum_chart_tangent_singular_value", math.nan),
        )),
        **transport,
        "checks": checks,
        "admitted": all(checks.values()),
    }


def analyze(suite: str | Path, output: str | Path | None = None) -> Path:
    suite = Path(suite).resolve()
    config = _yaml(suite / "config.resolved.yaml")
    records = _json(suite / "matrix_status.json") if (suite / "matrix_status.json").exists() else []
    rows = [_run_row(record) for record in records]
    expected = {
        (str(method), int(seed))
        for method in config["methods"] for seed in config["seeds"]
    }
    observed = {(row["method"], row["seed"]) for row in rows}
    by_method = {row["method"]: row for row in rows}
    configured_surface_updates = (
        int(config.get("surface", {}).get("rounds", 0))
        * int(config.get("solver", {}).get("inner_steps", 0))
    )
    configured_uniform_updates = int(
        config.get("method_solver", {}).get("uniform", {}).get("inner_steps", 0)
    )
    work_comparison: dict[str, Any] = {
        "configured_surface_adaptation_updates_per_free_probe": configured_surface_updates,
        "configured_uniform_updates_per_free_probe": configured_uniform_updates,
        "configured_adaptation_budget_matched": (
            configured_surface_updates > 0
            and configured_surface_updates == configured_uniform_updates
        ),
        "surface_terminal_validation_pass_is_additional": True,
        "executed_gradient_work_ratio_surface_to_uniform": None,
        "executed_gradient_work_within_25_percent": None,
    }
    if {"uniform", "surface"} <= by_method.keys():
        uniform_work = max(int(by_method["uniform"]["gradient_steps"]), 1)
        executed_ratio = int(by_method["surface"]["gradient_steps"]) / uniform_work
        work_comparison["executed_gradient_work_ratio_surface_to_uniform"] = executed_ratio
        work_comparison["executed_gradient_work_within_25_percent"] = (
            0.8 <= executed_ratio <= 1.25
        )
    suite_protocol_checks = {
        "linked_solver_configured": config.get("solver", {}).get("kind") == "linked_policy_logit_adam",
        "pinned_source_commit": config.get("solver", {}).get("source_commit") == PINNED_DST_COMMIT,
        "full_expected_matrix": observed == expected,
        "all_rows_admitted": bool(rows) and all(row["admitted"] for row in rows),
    }
    if observed != expected:
        status = "incomplete_not_decidable"
    elif all(suite_protocol_checks.values()):
        status = "approved_preflight_not_reportable"
    else:
        status = "blocked"
    decision = {
        "status": status,
        "suite": str(suite),
        "environment": config["environment"],
        "expected_cells": len(expected),
        "observed_cells": len(observed),
        "missing_cells": [
            {"method": method, "seed": seed}
            for method, seed in sorted(expected - observed)
        ],
        "protocol_checks": suite_protocol_checks,
        "work_comparison": work_comparison,
        "blocked_rows": [
            {"method": row["method"], "seed": row["seed"], "checks": row["checks"]}
            for row in rows if not row["admitted"]
        ],
        "interpretation": (
            "Policy-chart preflight only. The dense regularized chart supports set-quality "
            "metrics but is not an independent PF-area reference; no R_PF claim is made."
        ),
    }
    target = Path(output).resolve() if output is not None else suite / "analysis"
    target.mkdir(parents=True, exist_ok=True)
    write_json_atomic(target / "policy_update_decision.json", {"decision": decision, "rows": rows})
    if rows:
        stream = StringIO()
        columns = [key for key in rows[0] if key != "checks"]
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        write_text_atomic(target / "policy_update_rows.csv", stream.getvalue())
    lines = [
        "# Finite-MDP policy-update analysis", "",
        f"Suite: `{suite}`", "",
        f"Decision: **{status}** ({len(observed)}/{len(expected)} cells present)", "",
        decision["interpretation"], "",
        "Configured adaptation work: "
        f"SURFACE={configured_surface_updates} versus Uniform={configured_uniform_updates} "
        "maximum Adam updates per free probe. Executed-work equality is reported "
        "separately because objective-change stopping may terminate either method early.", "",
        "| method | seed | admitted | points | gradient steps | IGD | fill | coverage@0.05 | max scalar discrepancy | min chart rank | max mass defect | min orientation |",
        "| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        shown_mass = "—" if row["maximum_mass_defect"] is None else f"{row['maximum_mass_defect']:.6g}"
        shown_orientation = "—" if row["minimum_orientation_ratio"] is None else f"{row['minimum_orientation_ratio']:.6g}"
        lines.append(
            f"| {row['method']} | {row['seed']} | {row['admitted']} | "
            f"{row['returned_points']} | {row['gradient_steps']} | "
            f"{row['igd_normalized_return']:.6g} | {row['fill_distance_normalized_return']:.6g} | "
            f"{row['reference_coverage_at_0p05']:.6g} | "
            f"{row['maximum_regularized_value_discrepancy']:.3g} | "
            f"{row['minimum_chart_rank']:.3g} | {shown_mass} | {shown_orientation} |"
        )
    if decision["missing_cells"]:
        lines.extend(("", "Missing cells: " + ", ".join(
            f"{item['method']}/seed{item['seed']}" for item in decision["missing_cells"]
        )))
    executed_ratio = work_comparison["executed_gradient_work_ratio_surface_to_uniform"]
    if executed_ratio is not None:
        lines.extend((
            "",
            f"Executed gradient-work ratio SURFACE/Uniform: `{executed_ratio:.6g}`; "
            "within 25%: "
            f"`{work_comparison['executed_gradient_work_within_25_percent']}`.",
        ))
    write_text_atomic(target / "REPORT.md", "\n".join(lines) + "\n")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args(argv)
    print(analyze(arguments.suite, arguments.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
