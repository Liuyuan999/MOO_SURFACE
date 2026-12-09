"""Analyze the matched exact/inexact M=3 quadratic controlled experiment."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml

from surface.runtime.artifacts import write_json_atomic, write_text_atomic

MATCHED_CONFIG_FIELDS = (
    "benchmark", "mesh_level", "free_probes", "delta", "rounds", "alpha",
    "transport", "density_cache_level", "evaluation",
)
TABLE_FIELDS = (
    "inner_label", "inner_steps", "method", "run_dir", "gradient_steps",
    "terminal_max_decision_error", "terminal_max_scalarized_objective_gap",
    "finest_independent_r_pf", "curved_cell_refinement_disagreement",
    "terminal_density_sup_error_on_evaluation_grid", "heldout_divergence_error",
    "maximum_mass_defect", "minimum_orientation_ratio", "maximum_face_drift",
    "maximum_cell_condition", "admitted",
)


def _load_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected a mapping in {path}")
    return value


def _protocol_checks(inexact: dict[str, Any], exact: dict[str, Any]) -> dict[str, bool]:
    checks = {}
    for field in MATCHED_CONFIG_FIELDS:
        left, right = inexact.get(field), exact.get(field)
        if field == "transport":
            ignored = {"backend", "device"}  # Execution provenance only.
            left = {key: value for key, value in (left or {}).items() if key not in ignored}
            right = {key: value for key, value in (right or {}).items() if key not in ignored}
        checks[field] = left == right

    checks["comparison_methods"] = (
        inexact.get("comparison", {}).get("methods") == exact.get("comparison", {}).get("methods")
    )
    return checks


def _finest_residual(row: dict[str, Any]) -> float:
    values = row.get("independent_curved_cell_residuals")
    if not isinstance(values, dict) or not values:
        raise ValueError("each quadratic row needs independent curved-cell residuals")
    level = max(values, key=lambda value: int(value))
    return float(values[level])


def _optional_float(row: dict[str, Any], field: str) -> float | None:
    value = row.get(field)
    return None if value is None else float(value)


def _row(record: dict[str, Any], inner_steps: int | None) -> dict[str, Any]:
    method = str(record["method"])
    output = {
        "inner_label": "exact" if inner_steps is None else str(inner_steps),
        "inner_steps": inner_steps,
        "method": method,
        "run_dir": str(record["run_dir"]),
        "gradient_steps": int(record["gradient_steps"]),
        "terminal_max_decision_error": float(record["terminal_max_decision_error"]),
        "terminal_max_scalarized_objective_gap": float(
            record["terminal_max_scalarized_objective_gap"]
        ),
        "finest_independent_r_pf": _finest_residual(record),
        "curved_cell_refinement_disagreement": float(
            record["curved_cell_refinement_disagreement"]
        ),
        "terminal_density_sup_error_on_evaluation_grid": _optional_float(
            record, "terminal_density_sup_error_on_evaluation_grid"
        ),
        "heldout_divergence_error": _optional_float(record, "heldout_divergence_error"),
        "maximum_mass_defect": _optional_float(record, "maximum_mass_defect"),
        "minimum_orientation_ratio": float(record["minimum_orientation_ratio"]),
        "maximum_face_drift": _optional_float(record, "maximum_face_drift"),
        "maximum_cell_condition": float(record["maximum_cell_condition"]),
    }
    finite = all(
        value is None or (isinstance(value, (int, float)) and np.isfinite(value))
        for key, value in output.items()
        if key not in {"inner_steps", "inner_label", "method", "run_dir"}
    )
    structural = (
        output["minimum_orientation_ratio"] > 0.0
        and output["maximum_cell_condition"] <= 25.0
        and output["curved_cell_refinement_disagreement"] <= 0.01
        and (
            output["maximum_face_drift"] is None
            or output["maximum_face_drift"] <= 1e-10
        )
        and (
            output["maximum_mass_defect"] is None
            or output["maximum_mass_defect"] <= 0.1
        )
        and (
            output["heldout_divergence_error"] is None
            or output["heldout_divergence_error"] <= 0.75
        )
    )
    exact_work = inner_steps is not None or output["gradient_steps"] == 0
    exact_error = inner_steps is not None or (
        output["terminal_max_decision_error"] <= 1e-10
        and output["terminal_max_scalarized_objective_gap"] <= 1e-12
    )
    output["checks"] = {
        "finite": bool(finite),
        "structural": bool(structural),
        "exact_zero_gradient_steps": bool(exact_work),
        "exact_numerical_error": bool(exact_error),
    }
    output["admitted"] = all(output["checks"].values())
    return output


def _write_figure(rows: list[dict[str, Any]], path: Path) -> None:
    labels = ["1", "2", "4", "8", "16", "exact"]
    positions = np.arange(len(labels))
    by_key = {(row["inner_label"], row["method"]): row for row in rows}
    fields = (
        ("terminal_max_decision_error", "max decision error"),
        ("terminal_max_scalarized_objective_gap", "max scalarized gap"),
        ("finest_independent_r_pf", "finest independent R_PF"),
        ("gradient_steps", "gradient steps"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    for axis, (field, label) in zip(axes.ravel(), fields):
        for method, marker in (("uniform", "s"), ("surface", "o")):
            values = [
                by_key.get((inner, method), {}).get(field, np.nan)
                for inner in labels
            ]
            axis.plot(positions, values, marker=marker, label=method)
        axis.set_xticks(positions, labels)
        axis.set_xlabel("inner solve")
        axis.set_ylabel(label)
        axis.grid(True, alpha=0.3)
        if field != "gradient_steps":
            positive = [
                value for value in np.ravel([
                    by_key.get((inner, method), {}).get(field, np.nan)
                    for inner in labels for method in ("uniform", "surface")
                ])
                if np.isfinite(value) and value > 0.0
            ]
            if positive:
                axis.set_yscale("log")
    axes[0, 0].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def analyze_quadratic(
    inexact_parent: str | Path,
    exact_parent: str | Path,
    *,
    output: str | Path | None = None,
) -> Path:
    inexact_parent, exact_parent = Path(inexact_parent), Path(exact_parent)
    inexact_config = _load_yaml(inexact_parent / "config.resolved.yaml")
    exact_config = _load_yaml(exact_parent / "config.resolved.yaml")
    protocol = _protocol_checks(inexact_config, exact_config)
    if not all(protocol.values()):
        failed = [field for field, passed in protocol.items() if not passed]
        raise ValueError(f"exact/inexact protocols differ in: {failed}")
    rows = []
    for record in _load_json(inexact_parent / "summary.json"):
        rows.append(_row(record, int(record["inner_steps"])))
    for record in _load_json(exact_parent / "summary.json"):
        rows.append(_row(record, None))
    rows.sort(key=lambda row: (
        10**9 if row["inner_steps"] is None else row["inner_steps"],
        row["method"],
    ))
    expected = {
        (label, method)
        for label in ("1", "2", "4", "8", "16", "exact")
        for method in ("uniform", "surface")
    }
    observed = {(row["inner_label"], row["method"]) for row in rows}
    decision = {
        "status": "approved" if observed == expected and all(
            row["admitted"] for row in rows
        ) else "blocked",
        "protocol_checks": protocol,
        "expected_rows": len(expected),
        "observed_rows": len(rows),
        "missing_rows": sorted([list(item) for item in expected - observed]),
        "blocked_rows": [
            {"inner_label": row["inner_label"], "method": row["method"],
             "checks": row["checks"], "run_dir": row["run_dir"]}
            for row in rows if not row["admitted"]
        ],
    }
    target = Path(output) if output is not None else exact_parent / "analysis"
    target.mkdir(parents=True, exist_ok=True)
    write_json_atomic(target / "quadratic_exact_inexact.json", {
        "inexact_parent": str(inexact_parent.resolve()),
        "exact_parent": str(exact_parent.resolve()),
        "decision": decision,
        "rows": rows,
    })
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=TABLE_FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(target / "quadratic_exact_inexact.csv", stream.getvalue())
    lines = [
        "# Quadratic M=3 exact/inexact analysis", "",
        f"Inexact parent: `{inexact_parent}`", "",
        f"Exact parent: `{exact_parent}`", "",
        f"Decision: **{decision['status']}**", "",
        "| inner | method | gradient steps | decision error | scalarized gap | finest R_PF | refinement | density error | mass defect | divergence | min orientation | max condition | admitted |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    def shown(value: Any) -> str:
        return "—" if value is None else f"{value:.6g}" if isinstance(value, float) else str(value)
    for row in rows:
        lines.append(
            f"| {row['inner_label']} | {row['method']} | {row['gradient_steps']} | "
            f"{shown(row['terminal_max_decision_error'])} | "
            f"{shown(row['terminal_max_scalarized_objective_gap'])} | "
            f"{shown(row['finest_independent_r_pf'])} | "
            f"{shown(row['curved_cell_refinement_disagreement'])} | "
            f"{shown(row['terminal_density_sup_error_on_evaluation_grid'])} | "
            f"{shown(row['maximum_mass_defect'])} | "
            f"{shown(row['heldout_divergence_error'])} | "
            f"{shown(row['minimum_orientation_ratio'])} | "
            f"{shown(row['maximum_cell_condition'])} | {row['admitted']} |"
        )
    write_text_atomic(target / "REPORT.md", "\n".join(lines) + "\n")
    _write_figure(rows, target / "quadratic_exact_inexact.png")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inexact-parent", required=True, type=Path)
    parser.add_argument("--exact-parent", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    print(analyze_quadratic(
        args.inexact_parent, args.exact_parent, output=args.output,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
