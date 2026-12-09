"""Analyze the matched M=2 quadratic exact/inexact controlled experiment."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml

from surface.runtime.artifacts import write_json_atomic, write_text_atomic


MATCHED_FIELDS = ("benchmark", "free_probes", "delta", "rounds", "alpha", "grid_size")


def _json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def _yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected mapping in {path}")
    return value


def _protocol(inexact: dict[str, Any], exact: dict[str, Any]) -> dict[str, bool]:
    checks = {field: inexact.get(field) == exact.get(field) for field in MATCHED_FIELDS}
    checks["methods"] = (
        inexact.get("comparison", {}).get("methods")
        == exact.get("comparison", {}).get("methods")
    )
    return checks


def _row(record: dict[str, Any], steps: int | None) -> dict[str, Any]:
    fields = (
        "independent_r_pf_low", "independent_r_pf_high",
        "independent_evaluator_disagreement", "terminal_max_decision_error",
        "terminal_max_scalarized_objective_gap", "gradient_steps",
        "scalarized_solves", "terminal_solves",
    )
    row = {
        "inner_label": "exact" if steps is None else str(steps),
        "inner_steps": steps,
        "method": str(record["method"]),
        "terminal_density_sup_error": record.get("terminal_density_sup_error"),
        "run_dir": str(Path(record["run_dir"]).resolve()),
    }
    for field in fields:
        row[field] = record[field]
    numeric = [
        value for key, value in row.items()
        if key not in {"inner_label", "inner_steps", "method", "run_dir"}
        and value is not None
    ]
    finite = all(math.isfinite(float(value)) for value in numeric)
    refinement = float(row["independent_evaluator_disagreement"]) <= 1e-5
    exact_work = steps is not None or int(row["gradient_steps"]) == 0
    exact_error = steps is not None or (
        float(row["terminal_max_decision_error"]) <= 1e-12
        and float(row["terminal_max_scalarized_objective_gap"]) <= 1e-12
    )
    row["checks"] = {
        "finite": finite,
        "independent_refinement": refinement,
        "exact_zero_work": exact_work,
        "exact_zero_error": exact_error,
    }
    row["admitted"] = all(row["checks"].values())
    return row


def _figure(rows: list[dict[str, Any]], path: Path) -> None:
    labels = ("1", "2", "4", "8", "16", "exact")
    positions = np.arange(len(labels))
    by_key = {(row["inner_label"], row["method"]): row for row in rows}
    fields = (
        ("terminal_max_decision_error", "max decision error"),
        ("terminal_max_scalarized_objective_gap", "max scalarized gap"),
        ("independent_r_pf_high", "independent R_PF"),
        ("gradient_steps", "gradient steps"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    for axis, (field, ylabel) in zip(axes.ravel(), fields):
        for method, marker in (("uniform", "s"), ("surface", "o")):
            values = [by_key[(label, method)][field] for label in labels]
            axis.plot(positions, values, marker=marker, label=method)
        if field != "gradient_steps":
            positive = [float(value) for value in np.ravel([
                by_key[(label, method)][field]
                for label in labels for method in ("uniform", "surface")
            ]) if float(value) > 0.0]
            if positive:
                axis.set_yscale("log")
        axis.set_xticks(positions, labels)
        axis.set(xlabel="inner solve", ylabel=ylabel)
        axis.grid(True, which="both", alpha=0.3)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def analyze(inexact_parent: Path, exact_parent: Path, output: Path) -> Path:
    if output.exists():
        raise FileExistsError(output)
    inexact_config = _yaml(inexact_parent / "config.resolved.yaml")
    exact_config = _yaml(exact_parent / "config.resolved.yaml")
    protocol = _protocol(inexact_config, exact_config)
    if not all(protocol.values()):
        raise ValueError(f"protocol mismatch: {[key for key, value in protocol.items() if not value]}")
    rows = [
        _row(record, int(record["inner_steps"]))
        for record in _json(inexact_parent / "summary.json")
    ]
    rows += [_row(record, None) for record in _json(exact_parent / "summary.json")]
    rows.sort(key=lambda row: (
        10**9 if row["inner_steps"] is None else row["inner_steps"], row["method"],
    ))
    expected = {
        (label, method)
        for label in ("1", "2", "4", "8", "16", "exact")
        for method in ("uniform", "surface")
    }
    observed = {(row["inner_label"], row["method"]) for row in rows}
    decision = {
        "status": "approved" if observed == expected and all(row["admitted"] for row in rows) else "blocked",
        "expected_rows": 12,
        "observed_rows": len(rows),
        "missing_rows": sorted([list(item) for item in expected - observed]),
        "protocol_checks": protocol,
        "blocked_rows": [
            {"inner_label": row["inner_label"], "method": row["method"],
             "checks": row["checks"], "run_dir": row["run_dir"]}
            for row in rows if not row["admitted"]
        ],
    }
    output.mkdir(parents=True)
    write_json_atomic(output / "summary.json", {
        "inexact_parent": str(inexact_parent.resolve()),
        "exact_parent": str(exact_parent.resolve()),
        "decision": decision,
        "rows": rows,
    })
    fields = (
        "inner_label", "inner_steps", "method", "gradient_steps",
        "terminal_max_decision_error", "terminal_max_scalarized_objective_gap",
        "independent_r_pf_high", "independent_evaluator_disagreement",
        "terminal_density_sup_error", "scalarized_solves", "terminal_solves",
        "admitted", "run_dir",
    )
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(output / "quadratic_m2.csv", stream.getvalue())
    _figure(rows, output / "quadratic_m2.png")

    lines = [
        "# Quadratic M=2 exact/inexact analysis", "",
        f"Inexact source: `{inexact_parent.resolve()}`", "",
        f"Exact source: `{exact_parent.resolve()}`", "",
        f"Decision: **{decision['status']}**", "",
        "Fixed-step solves start from zero when no warm start exists; subsequent SURFACE rounds use slot-matched warm starts.", "",
        "| inner | method | gradient steps | decision error | scalarized gap | independent R_PF | refinement | density error | admitted |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    show = lambda value: "N/A" if value is None else f"{float(value):.6g}"
    for row in rows:
        lines.append(
            f"| {row['inner_label']} | {row['method']} | {row['gradient_steps']} | "
            f"{show(row['terminal_max_decision_error'])} | "
            f"{show(row['terminal_max_scalarized_objective_gap'])} | "
            f"{show(row['independent_r_pf_high'])} | "
            f"{show(row['independent_evaluator_disagreement'])} | "
            f"{show(row['terminal_density_sup_error'])} | {row['admitted']} |"
        )
    write_text_atomic(output / "REPORT.md", "\n".join(lines) + "\n")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inexact-parent", required=True, type=Path)
    parser.add_argument("--exact-parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(analyze(args.inexact_parent.resolve(), args.exact_parent.resolve(), args.output.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
