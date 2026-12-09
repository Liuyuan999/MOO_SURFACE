"""Build the auditable DTLZ2 M=2 controlled-experiment report."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml

from surface.controlled import make_chart, pf_cell_residual
from surface.runtime.artifacts import write_json_atomic, write_text_atomic


def _load_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def _evaluate_run(run_dir: Path, free_probes: int) -> dict[str, Any]:
    config = yaml.safe_load((run_dir / "config.resolved.yaml").read_text())
    trace = np.load(run_dir / "trace.npz")
    weights = np.asarray(trace["final_weights"], dtype=float)
    chart = make_chart(str(config["benchmark"]), float(config.get("kappa", 0.0)))
    low = pf_cell_residual(chart, weights, grid_size=8193)
    high = pf_cell_residual(chart, weights, grid_size=32769)
    metrics = _load_json(run_dir / "metrics.json")
    finite = all(math.isfinite(value) for value in (
        low, high, float(trace["density_error"][-1]),
        float(trace["decision_error"][-1]),
    ))
    return {
        "free_probes": int(free_probes),
        "cells": int(len(weights) - 1),
        "outer_rounds": int(config["rounds"]),
        "terminal_r_pf_stored": float(metrics["terminal_r_pf"]),
        "independent_r_pf_low": float(low),
        "independent_r_pf_high": float(high),
        "independent_evaluator_disagreement": float(abs(high - low)),
        "terminal_density_sup_error": float(trace["density_error"][-1]),
        "terminal_decision_error": float(trace["decision_error"][-1]),
        "finite": bool(finite),
        "run_dir": str(run_dir.resolve()),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    from io import StringIO

    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(path, buffer.getvalue())


def _rate_figure(output: Path, rows: list[dict[str, Any]]) -> None:
    probes = np.asarray([row["free_probes"] for row in rows], dtype=float)
    residual = np.asarray([row["independent_r_pf_high"] for row in rows], dtype=float)
    slope, intercept = np.polyfit(np.log(probes), np.log(residual), 1)
    fit = np.exp(intercept) * probes ** slope
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.loglog(probes, residual, "o-", label=r"independent high-resolution $R_{PF}$")
    ax.loglog(probes, fit, "--", label=fr"log-log fit, slope {slope:.3f}")
    ax.set(xlabel="free probes", ylabel=r"$R_{PF}$", title="DTLZ2 M=2 resolution study")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "resolution_rate.png", dpi=200)
    plt.close(fig)


def _trajectory_figure(output: Path, exact_run: Path) -> None:
    trace = np.load(exact_run / "trace.npz")
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.semilogy(trace["rounds"], trace["residual"], "o-", label=r"$R_{PF}$")
    ax.semilogy(trace["rounds"], trace["density_error"], "s-", label="density sup error")
    ax.semilogy(trace["rounds"], trace["decision_error"], "^-", label="decision error")
    ax.set(xlabel="outer round", ylabel="error", title="DTLZ2 M=2 exact-inner trajectory")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "exact_trajectory.png", dpi=200)
    plt.close(fig)


def analyze(exact_run: Path, rate_suite: Path, output: Path) -> Path:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)

    rate_records = _load_json(rate_suite / "summary.json")
    rows = sorted(
        (
            _evaluate_run(Path(record["run_dir"]), int(record["free_probes"]))
            for record in rate_records
        ),
        key=lambda row: row["free_probes"],
    )
    exact_config = yaml.safe_load((exact_run / "config.resolved.yaml").read_text())
    exact = _evaluate_run(exact_run, int(exact_config["free_probes"]))
    probes = np.asarray([row["free_probes"] for row in rows], dtype=float)
    residuals = np.asarray([row["independent_r_pf_high"] for row in rows], dtype=float)
    observed_order = float(-np.polyfit(np.log(probes), np.log(residuals), 1)[0])
    summary = {
        "status": "controlled_evidence",
        "benchmark": "DTLZ2",
        "objectives": 2,
        "evaluator": {
            "description": "analytic DTLZ2 chart speed integrated independently over final cells",
            "low_grid_size": 8193,
            "high_grid_size": 32769,
        },
        "source_exact_run": str(exact_run.resolve()),
        "source_rate_suite": str(rate_suite.resolve()),
        "exact_run": exact,
        "rate_rows": rows,
        "observed_order": observed_order,
        "all_finite": bool(exact["finite"] and all(row["finite"] for row in rows)),
        "maximum_independent_evaluator_disagreement": max(
            [exact["independent_evaluator_disagreement"]]
            + [row["independent_evaluator_disagreement"] for row in rows]
        ),
    }
    write_json_atomic(output / "summary.json", summary)
    _write_csv(output / "resolution_rate.csv", rows)
    _rate_figure(output, rows)
    _trajectory_figure(output, exact_run)

    lines = [
        "# DTLZ2 M=2 controlled report", "",
        "The independent evaluator integrates the analytic DTLZ2 chart speed over the final transported cells. "
        "It does not reuse the reconstructed density used by SURFACE.", "",
        f"- Exact-inner source: `{exact_run.resolve()}`",
        f"- Resolution source: `{rate_suite.resolve()}`",
        f"- All reported values finite: **{summary['all_finite']}**",
        f"- Fitted decay order in free probes: **{observed_order:.4f}**",
        f"- Maximum low/high evaluator disagreement: **{summary['maximum_independent_evaluator_disagreement']:.3e}**",
        "", "## Exact-inner terminal checks", "",
        "| free probes | high-resolution R_PF | low/high disagreement | density sup error | decision error |",
        "| ---: | ---: | ---: | ---: | ---: |",
        f"| {exact['free_probes']} | {exact['independent_r_pf_high']:.8g} | "
        f"{exact['independent_evaluator_disagreement']:.3e} | "
        f"{exact['terminal_density_sup_error']:.8g} | {exact['terminal_decision_error']:.3e} |",
        "", "## Resolution study", "",
        "| free probes | cells | high-resolution R_PF | low/high disagreement | density sup error |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['free_probes']} | {row['cells']} | {row['independent_r_pf_high']:.8g} | "
            f"{row['independent_evaluator_disagreement']:.3e} | "
            f"{row['terminal_density_sup_error']:.8g} |"
        )
    lines += [
        "", "## Figures", "",
        "- `exact_trajectory.png`: outer-round residual, density error, and exact-inner decision error.",
        "- `resolution_rate.png`: terminal independent residual and fitted log-log rate.",
        "", "The decision error is zero up to floating-point arithmetic because this control uses the analytic exact inner solver.",
    ]
    write_text_atomic(output / "REPORT.md", "\n".join(lines) + "\n")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exact-run", required=True, type=Path)
    parser.add_argument("--rate-suite", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path("results/controlled/_analysis") / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-dtlz2-m2"
    )
    print(analyze(args.exact_run.resolve(), args.rate_suite.resolve(), output.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
