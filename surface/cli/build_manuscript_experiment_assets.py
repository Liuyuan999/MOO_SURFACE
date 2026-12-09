"""Build source-indexed manuscript tables and figures from admitted analyses."""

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

from surface.runtime.artifacts import write_json_atomic, write_text_atomic


PRIMARY_TASKS = ("zdt1", "zdt2", "zdt4", "dtlz2", "dtlz3", "dtlz4")
METHOD_ORDER = (
    "surface", "uniform", "umod", "deagng", "lmpfe", "subset",
    "nsga3", "smsemoa", "moead", "moead_awa",
)
METRICS = (
    ("mass_max_relative_deviation_mean", "PF-area imbalance", r"$R_\infty$"),
    ("area_weighted_igd_mean", "PF-area IGD", r"$\mathrm{IGD}_{\rm area}$"),
    ("pf_area_fill_distance_mean", "fill distance", "FD"),
    ("normalized_hypervolume_gap_mean", "normalized HV gap", r"$\Delta\mathrm{HV}$"),
)
DISPLAY = {
    "surface": "SURFACE", "uniform": "Uniform", "umod": "UMOD",
    "deagng": "DEA-GNG", "lmpfe": "LMPFE", "subset": "Subset",
    "nsga3": "NSGA-III", "smsemoa": "SMS-EMOA", "moead": "MOEA/D",
    "moead_awa": "MOEA/D-AWA",
}


def _load(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


def _task_key(row: dict[str, Any]) -> tuple[str, int, int]:
    return str(row["benchmark"]), int(row["objectives"]), int(row["returned_points"])


def _average_ranks(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(len(array), dtype=float)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and np.isclose(array[order[end]], array[order[start]], rtol=1e-12, atol=1e-15):
            end += 1
        ranks[order[start:end]] = 0.5 * ((start + 1) + end)
        start = end
    return ranks


def _primary_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [
        dict(row) for row in payload["aggregate_rows"]
        if row["benchmark"] in PRIMARY_TASKS
        and (row["benchmark"].startswith("zdt") and int(row["objectives"]) == 2
             or row["benchmark"].startswith("dtlz") and int(row["objectives"]) in (2, 3))
    ]
    groups: dict[tuple[str, int, int], set[str]] = {}
    for row in rows:
        groups.setdefault(_task_key(row), set()).add(str(row["method"]))
    expected = set(METHOD_ORDER)
    incomplete = {key: methods for key, methods in groups.items() if methods != expected}
    if incomplete:
        raise ValueError(f"primary task groups do not have the frozen method set: {incomplete}")
    return rows


def _rank_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    methods = list(METHOD_ORDER)
    by_method: dict[str, dict[str, list[float]]] = {
        method: {field: [] for field, _, _ in METRICS} for method in methods
    }
    wins = {method: {field: 0 for field, _, _ in METRICS} for method in methods}
    coverage_by_group = {method: [] for method in methods}
    all_metric_by_group = {method: [] for method in methods}
    groups = sorted({_task_key(row) for row in rows})
    for key in groups:
        task_rows = {str(row["method"]): row for row in rows if _task_key(row) == key}
        group_ranks = {method: [] for method in methods}
        for field, _, _ in METRICS:
            values = [float(task_rows[method][field]) for method in methods]
            ranks = _average_ranks(values)
            best = float(np.min(values))
            for method, value, rank in zip(methods, values, ranks):
                by_method[method][field].append(float(rank))
                group_ranks[method].append(float(rank))
                if np.isclose(value, best, rtol=1e-12, atol=1e-15):
                    wins[method][field] += 1
        for method in methods:
            coverage_by_group[method].append(float(np.mean(group_ranks[method][:3])))
            all_metric_by_group[method].append(float(np.mean(group_ranks[method])))
    output = []
    for method in methods:
        row: dict[str, Any] = {"method": method, "task_groups": len(groups)}
        for field, _, _ in METRICS:
            values = by_method[method][field]
            row[f"{field}_mean_rank"] = float(np.mean(values))
            row[f"{field}_rank_sample_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            row[f"{field}_wins"] = int(wins[method][field])
        row["coverage_mean_rank"] = float(np.mean([
            row[f"{field}_mean_rank"] for field, _, _ in METRICS[:3]
        ]))
        row["coverage_rank_sample_std"] = float(np.std(coverage_by_group[method], ddof=1)) if len(groups) > 1 else 0.0
        row["all_metric_mean_rank"] = float(np.mean([
            row[f"{field}_mean_rank"] for field, _, _ in METRICS
        ]))
        row["all_metric_rank_sample_std"] = float(np.std(all_metric_by_group[method], ddof=1)) if len(groups) > 1 else 0.0
        output.append(row)
    return output


def _surface_uniform(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for key in sorted({_task_key(row) for row in rows}):
        group = {row["method"]: row for row in rows if _task_key(row) == key}
        surface, uniform = group["surface"], group["uniform"]
        item: dict[str, Any] = {
            "benchmark": key[0], "objectives": key[1], "returned_points": key[2],
        }
        for field, _, _ in METRICS:
            s_value, u_value = float(surface[field]), float(uniform[field])
            item[f"surface_{field}"] = s_value
            item[f"uniform_{field}"] = u_value
            item[f"relative_reduction_{field}"] = (u_value - s_value) / max(abs(u_value), 1e-15)
        output.append(item)
    return output


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _rank_table(rows: list[dict[str, Any]]) -> str:
    ordered = sorted(rows, key=lambda row: (row["coverage_mean_rank"], row["method"]))
    best = {
        key: min(row[key] for row in ordered)
        for key in (
            "mass_max_relative_deviation_mean_mean_rank",
            "area_weighted_igd_mean_mean_rank",
            "pf_area_fill_distance_mean_mean_rank",
            "normalized_hypervolume_gap_mean_mean_rank",
            "coverage_mean_rank",
        )
    }
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
        r"Method & $R_\infty$ rank & IGD rank & FD rank & HV-gap rank & Coverage rank \\",
        r"\midrule",
    ]
    keys = tuple(best)
    for row in ordered:
        values = []
        for key in keys:
            value = float(row[key])
            shown = f"{value:.2f}"
            values.append(rf"\textbf{{{shown}}}" if np.isclose(value, best[key]) else shown)
        lines.append(f"{DISPLAY[row['method']]} & " + " & ".join(values) + r" \\")
    lines.extend([
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Mean ranks over the nine frozen ZDT/DTLZ task--dimension groups. All four metrics are minimized. Coverage rank averages the first three PF-area representation metrics and deliberately excludes hypervolume.}",
        r"\label{tab:synthetic_mean_ranks_v2}", r"\end{table}", "",
    ])
    return "\n".join(lines)


def _surface_uniform_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular}{@{}lrr|rr|rr|rr@{}}", r"\toprule",
        r"Task & $M$ & $K$ & \multicolumn{2}{c}{$R_\infty\downarrow$} & \multicolumn{2}{c}{$\mathrm{IGD}_{\rm area}\downarrow$} & \multicolumn{2}{c}{$\Delta\mathrm{HV}\downarrow$} \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
        r" & & & SURFACE & Uniform & SURFACE & Uniform & SURFACE & Uniform \\", r"\midrule",
    ]
    for row in rows:
        name = row["benchmark"].upper()
        vals = []
        for field in (METRICS[0][0], METRICS[1][0], METRICS[3][0]):
            s_value, u_value = row[f"surface_{field}"], row[f"uniform_{field}"]
            vals.extend([rf"\textbf{{{s_value:.3f}}}", f"{u_value:.3f}"])
        lines.append(
            f"{name} & {row['objectives']} & {row['returned_points']} & "
            + " & ".join(vals) + r" \\")
    lines.extend([
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Five-seed held-out common-oracle comparison. $K$ is returned cardinality. Every metric uses an independent approximately equal-area analytic-PF reference.}",
        r"\label{tab:surface_uniform_primary_v2}", r"\end{table*}", "",
    ])
    return "\n".join(lines)


def _rank_figure(rows: list[dict[str, Any]], output: Path) -> None:
    ordered = sorted(rows, key=lambda row: row["coverage_mean_rank"])
    figure, axis = plt.subplots(figsize=(6.0, 4.5), constrained_layout=True)
    for row in ordered:
        axis.scatter(
            row["coverage_mean_rank"],
            row["normalized_hypervolume_gap_mean_mean_rank"],
            s=75 if row["method"] == "surface" else 45,
            marker="*" if row["method"] == "surface" else "o",
        )
        axis.annotate(
            DISPLAY[row["method"]],
            (row["coverage_mean_rank"], row["normalized_hypervolume_gap_mean_mean_rank"]),
            xytext=(4, 3), textcoords="offset points", fontsize=8,
        )
    axis.set(xlabel="mean PF-area coverage rank", ylabel="mean normalized-HV-gap rank")
    axis.grid(alpha=0.25)
    figure.savefig(output, dpi=220)
    plt.close(figure)


def _cardinality_figure(rows: list[dict[str, Any]], output: Path) -> None:
    selected = ("surface", "uniform", "umod", "smsemoa", "nsga3")
    figure, axes = plt.subplots(2, 4, figsize=(14, 6.8), constrained_layout=True)
    for row_index, objectives in enumerate((2, 3)):
        subset = [row for row in rows if row["benchmark"] == "dtlz2" and int(row["objectives"]) == objectives]
        for axis, (field, label, _) in zip(axes[row_index], METRICS):
            for method in selected:
                series = sorted((row for row in subset if row["method"] == method), key=lambda row: row["returned_points"])
                axis.plot(
                    [row["returned_points"] for row in series],
                    [row[field] for row in series], "o-", label=DISPLAY[method],
                    linewidth=2.2 if method == "surface" else 1.1,
                )
            axis.set(xlabel="returned cardinality K", ylabel=label)
            axis.grid(alpha=0.25)
            axis.set_title(f"DTLZ2, M={objectives}")
    axes[0, 0].legend(fontsize=7)
    figure.savefig(output, dpi=220)
    plt.close(figure)


def build(primary: Path, cardinality: Path, output: Path) -> Path:
    primary_payload, cardinality_payload = _load(primary), _load(cardinality)
    primary_rows = _primary_rows(primary_payload)
    ranks = _rank_summary(primary_rows)
    comparison = _surface_uniform(primary_rows)
    cardinality_rows = [dict(row) for row in cardinality_payload["aggregate_rows"] if row["benchmark"] == "dtlz2"]

    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output / "source_index.json", {
        "schema_version": "manuscript-experiment-assets-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "primary_analysis": str(primary.resolve()),
        "cardinality_analysis": str(cardinality.resolve()),
        "included_tasks": list(PRIMARY_TASKS),
        "included_methods": list(METHOD_ORDER),
        "excluded_by_design": {
            "dtlz1": "retired affine-PF null control",
            "stress_tasks": "reported separately from the regular-chart comparison",
        },
    })
    write_json_atomic(output / "summary.json", {
        "schema_version": "manuscript-experiment-assets-v1",
        "task_groups": len({_task_key(row) for row in primary_rows}),
        "rank_summary": ranks,
        "surface_uniform": comparison,
    })
    _write_csv(output / "method_rank_summary.csv", ranks)
    _write_csv(output / "surface_uniform_primary.csv", comparison)
    write_text_atomic(output / "synthetic_mean_ranks.tex", _rank_table(ranks))
    write_text_atomic(output / "surface_uniform_primary.tex", _surface_uniform_table(comparison))
    _rank_figure(ranks, output / "coverage_vs_hv_mean_rank.png")
    _cardinality_figure(cardinality_rows, output / "dtlz2_cardinality_selected_methods.png")

    surface = next(row for row in ranks if row["method"] == "surface")
    hv_best = min(ranks, key=lambda row: row["normalized_hypervolume_gap_mean_mean_rank"])
    reductions = {
        field: [row[f"relative_reduction_{field}"] for row in comparison]
        for field, _, _ in METRICS
    }
    lines = [
        "# Manuscript-ready synthetic experiment assets", "",
        f"Frozen primary task groups: {len(comparison)}; methods: {len(ranks)}.", "",
        f"SURFACE mean PF-area coverage rank: {surface['coverage_mean_rank']:.3f}.",
        f"Best normalized-HV-gap mean rank: {DISPLAY[hv_best['method']]} ({hv_best['normalized_hypervolume_gap_mean_mean_rank']:.3f}).", "",
        "Median SURFACE reduction relative to Uniform:", "",
    ]
    for field, label, _ in METRICS:
        lines.append(f"- {label}: {100.0 * float(np.median(reductions[field])):.2f}%")
    lines.extend(["", "The primary set excludes DTLZ1 and all stress-only tasks by preregistered status, not by observed score. Complete per-task rows remain in the source analysis.", ""])
    write_text_atomic(output / "REPORT.md", "\n".join(lines))
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", required=True, type=Path)
    parser.add_argument("--cardinality", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    print(build(args.primary, args.cardinality, args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
