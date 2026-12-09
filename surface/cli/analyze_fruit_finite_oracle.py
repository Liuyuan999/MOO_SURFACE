"""Build tables and standalone figures for a Fruit finite-oracle run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from surface.runtime.artifacts import write_json_atomic, write_text_atomic


LABELS = {
    "uniform": "Uniform",
    "sliced_rearrangement": "Sliced",
    "balanced_sinkhorn": "Balanced OT",
}
COLORS = {
    "uniform": "#E69F00",
    "sliced_rearrangement": "#0072B2",
    "balanced_sinkhorn": "#009E73",
}


def run(run_dirs: list[Path], output: Path) -> Path:
    sources, merged = [], {}
    for run_dir in run_dirs:
        source = run_dir / "results.json"
        if not source.is_file():
            source = run_dir / "results.partial.json"
        payload = json.loads(source.read_text())
        sources.append(str(source))
        for row in payload["rows"] if isinstance(payload, dict) else payload:
            merged[(int(row["returned_count"]), row["method"])] = row
    rows = list(merged.values())
    output.mkdir(parents=True, exist_ok=True)
    methods = tuple(method for method in LABELS if any(row["method"] == method for row in rows))
    cardinalities = sorted({int(row["returned_count"]) for row in rows})
    slopes = {}
    for method in methods:
        selected = sorted((row for row in rows if row["method"] == method), key=lambda row: row["returned_count"])
        if len(selected) >= 2:
            slopes[method] = {
                key: float(np.polyfit(
                    np.log([row["returned_count"] for row in selected]),
                    np.log([row[key] for row in selected]), 1,
                )[0])
                for key in ("pf_area_mass_cv", "area_weighted_igd")
            }
    write_json_atomic(output / "summary.json", {
        "sources": sources, "rows": rows, "log_log_slopes": slopes,
    })
    lines = [
        "# Fruit Tree finite-oracle cardinality study", "",
        "| N | method | R1 | R2/CV | area-IGD | p95 distance | environment HV |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda item: (item["returned_count"], item["method"])):
        lines.append(
            f"| {row['returned_count']} | {LABELS.get(row['method'], row['method'])} | "
            f"{row['pf_area_mass_l1_residual']:.6g} | {row['pf_area_mass_cv']:.6g} | "
            f"{row['area_weighted_igd']:.6g} | {row['pf_area_distance_p95']:.6g} | "
            f"{row.get('hypervolume_normalized_environment_returns', float('nan')):.6g} |"
        )
    lines.extend(["", "Worst-cell Voronoi maxima are intentionally excluded from the table and selection.", ""])
    write_text_atomic(output / "REPORT.md", "\n".join(lines))
    plots = (
        ("pf_area_mass_cv", "pf_area_mass_rms_residual_standard_error", r"PF-area mass $R_2$ / CV", "fruit_finite_oracle_r2.png"),
        ("pf_area_mass_l1_residual", "pf_area_mass_l1_residual_standard_error", r"PF-area mass $R_1$", "fruit_finite_oracle_r1.png"),
        ("area_weighted_igd", "area_weighted_igd_standard_error", "area-weighted IGD", "fruit_finite_oracle_igd.png"),
        ("hypervolume_normalized_environment_returns", None, "environment-normalized HV", "fruit_finite_oracle_hv.png"),
    )
    for metric, error, ylabel, filename in plots:
        figure, axis = plt.subplots(figsize=(6.6, 4.6), constrained_layout=True)
        for method in methods:
            selected = sorted(
                (row for row in rows if row["method"] == method and metric in row),
                key=lambda row: row["returned_count"],
            )
            if not selected:
                continue
            x = [row["returned_count"] for row in selected]
            y = [row[metric] for row in selected]
            yerr = [row[error] for row in selected] if error else None
            axis.errorbar(
                x, y, yerr=yerr, marker="o", linewidth=2.2, capsize=3,
                label=LABELS[method], color=COLORS[method],
            )
        axis.set_xlabel(r"returned policies $N$")
        axis.set_ylabel(ylabel)
        axis.set_xticks(cardinalities)
        axis.grid(alpha=0.25)
        axis.legend(frameon=False)
        figure.savefig(output / filename, dpi=240)
        plt.close(figure)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(run(args.run_dir, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
