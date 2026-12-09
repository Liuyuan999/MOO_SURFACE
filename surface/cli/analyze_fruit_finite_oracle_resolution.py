"""Re-evaluate all Fruit finite-oracle cardinalities on one streaming reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from surface.benchmarks.mogym.tabular import make_tabular_momdp
from surface.cli.run_fruit_tree_resolution_replay import _stream_metrics
from surface.runtime.artifacts import write_json_atomic, write_text_atomic


def _arrays(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as data:
        return np.asarray(data["weights"]), np.asarray(data["vector_returns"])


def run(
    *, low_run: Path, p6_run: Path, p8_run: Path, p10_run: Path,
    frozen_reference: Path, output: Path, reference_power: int,
    scrambles: int, seed: int, laguerre_run: Path | None = None,
) -> Path:
    candidates, metadata = {}, {}
    for partition, count in ((4, 126), (5, 252)):
        for method in ("uniform", "sliced_rearrangement", "balanced_sinkhorn"):
            path = low_run / f"p{partition}-{method}.npz"
            _, returns = _arrays(path)
            key = f"{method}-n{count}"
            candidates[key], metadata[key] = returns, (method, count, str(path))
    for method in ("uniform", "sliced_rearrangement", "balanced_sinkhorn"):
        path = p6_run / f"p6-{method}.npz"
        _, returns = _arrays(path)
        key = f"{method}-n462"
        candidates[key], metadata[key] = returns, (method, 462, str(path))
    for run_dir, count in ((p8_run, 1287), (p10_run, 3003)):
        for source_method, method in (("uniform", "uniform"), ("sliced_finite_oracle", "sliced_rearrangement")):
            path = run_dir / f"{source_method}.npz"
            _, returns = _arrays(path)
            key = f"{method}-n{count}"
            candidates[key], metadata[key] = returns, (method, count, str(path))
    if laguerre_run is not None:
        path = laguerre_run / "laguerre_capacity_finite_oracle.npz"
        _, returns = _arrays(path)
        key = "laguerre_capacity-n1287"
        candidates[key] = returns
        metadata[key] = ("laguerre_capacity", 1287, str(path))
    with np.load(frozen_reference) as data:
        frozen_returns = np.asarray(data["vector_returns"])
    lower = frozen_returns.min(axis=0)
    span = np.maximum(frozen_returns.max(axis=0) - lower, 1.0e-12)
    model = make_tabular_momdp("fruit_tree", discount=0.999)
    metrics = _stream_metrics(
        model, candidates, temperature=0.5,
        reference_power=reference_power, scrambles=scrambles, seed=seed,
        lower=lower, span=span, batch_size=4096,
    )
    rows = []
    for key, metric in metrics.items():
        method, count, source = metadata[key]
        rows.append({
            "method": method, "returned_count": count,
            "source_artifact": source, **metric,
        })
    rows.sort(key=lambda row: (row["returned_count"], row["method"]))
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output / "summary.json", {
        "rows": rows,
        "reference_power": reference_power,
        "scrambles": scrambles,
        "seed": seed,
        "normalization_reference": str(frozen_reference),
    })
    lines = [
        "# Fruit finite-oracle common-reference resolution study", "",
        "| N | method | R1 | R2/CV | area-IGD | fill | samples per point/scramble |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['returned_count']} | {row['method']} | "
            f"{row['pf_area_mass_l1_residual']:.6g} | {row['pf_area_mass_rms_residual']:.6g} | "
            f"{row['area_weighted_igd']:.6g} | {row['pf_area_fill_distance']:.6g} | "
            f"{row['expected_samples_per_returned_point_per_scramble']:.1f} |"
        )
    write_text_atomic(output / "REPORT.md", "\n".join(lines) + "\n")
    labels = {"uniform": "Uniform", "sliced_rearrangement": "Sliced", "balanced_sinkhorn": "Balanced OT", "laguerre_capacity": "Laguerre capacity"}
    colors = {"uniform": "#E69F00", "sliced_rearrangement": "#0072B2", "balanced_sinkhorn": "#009E73", "laguerre_capacity": "#CC79A7"}
    for metric, ylabel, filename in (
        ("pf_area_mass_l1_residual", r"PF-area mass $R_1$", "fruit_resolution_r1.png"),
        ("pf_area_mass_rms_residual", r"PF-area mass $R_2$ / CV", "fruit_resolution_r2.png"),
        ("area_weighted_igd", "area-weighted IGD", "fruit_resolution_igd.png"),
    ):
        figure, axis = plt.subplots(figsize=(6.8, 4.7), constrained_layout=True)
        for method in labels:
            selected = [row for row in rows if row["method"] == method]
            if not selected:
                continue
            axis.plot(
                [row["returned_count"] for row in selected],
                [row[metric] for row in selected],
                marker="o", linewidth=2.2, label=labels[method], color=colors[method],
            )
        axis.set_xscale("log")
        axis.set_xlabel(r"returned policies $N$")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        axis.legend(frameon=False)
        figure.savefig(output / filename, dpi=240)
        plt.close(figure)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--low-run", required=True, type=Path)
    parser.add_argument("--p6-run", required=True, type=Path)
    parser.add_argument("--p8-run", required=True, type=Path)
    parser.add_argument("--p10-run", required=True, type=Path)
    parser.add_argument("--laguerre-run", type=Path)
    parser.add_argument("--frozen-reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference-power", type=int, default=19)
    parser.add_argument("--scrambles", type=int, default=4)
    parser.add_argument("--seed", type=int, default=97)
    args = parser.parse_args()
    print(run(**vars(args)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
