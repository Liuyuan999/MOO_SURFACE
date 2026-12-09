"""Aggregate the frozen finite-oracle stability screens."""

from __future__ import annotations

import argparse
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np

from surface.runtime.artifacts import write_json_atomic, write_text_atomic


def _latest(root: Path, pattern: str) -> Path:
    candidates = sorted(root.glob(pattern))
    if not candidates:
        raise FileNotFoundError(pattern)
    return candidates[-1]


def run(root: Path, output: Path) -> Path:
    sources = {
        "DTLZ2 M=4": _latest(root, "m4/*m4-dtlz2-v3/results.json"),
        "Radial M=4": _latest(root, "m4/*m4-radial-k1p5-v3/results.json"),
        "DTLZ2 M=6": _latest(root, "m6/*m6-dtlz2-v3/results.json"),
        "Radial M=6": _latest(root, "m6/*m6-radial-k1p25-v3/results.json"),
    }
    methods = ("uniform", "sliced-q12-d24", "balanced-low-entropy")
    rows = []
    for case, path in sources.items():
        payload = json.loads(path.read_text())
        lookup = {row["method"]: row for row in payload["rows"]}
        uniform = lookup["uniform"]["metrics"]
        for method in methods:
            metric = lookup[method]["metrics"]
            rows.append({
                "case": case,
                "method": method,
                "r1": metric["r1"],
                "r2_cv": metric["r2_cv"],
                "area_igd": metric["area_igd"],
                "r2_ratio_to_uniform": metric["r2_cv"] / uniform["r2_cv"],
                "igd_ratio_to_uniform": metric["area_igd"] / uniform["area_igd"],
                "source": str(path),
            })
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output / "summary.json", {"rows": rows, "sources": {key: str(value) for key, value in sources.items()}})
    lines = [
        "# Finite-oracle stability summary", "",
        "| case | method | R1 | R2/CV | R2 / Uniform | area-IGD | IGD / Uniform |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['case']} | {row['method']} | {row['r1']:.6g} | "
            f"{row['r2_cv']:.6g} | {row['r2_ratio_to_uniform']:.4f} | "
            f"{row['area_igd']:.6g} | {row['igd_ratio_to_uniform']:.4f} |"
        )
    write_text_atomic(output / "REPORT.md", "\n".join(lines) + "\n")
    labels = tuple(sources)
    colors = {"uniform": "#E69F00", "sliced-q12-d24": "#0072B2", "balanced-low-entropy": "#009E73"}
    display = {"uniform": "Uniform", "sliced-q12-d24": "Sliced", "balanced-low-entropy": "Balanced OT"}
    x = np.arange(len(labels))
    width = 0.24
    for key, ylabel, filename in (
        ("r2_ratio_to_uniform", r"PF-area mass $R_2$ / Uniform", "finite_oracle_r2_ratio.png"),
        ("igd_ratio_to_uniform", "area-weighted IGD / Uniform", "finite_oracle_igd_ratio.png"),
    ):
        figure, axis = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
        for slot, method in enumerate(methods):
            values = [next(row[key] for row in rows if row["case"] == case and row["method"] == method) for case in labels]
            axis.bar(x + (slot - 1) * width, values, width, label=display[method], color=colors[method])
        axis.axhline(1.0, color="0.3", linestyle="--", linewidth=1)
        axis.set_xticks(x, labels)
        axis.set_ylabel(ylabel)
        axis.set_ylim(bottom=0.0)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False)
        figure.savefig(output / filename, dpi=240)
        plt.close(figure)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/finite_oracle_transport_stability"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.root, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
