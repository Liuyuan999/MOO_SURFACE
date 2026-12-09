"""Combine GPI-PD/GPI-LS Minecart optimizer-quality preflights."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from surface.runtime.artifacts import write_json_atomic, write_text_atomic


def analyze(suites: list[Path], output: Path) -> Path:
    rows = []
    for suite in suites:
        metrics = json.loads((suite / "metrics.json").read_text())
        decision = json.loads((suite / "decision.json").read_text())
        rows.append({**metrics, "decision_status": decision["status"], "suite": str(suite.resolve())})
    if {row["algorithm"] for row in rows} != {"gpi_pd", "gpi_ls"}:
        raise ValueError("analysis requires exactly the GPI-PD and GPI-LS preflight variants")
    admitted = [row for row in rows if row["admission"]["admitted"]]
    selected = max(admitted, key=lambda row: (row["hypervolume"], -row["normalized_igd_to_official_front"])) if admitted else None
    payload = {
        "schema_version": "minecart-gpi-optimizer-selection-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "approved_for_conditioned_surface_preflight" if selected else "blocked_optimizer_quality",
        "selected_algorithm": None if selected is None else selected["algorithm"],
        "selection_rule": "pass all raw-return gates, then maximize development hypervolume; normalized IGD breaks ties",
        "rows": rows,
        "next_step": "build the common frozen-conditioned-policy Uniform/SURFACE query comparison" if selected else "do not launch a Minecart SURFACE comparison",
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json_atomic(output / "summary.json", payload)
    lines = [
        "# Minecart GPI optimizer-quality preflight", "",
        f"Decision: **{payload['status']}**; selected: **{payload['selected_algorithm'] or 'none'}**.", "",
        "This is a development solver gate. It is not a SURFACE comparison and does not provide a PF-area measure.", "",
        "| algorithm | steps | support | ND | ore policies | max ore 1 | max ore 2 | HV | normalized IGD | admitted |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for row in sorted(rows, key=lambda item: item["algorithm"]):
        lines.append(
            f"| {row['algorithm']} | {row['training_timesteps_completed']} | {row['weight_support_size']} | "
            f"{row['nondominated_policies']} | {row['policies_collecting_ore']} | {row['maximum_ore_1']:.6g} | "
            f"{row['maximum_ore_2']:.6g} | {row['hypervolume']:.6g} | "
            f"{row['normalized_igd_to_official_front']:.6g} | {row['admission']['admitted']} |"
        )
    write_text_atomic(output / "REPORT.md", "\n".join(lines) + "\n")
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    names = [row["algorithm"] for row in rows]
    axes[0].bar(names, [row["policies_collecting_ore"] for row in rows])
    axes[0].set_ylabel("ore-collecting policies")
    axes[1].bar(names, [row["hypervolume"] for row in rows])
    axes[1].set_ylabel("hypervolume")
    axes[2].bar(names, [row["normalized_igd_to_official_front"] for row in rows])
    axes[2].set_ylabel("normalized IGD")
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(output / "optimizer_quality.png", dpi=180)
    plt.close(figure)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    print(analyze([path.resolve() for path in args.suite], args.output.resolve()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
