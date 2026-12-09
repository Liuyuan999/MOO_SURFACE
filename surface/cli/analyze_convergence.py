"""Analyze checkpointed SURFACE development runs and calibrate safe time caps."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import yaml

from surface.runtime.artifacts import write_json_atomic, write_text_atomic


def _load(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def _solver_ok(diagnostics: dict[str, Any]) -> bool:
    slots = diagnostics.get("slots", []) if isinstance(diagnostics, dict) else []
    return bool(slots) and all(
        bool(slot.get("solution_success", slot.get("local_success")))
        and abs(float(slot.get("epigraph_violation", math.inf))) <= 1e-6
        and abs(float(slot.get("ray_activity_spread", math.inf))) <= 1e-4
        for slot in slots
    )


def _certificate_ok(certificate: dict[str, Any], objectives: int) -> bool:
    if objectives == 4:
        return (
            float(certificate.get("minimum_orientation_ratio", -math.inf)) >= 0.01
            and abs(float(certificate.get("maximum_face_drift", math.inf))) <= 1e-9
            and abs(float(certificate.get("independent_mass_residual_high", math.inf))) <= 0.25
            and abs(float(certificate.get("mass_refinement_disagreement", math.inf))) <= 0.15
            and float(certificate.get("maximum_cell_condition", math.inf)) <= 30.0
            and abs(float(certificate.get("heldout_divergence_error", math.inf))) <= 0.75
        )
    return (
        float(certificate.get("min_orientation_ratio", -math.inf)) > 0.0
        and abs(float(certificate.get("face_drift", math.inf))) <= 1e-10
        and abs(float(certificate.get("mass_defect", math.inf))) <= 0.1
        and float(certificate.get("max_cell_condition", math.inf)) <= 25.0
    )


def convergence_index(
    values: list[float], admissible: list[bool], *, tolerance: float = 0.02, window: int = 3,
) -> int | None:
    """First persistent plateau using a trailing window and one-step lookback."""
    if len(values) != len(admissible) or window < 2:
        raise ValueError("invalid convergence trajectory")
    stable = [False] * len(values)
    for index in range(window, len(values)):
        recent = values[index - window + 1 : index + 1]
        scale = max(min(abs(value) for value in recent), 1e-15)
        variation = (max(recent) - min(recent)) / scale
        previous = values[index - window]
        improvement = max(0.0, (previous - values[index]) / max(abs(previous), 1e-15))
        stable[index] = (
            all(admissible[index - window + 1 : index + 1])
            and variation <= tolerance
            and improvement <= tolerance
        )
    for index in range(window, len(values)):
        if stable[index] and all(stable[index:]):
            return index
    return None


def _run_row(run: dict[str, Any], alpha: float) -> dict[str, Any]:
    run_dir = Path(run["run_dir"])
    metrics = _load(run_dir / "metrics.json")
    metadata = _load(run_dir / "method_metadata.json")
    checkpoints = metrics.get("convergence_checkpoints", [])
    raw_checkpoints = metadata.get("convergence_checkpoints", [])
    if len(checkpoints) != len(raw_checkpoints) or not checkpoints:
        raise RuntimeError(f"missing or inconsistent convergence checkpoints: {run_dir}")
    round_diagnostics = metadata.get("round_solver_diagnostics", [])
    terminal_diagnostics = metadata.get("terminal_solver_diagnostics", {})
    certificates = metadata.get("transport_certificates", [])
    admissible = []
    for index, checkpoint in enumerate(checkpoints):
        diagnostic = (
            round_diagnostics[index]
            if index < len(round_diagnostics)
            else terminal_diagnostics
        )
        finite = all(np.isfinite(float(checkpoint[name])) for name in (
            "igd", "hypervolume", "fill_distance", "spacing", "cumulative_wall_time_seconds",
        ))
        certificate_ok = True
        round_number = int(checkpoint["round"])
        if int(run["objectives"]) in {3, 4} and round_number > 0:
            certificate_ok = (
                round_number <= len(certificates)
                and _certificate_ok(certificates[round_number - 1], int(run["objectives"]))
            )
        admissible.append(bool(finite and _solver_ok(diagnostic) and certificate_ok))
    values = [float(checkpoint["igd"]) for checkpoint in checkpoints]
    index = convergence_index(values, admissible)
    return {
        "benchmark": run["benchmark"],
        "objectives": int(run["objectives"]),
        "seed": int(run["seed"]),
        "alpha": alpha,
        "run_dir": str(run_dir),
        "checkpoints": len(checkpoints),
        "all_checkpoints_admissible": all(admissible),
        "terminal_igd": values[-1],
        "terminal_fill_distance": float(checkpoints[-1]["fill_distance"]),
        "terminal_hypervolume": float(checkpoints[-1]["hypervolume"]),
        "converged": index is not None,
        "convergence_round": None if index is None else int(checkpoints[index]["round"]),
        "convergence_time_seconds": (
            None if index is None else float(checkpoints[index]["cumulative_wall_time_seconds"])
        ),
        "terminal_time_seconds": float(checkpoints[-1]["cumulative_wall_time_seconds"]),
    }


def analyze(suites: list[Path], output: Path) -> Path:
    rows = []
    for suite in suites:
        config = yaml.safe_load((suite / "config.resolved.yaml").read_text())
        alpha = float(config["shared_scalarized"]["alpha"])
        for run in _load(suite / "matrix_status.json"):
            if run["status"] != config["cell_status"] or run["method"] != "surface":
                continue
            rows.append(_run_row(run, alpha))
    grouped: dict[tuple[int, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["objectives"], row["alpha"])].append(row)
    aggregates = []
    for (objectives, alpha), group in sorted(grouped.items()):
        times = [float(row["convergence_time_seconds"]) for row in group if row["converged"]]
        complete = len(times) == len(group)
        maximum = max(times) if times else None
        aggregates.append({
            "objectives": objectives,
            "alpha": alpha,
            "runs": len(group),
            "converged_runs": len(times),
            "all_runs_converged": complete,
            "maximum_convergence_time_seconds": maximum,
            "safe_time_limit_seconds": None if not complete else 1.5 * maximum,
            "mean_terminal_igd": mean(float(row["terminal_igd"]) for row in group),
            "all_checkpoints_admissible": all(row["all_checkpoints_admissible"] for row in group),
        })
    output.mkdir(parents=True, exist_ok=False)
    write_json_atomic(output / "summary.json", {
        "status": "development_convergence_analysis_not_reportable",
        "plateau_rule": {
            "metric": "igd", "relative_tolerance": 0.02, "window": 3,
            "persistence": "all subsequent trailing windows must remain stable",
        },
        "source_suites": [str(path) for path in suites],
        "runs": rows,
        "aggregates": aggregates,
    })
    columns = tuple(rows[0]) if rows else ()
    if columns:
        from io import StringIO
        buffer = StringIO()
        writer = csv.DictWriter(buffer, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
        write_text_atomic(output / "runs.csv", buffer.getvalue())
    lines = [
        "# SURFACE convergence calibration", "",
        "Development-only checkpoint analysis; not held-out evidence.", "",
        "| M | alpha | converged | all admissible | max convergence (s) | safe cap (s) | mean terminal IGD |",
        "| ---: | ---: | ---: | :---: | ---: | ---: | ---: |",
    ]
    for row in aggregates:
        maximum = "—" if row["maximum_convergence_time_seconds"] is None else f"{row['maximum_convergence_time_seconds']:.3f}"
        safe = "—" if row["safe_time_limit_seconds"] is None else f"{row['safe_time_limit_seconds']:.3f}"
        lines.append(
            f"| {row['objectives']} | {row['alpha']:.1f} | {row['converged_runs']}/{row['runs']} | "
            f"{row['all_checkpoints_admissible']} | {maximum} | {safe} | {row['mean_terminal_igd']:.6g} |"
        )
    write_text_atomic(output / "REPORT.md", "\n".join(lines) + "\n")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", action="append", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path("results/convergence_calibration/_analysis") / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-surface-convergence"
    )
    print(analyze([path.resolve() for path in args.suite], output.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
