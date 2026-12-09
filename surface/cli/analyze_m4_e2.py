"""Analyze the conditional DTLZ2 M=4 E.2 resolution/iteration sweep."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from io import StringIO
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from surface.evaluation.reconstruction_metrics import reconstruction_component_metrics_m4
from surface.runtime.artifacts import write_json_atomic, write_text_atomic
from surface.transport.bernstein_moser_m4 import simplex_points
from surface.transport.density_m4 import DampedCacheDensityM4, PiecewiseLinearDensityM4


def _json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def _exact_density(points: np.ndarray, *, delta: float, normalizer: float) -> np.ndarray:
    barycentric = np.column_stack((1.0 - points.sum(axis=1), points))
    weights = delta + (1.0 - 4.0 * delta) * barycentric
    values = weights / np.linalg.norm(weights, axis=1, keepdims=True)
    coordinate = (1.0 - 4.0 * delta) * np.array((
        (-1.0, -1.0, -1.0), (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
    ))
    derivative = (
        np.eye(4)[None] - values[:, :, None] * values[:, None, :]
    ) / np.linalg.norm(weights, axis=1)[:, None, None]
    jacobian = np.einsum("nom,mi->noi", derivative, coordinate)
    gram = np.einsum("noi,noj->nij", jacobian, jacobian)
    return np.sqrt(np.maximum(np.linalg.det(gram), 0.0)) / 2.0 / normalizer


def _density_trajectory(run_dir: Path, config: dict, normalizer: float) -> list[float]:
    state_path = run_dir / "terminal_transport_state.npz"
    if not state_path.is_file():
        return []
    with np.load(state_path) as state:
        level = int(state["cache_level"])
        values = np.asarray(state["cache_values"], dtype=float)
        alpha = float(state["alpha"])
    probes = simplex_points(
        int(config["evaluation"]["reconstruction_component_samples"]),
        seed=int(config["evaluation"]["reconstruction_component_seed"]) + 2,
    )
    exact = _exact_density(
        probes, delta=float(config["shared_scalarized"]["delta"]),
        normalizer=normalizer,
    )
    caches, errors = [], []
    for raw in values:
        caches.append(PiecewiseLinearDensityM4.from_area_samples(level, raw))
        errors.append(float(np.max(np.abs(
            DampedCacheDensityM4(tuple(caches), alpha)(probes) - exact
        ))))
    return errors


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row if not isinstance(row[key], (list, dict))})
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(path, stream.getvalue())


def analyze(sweep: Path, output: Path) -> Path:
    index = _json(sweep / "index.json")
    rows, trajectories = [], []
    for entry in index["suites"]:
        suite = Path(entry["suite"])
        config = yaml.safe_load((suite / "config.resolved.yaml").read_text())
        components = reconstruction_component_metrics_m4(config)
        for source in _json(suite / "matrix_status.json"):
            run_dir = Path(source["run_dir"])
            metrics = _json(run_dir / "metrics.json")
            metadata = _json(run_dir / "method_metadata.json")
            pointset = metrics["pf_area_pointset"]["high"]
            native = metrics.get("native_pf_area", {})
            row = {
                "partition_level": int(entry["partition_level"]),
                "free_probes": int(entry["free_probes"]),
                "returned_points": int(entry["returned_points"]),
                "method": source["method"],
                "run_dir": str(run_dir.resolve()),
                "pf_mass_r_inf": float(pointset["mass_max_relative_deviation"]),
                "pf_area_igd": float(pointset["area_weighted_igd"]),
                "pf_area_fill_distance": float(pointset["pf_area_fill_distance"]),
                "native_r_pf": float(native["residual"]) if native.get("status") == "independently_evaluated" else None,
                "wall_time_seconds": float(metrics["wall_time_seconds"]),
                "scalarized_solves": int(metrics["work"]["scalarized_solves"]),
                "maximum_decision_error": 0.0,
            }
            if source["method"] == "surface":
                terminal = metadata["transport_certificates"][-1]
                diagnostics = [
                    slot for group in metadata["round_solver_diagnostics"]
                    for slot in group["slots"]
                ] + metadata["terminal_solver_diagnostics"]["slots"]
                if not diagnostics or not all(slot.get("analytic_global_solution") for slot in diagnostics):
                    raise RuntimeError(f"M=4 E.2 lost exact-inner contract: {run_dir}")
                row.update(
                    chart_c0_sup_error=components["chart_c0_sup_error"],
                    chart_c1_error=components["chart_c1_error"],
                    reconstructed_density_c0_sup_error=components["reconstructed_density_c0_sup_error"],
                    minimum_orientation_ratio=float(terminal["minimum_orientation_ratio"]),
                    maximum_face_drift=float(terminal["maximum_face_drift"]),
                    maximum_mass_defect=float(terminal["independent_mass_residual_high"]),
                    mass_refinement_disagreement=float(terminal["mass_refinement_disagreement"]),
                    maximum_cell_condition=float(terminal["maximum_cell_condition"]),
                    heldout_divergence_error=float(terminal["heldout_divergence_error"]),
                )
                row["admitted"] = bool(
                    row["minimum_orientation_ratio"] >= 0.01
                    and row["maximum_face_drift"] <= 1e-9
                    and row["maximum_mass_defect"] <= 0.25
                    and row["mass_refinement_disagreement"] <= 0.15
                    and row["maximum_cell_condition"] <= 30.0
                    and row["heldout_divergence_error"] <= 0.75
                )
                density_errors = _density_trajectory(
                    run_dir, config, components["analytic_density_normalizer"],
                )
            else:
                row["admitted"], density_errors = True, []
            rows.append(row)
            checkpoints = metrics.get("convergence_checkpoints", [])
            trajectories.append({
                "partition_level": int(entry["partition_level"]),
                "method": source["method"],
                "rounds": [int(item["round"]) for item in checkpoints],
                "pf_mass_r_inf": [float(item["pf_area_pointset"]["high"]["mass_max_relative_deviation"]) for item in checkpoints],
                "pf_area_igd": [float(item["pf_area_pointset"]["high"]["area_weighted_igd"]) for item in checkpoints],
                "density_c0_error_after_update": density_errors,
                "maximum_decision_error": [0.0] * len(checkpoints),
            })
    rows.sort(key=lambda row: (row["partition_level"], row["method"]))
    surface = [row for row in rows if row["method"] == "surface"]
    status = "approved" if len(rows) == 10 and all(row["admitted"] for row in rows) else "blocked"
    payload = {
        "schema_version": "dtlz2-m4-e2-analysis-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "source_sweep": str(sweep.resolve()),
        "rows": rows,
        "trajectories": trajectories,
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json_atomic(output / "summary.json", payload)
    _csv(output / "resolution.csv", rows)

    figure, axes = plt.subplots(2, 2, figsize=(10, 7.3), constrained_layout=True)
    for method, marker in (("uniform", "s"), ("surface", "o")):
        group = [row for row in rows if row["method"] == method]
        axes[0, 0].loglog([r["free_probes"] for r in group], [r["pf_mass_r_inf"] for r in group], marker + "-", label=method)
        axes[0, 1].loglog([r["free_probes"] for r in group], [r["pf_area_igd"] for r in group], marker + "-", label=method)
    axes[0, 0].set(xlabel="free probes", ylabel=r"PF-area mass $R_\infty$")
    axes[0, 1].set(xlabel="free probes", ylabel="PF-area IGD")
    axes[0, 0].legend()
    axes[1, 0].loglog([r["free_probes"] for r in surface], [r["chart_c1_error"] for r in surface], "o-", label="chart C1")
    axes[1, 0].loglog([r["free_probes"] for r in surface], [r["reconstructed_density_c0_sup_error"] for r in surface], "s-", label="density C0")
    axes[1, 0].set(xlabel="free probes", ylabel="initial reconstruction error")
    axes[1, 0].legend()
    axes[1, 1].plot([r["free_probes"] for r in surface], [r["maximum_mass_defect"] for r in surface], "o-", label="mass")
    axes[1, 1].plot([r["free_probes"] for r in surface], [r["minimum_orientation_ratio"] for r in surface], "s-", label="orientation")
    axes[1, 1].set(xlabel="free probes", ylabel="transport certificate")
    axes[1, 1].legend()
    for axis in axes.ravel():
        axis.grid(True, which="both", alpha=0.25)
    figure.savefig(output / "resolution_components.png", dpi=180)
    plt.close(figure)

    selected = {surface[0]["partition_level"], surface[len(surface) // 2]["partition_level"], surface[-1]["partition_level"]}
    figure, axes = plt.subplots(1, 3, figsize=(14, 3.8), constrained_layout=True)
    for item in trajectories:
        if item["method"] != "surface" or item["partition_level"] not in selected:
            continue
        label = f"p={item['partition_level']}"
        axes[0].semilogy(item["rounds"], np.maximum(item["pf_mass_r_inf"], 1e-16), "o-", label=label)
        axes[1].semilogy(item["rounds"], np.maximum(item["pf_area_igd"], 1e-16), "o-", label=label)
        density_rounds = np.arange(1, len(item["density_c0_error_after_update"]) + 1)
        axes[2].semilogy(density_rounds, np.maximum(item["density_c0_error_after_update"], 1e-16), "o-", label=f"density {label}")
        axes[2].plot(item["rounds"], np.full(len(item["rounds"]), 1e-16), "--", label=f"decision {label}")
    axes[0].set(xlabel="outer round", ylabel=r"PF-area mass $R_\infty$")
    axes[1].set(xlabel="outer round", ylabel="PF-area IGD")
    axes[2].set(xlabel="outer round", ylabel="density / decision error")
    for axis in axes:
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(fontsize=7)
    figure.savefig(output / "iteration_trajectories.png", dpi=180)
    plt.close(figure)

    lines = [
        "# Conditional DTLZ2 M=4 E.2 extension", "",
        f"Source: {sweep.resolve()}", "",
        f"Decision: **{status}**. Exact analytic full-ray inner solves give zero decision error.", "",
        "| p | free N | returned | method | R_inf | IGD_A | fill | native R_PF | chart C1 | density C0 | mass | orientation | condition | admitted |",
        "| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for row in rows:
        show = lambda key: "—" if row.get(key) is None else f"{row[key]:.6g}"
        lines.append(
            f"| {row['partition_level']} | {row['free_probes']} | {row['returned_points']} | {row['method']} | "
            f"{row['pf_mass_r_inf']:.6g} | {row['pf_area_igd']:.6g} | {row['pf_area_fill_distance']:.6g} | "
            f"{show('native_r_pf')} | {show('chart_c1_error')} | {show('reconstructed_density_c0_sup_error')} | "
            f"{show('maximum_mass_defect')} | {show('minimum_orientation_ratio')} | "
            f"{show('maximum_cell_condition')} | {row['admitted']} |"
        )
    lines += ["", "Density trajectories are reconstructed from every saved normalized cache prefix. Decision error is zero only because every solver slot verifies the analytic global DTLZ2 full-ray solution."]
    write_text_atomic(output / "REPORT.md", "\n".join(lines) + "\n")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    sweep = args.sweep.resolve()
    output = args.output.resolve() if args.output is not None else sweep.parents[1] / "_analysis" / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-dtlz2-m4-e2"
    )
    print(analyze(sweep, output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
