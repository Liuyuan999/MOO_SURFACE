"""Build source-indexed validation, E.1, and E.2 controlled M=3 reports."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from io import StringIO
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml

from surface.benchmarks.controlled.m3 import make_m3_chart
from surface.evaluation.reconstruction_metrics import reconstruction_component_metrics_m3
from surface.runtime.artifacts import write_json_atomic, write_text_atomic


def _json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def _yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected mapping in {path}")
    return value


def _finest(row: dict[str, Any]) -> float:
    values = row["independent_curved_cell_residuals"]
    return float(values[max(values, key=lambda level: int(level))])


def _coarsest(row: dict[str, Any]) -> float:
    values = row["independent_curved_cell_residuals"]
    return float(values[min(values, key=lambda level: int(level))])


def _optional(row: dict[str, Any], field: str) -> float | None:
    value = row.get(field)
    return None if value is None else float(value)


def _finite_values(row: dict[str, Any]) -> bool:
    for value in row.values():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not math.isfinite(float(value)):
                return False
    return True


def _admission(row: dict[str, Any]) -> dict[str, bool]:
    return {
        "finite": _finite_values(row),
        "positive_orientation": float(row["minimum_orientation_ratio"]) > 0.0,
        "bounded_condition": float(row["maximum_cell_condition"]) <= 25.0,
        "face_preserved": row.get("maximum_face_drift") is None
        or abs(float(row["maximum_face_drift"])) <= 1e-10,
        "mass_compatible": row.get("maximum_mass_defect") is None
        or abs(float(row["maximum_mass_defect"])) <= 0.1,
        "refinement_stable": float(row["curved_cell_refinement_disagreement"]) <= 0.01,
    }


def _csv(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...]) -> None:
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(path, stream.getvalue())


def _validation(source: Path, output: Path) -> dict[str, Any]:
    raw = _json(source / "summary.json")
    rows = []
    for item in raw:
        row = {
            "method": str(item["method"]),
            "returned_count": int(item["terminal_solves"]) + 3,
            "r_pf_low": _coarsest(item),
            "r_pf_high": _finest(item),
            "refinement_disagreement": float(item["curved_cell_refinement_disagreement"]),
            "density_sup_error": _optional(item, "terminal_density_sup_error_on_evaluation_grid"),
            "decision_error": float(item["terminal_max_decision_error"]),
            "mass_defect": _optional(item, "maximum_mass_defect"),
            "minimum_orientation_ratio": float(item["minimum_orientation_ratio"]),
            "maximum_cell_condition": float(item["maximum_cell_condition"]),
            "maximum_face_drift": _optional(item, "maximum_face_drift"),
            "scalarized_solves": int(item["scalarized_solves"]),
            "gradient_steps": int(item["gradient_steps"]),
            "run_dir": str(Path(item["run_dir"]).resolve()),
        }
        checks = _admission({
            **item,
            "curved_cell_refinement_disagreement": row["refinement_disagreement"],
        })
        row["checks"] = checks
        row["admitted"] = all(checks.values())
        rows.append(row)

    output.mkdir(parents=True)
    decision = "approved" if len(rows) == 4 and all(row["admitted"] for row in rows) else "blocked"
    payload = {
        "status": decision,
        "source_suite": str(source.resolve()),
        "interpretation": {
            "uniform": "matched fixed-preference control",
            "surface": "proposed reconstruction plus finite transport",
            "oracle_j": "analytic-density finite-transport diagnostic only",
            "oracle_transport": "independent exact-density transport diagnostic only",
        },
        "rows": rows,
    }
    write_json_atomic(output / "summary.json", payload)
    _csv(output / "validation.csv", rows, (
        "method", "returned_count", "r_pf_low", "r_pf_high",
        "refinement_disagreement", "density_sup_error", "decision_error",
        "mass_defect", "minimum_orientation_ratio", "maximum_cell_condition",
        "maximum_face_drift", "scalarized_solves", "gradient_steps", "admitted", "run_dir",
    ))

    surface = next(item for item in raw if item["method"] == "surface")
    trajectory = np.asarray(surface["independent_curved_cell_residual_trajectory"], dtype=float)
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    ax.semilogy(np.arange(1, len(trajectory) + 1), trajectory, "o-", label="SURFACE")
    final_round = len(trajectory)
    for item, marker in ((item, marker) for item, marker in zip(raw, ("s", "o", "^", "D")) if item["method"] != "surface"):
        ax.scatter([final_round], [_finest(item)], marker=marker, s=50, label=f"{item['method']} (one-shot)")
    ax.set(xlabel="SURFACE outer update", ylabel=r"independent $R_{PF}$",
           title="DTLZ2 M=3 validation")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "validation_trajectory.png", dpi=200)
    plt.close(fig)

    lines = [
        "# DTLZ2 M=3 controlled validation", "",
        f"Source: `{source.resolve()}`", "",
        f"Decision: **{decision}**. Oracle-J and oracle transport are analytic diagnostics, not general baselines.", "",
        "| method | count | R_PF low | R_PF high | refinement | density error | decision error | mass defect | min orientation | max condition | face drift | solves | admitted |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for row in rows:
        show = lambda value: "—" if value is None else f"{value:.6g}"
        lines.append(
            f"| {row['method']} | {row['returned_count']} | {row['r_pf_low']:.6g} | {row['r_pf_high']:.6g} | "
            f"{row['refinement_disagreement']:.3g} | {show(row['density_sup_error'])} | {row['decision_error']:.3g} | "
            f"{show(row['mass_defect'])} | {row['minimum_orientation_ratio']:.6g} | "
            f"{row['maximum_cell_condition']:.6g} | {show(row['maximum_face_drift'])} | "
            f"{row['scalarized_solves']} | {row['admitted']} |"
        )
    lines += ["", "The figure shows the complete SURFACE trajectory; the other methods are one-shot controls and appear only at the terminal x-position."]
    write_text_atomic(output / "REPORT.md", "\n".join(lines) + "\n")
    return payload


def _radial(source: Path, registered_path: Path, output: Path) -> dict[str, Any]:
    raw = _json(source / "summary.json")
    registered = _json(registered_path)
    output.mkdir(parents=True)
    diagnostic_rows = []
    for item in raw:
        row = {
            "kappa": float(item["kappa"]),
            "method": str(item["method"]),
            "measured_area_distortion": float(item["measured_area_distortion_on_grid"]),
            "r_pf_high": _finest(item),
            "refinement_disagreement": float(item["curved_cell_refinement_disagreement"]),
            "mass_defect": _optional(item, "maximum_mass_defect"),
            "minimum_orientation_ratio": float(item["minimum_orientation_ratio"]),
            "maximum_cell_condition": float(item["maximum_cell_condition"]),
            "maximum_face_drift": _optional(item, "maximum_face_drift"),
            "heldout_divergence_error": _optional(item, "heldout_divergence_error"),
            "analytic_density_normalization_disagreement": _optional(
                item, "analytic_density_normalization_disagreement"
            ),
            "scalarized_solves": int(item["scalarized_solves"]),
            "run_dir": str(Path(item["run_dir"]).resolve()),
        }
        row["admission_checks"] = _admission(item)
        diagnostic_rows.append(row)
    payload = {
        "status": "registered_manuscript_curve_plus_fresh_development_diagnostics",
        "registered_source": str(registered_path.resolve()),
        "fresh_source": str(source.resolve()),
        "registered": registered,
        "fresh_diagnostic_rows": diagnostic_rows,
    }
    write_json_atomic(output / "summary.json", payload)
    _csv(output / "fresh_diagnostics.csv", diagnostic_rows, (
        "kappa", "method", "measured_area_distortion", "r_pf_high",
        "refinement_disagreement", "mass_defect", "minimum_orientation_ratio",
        "maximum_cell_condition", "maximum_face_drift", "heldout_divergence_error",
        "analytic_density_normalization_disagreement", "scalarized_solves", "run_dir",
    ))

    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    distortion = np.asarray(registered["measured_area_distortion"], dtype=float)
    for method, marker in (("uniform", "s"), ("surface", "o"), ("oracle_j", "^")):
        ax.loglog(distortion, np.maximum(registered["r_pf"][method], 1e-12), marker + "-", label=method)
    ax.set(xlabel=r"measured $\max J_\kappa/\min J_\kappa$", ylabel=r"$R_{PF}$",
           title="Registered M=3 radial-distortion control")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "registered_distortion_curve.png", dpi=200)
    plt.close(fig)

    surface_raw = sorted(
        (item for item in raw if item["method"] == "surface"),
        key=lambda item: float(item["kappa"]),
    )
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(6.2, 4.1))
    for index, item in enumerate(surface_raw):
        trajectory = np.asarray(
            item["independent_curved_cell_residual_trajectory"], dtype=float
        )
        ax.semilogy(
            np.arange(1, len(trajectory) + 1),
            np.maximum(trajectory, 1e-15),
            "o-",
            color=cmap(index / max(len(surface_raw) - 1, 1)),
            label=fr"$\kappa={float(item['kappa']):g}$",
        )
    ax.set(
        xlabel="SURFACE outer update",
        ylabel=r"independent $R_{PF}$",
        title="Fresh M=3 radial SURFACE trajectories",
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(ncol=3, fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "fresh_surface_trajectories.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.0), constrained_layout=True)
    panels = (
        ("refinement_disagreement", "certificate refinement disagreement", True),
        ("mass_defect", "maximum mass defect", True),
        ("minimum_orientation_ratio", "minimum orientation ratio", False),
        ("maximum_cell_condition", "maximum cell condition", False),
        ("maximum_face_drift", "maximum face drift", True),
        ("heldout_divergence_error", "held-out divergence error", True),
    )
    for axis, (field, label, log_scale) in zip(axes.ravel(), panels):
        for method, marker in (("uniform", "s"), ("surface", "o"), ("oracle_j", "^")):
            group = sorted(
                (
                    row for row in diagnostic_rows
                    if row["method"] == method and row.get(field) is not None
                ),
                key=lambda row: row["kappa"],
            )
            if not group:
                continue
            values = np.asarray([row[field] for row in group], dtype=float)
            if log_scale:
                values = np.maximum(np.abs(values), 1e-16)
                axis.semilogy([row["kappa"] for row in group], values, marker + "-", label=method)
            else:
                axis.plot([row["kappa"] for row in group], values, marker + "-", label=method)
        axis.set(xlabel=r"radial distortion $\kappa$", ylabel=label)
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(fontsize=7)
    fig.suptitle("Fresh E.1 transport certificates versus radial distortion")
    fig.savefig(output / "fresh_certificate_refinement_vs_kappa.png", dpi=200)
    plt.close(fig)

    lines = [
        "# E.1 M=3 radial-distortion report", "",
        f"Registered manuscript source: `{registered_path.resolve()}`", "",
        f"Fresh deterministic diagnostic source: `{source.resolve()}`", "",
        "The registered v4 values remain authoritative for the existing manuscript figure. The fresh run is retained separately as a development diagnostic. Oracle-J is an analytic-density control available for this manufactured chart, not a general benchmark baseline.", "",
        "Fresh analysis figures include all SURFACE outer trajectories and the requested certificate/refinement panels versus kappa. These panels do not replace or censor any registered curve value.", "",
        "| kappa | measured distortion | Uniform R_PF | SURFACE R_PF | Oracle-J R_PF |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for index, kappa in enumerate(registered["kappa"]):
        lines.append(
            f"| {kappa:g} | {distortion[index]:.6g} | {registered['r_pf']['uniform'][index]:.6g} | "
            f"{registered['r_pf']['surface'][index]:.6g} | {registered['r_pf']['oracle_j'][index]:.6g} |"
        )
    write_text_atomic(output / "REPORT.md", "\n".join(lines) + "\n")
    return payload


def _resolution(source: Path, output: Path) -> dict[str, Any]:
    raw = _json(source / "summary.json")
    rows = []
    for item in raw:
        row = {
            "mesh_level": int(item["mesh_level"]),
            "free_probes": int(item["terminal_solves"]),
            "method": str(item["method"]),
            "r_pf_high": _finest(item),
            "r_pf_low": _coarsest(item),
            "refinement_disagreement": float(item["curved_cell_refinement_disagreement"]),
            "density_sup_error": _optional(item, "terminal_density_sup_error_on_evaluation_grid"),
            "decision_error": float(item["terminal_max_decision_error"]),
            "mass_defect": _optional(item, "maximum_mass_defect"),
            "minimum_orientation_ratio": float(item["minimum_orientation_ratio"]),
            "maximum_cell_condition": float(item["maximum_cell_condition"]),
            "maximum_face_drift": _optional(item, "maximum_face_drift"),
            "scalarized_solves": int(item["scalarized_solves"]),
            "run_dir": str(Path(item["run_dir"]).resolve()),
        }
        if item["method"] == "surface":
            config = _yaml(Path(item["run_dir"]) / "config.resolved.yaml")
            chart = make_m3_chart(str(config["benchmark"]), float(config.get("kappa", 0.0)))
            row.update(reconstruction_component_metrics_m3(chart, config))
        row["admission_checks"] = _admission(item)
        row["admitted"] = all(row["admission_checks"].values())
        rows.append(row)
    rows.sort(key=lambda row: (row["mesh_level"], row["method"]))
    surface_rows = [row for row in rows if row["method"] == "surface"]
    probes = np.asarray([row["free_probes"] for row in surface_rows], dtype=float)
    residuals = np.asarray([row["r_pf_high"] for row in surface_rows], dtype=float)
    observed_order = float(-np.polyfit(np.log(probes), np.log(residuals), 1)[0])
    payload = {
        "status": "approved" if len(rows) == 10 and all(row["admitted"] for row in rows) else "blocked",
        "source_suite": str(source.resolve()),
        "observed_surface_r_pf_order_in_free_probes": observed_order,
        "rows": rows,
    }
    output.mkdir(parents=True)
    write_json_atomic(output / "summary.json", payload)
    fields = (
        "mesh_level", "free_probes", "method", "r_pf_low", "r_pf_high",
        "refinement_disagreement", "density_sup_error", "decision_error",
        "chart_c0_sup_error", "chart_c1_jacobian_sup_error_frobenius", "chart_c1_error",
        "reconstructed_density_c0_sup_error", "mass_defect", "minimum_orientation_ratio",
        "maximum_cell_condition", "maximum_face_drift", "scalarized_solves", "admitted", "run_dir",
    )
    _csv(output / "resolution.csv", rows, fields)

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.8))
    for method, marker in (("uniform", "s"), ("surface", "o")):
        group = [row for row in rows if row["method"] == method]
        axes[0, 0].loglog([r["free_probes"] for r in group], [r["r_pf_high"] for r in group], marker + "-", label=method)
    axes[0, 0].set(xlabel="free probes", ylabel=r"terminal $R_{PF}$")
    axes[0, 0].legend()
    axes[0, 1].loglog(probes, [r["density_sup_error"] for r in surface_rows], "s-", label="terminal density C0")
    axes[0, 1].loglog(probes, [r["reconstructed_density_c0_sup_error"] for r in surface_rows], "o-", label="initial reconstruction density C0")
    axes[0, 1].set(xlabel="free probes", ylabel="density error")
    axes[0, 1].legend()
    axes[1, 0].loglog(probes, [r["chart_c1_error"] for r in surface_rows], "o-", label="chart C1")
    axes[1, 0].loglog(probes, [r["chart_c0_sup_error"] for r in surface_rows], "s-", label="chart C0")
    axes[1, 0].set(xlabel="free probes", ylabel="reconstruction error")
    axes[1, 0].legend()
    axes[1, 1].plot(probes, [r["minimum_orientation_ratio"] for r in surface_rows], "o-", label="min orientation")
    axes[1, 1].plot(probes, [r["maximum_cell_condition"] for r in surface_rows], "s-", label="max condition")
    axes[1, 1].set(xlabel="free probes", ylabel="certificate")
    axes[1, 1].legend()
    for ax in axes.ravel():
        ax.grid(True, which="both", alpha=0.3)
    fig.suptitle("DTLZ2 M=3 resolution and component diagnostics")
    fig.tight_layout()
    fig.savefig(output / "resolution_components.png", dpi=200)
    plt.close(fig)

    selected = [surface_rows[0], surface_rows[len(surface_rows) // 2], surface_rows[-1]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for row in selected:
        trace = np.load(Path(row["run_dir"]) / "trace.npz")
        density = np.asarray(trace["density_sup_errors_on_evaluation_grid"], dtype=float)
        density_rounds = np.arange(1, len(density) + 1)
        source_item = next(item for item in raw if item["method"] == "surface" and int(item["mesh_level"]) == row["mesh_level"])
        axes[0].semilogy(np.arange(1, len(source_item["independent_curved_cell_residual_trajectory"]) + 1), source_item["independent_curved_cell_residual_trajectory"], label=f"N={row['free_probes']}")
        axes[1].semilogy(density_rounds, density, label=f"density, N={row['free_probes']}")
        decision = np.asarray(trace["decision_errors"], dtype=float)
        decision_rounds = np.arange(len(decision))
        axes[1].plot(decision_rounds, np.maximum(decision, 1e-16), "--", label=f"decision, N={row['free_probes']}")
    axes[0].set(xlabel="outer update", ylabel=r"independent $R_{PF}$")
    axes[1].set(xlabel="outer update", ylabel="observable error")
    for ax in axes:
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "iteration_trajectories.png", dpi=200)
    plt.close(fig)

    lines = [
        "# E.2 DTLZ2 M=3 resolution and iteration report", "",
        f"Source: `{source.resolve()}`", "",
        f"Decision: **{payload['status']}**. Fitted SURFACE decay order in free probes: **{observed_order:.4f}**.", "",
        "Chart C1 and initial density C0 values were computed offline from each immutable child config using the analytic chart and the production reconstruction; no experiment was rerun.", "",
        "| p | N | method | R_PF high | refinement | terminal density | decision | chart C1 | initial density C0 | mass | orientation | condition | admitted |",
        "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for row in rows:
        show = lambda value: "—" if value is None else f"{value:.6g}"
        lines.append(
            f"| {row['mesh_level']} | {row['free_probes']} | {row['method']} | {row['r_pf_high']:.6g} | "
            f"{row['refinement_disagreement']:.3g} | {show(row['density_sup_error'])} | {row['decision_error']:.3g} | "
            f"{show(row.get('chart_c1_error'))} | {show(row.get('reconstructed_density_c0_sup_error'))} | "
            f"{show(row['mass_defect'])} | {row['minimum_orientation_ratio']:.6g} | "
            f"{row['maximum_cell_condition']:.6g} | {row['admitted']} |"
        )
    lines += ["", "The theorem's unspecified coupling constant is not fitted; density and decision components remain separate."]
    write_text_atomic(output / "REPORT.md", "\n".join(lines) + "\n")
    return payload


def analyze(validation: Path, radial: Path, resolution: Path, registered: Path, output: Path) -> Path:
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    validation_result = _validation(validation, output / "validation")
    radial_result = _radial(radial, registered, output / "e1_radial")
    resolution_result = _resolution(resolution, output / "e2_resolution")
    write_json_atomic(output / "source_index.json", {
        "validation": validation_result["source_suite"],
        "radial_fresh": radial_result["fresh_source"],
        "radial_registered": radial_result["registered_source"],
        "resolution": resolution_result["source_suite"],
        "validation_status": validation_result["status"],
        "resolution_status": resolution_result["status"],
    })
    write_text_atomic(output / "README.md", "\n".join([
        "# Controlled M=3 analysis bundle", "",
        "- `validation/`: DTLZ2 four-arm analytic validation.",
        "- `e1_radial/`: registered manuscript radial curve plus separately labeled fresh diagnostics.",
        "- `e2_resolution/`: resolution, iteration, reconstruction, and transport diagnostics.",
        "- `source_index.json`: immutable source paths and decisions.", "",
    ]))
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--radial", required=True, type=Path)
    parser.add_argument("--resolution", required=True, type=Path)
    parser.add_argument("--registered-radial", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path("results/controlled/_analysis") / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-m3-controls"
    )
    print(analyze(
        args.validation.resolve(), args.radial.resolve(), args.resolution.resolve(),
        args.registered_radial.resolve(), output.resolve(),
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
