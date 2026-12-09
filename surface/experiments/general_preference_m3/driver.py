"""Four-method controlled general-preference SURFACE experiment for M=3."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from surface.baselines.uniform import fixed_m3_grid
from surface.benchmarks.controlled.m3 import RadialM3
from surface.geometry.reconstruction import LocalWendlandP2
from surface.geometry.simplex import triangular_lattice, trimmed_barycentric_coordinates
from surface.runtime.artifacts import write_json_atomic, write_npz_atomic, write_yaml_atomic
from surface.transport.bernstein_moser import BernsteinMoser
from surface.transport.torch_moser import TorchBernsteinMoser

from .density import bernstein_preference_density, damp_density, piecewise_preference_density
from .metrics import target_cell_masses_m3, target_mass_metrics
from .profile import (
    ConstantProfile,
    FocusedGaussianProfile,
    PreferenceWeightedAnalyticDensityM3,
    analytic_pf_diameter,
)


def _transport(config: dict):
    settings = config["transport"]
    cls = TorchBernsteinMoser if config.get("device", "cuda").startswith("cuda") else BernsteinMoser
    kwargs = dict(
        degree=int(settings["degree"]),
        collocation_points=int(settings["collocation_points"]),
        flow_steps=int(settings["flow_steps"]),
        regularization=float(settings["regularization"]),
        certificate_subdivisions=int(settings["certificate_subdivisions"]),
    )
    if cls is TorchBernsteinMoser:
        kwargs.update(device=config.get("device", "cuda"), batch_size=int(settings.get("batch_size", 65536)))
    return cls(**kwargs)


def _chart_values(chart, uv, delta):
    return chart.objective(trimmed_barycentric_coordinates(uv, delta))


def _make_profile(chart, config):
    mesh = triangular_lattice(int(config["diameter_level"]))
    diameter = analytic_pf_diameter(chart, delta=float(config["delta"]), level=int(config["diameter_level"]))
    center_weight = np.asarray(config["focus_weight"], dtype=float)
    center = chart.objective(center_weight[None, :])[0]
    profile = FocusedGaussianProfile(center=center, sigma=float(config["sigma_fraction"]) * diameter)
    return profile, {"center_weight": center_weight.tolist(), "center_pf": center.tolist(), "pf_diameter": diameter, "sigma": profile.sigma}


def _surface_run(chart, mesh, config, profile, *, approximation: str, target_profile=None) -> dict:
    delta = float(config["delta"])
    rounds = int(config["rounds"])
    alpha = float(config["alpha"])
    target_profile = profile if target_profile is None else target_profile
    transport_config = dict(config)
    if approximation == "bernstein":
        transport_config["device"] = "cpu"
    transport = _transport(transport_config)
    reference = mesh.uv.copy()
    corners, free = mesh.corner_indices, mesh.free_indices
    corner_weights = trimmed_barycentric_coordinates(reference[corners], delta)
    corner_decisions, corner_values = chart.solve(corner_weights, None, None)
    warm = None
    previous = []
    maps, records = [], []
    for round_index in range(rounds):
        weights = trimmed_barycentric_coordinates(reference[free], delta)
        decisions, values = chart.solve(weights, warm, None)
        all_values = np.empty((len(reference), 3))
        all_values[corners] = corner_values
        all_values[free] = values
        reconstruction = LocalWendlandP2(
            reference, all_values, int(config["reconstruction_stencil"]),
            float(config["reconstruction_support_multiple"]),
        )
        if approximation == "piecewise_linear":
            new_density = piecewise_preference_density(
                reconstruction, profile, level=int(config["density_cache_level"]),
                derivative_step=float(config["density_derivative_step"]),
            )
        else:
            new_density = bernstein_preference_density(
                reconstruction, profile, degree=int(config["bernstein_density_degree"]),
                derivative_step=float(config["density_derivative_step"]),
            )
        previous.append(new_density)
        density = damp_density(previous[:-1], new_density, alpha)
        transported, certificate, fitted = transport.transport_with_map(mesh, density)
        transported[corners] = mesh.uv[corners]
        reference = transported
        maps.append(fitted)
        masses = target_cell_masses_m3(
            chart, mesh, fitted, target_profile, delta=delta,
            normalizer=config["target_normalizer"],
            subdivisions=int(config["metric_subdivisions"]),
        )
        records.append({
            "round": round_index + 1,
            **target_mass_metrics(masses),
            "heldout_divergence_error": certificate.heldout_divergence_error,
            "mass_defect": certificate.mass_defect,
            "minimum_orientation_ratio": certificate.min_orientation_ratio,
            "maximum_cell_condition": certificate.max_cell_condition,
            "maximum_face_drift": certificate.face_drift,
        })
        warm = decisions
    terminal_weights = trimmed_barycentric_coordinates(reference[free], delta)
    terminal_decisions, terminal_values = chart.solve(terminal_weights, warm, None)
    final_values = np.empty((len(reference), 3))
    final_values[corners] = corner_values
    final_values[free] = terminal_values
    masses = target_cell_masses_m3(
        chart, mesh, maps[-1], target_profile, delta=delta,
        normalizer=config["target_normalizer"],
        subdivisions=int(config["metric_subdivisions"]),
    )
    return {
        "weights": trimmed_barycentric_coordinates(reference, delta),
        "reference_uv": reference,
        "values": final_values,
        "maps": maps,
        "rounds": records,
        "target_metrics": target_mass_metrics(masses),
        "certificate": records[-1],
    }


def _oracle_run(chart, mesh, config, profile, target_density):
    transport = _transport(config)
    _, certificate, fitted = transport.transport_with_map(mesh, target_density)
    transported = fitted.apply(mesh.uv)
    transported[mesh.corner_indices] = mesh.uv[mesh.corner_indices]
    masses = target_cell_masses_m3(
        chart, mesh, fitted, profile, delta=float(config["delta"]),
        normalizer=config["target_normalizer"],
        subdivisions=int(config["metric_subdivisions"]),
    )
    metrics = target_mass_metrics(masses)
    metrics.update({
        "heldout_divergence_error": certificate.heldout_divergence_error,
        "mass_defect": certificate.mass_defect,
        "minimum_orientation_ratio": certificate.min_orientation_ratio,
        "maximum_cell_condition": certificate.max_cell_condition,
        "maximum_face_drift": certificate.face_drift,
    })
    return {"weights": trimmed_barycentric_coordinates(transported, config["delta"]), "reference_uv": transported, "values": _chart_values(chart, transported, config["delta"]), "maps": [fitted] * int(config["rounds"]), "rounds": [{"round": i + 1, **metrics} for i in range(int(config["rounds"]))], "target_metrics": metrics, "certificate": metrics}


def _uniform_run(chart, mesh, config):
    result = fixed_m3_grid(chart, mesh_level=int(config["mesh_level"]), delta=float(config["delta"]))
    identity = type("Identity", (), {"apply": staticmethod(lambda points: np.asarray(points, dtype=float).copy())})()
    masses = target_cell_masses_m3(chart, mesh, identity, config["profile"], delta=config["delta"], normalizer=config["target_normalizer"], subdivisions=config["metric_subdivisions"])
    return {"weights": result.weights, "reference_uv": mesh.uv, "values": result.objectives, "maps": [identity], "rounds": [], "target_metrics": target_mass_metrics(masses), "certificate": {"heldout_divergence_error": 0.0, "mass_defect": target_mass_metrics(masses)["r_theta"], "minimum_orientation_ratio": 1.0, "maximum_cell_condition": 1.0, "maximum_face_drift": 0.0}}


def _plot_front(output, chart, mesh, config, results, profile):
    dense = triangular_lattice(int(config["plot_level"]))
    uv = dense.uv
    pf = _chart_values(chart, uv, config["delta"])
    colors = profile(pf)
    figure = plt.figure(figsize=(5.5, 4.8))
    axis = figure.add_subplot(111, projection="3d")
    axis.scatter(pf[:, 0], pf[:, 1], pf[:, 2], c=colors, cmap="viridis", s=7, alpha=0.28, linewidths=0)
    styles = {"uniform": ("Uniform weights", "#E69F00", "s"), "surface_uniform": ("SURFACE-uniform", "#0072B2", "*"), "oracle_focused": ("Oracle-focused", "#009E73", "^"), "SURFACE-focus": ("SURFACE-focus", "#D55E00", "o")}
    for method, result in results.items():
        points = result["values"]
        label, color, marker = styles[method]
        axis.scatter(points[:, 0], points[:, 1], points[:, 2], s=28, c=color, marker=marker, label=label, depthshade=False)
    axis.set(xlabel=r"$f_1$", ylabel=r"$f_2$", zlabel=r"$f_3$")
    # Oblique view chosen to separate the four allocations on the radial front.
    axis.set_proj_type("ortho")
    axis.view_init(elev=28, azim=40)
    axis.set_box_aspect((1.0, 1.0, 1.0))
    axis.tick_params(axis="both", which="major", labelsize=11)
    axis.xaxis.label.set_size(14)
    axis.yaxis.label.set_size(14)
    axis.zaxis.label.set_size(14)
    axis.legend(fontsize=10, loc="upper left", markerscale=1.15)
    figure.tight_layout()
    figure.savefig(output / "preference_front.png", dpi=240)
    figure.savefig(output / "preference_front.pdf")
    plt.close(figure)


def run(config: dict, output: Path) -> Path:
    chart = RadialM3(float(config["kappa"]))
    mesh = triangular_lattice(int(config["mesh_level"]))
    profile, profile_metadata = _make_profile(chart, config)
    config = dict(config)
    config["profile"] = profile
    target_density = PreferenceWeightedAnalyticDensityM3(chart, profile, delta=float(config["delta"]), quadrature_order=int(config["analytic_quadrature_order"]))
    config["target_normalizer"] = float(target_density.normalizer)
    results = {
        "uniform": _uniform_run(chart, mesh, config),
        "surface_uniform": _surface_run(chart, mesh, config, ConstantProfile(), approximation="piecewise_linear", target_profile=profile),
        "SURFACE-focus": _surface_run(chart, mesh, config, profile, approximation="bernstein"),
    }
    output.mkdir(parents=True, exist_ok=False)
    write_yaml_atomic(output / "config.resolved.yaml", {k: v for k, v in config.items() if k not in {"profile"}})
    write_json_atomic(output / "profile.json", profile_metadata | {"target_normalizer": target_density.normalizer, "normalization_disagreement": target_density.normalization_disagreement})
    rows = []
    for method, result in results.items():
        rows.append({"method": method, **result["target_metrics"], "certificate": result["certificate"], "rounds": result["rounds"]})
        write_npz_atomic(output / f"{method}.npz", weights=result["weights"], reference_uv=result["reference_uv"], values=result["values"])
    write_json_atomic(output / "results.json", {"schema_version": "general-preference-m3-v1", "profile": profile_metadata, "rows": rows})
    with (output / "results.csv").open("w", newline="") as handle:
        fields = ["method", "r_theta", "cv_theta", "target_mass_total", "target_mass_min", "target_mass_max"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for row in rows: writer.writerow({field: row.get(field) for field in fields})
    lines = ["# General preference M=3 controlled experiment", "", f"Profile: `{profile_metadata}`", "", "| method | R_theta | CV_theta |", "| --- | ---: | ---: |"]
    for row in rows: lines.append(f"| {row['method']} | {row['r_theta']:.6g} | {row['cv_theta']:.6g} |")
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    _plot_front(output, chart, mesh, config, results, profile)
    focused = {name: results[name] for name in  ("SURFACE-focus")}# ("oracle_focused", "SURFACE-focus")}
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    colors = {"oracle_focused": "#009E73", "SURFACE-focus": "#D55E00"}
    for name, result in focused.items():
        values = [item["r_theta"] for item in result["rounds"]]
        ax.plot(np.arange(1, len(values) + 1), values, "o-", color=colors[name],
                linewidth=2.0, markersize=5.5, label=name.replace("_", " "))
    ax.set(xlabel="outer round", ylabel=r"$R_\theta$")
    ax.tick_params(axis="both", labelsize=12)
    ax.xaxis.label.set_size(14); ax.yaxis.label.set_size(14)
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9, frameon=False)
    fig.tight_layout(); fig.savefig(output / "preference_convergence.pdf"); fig.savefig(output / "preference_convergence.png", dpi=220); plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    print(run(config, args.output.resolve()))


if __name__ == "__main__":
    main()
