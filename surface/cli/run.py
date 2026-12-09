"""Terminal entry points for controlled SURFACE experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..algorithms.oracle import run_oracle_j_m3, run_oracle_transport_m3
from ..algorithms.surface_m3 import run_surface_m3
from ..baselines.uniform import fixed_grid, fixed_m3_grid
from ..benchmarks.controlled.m3 import AnalyticAreaDensityM3, make_m3_chart
from ..benchmarks.catalog import BENCHMARKS
from ..evaluation.reconstruction_metrics import reconstruction_component_metrics_m3
from ..controlled import make_chart, pf_cell_residual, run_surface_1d
from ..evaluation.pf_area import evaluate_curved_cells_m3
from ..geometry.mesh import diagnose_triangle_mesh
from ..geometry.simplex import triangular_lattice
from ..io import load_config, make_run_dir, write_metadata
from ..runtime.artifacts import write_json_atomic, write_npz_atomic
from ..transport.bernstein_moser import BernsteinMoser
from ..transport.rosenblatt import TriangleRosenblattReference


def _plot_m2(run_dir: Path) -> None:
    data = np.load(run_dir / "trace.npz")
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.semilogy(data["rounds"], data["residual"], "o-", label="PF residual")
    ax.semilogy(
        data["rounds"], data["coupled_error_proxy_c0_1"], "s-",
        label=r"coupled proxy ($C_0=1$)",
    )
    ax.set(xlabel="outer round", ylabel="error", title="SURFACE controlled trace")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "trace.png", dpi=180)
    plt.close(fig)


def _plot_m3(run_dir: Path) -> None:
    data = np.load(run_dir / "trace.npz")
    rounds = np.arange(1, len(data["divergence_errors"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    axes[0].plot(rounds, data["divergence_errors"], "o-")
    axes[0].set(xlabel="transport update", ylabel="held-out divergence error")
    axes[1].plot(rounds, data["orientations"], "o-", label="minimum orientation")
    axes[1].plot(rounds, data["face_drifts"], "s-", label="face drift")
    axes[1].set(xlabel="transport update", ylabel="certificate value")
    axes[1].legend()
    for axis in axes:
        axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / "trace.png", dpi=180)
    plt.close(fig)




def _flat_simplex_residual_m3(objectives: np.ndarray, triangles: np.ndarray) -> float:
    """Corner-only objective-space triangle-area residual."""
    cells = np.asarray(objectives, dtype=float)[np.asarray(triangles, dtype=int)]
    areas = 0.5 * np.linalg.norm(
        np.cross(cells[:, 1] - cells[:, 0], cells[:, 2] - cells[:, 0]), axis=1,
    )
    mean = float(np.mean(areas))
    if not np.isfinite(mean) or mean <= 0.0:
        raise RuntimeError("flat objective-space cells have nonpositive mean area")
    return float(np.max(np.abs(areas / mean - 1.0)))

def _run_m2(config: dict) -> Path:
    chart = make_chart(config["benchmark"], float(config.get("kappa", 0.0)))
    trace = run_surface_1d(
        chart,
        free_probes=int(config["free_probes"]),
        rounds=int(config["rounds"]),
        alpha=float(config["alpha"]),
        delta=float(config.get("delta", 0.01)),
        inner_steps=config.get("inner_steps"),
        grid_size=int(config.get("grid_size", 4097)),
    )
    run_dir = make_run_dir(config)
    write_metadata(run_dir, config)
    write_npz_atomic(
        run_dir / "trace.npz",
        rounds=trace.rounds,
        residual=trace.residual,
        density_error=trace.density_error,
        decision_error=trace.decision_error,
        coupled_error_proxy_c0_1=trace.coupled_error,
        final_weights=trace.final_weights,
        final_values=trace.final_values,
        final_decisions=trace.final_decisions,
    )
    metrics = {
        "implementation_status": config.get("implementation_status", "development_not_reportable"),
        "method": "surface",
        "terminal_r_pf": float(trace.residual[-1]),
        "terminal_coupled_error_proxy_c0_1": float(trace.coupled_error[-1]),
        "independent_r_pf_low": pf_cell_residual(chart, trace.final_weights, grid_size=8193),
        "independent_r_pf_high": pf_cell_residual(chart, trace.final_weights, grid_size=32769),
        "independent_evaluator_disagreement": abs(
            pf_cell_residual(chart, trace.final_weights, grid_size=32769)
            - pf_cell_residual(chart, trace.final_weights, grid_size=8193)
        ),
        "terminal_max_decision_error": float(trace.decision_error[-1]),
        "terminal_max_scalarized_objective_gap": _m2_quadratic_gap(
            chart, trace.final_weights, trace.final_decisions, trace.final_values,
        ),
        "terminal_density_sup_error": float(trace.density_error[-1]),
        "scalarized_solves": (int(config["rounds"]) + 1) * (int(config["free_probes"]) + 2),
        "terminal_solves": int(config["free_probes"]) + 2,
        "gradient_steps": (int(config["rounds"]) + 1) * (int(config["free_probes"]) + 2) * int(config.get("inner_steps") or 0),
    }
    write_json_atomic(run_dir / "metrics.json", metrics)
    _plot_m2(run_dir)
    return run_dir



def _m2_quadratic_gap(chart, weights, decisions, values) -> float | None:
    if chart.name != "quadratic_linear_scalarization":
        return None
    scalar_weights = np.column_stack((weights, 1.0 - weights))
    exact_values = chart.objective(weights)
    return float(np.max(np.maximum(
        np.sum(scalar_weights * (values - exact_values), axis=1), 0.0,
    )))


def _run_m2_uniform(config: dict) -> Path:
    """Matched fixed-grid M=2 control with the same scalarized solver."""
    chart = make_chart(config["benchmark"], float(config.get("kappa", 0.0)))
    count = int(config["free_probes"]) + 2
    delta = float(config.get("delta", 0.01))
    weights = np.linspace(delta, 1.0 - delta, count)
    inner_steps = config.get("inner_steps")
    result = fixed_grid(
        weights, lambda current, _: chart.scalar_solve(current, None, inner_steps),
    )
    exact = chart.exact_decision(weights)
    decision_error = float(np.max(np.linalg.norm(result.decisions - exact, axis=1)))
    low = pf_cell_residual(chart, weights, grid_size=8193)
    high = pf_cell_residual(chart, weights, grid_size=32769)
    run_dir = make_run_dir(config)
    write_metadata(run_dir, config)
    write_npz_atomic(
        run_dir / "trace.npz",
        rounds=np.array((0,)),
        residual=np.array((high,)),
        decision_error=np.array((decision_error,)),
        final_weights=weights,
        final_values=result.objectives,
        final_decisions=result.decisions,
    )
    metrics = {
        "implementation_status": config.get("implementation_status", "development_not_reportable"),
        "method": "uniform",
        "terminal_r_pf": high,
        "independent_r_pf_low": low,
        "independent_r_pf_high": high,
        "independent_evaluator_disagreement": abs(high - low),
        "terminal_max_decision_error": decision_error,
        "terminal_max_scalarized_objective_gap": _m2_quadratic_gap(
            chart, weights, result.decisions, result.objectives,
        ),
        "terminal_density_sup_error": None,
        "scalarized_solves": count,
        "terminal_solves": count,
        "gradient_steps": count * int(inner_steps or 0),
    }
    write_json_atomic(run_dir / "metrics.json", metrics)
    return run_dir


def _run_m2_method_bundle(config: dict) -> Path:
    methods = config.get("comparison", {}).get("methods")
    if not isinstance(methods, list) or set(methods) != {"uniform", "surface"}:
        raise ValueError("M=2 controlled comparison.methods must be uniform and surface")
    entries = []
    for method in methods:
        child = dict(config, method=method)
        child["tag"] = f"{config.get('tag', config['benchmark'])}-{method}"
        run_dir = run(child)
        entries.append({"method": method, "run_dir": str(run_dir),
                        **json.loads((run_dir / "metrics.json").read_text())})
    parent_config = dict(config, tag=f"matched-{config.get('tag', config['benchmark'])}")
    parent = make_run_dir(parent_config)
    write_metadata(parent, parent_config)
    write_json_atomic(parent / "summary.json", entries)
    write_json_atomic(parent / "metrics.json", {
        "implementation_status": "development_not_reportable",
        "method": "matched_method_bundle",
        "completed_methods": len(entries),
    })
    return parent


def _run_m2_sweep(config: dict, parameter: str) -> Path:
    entries = []
    for value in config[parameter]:
        child = dict(config)
        child[parameter] = value
        child["tag"] = f"{config.get('tag', config['benchmark'])}-{parameter}-{value}"
        run_dir = run(child)
        metrics = json.loads((run_dir / "metrics.json").read_text())
        if metrics.get("method") == "matched_method_bundle":
            for method_entry in json.loads((run_dir / "summary.json").read_text()):
                entries.append({parameter: value, **method_entry})
        else:
            entries.append({parameter: value, "run_dir": str(run_dir), **metrics})
    parent_config = dict(config, tag=f"sweep-{config['benchmark']}-{parameter}")
    parent = make_run_dir(parent_config)
    write_metadata(parent, parent_config)
    write_json_atomic(parent / "summary.json", entries)
    return parent



def _run_m3(config: dict) -> Path:
    """Run one scalar M=3 SURFACE configuration and retain separate metrics."""
    for key in ("kappa", "inner_steps"):
        if isinstance(config.get(key), list):
            raise ValueError(f"{key} is a sweep; use the M=3 sweep dispatch")
    chart = make_m3_chart(config["benchmark"], float(config.get("kappa", 0.0)))
    transport_config = config["transport"]
    transport = BernsteinMoser(
        degree=int(transport_config["degree"]),
        collocation_points=int(transport_config["collocation_points"]),
        flow_steps=int(transport_config["flow_steps"]),
        regularization=float(transport_config.get("regularization", 1e-10)),
        certificate_subdivisions=int(transport_config.get("certificate_subdivisions", 4)),
    )
    trace = run_surface_m3(
        chart,
        mesh_level=int(config["mesh_level"]),
        rounds=int(config["rounds"]),
        alpha=float(config["alpha"]),
        delta=float(config.get("delta", 0.01)),
        cache_level=int(config["density_cache_level"]),
        transport=transport,
        inner_steps=config.get("inner_steps"),
        stencil_size=int(config.get("reconstruction_stencil", 18)),
        support_multiple=float(config.get("reconstruction_support_multiple", 3.0)),
    )
    if trace.final_transport_map is None:
        raise RuntimeError("an M=3 reportable run requires at least one transport update")
    evaluation_config = config["evaluation"]
    subdivisions = evaluation_config["curved_cell_subdivisions"]
    reference_mesh = triangular_lattice(int(config["mesh_level"]))
    evaluations = [
        evaluate_curved_cells_m3(
            chart, reference_mesh, trace.final_transport_map,
            delta=float(config.get("delta", 0.01)), subdivisions=int(level),
        )
        for level in subdivisions
    ]
    trajectory_level = int(evaluation_config.get(
        "trajectory_curved_cell_subdivision", subdivisions[0]
    ))
    trajectory_evaluations = [
        evaluate_curved_cells_m3(
            chart, reference_mesh, map_, delta=float(config.get("delta", 0.01)),
            subdivisions=trajectory_level,
        )
        for map_ in trace.transport_maps
    ]
    density_errors = _surface_density_errors(chart, trace, config)
    controlled_metrics = _controlled_exact_metrics(
        chart, trace.final_weights, trace.final_decisions, trace.final_values, config,
    )

    run_dir = make_run_dir(config)
    write_metadata(run_dir, config)
    payload = {
        "final_weights": trace.final_weights,
        "final_values": trace.final_values,
        "final_decisions": trace.final_decisions,
        "final_reference_uv": trace.final_reference_uv,
        "area_minima": trace.area_minima,
        "density_cache_integrals": trace.density_cache_integrals,
        "density_cache_values": trace.density_cache_values,
        "divergence_errors": trace.divergence_errors,
        "orientations": trace.orientations,
        "mass_defects": trace.mass_defects,
        "compatibility_shifts": trace.compatibility_shifts,
        "cell_conditions": trace.cell_conditions,
        "face_drifts": trace.face_drifts,
        "density_sup_errors_on_evaluation_grid": density_errors,
        "decision_errors": trace.decision_errors,
        "gradient_steps": np.array((trace.gradient_steps,)),
        "final_transport_coefficients": trace.final_transport_map.coefficients,
        f"curved_cell_mass_trajectory_subdivision_{trajectory_level}": np.stack(
            [evaluation.masses for evaluation in trajectory_evaluations]
        ),
    }
    for evaluation in evaluations:
        payload[f"curved_cell_masses_subdivision_{evaluation.subdivisions}"] = evaluation.masses
    write_npz_atomic(run_dir / "trace.npz", **payload)
    metrics = {
        "implementation_status": "development_not_reportable",
        "method": "surface",
        "corner_solves": trace.corner_solves,
        "free_solves": trace.free_solves,
        "scalarized_solves": trace.corner_solves + trace.free_solves,
        "terminal_solves": len(reference_mesh.free_indices),
        "gradient_steps": trace.gradient_steps,
        "terminal_max_decision_error": float(trace.decision_errors[-1]),
        "maximum_compatibility_shift": float(np.max(np.abs(trace.compatibility_shifts))),
        "heldout_divergence_error": float(trace.divergence_errors[-1]),
        "minimum_orientation_ratio": float(trace.orientations[-1]),
        "maximum_cell_condition": float(trace.cell_conditions.max()),
        "maximum_mass_defect": float(trace.mass_defects.max()),
        "terminal_r_pf": float(max(evaluations, key=lambda item: item.subdivisions).residual),
        "maximum_face_drift": float(trace.face_drifts.max()),
        "independent_curved_cell_residuals": {
            str(evaluation.subdivisions): evaluation.residual for evaluation in evaluations
        },
        "independent_curved_cell_residual_trajectory": [
            evaluation.residual for evaluation in trajectory_evaluations
        ],
        "trajectory_curved_cell_subdivision": trajectory_level,
        "curved_cell_refinement_disagreement": float(np.max(np.abs(
            evaluations[0].masses / evaluations[0].masses.mean()
            - evaluations[-1].masses / evaluations[-1].masses.mean()
        ))),
        "terminal_density_sup_error_on_evaluation_grid": float(density_errors[-1]),
        "terminal_flat_simplex_residual": _flat_simplex_residual_m3(
            trace.final_values, reference_mesh.triangles,
        ),
        **(
            reconstruction_component_metrics_m3(chart, config)
            if evaluation_config.get("reconstruction_component_metrics", False)
            else {}
        ),
        **controlled_metrics,
    }
    write_json_atomic(run_dir / "metrics.json", metrics)
    _plot_m3(run_dir)
    return run_dir



def _m3_evaluations(chart, mesh, transport, config: dict):
    return [
        evaluate_curved_cells_m3(
            chart, mesh, transport,
            delta=float(config.get("delta", 0.01)), subdivisions=int(level),
        )
        for level in config["evaluation"]["curved_cell_subdivisions"]
    ]


def _m3_cell_metrics(evaluations) -> dict:
    return {
        "terminal_r_pf": float(max(evaluations, key=lambda item: item.subdivisions).residual),
        "independent_curved_cell_residuals": {
            str(evaluation.subdivisions): evaluation.residual for evaluation in evaluations
        },
        "curved_cell_refinement_disagreement": float(np.max(np.abs(
            evaluations[0].masses / evaluations[0].masses.mean()
            - evaluations[-1].masses / evaluations[-1].masses.mean()
        ))),
    }


def _controlled_exact_metrics(chart, weights, decisions, objectives, config: dict) -> dict:
    """Observable controlled-chart diagnostics; never manufactures theorem C_0."""
    evaluation = config["evaluation"]
    level = int(evaluation.get("density_error_level", max(16, int(config["mesh_level"]))))
    probes = triangular_lattice(level).uv
    density = AnalyticAreaDensityM3(
        chart,
        delta=float(config.get("delta", 0.01)),
        quadrature_order=int(evaluation.get("analytic_density_quadrature_order", 32)),
    )
    exact_decisions = chart.exact_decision(weights)
    metrics = {
        "terminal_max_decision_error": float(np.max(np.linalg.norm(
            decisions - exact_decisions, axis=1
        ))),
        "measured_area_distortion_on_grid": float(
            np.max(density(probes)) / np.min(density(probes))
        ),
        "analytic_density_normalization_disagreement": density.normalization_disagreement,
    }
    if config["benchmark"] == "quadratic_ls_m3":
        exact_objectives = chart.objective(weights)
        gaps = np.sum(weights * (objectives - exact_objectives), axis=1)
        metrics["terminal_max_scalarized_objective_gap"] = float(np.max(np.maximum(gaps, 0.0)))
    return metrics


def _surface_density_errors(chart, trace, config: dict) -> np.ndarray:
    """Grid-refined sup-error trajectory for the damped finite density."""
    from surface.transport.density import DampedCacheDensityM3, PiecewiseLinearDensityM3

    evaluation = config["evaluation"]
    level = int(evaluation.get("density_error_level", max(16, int(config["mesh_level"]))))
    probes = triangular_lattice(level).uv
    exact = AnalyticAreaDensityM3(
        chart,
        delta=float(config.get("delta", 0.01)),
        quadrature_order=int(evaluation.get("analytic_density_quadrature_order", 32)),
    )(probes)
    caches = []
    errors = []
    for values, integral in zip(trace.density_cache_values, trace.density_cache_integrals):
        caches.append(PiecewiseLinearDensityM3(
            level=int(config["density_cache_level"]),
            values=values,
            unnormalized_integral=float(integral),
        ))
        damped = DampedCacheDensityM3(tuple(caches), float(config["alpha"]))
        errors.append(float(np.max(np.abs(damped(probes) - exact))))
    return np.asarray(errors, dtype=float)


def _run_m3_uniform(config: dict) -> Path:
    """Matched-count Uniform run on the unchanged initial M=3 simplex mesh."""
    chart = make_m3_chart(config["benchmark"], float(config.get("kappa", 0.0)))
    mesh = triangular_lattice(int(config["mesh_level"]))
    result = fixed_m3_grid(
        chart, mesh_level=int(config["mesh_level"]), delta=float(config.get("delta", 0.01)),
        inner_steps=config.get("inner_steps"),
    )
    controlled_metrics = _controlled_exact_metrics(
        chart, result.weights, result.decisions, result.objectives, config,
    )
    evaluations = _m3_evaluations(chart, mesh, lambda uv: uv, config)
    mesh_diagnostics = diagnose_triangle_mesh(mesh.uv, mesh.triangles)
    decision_error = float(np.max(np.linalg.norm(result.decisions - chart.exact_decision(result.weights), axis=1)))
    run_dir = make_run_dir(config)
    write_metadata(run_dir, config)
    write_npz_atomic(
        run_dir / "trace.npz", final_weights=result.weights, final_values=result.objectives,
        final_decisions=result.decisions,
        final_reference_uv=mesh.uv, curved_cell_masses_subdivision_low=evaluations[0].masses,
        curved_cell_masses_subdivision_high=evaluations[-1].masses,
    )
    metrics = {
        "implementation_status": "development_not_reportable",
        "method": "uniform",
        **controlled_metrics,
        "gradient_steps": result.work.gradient_steps,
        "terminal_max_decision_error": decision_error,
        "minimum_orientation_ratio": mesh_diagnostics.minimum_orientation_ratio,
        "maximum_cell_condition": mesh_diagnostics.maximum_edge_condition,
        "scalarized_solves": result.work.scalarized_solves,
        "terminal_solves": result.work.terminal_solves,
        **_m3_cell_metrics(evaluations),
    }
    write_json_atomic(run_dir / "metrics.json", metrics)
    return run_dir


def _run_m3_oracle_j(config: dict) -> Path:
    """Analytic-J density with the configured numerical MEQ implementation."""
    chart = make_m3_chart(config["benchmark"], float(config.get("kappa", 0.0)))
    oracle = config.get("oracle")
    if not isinstance(oracle, dict) or "analytic_normalization_quadrature_order" not in oracle:
        raise ValueError("oracle_j requires oracle.analytic_normalization_quadrature_order in the frozen config")
    density = AnalyticAreaDensityM3(
        chart, delta=float(config.get("delta", 0.01)),
        quadrature_order=int(oracle["analytic_normalization_quadrature_order"]),
    )
    transport_config = config["transport"]
    transport = BernsteinMoser(
        degree=int(transport_config["degree"]),
        collocation_points=int(transport_config["collocation_points"]),
        flow_steps=int(transport_config["flow_steps"]),
        regularization=float(transport_config.get("regularization", 1e-10)),
        certificate_subdivisions=int(transport_config.get("certificate_subdivisions", 4)),
    )
    result, map_ = run_oracle_j_m3(
        chart, mesh_level=int(config["mesh_level"]), exact_normalized_density=density,
        numerical_transport=transport, delta=float(config.get("delta", 0.01)),
        inner_steps=config.get("inner_steps"),
    )
    mesh = triangular_lattice(int(config["mesh_level"]))
    controlled_metrics = _controlled_exact_metrics(
        chart, result.weights, result.decisions, result.objectives, config,
    )
    evaluations = _m3_evaluations(chart, mesh, map_, config)
    certificate = result.certificate
    if certificate is None:
        raise RuntimeError("Oracle-J numerical MEQ must return a transport certificate")
    run_dir = make_run_dir(config)
    write_metadata(run_dir, config)
    write_npz_atomic(
        run_dir / "trace.npz", final_weights=result.weights, final_values=result.objectives,
        final_decisions=result.decisions,
        final_reference_uv=map_.apply(mesh.uv), final_transport_coefficients=map_.coefficients,
        divergence_errors=np.array((certificate.heldout_divergence_error,)),
        orientations=np.array((certificate.min_orientation_ratio,)),
        face_drifts=np.array((certificate.face_drift,)),
        mass_defects=np.array((certificate.mass_defect,)),
        compatibility_shifts=np.array((certificate.compatibility_shift,)),
        cell_conditions=np.array((certificate.max_cell_condition,)),
        curved_cell_masses_subdivision_low=evaluations[0].masses,
        curved_cell_masses_subdivision_high=evaluations[-1].masses,
    )
    metrics = {
        "implementation_status": "development_not_reportable",
        "method": "oracle_j",
        "method_role": "analytic_control_diagnostic_not_baseline",
        "density_source": "analytic_control_chart_jacobian",
        "scalarized_solves": result.work.scalarized_solves,
        "terminal_solves": result.work.terminal_solves,
        "gradient_steps": result.work.gradient_steps,
        "terminal_max_decision_error": float(np.max(np.linalg.norm(
            result.decisions - chart.exact_decision(result.weights), axis=1
        ))),
        "analytic_density_normalizer": density.normalizer,
        **controlled_metrics,
        "analytic_density_normalization_disagreement": density.normalization_disagreement,
        "heldout_divergence_error": certificate.heldout_divergence_error,
        "minimum_orientation_ratio": certificate.min_orientation_ratio,
        "maximum_cell_condition": certificate.max_cell_condition,
        "compatibility_shift": certificate.compatibility_shift,
        "maximum_face_drift": certificate.face_drift,
        "maximum_mass_defect": certificate.mass_defect,
        **_m3_cell_metrics(evaluations),
    }
    write_json_atomic(run_dir / "metrics.json", metrics)
    _plot_m3(run_dir)
    return run_dir
def _run_m3_oracle_transport(config: dict) -> Path:
    """Analytic density with an independently discretized Rosenblatt map."""
    chart = make_m3_chart(config["benchmark"], float(config.get("kappa", 0.0)))
    oracle = config.get("oracle")
    if not isinstance(oracle, dict):
        raise ValueError("oracle_transport requires an oracle mapping")
    reference_config = oracle.get("reference_transport")
    if not isinstance(reference_config, dict) or reference_config.get("kind") != "triangle_rosenblatt":
        raise ValueError("oracle_transport requires oracle.reference_transport.kind=triangle_rosenblatt")
    density = AnalyticAreaDensityM3(
        chart, delta=float(config.get("delta", 0.01)),
        quadrature_order=int(oracle["analytic_normalization_quadrature_order"]),
    )
    reference = TriangleRosenblattReference(
        density,
        marginal_grid_size=int(reference_config["marginal_grid_size"]),
        quadrature_order=int(reference_config["quadrature_order"]),
        inverse_iterations=int(reference_config["inverse_iterations"]),
    )
    result = run_oracle_transport_m3(
        chart, mesh_level=int(config["mesh_level"]), reference_transport=reference,
        delta=float(config.get("delta", 0.01)), inner_steps=config.get("inner_steps"),
    )
    mesh = triangular_lattice(int(config["mesh_level"]))
    evaluations = _m3_evaluations(chart, mesh, reference, config)
    transported = reference.apply(mesh.uv)
    controlled_metrics = _controlled_exact_metrics(
        chart, result.weights, result.decisions, result.objectives, config,
    )
    run_dir = make_run_dir(config)
    write_metadata(run_dir, config)
    write_npz_atomic(
        run_dir / "trace.npz",
        final_weights=result.weights,
        final_values=result.objectives,
        final_decisions=result.decisions,
        final_reference_uv=transported,
        curved_cell_masses_subdivision_low=evaluations[0].masses,
        curved_cell_masses_subdivision_high=evaluations[-1].masses,
    )
    metrics = {
        "implementation_status": "development_not_reportable",
        "method": "oracle_transport",
        "transport_mode": result.transport_mode,
        "reference_transport_kind": "triangle_rosenblatt",
        "scalarized_solves": result.work.scalarized_solves,
        "terminal_solves": result.work.terminal_solves,
        "gradient_steps": result.work.gradient_steps,
        "terminal_max_decision_error": float(np.max(np.linalg.norm(
            result.decisions - chart.exact_decision(result.weights), axis=1
        ))),
        "analytic_density_normalizer": density.normalizer,
        "analytic_density_normalization_disagreement": density.normalization_disagreement,
        "reference_density_mass": reference.normalization_mass,
        "reference_minimum_marginal": reference.minimum_marginal,
        "minimum_orientation_ratio": result.minimum_orientation_ratio,
        "maximum_cell_condition": result.maximum_cell_condition,
        "maximum_face_drift": result.face_drift,
        **controlled_metrics,
        **_m3_cell_metrics(evaluations),
    }
    write_json_atomic(run_dir / "metrics.json", metrics)
    return run_dir


def _run_m3_method_bundle(config: dict) -> Path:
    """Run every declared matched-count method with one shared task config."""
    methods = config.get("comparison", {}).get("methods")
    if not isinstance(methods, list) or not methods:
        raise ValueError("comparison.methods must be a non-empty list")
    entries = []
    for method in methods:
        child = dict(config)
        child["method"] = method
        child["tag"] = f"{config.get('tag', config['benchmark'])}-{method}"
        run_dir = run(child)
        entries.append({
            "method": method,
            "run_dir": str(run_dir),
            **json.loads((run_dir / "metrics.json").read_text()),
        })
    parent_config = dict(config, tag=f"matched-{config.get('tag', config['benchmark'])}")
    parent = make_run_dir(parent_config)
    write_metadata(parent, parent_config)
    write_json_atomic(parent / "summary.json", entries)
    write_json_atomic(parent / "metrics.json", {
        "implementation_status": "development_not_reportable",
        "method": "matched_method_bundle",
        "completed_methods": len(entries),
    })
    return parent


def _run_m3_sweep(config: dict, parameter: str) -> Path:
    entries = []
    for value in config[parameter]:
        child = dict(config)
        child[parameter] = value
        child["tag"] = f"{config['benchmark']}-{parameter}-{value}"
        run_dir = run(child)
        metrics = json.loads((run_dir / "metrics.json").read_text())
        if metrics.get("method") == "matched_method_bundle":
            for method_entry in json.loads((run_dir / "summary.json").read_text()):
                entries.append({parameter: value, **method_entry})
        else:
            entries.append({parameter: value, "run_dir": str(run_dir), **metrics})
    parent_config = dict(config, tag=f"sweep-{config['benchmark']}-{parameter}")
    parent = make_run_dir(parent_config)
    write_metadata(parent, parent_config)
    write_json_atomic(parent / "summary.json", entries)
    return parent


def run(config: dict) -> Path:
    """Dispatch a resolved controlled configuration without changing M=2 paths."""
    if "mesh_level" not in config:
        for parameter in ("inner_steps", "alpha"):
            if isinstance(config.get(parameter), list):
                return _run_m2_sweep(config, parameter)
        comparison = config.get("comparison", {})
        if "method" not in config and isinstance(comparison, dict) and isinstance(
            comparison.get("methods"), list
        ):
            return _run_m2_method_bundle(config)
        method = config.get("method", "surface")
        if method == "surface":
            return _run_m2(config)
        if method == "uniform":
            return _run_m2_uniform(config)
        raise ValueError(f"unsupported M=2 method: {method}")
    for parameter in (
        "mesh_level", "kappa", "inner_steps", "alpha",
        "density_cache_level", "reconstruction_stencil",
    ):
        if isinstance(config.get(parameter), list):
            return _run_m3_sweep(config, parameter)
    comparison = config.get("comparison", {})
    if "method" not in config and isinstance(comparison, dict) and isinstance(
        comparison.get("methods"), list
    ):
        return _run_m3_method_bundle(config)
    method = config.get("method", "surface")
    if method == "surface":
        return _run_m3(config)
    if method == "uniform":
        return _run_m3_uniform(config)
    if method == "oracle_j":
        return _run_m3_oracle_j(config)
    if method == "oracle_transport":
        return _run_m3_oracle_transport(config)
    raise ValueError(f"unsupported M=3 method: {method}")


def sweep_n(config: dict) -> Path:
    if "mesh_level" in config:
        raise ValueError("M=3 resolution sweeps require a dedicated mesh-level manifest")
    entries = []
    for probes in config["sweep_free_probes"]:
        child = dict(config, free_probes=int(probes), tag=f"{config.get('tag', config['benchmark'])}-n{probes}")
        run_dir = _run_m2(child)
        entries.append({"free_probes": int(probes), "run_dir": str(run_dir),
                        **json.loads((run_dir / "metrics.json").read_text())})
    parent_config = dict(config, tag=f"sweep-{config.get('tag', config['benchmark'])}")
    parent = make_run_dir(parent_config)
    write_metadata(parent, parent_config)
    write_json_atomic(parent / "summary.json", entries)
    return parent


def main() -> None:
    parser = argparse.ArgumentParser(prog="surface")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "sweep-n"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True)
    commands.add_parser("catalog", help="print benchmark admission and implementation status")
    args = parser.parse_args()
    if args.command == "catalog":
        print(json.dumps([spec.__dict__ for spec in BENCHMARKS], indent=2))
        return
    config = load_config(args.config)
    output = run(config) if args.command == "run" else sweep_n(config)
    print(output)


if __name__ == "__main__":
    main()
