"""Independent reconstruction diagnostics for analytic M=3 and M=4 controls."""

from __future__ import annotations

import numpy as np

from surface.benchmarks.controlled.m3 import (
    AnalyticAreaDensityM3,
    exact_objective_jacobian,
)
from surface.geometry.reconstruction import LocalWendlandP2, area_factor
from surface.geometry.reconstruction_nd import LocalWendlandP2ND, area_factor_nd
from surface.geometry.simplex_m4 import tetrahedral_lattice
from surface.transport.bernstein_moser_m4 import simplex_points
from surface.transport.density_m4 import PiecewiseLinearDensityM4
from surface.geometry.simplex import triangular_lattice, trimmed_barycentric_coordinates
from surface.transport.density import PiecewiseLinearDensityM3


def reconstruction_component_metrics_m3(chart, config: dict) -> dict:
    """Evaluate the initial-mesh reconstruction used by a one-update rate run.

    The chart and density targets are analytic and independent of the fitted
    SURFACE reconstruction. The reported C1 convention is the larger of the
    value sup error and the Frobenius-Jacobian sup error; both components are
    retained separately.
    """
    mesh = triangular_lattice(int(config["mesh_level"]))
    delta = float(config.get("delta", 0.01))
    values = chart.objective(trimmed_barycentric_coordinates(mesh.uv, delta))
    reconstruction = LocalWendlandP2(
        mesh.uv,
        values,
        int(config.get("reconstruction_stencil", 18)),
        float(config.get("reconstruction_support_multiple", 3.0)),
    )
    evaluation = config["evaluation"]
    level = int(evaluation.get("reconstruction_error_level", 80))
    probes = triangular_lattice(level).uv
    step = float(evaluation.get("reconstruction_derivative_step", 0.25 / level))

    fitted_values = reconstruction.evaluate(probes)
    exact_values = chart.objective(trimmed_barycentric_coordinates(probes, delta))
    fitted_jacobian = reconstruction.jacobian(probes, step)
    exact_jacobian = exact_objective_jacobian(chart, probes, delta=delta)
    value_error = float(np.max(np.linalg.norm(fitted_values - exact_values, axis=1)))
    jacobian_error = float(np.max(np.linalg.norm(
        fitted_jacobian - exact_jacobian, axis=(1, 2),
    )))

    cache_level = int(config["density_cache_level"])
    cache_mesh = triangular_lattice(cache_level)
    cache_raw = np.maximum(
        area_factor(reconstruction, cache_mesh.uv, 0.25 / cache_level), 1e-15,
    )
    normalization = PiecewiseLinearDensityM3.from_area_samples(
        cache_level, cache_raw,
    ).unnormalized_integral
    reconstructed_density = area_factor(reconstruction, probes, step) / normalization
    exact_density = AnalyticAreaDensityM3(
        chart,
        delta=delta,
        quadrature_order=int(evaluation.get("analytic_density_quadrature_order", 64)),
    )(probes)
    return {
        "chart_c0_sup_error": value_error,
        "chart_c1_jacobian_sup_error_frobenius": jacobian_error,
        "chart_c1_error": max(value_error, jacobian_error),
        "reconstructed_density_c0_sup_error": float(np.max(np.abs(
            reconstructed_density - exact_density
        ))),
        "reconstruction_error_level": level,
        "reconstruction_derivative_step": step,
    }


def reconstruction_component_metrics_m4(config: dict) -> dict:
    """Independent C0/C1 and density-C0 diagnostics for exact DTLZ2 M=4."""
    partitions = int(config["reference_partitions"]["4"])
    delta = float(config["shared_scalarized"]["delta"])
    scalar = 1.0 - 4.0 * delta
    mesh = tetrahedral_lattice(partitions)
    barycentric = mesh.barycentric
    weights = delta + scalar * barycentric
    values = weights / np.linalg.norm(weights, axis=1, keepdims=True)
    surface = config["shared_scalarized"]
    reconstruction = LocalWendlandP2ND(
        mesh.uvw,
        values,
        int(surface["reconstruction_stencil"]),
        float(surface.get("reconstruction_support_multiple", 3.0)),
    )
    evaluation = config.get("evaluation", {})
    sample_count = int(evaluation.get("reconstruction_component_samples", 8192))
    seed = int(evaluation.get("reconstruction_component_seed", 48007))
    probes = simplex_points(sample_count, seed=seed)
    step = float(evaluation.get("reconstruction_derivative_step", 0.05 / max(partitions, 1)))
    probe_barycentric = np.column_stack((1.0 - probes.sum(axis=1), probes))
    probe_weights = delta + scalar * probe_barycentric
    exact_values = probe_weights / np.linalg.norm(probe_weights, axis=1, keepdims=True)
    coordinate = scalar * np.array((
        (-1.0, -1.0, -1.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ))
    norm = np.linalg.norm(probe_weights, axis=1)
    derivative = (
        np.eye(4)[None] - exact_values[:, :, None] * exact_values[:, None, :]
    ) / norm[:, None, None]
    exact_jacobian = np.einsum("nom,mi->noi", derivative, coordinate)
    fitted_values = reconstruction.evaluate(probes)
    fitted_jacobian = reconstruction.jacobian(probes, step)
    value_error = float(np.max(np.linalg.norm(fitted_values - exact_values, axis=1)))
    jacobian_error = float(np.max(np.linalg.norm(
        fitted_jacobian - exact_jacobian, axis=(1, 2),
    )))

    cache_level = int(surface["cache_level"])
    cache_mesh = tetrahedral_lattice(cache_level)
    cache_raw = np.maximum(
        area_factor_nd(reconstruction, cache_mesh.uvw, 0.25 / cache_level), 1e-15,
    )
    reconstructed_density = PiecewiseLinearDensityM4.from_area_samples(
        cache_level, cache_raw,
    )(probes)
    exact_gram = np.einsum("noi,noj->nij", exact_jacobian, exact_jacobian)
    exact_raw = np.sqrt(np.maximum(np.linalg.det(exact_gram), 0.0)) / 2.0
    normalization_probes = simplex_points(
        int(evaluation.get("analytic_density_normalization_samples", 32768)),
        seed=seed + 1,
    )
    normalization_barycentric = np.column_stack((
        1.0 - normalization_probes.sum(axis=1), normalization_probes,
    ))
    normalization_weights = delta + scalar * normalization_barycentric
    normalization_values = normalization_weights / np.linalg.norm(
        normalization_weights, axis=1, keepdims=True,
    )
    normalization_norm = np.linalg.norm(normalization_weights, axis=1)
    normalization_derivative = (
        np.eye(4)[None]
        - normalization_values[:, :, None] * normalization_values[:, None, :]
    ) / normalization_norm[:, None, None]
    normalization_jacobian = np.einsum(
        "nom,mi->noi", normalization_derivative, coordinate,
    )
    normalization_gram = np.einsum(
        "noi,noj->nij", normalization_jacobian, normalization_jacobian,
    )
    exact_normalizer = float(np.mean(
        np.sqrt(np.maximum(np.linalg.det(normalization_gram), 0.0)) / 2.0
    ) / 6.0)
    exact_density = exact_raw / exact_normalizer
    return {
        "chart_c0_sup_error": value_error,
        "chart_c1_jacobian_sup_error_frobenius": jacobian_error,
        "chart_c1_error": max(value_error, jacobian_error),
        "reconstructed_density_c0_sup_error": float(np.max(np.abs(
            reconstructed_density - exact_density
        ))),
        "reconstruction_component_samples": sample_count,
        "reconstruction_derivative_step": step,
        "analytic_density_normalizer": exact_normalizer,
    }
