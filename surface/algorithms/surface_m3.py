"""M=3 SURFACE outer loop for controlled charts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from surface.geometry.reconstruction import LocalWendlandP2, area_factor
from surface.geometry.simplex import triangular_lattice, trimmed_barycentric_coordinates
from surface.transport.bernstein_moser import BernsteinMoser, MoserMapM3
from surface.transport.density import DampedCacheDensityM3, PiecewiseLinearDensityM3

Array = np.ndarray


def _trimmed_barycentric(uv: Array, delta: float) -> Array:
    """Map unit-reference simplex coordinates to ``Delta_3^delta`` weights."""
    reference = np.atleast_2d(np.asarray(uv, dtype=float))
    barycentric = np.column_stack((1.0 - reference.sum(axis=1), reference))
    return delta + (1.0 - 3.0 * delta) * barycentric


@dataclass
class SurfaceM3Trace:
    """Returned samples and mandatory M=3 SURFACE implementation diagnostics."""

    final_weights: Array
    final_values: Array
    final_decisions: Array
    final_reference_uv: Array
    area_minima: Array
    density_cache_integrals: Array
    density_cache_values: Array
    divergence_errors: Array
    orientations: Array
    mass_defects: Array
    compatibility_shifts: Array
    cell_conditions: Array
    transport_maps: tuple[MoserMapM3, ...]
    final_transport_map: MoserMapM3 | None
    face_drifts: Array
    decision_errors: Array
    corner_solves: int
    free_solves: int
    gradient_steps: int


def run_surface_m3(chart, *, mesh_level: int, rounds: int, alpha: float, cache_level: int,
                   transport: BernsteinMoser, delta: float = 0.01,
                   inner_steps: int | None = None, stencil_size: int = 18,
                   support_multiple: float = 3.0) -> SurfaceM3Trace:
    """Run the manuscript's solve--reconstruct--damp--transport M=3 loop."""
    if mesh_level < 1 or cache_level < 1 or rounds < 0:
        raise ValueError("mesh, cache, and round counts must be positive")
    if not 0.0 < alpha <= 1.0 or not 0.0 < delta < 1.0 / 3.0:
        raise ValueError("invalid damping or trimmed-simplex margin")

    reference = triangular_lattice(mesh_level)
    cache_mesh = triangular_lattice(cache_level)
    weights = reference.uv.copy()
    free = reference.free_indices
    corners = reference.corner_indices

    # Corners are fixed and cached once. A deliberately inexact free-probe
    # sweep must not silently weaken those required tight corner solutions.
    corner_weights = _trimmed_barycentric(reference.uv[corners], delta)
    corner_decisions, corner_values = chart.solve(corner_weights, None, None)
    warm_free: Array | None = None
    density_caches: list[PiecewiseLinearDensityM3] = []
    density = DampedCacheDensityM3(tuple(density_caches), alpha)
    records: list[tuple[float, float, object]] = []
    decision_errors: list[float] = []
    transport_maps: list[MoserMapM3] = []
    last_transport_map: MoserMapM3 | None = None

    for _ in range(rounds):
        free_weights = _trimmed_barycentric(weights[free], delta)
        free_decisions, free_values = chart.solve(free_weights, warm_free, inner_steps)
        exact_free = chart.exact_decision(free_weights)
        decision_errors.append(float(np.max(np.linalg.norm(free_decisions - exact_free, axis=1))))
        all_values = np.empty((len(weights), free_values.shape[1]), dtype=float)
        all_values[corners] = corner_values
        all_values[free] = free_values
        reconstruction = LocalWendlandP2(weights, all_values, stencil_size, support_multiple)

        cache_step = 0.25 / cache_level
        raw_cache = np.maximum(area_factor(reconstruction, cache_mesh.uv, cache_step), 1e-15)
        target = PiecewiseLinearDensityM3.from_area_samples(cache_level, raw_cache)
        density_caches.append(target)
        density = DampedCacheDensityM3(tuple(density_caches), alpha)
        transported, certificate, last_transport_map = transport.transport_with_map(reference, density)
        # The numerical field is face-tangent; preserve fixed corners explicitly.
        transported[corners] = reference.uv[corners]
        weights = transported
        transport_maps.append(last_transport_map)
        records.append((float(raw_cache.min()), target.unnormalized_integral, certificate))
        warm_free = free_decisions

    # Algorithm 1 requires a terminal re-solve at W^(T), then appends the
    # cached corners. It is intentionally outside the reconstruction loop.
    terminal_weights = _trimmed_barycentric(weights[free], delta)
    terminal_free_decisions, terminal_free_values = chart.solve(terminal_weights, warm_free, inner_steps)
    exact_terminal = chart.exact_decision(terminal_weights)
    decision_errors.append(float(np.max(np.linalg.norm(terminal_free_decisions - exact_terminal, axis=1))))
    final_decisions = np.empty((len(weights), terminal_free_decisions.shape[1]), dtype=float)
    final_decisions[corners] = corner_decisions
    final_decisions[free] = terminal_free_decisions
    final_values = np.empty((len(weights), terminal_free_values.shape[1]), dtype=float)
    final_values[corners] = corner_values
    final_values[free] = terminal_free_values

    return SurfaceM3Trace(
        final_weights=_trimmed_barycentric(weights, delta),
        final_values=final_values,
        final_decisions=final_decisions,
        final_reference_uv=weights,
        area_minima=np.asarray([record[0] for record in records], dtype=float),
        density_cache_integrals=np.asarray([record[1] for record in records], dtype=float),
        density_cache_values=(np.stack([cache.values for cache in density_caches])
                              if density_caches else np.empty((0, len(cache_mesh.uv)), dtype=float)),
        divergence_errors=np.asarray([record[2].heldout_divergence_error for record in records], dtype=float),
        orientations=np.asarray([record[2].min_orientation_ratio for record in records], dtype=float),
        mass_defects=np.asarray([record[2].mass_defect for record in records], dtype=float),
        compatibility_shifts=np.asarray([record[2].compatibility_shift for record in records], dtype=float),
        cell_conditions=np.asarray([record[2].max_cell_condition for record in records], dtype=float),
        transport_maps=tuple(transport_maps),
        final_transport_map=last_transport_map,
        face_drifts=np.asarray([record[2].face_drift for record in records], dtype=float),
        decision_errors=np.asarray(decision_errors, dtype=float),
        corner_solves=len(corners),
        free_solves=(rounds + 1) * len(free),
        gradient_steps=(rounds + 1) * len(free) * int(inner_steps or 0),
    )
