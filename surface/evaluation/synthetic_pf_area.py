"""Independent PF-area diagnostics for regular analytic ZDT/DTLZ fronts.

Native cell residuals are defined only for Uniform/SURFACE, whose simplex-cell
connectivity is known.  The Voronoi residual is a common point-set diagnostic
computed from an independently generated, approximately equal-area PF sample.
"""

from __future__ import annotations

from functools import lru_cache
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri
from surface.evaluation.common import nearest_distances, smooth_uniformity, uniformity

from surface.evaluation.pf_area import evaluate_curved_cells_m3, evaluate_curved_cells_m4
from surface.geometry.simplex import triangular_lattice
from surface.geometry.simplex_m4 import tetrahedral_lattice

Array = np.ndarray

_M2_REGULAR = {
    "zdt1", "zdt2", "zdt4",
    "dtlz1", "dtlz2", "dtlz3", "dtlz4", "dtlz5", "dtlz6",
}
_M3_REGULAR = {"dtlz1", "dtlz2", "dtlz3", "dtlz4"}
_M4_REGULAR = {"dtlz1", "dtlz2", "dtlz3", "dtlz4"}


class PFMetricUnavailable(ValueError):
    """Raised when a task has no defensible ambient PF-area diagnostic."""


@dataclass(frozen=True)
class _AnalyticChart:
    name: str

    def objective(self, weights: Array) -> Array:
        return analytic_front_objectives(self.name, weights)


@dataclass(frozen=True)
class _IdentityMap:
    def apply(self, points: Array) -> Array:
        return np.asarray(points, dtype=float)


def analytic_front_objectives(name: str, weights: Array) -> Array:
    """Evaluate the exact full-ray PF chart for registered regular tasks."""
    canonical = name.lower()
    values = np.atleast_2d(np.asarray(weights, dtype=float))
    if values.ndim != 2 or values.shape[1] not in {2, 3, 4}:
        raise ValueError("weights must have shape (n, 2), (n, 3), or (n, 4)")
    if not np.all(np.isfinite(values)) or np.any(values < -1e-12):
        raise ValueError("weights must be finite and nonnegative")
    totals = values.sum(axis=1, keepdims=True)
    if np.any(totals <= 0.0):
        raise ValueError("weights must have positive sums")
    normalized = values / totals
    objectives = normalized.shape[1]
    if objectives == 2 and canonical in {"zdt1", "zdt4"}:
        ratio = normalized[:, 1] / np.maximum(normalized[:, 0], 1e-15)
        root = 2.0 / (1.0 + np.sqrt(1.0 + 4.0 * ratio))
        first = root * root
        return np.column_stack((first, 1.0 - root))
    if objectives == 2 and canonical == "zdt2":
        ratio = normalized[:, 1] / np.maximum(normalized[:, 0], 1e-15)
        first = 2.0 / (ratio + np.sqrt(ratio * ratio + 4.0))
        return np.column_stack((first, 1.0 - first * first))
    if canonical == "dtlz1" and objectives in {2, 3, 4}:
        return 0.5 * normalized
    if (
        objectives == 2 and canonical in {"dtlz2", "dtlz3", "dtlz4", "dtlz5", "dtlz6"}
    ) or (
        objectives in {3, 4} and canonical in {"dtlz2", "dtlz3", "dtlz4"}
    ):
        return normalized / np.linalg.norm(normalized, axis=1, keepdims=True)
    raise PFMetricUnavailable(
        f"no regular analytic PF-area chart is registered for {canonical} M={objectives}"
    )


def _mass_summary(low: Array, high: Array, *, low_resolution: int, high_resolution: int) -> dict:
    low_masses = np.asarray(low, dtype=float)
    high_masses = np.asarray(high, dtype=float)
    if low_masses.shape != high_masses.shape or low_masses.ndim != 1:
        raise ValueError("low/high cell masses must be aligned vectors")
    if np.any(low_masses <= 0.0) or np.any(high_masses <= 0.0):
        raise RuntimeError("PF-area quadrature produced a nonpositive cell mass")
    low_scaled = low_masses / low_masses.mean()
    high_scaled = high_masses / high_masses.mean()
    low_residual = float(np.max(np.abs(low_scaled - 1.0)))
    high_residual = float(np.max(np.abs(high_scaled - 1.0)))
    return {
        "status": "independently_evaluated",
        "definition": "max_cell_abs(K * cell_pf_area / total_pf_area - 1)",
        "residual": high_residual,
        "residual_low": low_residual,
        "residual_high": high_residual,
        "residual_refinement_difference": abs(high_residual - low_residual),
        "mass_refinement_disagreement": float(np.max(np.abs(high_scaled - low_scaled))),
        "total_area_low": float(low_masses.sum()),
        "total_area_high": float(high_masses.sum()),
        "cells": int(len(high_masses)),
        "low_resolution": int(low_resolution),
        "high_resolution": int(high_resolution),
        "evaluator_independent_of_reconstruction": True,
    }


def _m2_cell_masses(name: str, weights: Array, subdivisions: int) -> Array:
    points = np.asarray(weights, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ValueError("M=2 native residual requires an ordered (n, 2) weight array")
    if subdivisions < 1:
        raise ValueError("subdivisions must be positive")
    parameter = np.linspace(0.0, 1.0, subdivisions + 1)
    masses = []
    for left, right in zip(points[:-1], points[1:]):
        cell_weights = (
            (1.0 - parameter[:, None]) * left[None, :]
            + parameter[:, None] * right[None, :]
        )
        objectives = analytic_front_objectives(name, cell_weights)
        masses.append(float(np.linalg.norm(np.diff(objectives, axis=0), axis=1).sum()))
    return np.asarray(masses)


def native_pf_area_certificate(
    name: str,
    weights: Array,
    *,
    transport_map=None,
    low_resolution: int = 8,
    high_resolution: int = 16,
) -> dict:
    """Evaluate the complete connected simplex cells against the exact PF chart."""
    points = np.asarray(weights, dtype=float)
    objectives = points.shape[1] if points.ndim == 2 else 0
    canonical = name.lower()
    if objectives == 2:
        if canonical not in _M2_REGULAR:
            raise PFMetricUnavailable(
                f"native PF-area residual is not valid for {canonical} M=2"
            )
        low = _m2_cell_masses(canonical, points, max(4, 4 * low_resolution))
        high = _m2_cell_masses(canonical, points, max(8, 4 * high_resolution))
        return _mass_summary(
            low, high,
            low_resolution=max(4, 4 * low_resolution),
            high_resolution=max(8, 4 * high_resolution),
        )
    if objectives == 3:
        if canonical not in _M3_REGULAR:
            raise PFMetricUnavailable(
                f"ambient two-dimensional PF-area residual is not valid for {canonical} M=3"
            )
        level = _triangle_level(len(points))
        mesh = triangular_lattice(level)
        map_ = _IdentityMap() if transport_map is None else transport_map
        delta = float(np.min(points))
        scale = 1.0 - 3.0 * delta
        if scale <= 0.0:
            raise ValueError("invalid trimmed M=3 weight simplex")
        low = evaluate_curved_cells_m3(
            _AnalyticChart(canonical), mesh, map_,
            delta=delta, subdivisions=low_resolution,
        )
        high = evaluate_curved_cells_m3(
            _AnalyticChart(canonical), mesh, map_,
            delta=delta, subdivisions=high_resolution,
        )
        return _mass_summary(
            low.masses, high.masses,
            low_resolution=low_resolution,
            high_resolution=high_resolution,
        )
    if objectives == 4:
        if canonical not in _M4_REGULAR:
            raise PFMetricUnavailable(
                f"ambient three-dimensional PF-area residual is not valid for {canonical} M=4"
            )
        level = _tetrahedron_level(len(points))
        mesh = tetrahedral_lattice(level)
        map_ = _IdentityMap() if transport_map is None else transport_map
        delta = float(np.min(points))
        scale = 1.0 - 4.0 * delta
        if scale <= 0.0:
            raise ValueError("invalid trimmed M=4 weight simplex")
        low = evaluate_curved_cells_m4(
            _AnalyticChart(canonical), mesh, map_,
            delta=delta, subdivisions=low_resolution,
        )
        high = evaluate_curved_cells_m4(
            _AnalyticChart(canonical), mesh, map_,
            delta=delta, subdivisions=high_resolution,
        )
        return _mass_summary(
            low.masses, high.masses,
            low_resolution=low_resolution,
            high_resolution=high_resolution,
        )
    raise PFMetricUnavailable(f"native PF-area evaluator does not support M={objectives}")


def _triangle_level(vertices: int) -> int:
    level = int(round((np.sqrt(8 * vertices + 1) - 3) / 2))
    if (level + 1) * (level + 2) // 2 != vertices:
        raise ValueError("M=3 weight count is not a complete triangular lattice")
    return level


def _tetrahedron_level(vertices: int) -> int:
    level = 1
    while (level + 1) * (level + 2) * (level + 3) // 6 < vertices:
        level += 1
    if (level + 1) * (level + 2) * (level + 3) // 6 != vertices:
        raise ValueError("M=4 weight count is not a complete tetrahedral lattice")
    return level


def _radical_inverse(indices: Array, base: int) -> Array:
    work = np.asarray(indices, dtype=np.int64).copy()
    values = np.zeros(len(work), dtype=float)
    denominator = 1.0
    while np.any(work):
        denominator *= base
        values += (work % base) / denominator
        work //= base
    return values


@lru_cache(maxsize=32)
def _equal_area_reference(name: str, objectives: int, count: int) -> Array:
    canonical = name.lower()
    if count < 2:
        raise ValueError("reference sample count must exceed one")
    if objectives == 2:
        if canonical not in _M2_REGULAR:
            raise PFMetricUnavailable(
                f"no regular equal-area PF reference for {canonical} M=2"
            )
        grid_count = max(65537, 4 * count + 1)
        coordinate = np.linspace(0.0, 1.0, grid_count)
        weights = np.column_stack((coordinate, 1.0 - coordinate))
        curve = analytic_front_objectives(canonical, weights)
        increments = np.linalg.norm(np.diff(curve, axis=0), axis=1)
        cumulative = np.concatenate(([0.0], np.cumsum(increments)))
        cumulative /= cumulative[-1]
        quantiles = (np.arange(count, dtype=float) + 0.5) / count
        return np.column_stack([
            np.interp(quantiles, cumulative, curve[:, column])
            for column in range(2)
        ])
    if objectives == 3 and canonical == "dtlz1":
        indices = np.arange(1, count + 1, dtype=np.int64)
        radius = np.sqrt(_radical_inverse(indices, 2))
        angle = _radical_inverse(indices, 3)
        uv = np.column_stack((radius * (1.0 - angle), radius * angle))
        barycentric = np.column_stack((1.0 - uv.sum(axis=1), uv))
        return 0.5 * barycentric
    if objectives == 3 and canonical in {"dtlz2", "dtlz3", "dtlz4"}:
        indices = np.arange(1, count + 1, dtype=np.int64)
        height = _radical_inverse(indices, 2)
        angle = 0.5 * np.pi * _radical_inverse(indices, 3)
        radius = np.sqrt(np.maximum(1.0 - height * height, 0.0))
        return np.column_stack((
            radius * np.cos(angle),
            radius * np.sin(angle),
            height,
        ))
    if objectives == 4 and canonical in _M4_REGULAR:
        indices = np.arange(1, count + 1, dtype=np.int64)
        uniforms = np.column_stack([
            _radical_inverse(indices, base) for base in (2, 3, 5, 7)
        ])
        uniforms = np.clip(uniforms, 1e-12, 1.0 - 1e-12)
        if canonical == "dtlz1":
            exponential = -np.log(uniforms)
            return 0.5 * exponential / exponential.sum(axis=1, keepdims=True)
        normal = ndtri(uniforms)
        positive = np.abs(normal)
        norms = np.linalg.norm(positive, axis=1, keepdims=True)
        return positive / np.maximum(norms, 1e-15)
    raise PFMetricUnavailable(
        f"no regular equal-area PF reference for {canonical} M={objectives}"
    )


def _voronoi_residual(samples: Array, approximation: Array) -> float:
    reference = np.asarray(samples, dtype=float)
    points = np.asarray(approximation, dtype=float)
    if points.ndim != 2 or reference.ndim != 2 or points.shape[1] != reference.shape[1]:
        raise ValueError("reference and approximation point sets are incompatible")
    counts = np.zeros(len(points), dtype=np.int64)
    for start in range(0, len(reference), 4096):
        batch = reference[start:start + 4096]
        distances = np.sum((batch[:, None, :] - points[None, :, :]) ** 2, axis=2)
        nearest = np.argmin(distances, axis=1)
        counts += np.bincount(nearest, minlength=len(points))
    scaled = len(points) * counts.astype(float) / len(reference)
    return float(np.max(np.abs(scaled - 1.0)))


def pf_area_voronoi_certificate(
    name: str,
    approximation: Array,
    *,
    low_samples: int = 8192,
    high_samples: int = 32768,
) -> dict:
    """Common PF-area Voronoi imbalance for any method's returned point set."""
    points = np.asarray(approximation, dtype=float)
    if points.ndim != 2:
        raise ValueError("approximation must be a two-dimensional point array")
    low = _voronoi_residual(
        _equal_area_reference(name, points.shape[1], low_samples), points,
    )
    high = _voronoi_residual(
        _equal_area_reference(name, points.shape[1], high_samples), points,
    )
    return {
        "status": "independently_evaluated",
        "definition": "max_point_abs(N * PF_area(Voronoi_cell) / total_pf_area - 1)",
        "residual": high,
        "residual_low": low,
        "residual_high": high,
        "residual_refinement_difference": abs(high - low),
        "low_samples": int(low_samples),
        "high_samples": int(high_samples),
        "evaluator_independent_of_all_methods": True,
    }


def _pointset_statistics(reference: Array, approximation: Array) -> dict:
    """Common true-PF-area point-set statistics for one reference resolution."""
    samples = np.asarray(reference, dtype=float)
    points = np.asarray(approximation, dtype=float)
    if samples.ndim != 2 or points.ndim != 2 or samples.shape[1] != points.shape[1]:
        raise ValueError("reference and approximation point sets are incompatible")
    counts = np.zeros(len(points), dtype=np.int64)
    nearest_parts = []
    for start in range(0, len(samples), 4096):
        batch = samples[start:start + 4096]
        distances = np.linalg.norm(
            batch[:, None, :] - points[None, :, :], axis=2,
        )
        assignments = np.argmin(distances, axis=1)
        counts += np.bincount(assignments, minlength=len(points))
        nearest_parts.append(distances[np.arange(len(batch)), assignments])
    nearest = np.concatenate(nearest_parts)
    mass = counts.astype(float) / len(samples)
    relative = len(points) * mass - 1.0
    positive = mass > 0.0
    entropy = -float(np.sum(mass[positive] * np.log(mass[positive])))
    evenness = entropy / np.log(len(points)) if len(points) > 1 else 1.0
    point_to_pf = nearest_distances(points, samples)
    return {
        "mass_max_relative_deviation": float(np.max(np.abs(relative))),
        "mass_mean_absolute_relative_deviation": float(np.mean(np.abs(relative))),
        "mass_rms_relative_deviation": float(np.sqrt(np.mean(relative * relative))),
        "mass_entropy_evenness": float(evenness),
        "empty_voronoi_cells": int(np.count_nonzero(counts == 0)),
        "area_weighted_igd": float(np.mean(nearest)),
        "pf_area_fill_distance": float(np.max(nearest)),
        "pf_area_distance_p95": float(np.quantile(nearest, 0.95)),
        "generational_distance_to_pf": float(np.mean(point_to_pf)),
        "maximum_distance_to_pf": float(np.max(point_to_pf)),
    }


def pf_area_pointset_certificate(
    name: str,
    approximation: Array,
    *,
    low_samples: int = 8192,
    high_samples: int = 32768,
) -> dict:
    """All-method nonuniformity, coverage, and convergence under true PF area."""
    points = np.asarray(approximation, dtype=float)
    if points.ndim != 2 or len(points) == 0 or not np.all(np.isfinite(points)):
        raise ValueError("approximation must be a nonempty finite point array")
    low = _pointset_statistics(
        _equal_area_reference(name, points.shape[1], low_samples), points,
    )
    high = _pointset_statistics(
        _equal_area_reference(name, points.shape[1], high_samples), points,
    )
    refinements = {
        key: abs(float(high[key]) - float(low[key]))
        for key in (
            "mass_max_relative_deviation",
            "mass_mean_absolute_relative_deviation",
            "mass_rms_relative_deviation",
            "mass_entropy_evenness",
            "area_weighted_igd",
            "pf_area_fill_distance",
            "pf_area_distance_p95",
            "generational_distance_to_pf",
            "maximum_distance_to_pf",
        )
    }
    return {
        "status": "independently_evaluated",
        "reference_measure": "analytic_true_pf_area",
        "distance_coordinates": "raw_objectives",
        "returned_points": int(len(points)),
        "low_samples": int(low_samples),
        "high_samples": int(high_samples),
        "uniformity": uniformity(points) if len(points) >= 2 else None,
        "smooth_uniformity_eta20": smooth_uniformity(points, 20.0) if len(points) >= 2 else None,
        "low": low,
        "high": high,
        "refinement_absolute_differences": refinements,
        "evaluator_independent_of_all_methods": True,
    }

