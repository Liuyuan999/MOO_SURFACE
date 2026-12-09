"""Metrics for disconnected and intrinsically degenerate stress fronts.

These diagnostics deliberately avoid assigning an ambient PF-area residual to
fronts that are disconnected or have intrinsic dimension below ``M - 1``.
Component labels must come from a benchmark-specific analytic construction or
an explicitly frozen reference artifact; they are never inferred from a
compared method's output.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from surface.evaluation.common import fill_distance, inverted_generational_distance

Array = np.ndarray


def _points(values: Array, name: str) -> Array:
    points = np.asarray(values, dtype=float)
    if points.ndim != 2 or len(points) == 0 or not np.all(np.isfinite(points)):
        raise ValueError(f"{name} must be a nonempty finite point matrix")
    return points


DISCONNECTED_INTERVALS = {
    "zdt3": (
        (0.0, 0.0830015349),
        (0.1822287280, 0.2577623634),
        (0.4093136748, 0.4538821041),
        (0.6183967944, 0.6525117038),
        (0.8233317983, 0.8518328654),
    ),
    "dtlz7": ((0.0, 0.251412), (0.631627, 0.859401)),
}


def disconnected_component_labels(problem_name: str, reference: Array) -> Array:
    """Assign analytic component labels independent of an algorithm's output."""
    points = _points(reference, "reference")
    name = problem_name.lower()
    if name == "zdt3":
        if points.shape[1] != 2:
            raise ValueError("ZDT3 component labels require two objectives")
        intervals = np.asarray(DISCONNECTED_INTERVALS[name], dtype=float)
        coordinate = points[:, 0, None]
        distances = np.maximum(
            np.maximum(intervals[None, :, 0] - coordinate, 0.0),
            np.maximum(coordinate - intervals[None, :, 1], 0.0),
        )
        return np.argmin(distances, axis=1).astype(int)
    if name == "dtlz7":
        intervals = np.asarray(DISCONNECTED_INTERVALS[name], dtype=float)
        labels = np.zeros(len(points), dtype=int)
        for axis in range(points.shape[1] - 1):
            coordinate = points[:, axis, None]
            distances = np.maximum(
                np.maximum(intervals[None, :, 0] - coordinate, 0.0),
                np.maximum(coordinate - intervals[None, :, 1], 0.0),
            )
            branch = np.argmin(distances, axis=1)
            labels += branch.astype(int) << axis
        return labels
    raise ValueError(f"no analytic disconnected-component labels for {problem_name}")

@dataclass(frozen=True)
class IntrinsicDimensionDiagnostics:
    expected_dimension: int
    neighbor_count: int
    evaluated_points: int
    minimum_retained_singular_value: float
    maximum_normal_to_tangent_ratio: float
    minimum_local_rank: int
    maximum_local_rank: int
    rank_consistent: bool


def local_intrinsic_dimension_diagnostics(
    reference: Array,
    *,
    expected_dimension: int,
    neighbors: int = 12,
    relative_threshold: float = 0.08,
) -> IntrinsicDimensionDiagnostics:
    """Estimate local tangent rank from frozen-reference neighborhoods.

    The rank is the number of centered-neighborhood singular values exceeding
    ``relative_threshold`` times the largest singular value.  The reported
    normal/tangent ratio compares the first discarded value with the smallest
    retained value.  It is a diagnostic, not a proof of manifold dimension.
    """
    points = _points(reference, "reference")
    if not 1 <= expected_dimension < points.shape[1]:
        raise ValueError("expected_dimension must lie in [1, objectives-1]")
    if not 0.0 < relative_threshold < 1.0:
        raise ValueError("relative_threshold must lie in (0,1)")
    count = min(int(neighbors), len(points) - 1)
    if count <= expected_dimension:
        raise ValueError("not enough reference points for the requested local rank")
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    ranks, retained, ratios = [], [], []
    for index in range(len(points)):
        indices = np.argpartition(distances[index], count)[:count]
        neighborhood = points[indices]
        centered = neighborhood - neighborhood.mean(axis=0, keepdims=True)
        singular = np.linalg.svd(centered, compute_uv=False)
        scale = max(float(singular[0]), np.finfo(float).tiny)
        rank = int(np.sum(singular > relative_threshold * scale))
        ranks.append(rank)
        retained.append(float(singular[expected_dimension - 1]))
        discarded = (
            float(singular[expected_dimension])
            if expected_dimension < len(singular) else 0.0
        )
        ratios.append(discarded / max(retained[-1], np.finfo(float).tiny))
    return IntrinsicDimensionDiagnostics(
        expected_dimension=expected_dimension,
        neighbor_count=count,
        evaluated_points=len(points),
        minimum_retained_singular_value=min(retained),
        maximum_normal_to_tangent_ratio=max(ratios),
        minimum_local_rank=min(ranks),
        maximum_local_rank=max(ranks),
        rank_consistent=all(rank == expected_dimension for rank in ranks),
    )


def componentwise_set_metrics(
    approximation: Array,
    reference: Array,
    component_labels: Array,
    *,
    coverage_tolerance: float = 0.05,
) -> dict:
    """Evaluate every declared disconnected reference component separately."""
    samples = _points(approximation, "approximation")
    targets = _points(reference, "reference")
    labels = np.asarray(component_labels)
    if samples.shape[1] != targets.shape[1]:
        raise ValueError("approximation and reference dimensions differ")
    if labels.ndim != 1 or len(labels) != len(targets):
        raise ValueError("component_labels must give one label per reference point")
    if coverage_tolerance <= 0.0:
        raise ValueError("coverage_tolerance must be positive")
    rows = []
    for label in np.unique(labels):
        component = targets[labels == label]
        distances = np.linalg.norm(
            component[:, None, :] - samples[None, :, :], axis=2,
        ).min(axis=1)
        rows.append({
            "component": label.item() if hasattr(label, "item") else label,
            "reference_points": len(component),
            "igd": inverted_generational_distance(samples, component),
            "fill_distance": fill_distance(samples, component),
            "coverage": float(np.mean(distances <= coverage_tolerance)),
            "covered": bool(np.any(distances <= coverage_tolerance)),
        })
    return {
        "components": rows,
        "component_count": len(rows),
        "covered_components": sum(int(row["covered"]) for row in rows),
        "all_components_covered": all(row["covered"] for row in rows),
        "worst_component_igd": max(float(row["igd"]) for row in rows),
        "worst_component_fill_distance": max(
            float(row["fill_distance"]) for row in rows
        ),
        "minimum_component_coverage": min(float(row["coverage"]) for row in rows),
        "coverage_tolerance": coverage_tolerance,
        "pf_area_residual_applicable": False,
    }


def degenerate_front_metrics(
    approximation: Array,
    reference: Array,
    *,
    intrinsic_dimension: int,
    neighbors: int = 12,
    relative_threshold: float = 0.08,
) -> dict:
    """Set metrics plus local-rank diagnostics for a degenerate connected PF."""
    samples = _points(approximation, "approximation")
    targets = _points(reference, "reference")
    diagnostics = local_intrinsic_dimension_diagnostics(
        targets,
        expected_dimension=intrinsic_dimension,
        neighbors=neighbors,
        relative_threshold=relative_threshold,
    )
    return {
        "igd": inverted_generational_distance(samples, targets),
        "fill_distance": fill_distance(samples, targets),
        "intrinsic_dimension": asdict(diagnostics),
        "pf_area_residual_applicable": intrinsic_dimension == targets.shape[1] - 1,
        "interpretation": (
            "intrinsic set-quality diagnostic; no ambient PF-area residual"
            if intrinsic_dimension < targets.shape[1] - 1
            else "full-dimensional connected-front diagnostic"
        ),
    }
