"""Objective-chart protocol and independent numerical Jacobian utilities."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

Array = np.ndarray


@runtime_checkable
class ObjectiveChart(Protocol):
    """A sampled chart from intrinsic preference coordinates to objectives."""

    def objective(self, coordinates: Array) -> Array: ...


def finite_difference_jacobian(chart: ObjectiveChart, coordinates: Array, *, step: float = 1e-5) -> Array:
    """Central-difference chart Jacobian of shape ``(n, objectives, intrinsic)``.

    This routine intentionally does not share production reconstruction code;
    it is suitable for independent analytic-control diagnostics away from a
    chart boundary.  Boundary-aware evaluators must supply their own rule.
    """
    points = np.atleast_2d(np.asarray(coordinates, dtype=float))
    if step <= 0.0 or not np.isfinite(step):
        raise ValueError("step must be finite and positive")
    baseline = np.asarray(chart.objective(points), dtype=float)
    if baseline.ndim != 2 or baseline.shape[0] != len(points):
        raise ValueError("chart objective must return shape (n_points, objectives)")
    jacobian = np.empty((len(points), baseline.shape[1], points.shape[1]), dtype=float)
    for axis in range(points.shape[1]):
        offset = np.zeros_like(points)
        offset[:, axis] = step
        upper = np.asarray(chart.objective(points + offset), dtype=float)
        lower = np.asarray(chart.objective(points - offset), dtype=float)
        jacobian[:, :, axis] = (upper - lower) / (2.0 * step)
    return jacobian


def area_density_from_jacobian(jacobian: Array) -> Array:
    """Intrinsic area/arc-length factor ``sqrt(det(J.T @ J))``."""
    values = np.asarray(jacobian, dtype=float)
    if values.ndim != 3:
        raise ValueError("jacobian must have shape (n_points, objectives, intrinsic)")
    gram = np.einsum("noi,noj->nij", values, values)
    determinants = np.linalg.det(gram)
    if np.any(determinants < -1e-10):
        raise ValueError("Jacobian Gram determinant is negative beyond roundoff")
    return np.sqrt(np.maximum(determinants, 0.0))
