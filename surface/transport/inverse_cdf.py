"""One-dimensional normalized-density and inverse-CDF transport primitives."""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def trapezoid_cdf(grid: Array, density: Array) -> Array:
    coordinates = np.asarray(grid, dtype=float)
    values = np.maximum(np.asarray(density, dtype=float), 1e-15)
    if coordinates.ndim != 1 or values.shape != coordinates.shape or len(coordinates) < 2:
        raise ValueError("grid and density must be aligned one-dimensional arrays of length at least two")
    if not np.all(np.diff(coordinates) > 0.0):
        raise ValueError("inverse-CDF grid must be strictly increasing")
    increments = 0.5 * (values[1:] + values[:-1]) * np.diff(coordinates)
    cdf = np.concatenate(([0.0], np.cumsum(increments)))
    return cdf / cdf[-1]


def inverse_cdf(grid: Array, density: Array, quantiles: Array) -> Array:
    requested = np.asarray(quantiles, dtype=float)
    if np.any(requested < 0.0) or np.any(requested > 1.0):
        raise ValueError("quantiles must lie in [0, 1]")
    return np.interp(requested, trapezoid_cdf(grid, density), np.asarray(grid, dtype=float))
