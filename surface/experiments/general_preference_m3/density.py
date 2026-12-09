"""Preference-weighted positive density construction for the new experiment."""

from __future__ import annotations

import numpy as np

from surface.geometry.reconstruction import LocalWendlandP2, area_factor
from surface.geometry.simplex import triangular_lattice
from surface.transport.density import (
    BernsteinDensityM3,
    DampedCacheDensityM3,
    PiecewiseLinearDensityM3,
    bernstein_lattice,
)


def bernstein_preference_density(
    reconstruction: LocalWendlandP2,
    profile,
    *, degree: int, derivative_step: float,
) -> BernsteinDensityM3:
    """Build B_p[theta(P_t) J_{P_t}] with positive Bernstein coefficients."""
    lattice = bernstein_lattice(degree)
    uv = lattice[:, 1:]
    chart_values = reconstruction.evaluate(uv)
    raw = np.maximum(
        np.asarray(profile(chart_values), dtype=float)
        * area_factor(reconstruction, uv, derivative_step),
        1.0e-15,
    )
    return BernsteinDensityM3.from_area_samples(degree, raw)


def piecewise_preference_density(
    reconstruction: LocalWendlandP2,
    profile,
    *, level: int, derivative_step: float,
) -> PiecewiseLinearDensityM3:
    """Compatibility path used for the theta=1 reduction check."""
    mesh = triangular_lattice(level)
    raw = np.maximum(
        np.asarray(profile(reconstruction.evaluate(mesh.uv)), dtype=float)
        * area_factor(reconstruction, mesh.uv, derivative_step),
        1.0e-15,
    )
    return PiecewiseLinearDensityM3.from_area_samples(level, raw)


def damp_density(previous, new_density, alpha: float) -> DampedCacheDensityM3:
    """Apply the existing SURFACE density damping sequence."""
    caches = tuple(previous) + (new_density,)
    return DampedCacheDensityM3(caches, alpha)

