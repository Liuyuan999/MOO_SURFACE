"""Reusable preference profiles and analytic target densities for M=3."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from surface.benchmarks.controlled.m3 import (
    AnalyticAreaDensityM3,
    ControlledM3Chart,
    _triangle_integral,
)
from surface.geometry.simplex import trimmed_barycentric_coordinates

Array = np.ndarray
PreferenceProfile = Callable[[Array], Array]


@dataclass(frozen=True)
class ConstantProfile:
    """The theta=1 profile; kept explicit for reduction tests."""

    def __call__(self, objectives: Array) -> Array:
        return np.ones(len(np.atleast_2d(objectives)), dtype=float)


@dataclass(frozen=True)
class FocusedGaussianProfile:
    """Pure Gaussian preference profile in objective/PF space."""

    center: Array
    sigma: float
    amplitude: float = 1.0

    def __post_init__(self) -> None:
        center = np.asarray(self.center, dtype=float)
        if center.shape != (3,) or not np.all(np.isfinite(center)):
            raise ValueError("focused profile center must have shape (3,)")
        if self.sigma <= 0.0 or self.amplitude <= 0.0:
            raise ValueError("focused profile sigma/amplitude are invalid")
        object.__setattr__(self, "center", center)

    def __call__(self, objectives: Array) -> Array:
        values = np.atleast_2d(np.asarray(objectives, dtype=float))
        squared = np.sum((values - self.center[None, :]) ** 2, axis=1)
        return self.amplitude * np.exp(-squared / (2.0 * self.sigma ** 2))


def analytic_pf_diameter(
    chart: ControlledM3Chart, *, delta: float, level: int = 96,
) -> float:
    """Estimate the analytic PF diameter on a deterministic simplex lattice."""
    from surface.geometry.simplex import triangular_lattice

    mesh = triangular_lattice(level)
    objectives = chart.objective(trimmed_barycentric_coordinates(mesh.uv, delta))
    diameter = 0.0
    for start in range(0, len(objectives), 1024):
        distances = np.linalg.norm(
            objectives[start:start + 1024, None, :] - objectives[None, :, :], axis=2,
        )
        diameter = max(diameter, float(np.max(distances)))
    return diameter


@dataclass(frozen=True)
class PreferenceWeightedAnalyticDensityM3:
    """Normalized analytic target rho_theta proportional to theta(PF) J."""

    chart: ControlledM3Chart
    profile: PreferenceProfile
    delta: float = 0.01
    quadrature_order: int = 64
    area_density: AnalyticAreaDensityM3 = field(init=False)
    normalizer: float = field(init=False)
    normalization_disagreement: float = field(init=False)

    def __post_init__(self) -> None:
        area_density = AnalyticAreaDensityM3(
            self.chart, delta=self.delta, quadrature_order=self.quadrature_order,
        )

        def raw(uv: Array) -> Array:
            weights = trimmed_barycentric_coordinates(uv, self.delta)
            return np.asarray(self.profile(self.chart.objective(weights))) * (
                area_density(uv) * area_density.normalizer
            )

        normalizer = _triangle_integral(raw, self.quadrature_order)
        refined = _triangle_integral(raw, 2 * self.quadrature_order)
        if not np.isfinite(normalizer) or normalizer <= 0.0:
            raise ValueError("preference-weighted analytic density is invalid")
        object.__setattr__(self, "area_density", area_density)
        object.__setattr__(self, "normalizer", normalizer)
        object.__setattr__(self, "normalization_disagreement", abs(refined - normalizer) / refined)

    def __call__(self, uv: Array) -> Array:
        points = np.atleast_2d(np.asarray(uv, dtype=float))
        weights = trimmed_barycentric_coordinates(points, self.delta)
        values = self.profile(self.chart.objective(weights)) * (
            self.area_density(points) * self.area_density.normalizer
        )
        return values / self.normalizer

