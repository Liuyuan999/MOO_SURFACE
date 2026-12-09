"""Independent triangular Rosenblatt reference transport for M=3 controls.

This module is intentionally separate from the Bernstein--Moser production
transport. It provides a deterministic, high-resolution reference map for the
oracle-transport rung of controlled experiments. It is a numerical reference,
not an exact symbolic map, and its quadrature and inversion resolutions must
therefore be frozen in the run configuration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

Array = np.ndarray
Density = Callable[[Array], Array]


@dataclass
class TriangleRosenblattReference:
    """Map uniform mass on the unit triangle to a supplied unit-mass density.

    The source coordinates (u, v) are converted to their Rosenblatt uniforms,
    then inverted under the target density. This construction maps each edge
    to itself and fixes all three corners. Marginal inversion uses a frozen
    tabulation; conditional inversion uses fixed Gauss--Legendre quadrature
    and bisection.
    """

    density: Density
    marginal_grid_size: int = 4097
    quadrature_order: int = 32
    inverse_iterations: int = 48
    normalization_mass: float = field(init=False)
    minimum_marginal: float = field(init=False)

    def __post_init__(self) -> None:
        if self.marginal_grid_size < 65 or self.quadrature_order < 4:
            raise ValueError("reference transport resolution is too small")
        if self.inverse_iterations < 8:
            raise ValueError("reference transport needs at least eight bisection iterations")
        nodes, weights = np.polynomial.legendre.leggauss(self.quadrature_order)
        self._unit_nodes = 0.5 * (nodes + 1.0)
        self._unit_weights = 0.5 * weights
        self._x_grid = np.linspace(0.0, 1.0, self.marginal_grid_size)
        marginal = self._integrate_vertical(self._x_grid, np.ones_like(self._x_grid))
        if np.any(~np.isfinite(marginal)) or np.any(marginal[:-1] <= 0.0):
            raise ValueError("target density has a nonpositive or nonfinite marginal")
        dx = np.diff(self._x_grid)
        cumulative = np.concatenate((
            np.array((0.0,)),
            np.cumsum(0.5 * (marginal[:-1] + marginal[1:]) * dx),
        ))
        mass = float(cumulative[-1])
        if not np.isfinite(mass) or mass <= 0.0:
            raise ValueError("target density has nonpositive or nonfinite mass")
        self.normalization_mass = mass
        self.minimum_marginal = float(marginal[:-1].min())
        self._marginal = marginal
        self._cdf = cumulative / mass

    def _integrate_vertical(self, x: Array, upper_fraction: Array) -> Array:
        x_values = np.asarray(x, dtype=float).reshape(-1)
        fractions = np.asarray(upper_fraction, dtype=float).reshape(-1)
        if x_values.shape != fractions.shape:
            raise ValueError("x and upper_fraction must align")
        heights = np.maximum(1.0 - x_values, 0.0) * np.clip(fractions, 0.0, 1.0)
        y = heights[:, None] * self._unit_nodes[None, :]
        points = np.column_stack((
            np.repeat(x_values, self.quadrature_order),
            y.reshape(-1),
        ))
        values = np.asarray(self.density(points), dtype=float).reshape(
            len(x_values), self.quadrature_order,
        )
        return heights * (values @ self._unit_weights)

    def apply(self, uv: Array) -> Array:
        points = np.atleast_2d(np.asarray(uv, dtype=float))
        if points.shape[1] != 2 or np.any(~np.isfinite(points)):
            raise ValueError("reference points must be finite with shape (n, 2)")
        u, v = points[:, 0], points[:, 1]
        if np.any(u < -1e-12) or np.any(v < -1e-12) or np.any(u + v > 1.0 + 1e-12):
            raise ValueError("reference points lie outside the unit triangle")
        u = np.clip(u, 0.0, 1.0)
        v = np.clip(v, 0.0, 1.0 - u)

        # The first Rosenblatt coordinate for the uniform triangle has CDF
        # F_U(u)=2u-u^2. The conditional coordinate is uniform on [0,1-u].
        first_uniform = 2.0 * u - u * u
        second_uniform = np.divide(
            v, 1.0 - u, out=np.zeros_like(v), where=(1.0 - u) > 1e-15,
        )
        second_uniform = np.clip(second_uniform, 0.0, 1.0)
        target_x = np.interp(first_uniform, self._cdf, self._x_grid)
        target_height = np.maximum(1.0 - target_x, 0.0)

        low = np.zeros(len(points), dtype=float)
        high = np.ones(len(points), dtype=float)
        target_marginal = self._integrate_vertical(target_x, np.ones(len(points)))
        active = target_height > 1e-15
        for _ in range(self.inverse_iterations):
            middle = 0.5 * (low + high)
            conditional = np.divide(
                self._integrate_vertical(target_x, middle),
                target_marginal,
                out=np.zeros_like(middle),
                where=target_marginal > 0.0,
            )
            below = conditional < second_uniform
            low = np.where(active & below, middle, low)
            high = np.where(active & ~below, middle, high)
        fraction = 0.5 * (low + high)
        fraction[second_uniform <= 1e-15] = 0.0
        fraction[second_uniform >= 1.0 - 1e-15] = 1.0
        target_y = target_height * fraction
        transported = np.column_stack((target_x, target_y))
        transported[np.isclose(u, 0.0, atol=1e-15), 0] = 0.0
        return transported

    __call__ = apply
