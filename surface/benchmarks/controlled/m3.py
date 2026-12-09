"""Analytic M=3 controlled charts used to validate the shared SURFACE core."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Array = np.ndarray


class ControlledM3Chart:
    name: str

    def objective(self, weights: Array) -> Array:
        raise NotImplementedError

    def exact_decision(self, weights: Array) -> Array:
        raise NotImplementedError

    def solve(self, weights: Array, warm_start: Array | None = None, steps: int | None = None) -> tuple[Array, Array]:
        raise NotImplementedError


@dataclass(frozen=True)
class DTLZ2M3(ControlledM3Chart):
    name: str = "dtlz2_m3_reciprocal_ray"

    def objective(self, weights: Array) -> Array:
        w = np.asarray(weights, dtype=float)
        return w / np.linalg.norm(w, axis=1, keepdims=True)

    def exact_decision(self, weights: Array) -> Array:
        w = np.asarray(weights, dtype=float)
        return np.column_stack((np.arctan2(w[:, 1], w[:, 0]), np.arctan2(w[:, 2], np.hypot(w[:, 0], w[:, 1]))))

    def solve(self, weights: Array, warm_start: Array | None = None, steps: int | None = None) -> tuple[Array, Array]:
        if steps not in (None, 0):
            raise ValueError("DTLZ2 M=3 control has only the analytic exact solver.")
        return self.exact_decision(weights), self.objective(weights)


@dataclass(frozen=True)
class RadialM3(ControlledM3Chart):
    kappa: float
    name: str = "radial_m3"

    def objective(self, weights: Array) -> Array:
        w = np.asarray(weights, dtype=float)
        center = np.full(3, 1.0 / 3.0)
        scale = np.exp(self.kappa * np.sum((w - center) ** 2, axis=1))
        return scale[:, None] * w

    def exact_decision(self, weights: Array) -> Array:
        return np.asarray(weights, dtype=float)[:, :2]

    def solve(self, weights: Array, warm_start: Array | None = None, steps: int | None = None) -> tuple[Array, Array]:
        if steps not in (None, 0):
            raise ValueError("The radial M=3 control is chart-only.")
        return self.exact_decision(weights), self.objective(weights)


@dataclass(frozen=True)
class QuadraticLSM3(ControlledM3Chart):
    name: str = "quadratic_ls_m3"

    @staticmethod
    def centers() -> Array:
        return np.array(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)))

    def exact_decision(self, weights: Array) -> Array:
        return np.asarray(weights, dtype=float) @ self.centers()

    def objective(self, weights: Array) -> Array:
        x = self.exact_decision(weights)
        return 0.5 * np.sum((x[:, None, :] - self.centers()[None, :, :]) ** 2, axis=2)

    def solve(self, weights: Array, warm_start: Array | None = None, steps: int | None = None) -> tuple[Array, Array]:
        target = self.exact_decision(weights)
        if steps is None:
            return target, self.objective(weights)
        x = target.copy() if warm_start is None else np.asarray(warm_start, dtype=float).copy()
        for _ in range(steps):
            x -= 0.5 * (x - target)
        return x, 0.5 * np.sum((x[:, None, :] - self.centers()[None, :, :]) ** 2, axis=2)



def exact_objective_jacobian(chart: ControlledM3Chart, reference_uv: Array, *, delta: float = 0.01) -> Array:
    """Analytic PF-chart Jacobian with respect to reference simplex coordinates.

    This is a controlled-benchmark oracle: it uses derivatives of the known
    analytic charts, never the SURFACE reconstruction.
    """
    from surface.geometry.simplex import trimmed_barycentric_coordinates

    coordinates = np.atleast_2d(np.asarray(reference_uv, dtype=float))
    weights = trimmed_barycentric_coordinates(coordinates, delta)
    scale = 1.0 - 3.0 * delta
    weight_coordinate_jacobian = scale * np.array(((-1.0, -1.0), (1.0, 0.0), (0.0, 1.0)))
    if isinstance(chart, DTLZ2M3):
        norm = np.linalg.norm(weights, axis=1)
        image = weights / norm[:, None]
        derivative = (np.eye(3)[None, :, :] - image[:, :, None] * image[:, None, :]) / norm[:, None, None]
    elif isinstance(chart, RadialM3):
        center = np.full(3, 1.0 / 3.0)
        scale_factor = np.exp(chart.kappa * np.sum((weights - center) ** 2, axis=1))
        derivative = scale_factor[:, None, None] * (
            np.eye(3)[None, :, :] + weights[:, :, None] * (2.0 * chart.kappa * (weights - center))[:, None, :]
        )
    elif isinstance(chart, QuadraticLSM3):
        centers = chart.centers()
        decisions = chart.exact_decision(weights)
        derivative = np.einsum("nmd,qd->nmq", decisions[:, None, :] - centers[None, :, :], centers)
    else:
        raise TypeError(f"no analytic Jacobian is registered for {type(chart).__name__}")
    return np.einsum("nom,mi->noi", derivative, weight_coordinate_jacobian)


def exact_area_factor(chart: ControlledM3Chart, reference_uv: Array, *, delta: float = 0.01) -> Array:
    """Intrinsic PF-area factor from the analytic controlled-chart Jacobian."""
    jacobian = exact_objective_jacobian(chart, reference_uv, delta=delta)
    gram = np.einsum("noi,noj->nij", jacobian, jacobian)
    return np.sqrt(np.maximum(np.linalg.det(gram), 0.0))


def _triangle_integral(function, order: int) -> float:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    first = 0.5 * (nodes + 1.0)
    first_weights = 0.5 * weights
    total = 0.0
    for u, weight_u in zip(first, first_weights):
        second = 0.5 * (nodes + 1.0) * (1.0 - u)
        second_weights = 0.5 * weights * (1.0 - u)
        total += weight_u * float(np.dot(second_weights, function(np.column_stack((np.full(order, u), second)))))
    return total


@dataclass(frozen=True)
class AnalyticAreaDensityM3:
    """Normalized analytic-J density with a recorded quadrature-normalizer check."""

    chart: ControlledM3Chart
    delta: float = 0.01
    quadrature_order: int = 64
    normalizer: float = field(init=False)
    normalization_disagreement: float = field(init=False)

    def __post_init__(self) -> None:
        if self.quadrature_order < 4:
            raise ValueError("analytic density quadrature_order must be at least four")
        normalizer = _triangle_integral(lambda uv: exact_area_factor(self.chart, uv, delta=self.delta), self.quadrature_order)
        refined = _triangle_integral(lambda uv: exact_area_factor(self.chart, uv, delta=self.delta), 2 * self.quadrature_order)
        if not np.isfinite(normalizer) or normalizer <= 0.0:
            raise ValueError("analytic chart has nonpositive or nonfinite area")
        object.__setattr__(self, "normalizer", normalizer)
        object.__setattr__(self, "normalization_disagreement", abs(refined - normalizer) / refined)

    def __call__(self, reference_uv: Array) -> Array:
        return exact_area_factor(self.chart, reference_uv, delta=self.delta) / self.normalizer
def make_m3_chart(name: str, kappa: float = 0.0) -> ControlledM3Chart:
    charts: dict[str, ControlledM3Chart] = {
        "dtlz2_m3": DTLZ2M3(),
        "radial_m3": RadialM3(kappa),
        "quadratic_ls_m3": QuadraticLSM3(),
    }
    try:
        return charts[name]
    except KeyError as exc:
        raise ValueError(f"unknown M=3 controlled chart: {name}") from exc
