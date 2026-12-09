"""Positive, exactly normalized M=3 density representations for SURFACE."""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np
from scipy.stats import qmc

from surface.geometry.simplex import triangular_lattice
from surface.geometry.reconstruction import LocalWendlandP2, area_factor

Array = np.ndarray


def bernstein_lattice(degree: int) -> Array:
    """Return all barycentric M=3 Bernstein lattice points."""
    if degree < 1:
        raise ValueError("Bernstein degree must be positive")
    return np.array(
        [(a / degree, b / degree, (degree - a - b) / degree)
         for a in range(degree + 1) for b in range(degree + 1 - a)],
        dtype=float,
    )


def _multinomial(degree: int, a: int, b: int, c: int) -> float:
    return factorial(degree) / (factorial(a) * factorial(b) * factorial(c))


def _lattice_index(level: int, i: int, j: int) -> int:
    """Index ``(i/level, j/level)`` in ``triangular_lattice(level)`` order."""
    return i * (level + 1) - i * (i - 1) // 2 + j


@dataclass(frozen=True)
class PiecewiseLinearDensityM3:
    """A positive continuous P1 density with exact triangular-cell normalization."""

    level: int
    values: Array
    unnormalized_integral: float

    @classmethod
    def from_area_samples(cls, level: int, areas: Array) -> "PiecewiseLinearDensityM3":
        mesh = triangular_lattice(level)
        raw = np.maximum(np.asarray(areas, dtype=float), 1e-15)
        if raw.shape != (len(mesh.uv),):
            raise ValueError("area sample count does not match the density-cache lattice")
        triangle_values = raw[mesh.triangles]
        coordinate_areas = 0.5 / level**2
        integral = float(np.sum(coordinate_areas * triangle_values.mean(axis=1)))
        if not np.isfinite(integral) or integral <= 0.0:
            raise ValueError("density cache has nonpositive or nonfinite mass")
        return cls(level=level, values=raw / integral, unnormalized_integral=integral)

    def __call__(self, uv: Array) -> Array:
        points = np.atleast_2d(np.asarray(uv, dtype=float))
        if np.any(points < -1e-12) or np.any(points.sum(axis=1) > 1.0 + 1e-12):
            raise ValueError("density evaluated outside the reference simplex")
        out = np.empty(len(points), dtype=float)
        level = self.level
        for row, (u, v) in enumerate(points):
            x = min(max(float(u) * level, 0.0), float(level))
            y = min(max(float(v) * level, 0.0), float(level))
            i = min(int(np.floor(x)), level - 1)
            j = min(int(np.floor(y)), level - 1)
            while i + j >= level:
                if i > 0:
                    i -= 1
                else:
                    j -= 1
            local_u, local_v = x - i, y - j
            a = _lattice_index(level, i, j)
            b = _lattice_index(level, i + 1, j)
            c = _lattice_index(level, i, j + 1)
            if local_u + local_v <= 1.0 + 1e-12 or i + j == level - 1:
                out[row] = ((1.0 - local_u - local_v) * self.values[a]
                            + local_u * self.values[b] + local_v * self.values[c])
            else:
                d = _lattice_index(level, i + 1, j + 1)
                out[row] = ((1.0 - local_v) * self.values[b]
                            + (local_u + local_v - 1.0) * self.values[d]
                            + (1.0 - local_u) * self.values[c])
        return out


@dataclass(frozen=True)
class DampedCacheDensityM3:
    """The explicit damped density sequence used by an M=3 SURFACE run."""

    caches: tuple[PiecewiseLinearDensityM3, ...]
    alpha: float

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("damping must lie in (0, 1]")

    def __call__(self, uv: Array) -> Array:
        points = np.atleast_2d(np.asarray(uv, dtype=float))
        density = np.full(len(points), 2.0, dtype=float)
        for cache in self.caches:
            density = (1.0 - self.alpha) * density + self.alpha * cache(points)
        return density


def _volume_sobol_points_m3(count: int, *, seed: int) -> Array:
    power = int(np.ceil(np.log2(count)))
    uniform = qmc.Sobol(3, scramble=True, seed=seed).random_base2(power)[:count]
    exponential = -np.log(np.clip(uniform, np.finfo(float).tiny, 1.0))
    barycentric = exponential / exponential.sum(axis=1, keepdims=True)
    return barycentric[:, 1:]


@dataclass(frozen=True)
class ContinuousReconstructionDensityM3:
    """Damped normalized PF-area densities evaluated from smooth charts directly."""

    reconstructions: tuple[LocalWendlandP2, ...]
    normalizers: tuple[float, ...]
    normalization_disagreements: tuple[float, ...]
    alpha: float
    finite_difference_step: float
    floor: float = 1.0e-15

    @classmethod
    def empty(cls, *, alpha: float, finite_difference_step: float) -> "ContinuousReconstructionDensityM3":
        if not 0.0 < alpha <= 1.0 or finite_difference_step <= 0.0:
            raise ValueError("invalid continuous M=3 density settings")
        return cls((), (), (), alpha, finite_difference_step)

    def append(
        self, reconstruction: LocalWendlandP2, *, samples: int, seed: int,
    ) -> "ContinuousReconstructionDensityM3":
        if samples < 2:
            raise ValueError("continuous density normalization requires at least two points")
        training = _volume_sobol_points_m3(samples, seed=seed)
        raw = np.maximum(
            area_factor(reconstruction, training, self.finite_difference_step),
            self.floor,
        )
        integral = float(np.mean(raw) / 2.0)
        if not np.isfinite(integral) or integral <= 0.0:
            raise ValueError("continuous M=3 density has invalid normalization")
        heldout = _volume_sobol_points_m3(samples, seed=seed + 1)
        check = np.maximum(
            area_factor(reconstruction, heldout, self.finite_difference_step),
            self.floor,
        )
        disagreement = abs(float(np.mean(check) / (2.0 * integral)) - 1.0)
        return ContinuousReconstructionDensityM3(
            self.reconstructions + (reconstruction,),
            self.normalizers + (integral,),
            self.normalization_disagreements + (disagreement,),
            self.alpha, self.finite_difference_step, self.floor,
        )

    def __call__(self, uv: Array) -> Array:
        points = np.atleast_2d(np.asarray(uv, dtype=float))
        density = np.full(len(points), 2.0)
        for reconstruction, normalizer in zip(self.reconstructions, self.normalizers):
            raw = np.maximum(
                area_factor(reconstruction, points, self.finite_difference_step),
                self.floor,
            )
            density = (1.0 - self.alpha) * density + self.alpha * raw / normalizer
        return density

    def normalization_error(self, *, samples: int, seed: int) -> float:
        points = _volume_sobol_points_m3(samples, seed=seed)
        return abs(float(np.mean(self(points)) / 2.0) - 1.0)



@dataclass(frozen=True)
class BernsteinDensityM3:
    """Positive degree-p Bernstein density with the manuscript's exact normalizer."""

    degree: int
    coefficients: Array
    normalizer: float

    @classmethod
    def from_area_samples(cls, degree: int, areas: Array) -> "BernsteinDensityM3":
        values = np.maximum(np.asarray(areas, dtype=float), 1e-15)
        expected = (degree + 1) * (degree + 2) // 2
        if values.shape != (expected,):
            raise ValueError("area sample count does not match Bernstein lattice")
        normalizer = 0.5 * float(values.mean())
        return cls(degree=degree, coefficients=values, normalizer=normalizer)

    def __call__(self, uv: Array) -> Array:
        points = np.atleast_2d(np.asarray(uv, dtype=float))
        lam0 = 1.0 - points[:, 0] - points[:, 1]
        lam1, lam2 = points[:, 0], points[:, 1]
        if np.any(lam0 < -1e-12) or np.any(lam1 < -1e-12) or np.any(lam2 < -1e-12):
            raise ValueError("density evaluated outside the reference simplex")
        out = np.zeros(len(points), dtype=float)
        index = 0
        for a in range(self.degree + 1):
            for b in range(self.degree + 1 - a):
                c = self.degree - a - b
                out += (self.coefficients[index] * _multinomial(self.degree, a, b, c)
                        * lam0**a * lam1**b * lam2**c)
                index += 1
        return out / self.normalizer
