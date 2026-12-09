"""Positive sampled density caches for high-dimensional SURFACE transport."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import factorial

import numpy as np
from scipy.spatial import cKDTree

from surface.geometry.reconstruction_nd import LocalWendlandP2ND, area_factor_nd
from surface.transport.bernstein_moser_nd import simplex_points

Array = np.ndarray


@dataclass
class SampledShepardDensityND:
    centers: Array
    values: Array
    objectives: int
    neighbors: int
    unnormalized_mean: float
    _tree: cKDTree = field(repr=False)

    @classmethod
    def from_area_samples(
        cls,
        centers: Array,
        areas: Array,
        *,
        objectives: int,
        neighbors: int = 12,
    ) -> "SampledShepardDensityND":
        points = np.asarray(centers, dtype=float)
        raw = np.maximum(np.asarray(areas, dtype=float), 1e-15)
        if points.ndim != 2 or points.shape != (len(raw), objectives - 1):
            raise ValueError("density centers do not match the simplex dimension")
        if neighbors < 1 or neighbors > len(points):
            raise ValueError("invalid Shepard neighbor count")
        mean = float(np.mean(raw))
        if not np.isfinite(mean) or mean <= 0.0:
            raise ValueError("density cache has invalid mass")
        uniform = float(factorial(objectives - 1))
        return cls(
            centers=points,
            values=uniform * raw / mean,
            objectives=objectives,
            neighbors=neighbors,
            unnormalized_mean=mean,
            _tree=cKDTree(points),
        )

    def interpolation(self, points: Array) -> tuple[Array, Array]:
        query = np.atleast_2d(np.asarray(points, dtype=float))
        if query.shape[1] != self.objectives - 1:
            raise ValueError("density query has the wrong simplex dimension")
        barycentric = np.column_stack((1.0 - query.sum(axis=1), query))
        if np.min(barycentric) < -1e-5:
            raise ValueError("density evaluated outside the simplex")
        distances, indices = self._tree.query(query, k=self.neighbors)
        distances = np.atleast_2d(distances)
        indices = np.atleast_2d(indices)
        if len(query) == 1 and distances.shape[0] != 1:
            distances = distances.T
            indices = indices.T
        weights = 1.0 / np.maximum(distances, 1e-12) ** 2
        exact = distances <= 1e-12
        rows = np.any(exact, axis=1)
        if np.any(rows):
            weights[rows] = exact[rows]
        weights /= weights.sum(axis=1, keepdims=True)
        return indices, weights

    def __call__(self, points: Array) -> Array:
        indices, weights = self.interpolation(points)
        return np.sum(weights * self.values[indices], axis=1)


@dataclass(frozen=True)
class DampedSampledDensityND:
    caches: tuple[SampledShepardDensityND, ...]
    alpha: float
    objectives: int

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("damping must lie in (0,1]")
        if any(cache.objectives != self.objectives for cache in self.caches):
            raise ValueError("density cache dimensions differ")
        if self.caches and any(
            cache.centers.shape != self.caches[0].centers.shape
            or not np.array_equal(cache.centers, self.caches[0].centers)
            for cache in self.caches[1:]
        ):
            raise ValueError("damped high-dimensional caches must share centers")

    def __call__(self, points: Array) -> Array:
        query = np.atleast_2d(np.asarray(points, dtype=float))
        uniform = float(factorial(self.objectives - 1))
        if not self.caches:
            return np.full(len(query), uniform)
        indices, weights = self.caches[0].interpolation(query)
        cache_values = np.stack([
            np.sum(weights * cache.values[indices], axis=1)
            for cache in self.caches
        ])
        decay = 1.0 - self.alpha
        powers = decay ** np.arange(len(self.caches) - 1, -1, -1)
        return decay ** len(self.caches) * uniform + self.alpha * np.sum(
            powers[:, None] * cache_values, axis=0,
        )


@dataclass(frozen=True)
class ContinuousReconstructionDensityND:
    """Direct damped density from continuous ND chart reconstructions."""

    reconstructions: tuple[LocalWendlandP2ND, ...]
    normalizers: tuple[float, ...]
    normalization_disagreements: tuple[float, ...]
    alpha: float
    objectives: int
    finite_difference_step: float

    @classmethod
    def empty(
        cls, *, alpha: float, objectives: int, finite_difference_step: float,
    ) -> "ContinuousReconstructionDensityND":
        return cls((), (), (), alpha, objectives, finite_difference_step)

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0 or self.objectives < 2:
            raise ValueError("invalid continuous ND density settings")
        if self.finite_difference_step <= 0.0:
            raise ValueError("finite-difference step must be positive")
        if not (
            len(self.reconstructions) == len(self.normalizers)
            == len(self.normalization_disagreements)
        ):
            raise ValueError("continuous ND density histories differ")

    def _raw(self, reconstruction: LocalWendlandP2ND, points: Array) -> Array:
        return np.maximum(
            area_factor_nd(reconstruction, points, self.finite_difference_step),
            1.0e-15,
        )

    def append(
        self, reconstruction: LocalWendlandP2ND, *, samples: int, seed: int,
    ) -> "ContinuousReconstructionDensityND":
        calibration = simplex_points(samples, self.objectives, seed=seed)
        raw = self._raw(reconstruction, calibration)
        normalizer = float(np.mean(raw) / factorial(self.objectives - 1))
        if not np.isfinite(normalizer) or normalizer <= 0.0:
            raise ValueError("continuous ND density has invalid normalization")
        heldout = simplex_points(samples, self.objectives, seed=seed + 1)
        disagreement = abs(
            float(np.mean(self._raw(reconstruction, heldout) / normalizer)
                  / factorial(self.objectives - 1)) - 1.0
        )
        return ContinuousReconstructionDensityND(
            self.reconstructions + (reconstruction,),
            self.normalizers + (normalizer,),
            self.normalization_disagreements + (disagreement,),
            self.alpha,
            self.objectives,
            self.finite_difference_step,
        )

    def __call__(self, points: Array) -> Array:
        query = np.atleast_2d(np.asarray(points, dtype=float))
        uniform = float(factorial(self.objectives - 1))
        if not self.reconstructions:
            return np.full(len(query), uniform)
        components = np.stack([
            self._raw(reconstruction, query) / normalizer
            for reconstruction, normalizer in zip(
                self.reconstructions, self.normalizers,
            )
        ])
        decay = 1.0 - self.alpha
        powers = decay ** np.arange(len(components) - 1, -1, -1)
        return decay ** len(components) * uniform + self.alpha * np.sum(
            powers[:, None] * components, axis=0,
        )

    def normalization_error(self, *, samples: int, seed: int) -> float:
        probes = simplex_points(samples, self.objectives, seed=seed)
        return abs(
            float(np.mean(self(probes)) / factorial(self.objectives - 1)) - 1.0
        )
