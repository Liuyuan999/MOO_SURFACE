"""Dimension-general local P2/Wendland chart reconstruction for M>=4."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import permutations
import os

import numpy as np

Array = np.ndarray
M4_PERMUTATIONS = tuple(np.asarray(item, dtype=int) for item in permutations(range(4)))


def polynomial_p2(points: Array) -> Array:
    points = np.atleast_2d(np.asarray(points, dtype=float))
    columns = [np.ones(len(points))]
    columns.extend(points[:, axis] for axis in range(points.shape[1]))
    columns.extend(points[:, i] * points[:, j] for i in range(points.shape[1]) for j in range(i, points.shape[1]))
    return np.column_stack(columns)


def _kernel(radius: Array) -> Array:
    r = np.clip(radius, 0.0, 1.0)
    return (1.0 - r) ** 8 * (32.0 * r**3 + 25.0 * r**2 + 8.0 * r + 1.0)


@dataclass
class LocalWendlandP2ND:
    nodes: Array
    values: Array
    stencil_size: int = 21
    support_multiple: float = 3.0

    def __post_init__(self) -> None:
        self.nodes = np.asarray(self.nodes, dtype=float)
        self.values = np.asarray(self.values, dtype=float)
        if self.nodes.ndim != 2 or self.values.ndim != 2 or len(self.nodes) != len(self.values):
            raise ValueError("nodes and values must be aligned two-dimensional arrays")
        self.dimension = self.nodes.shape[1]
        self.polynomial_size = (self.dimension + 1) * (self.dimension + 2) // 2
        if len(self.nodes) < self.polynomial_size or self.stencil_size < self.polynomial_size:
            raise ValueError("insufficient samples for dimension-general P2 augmentation")
        workers = max(1, int(os.environ.get("SURFACE_RECONSTRUCTION_WORKERS", "1")))
        if workers == 1 or len(self.nodes) < 2:
            self._patches = [self._build_patch(index) for index in range(len(self.nodes))]
        else:
            with ThreadPoolExecutor(max_workers=min(workers, len(self.nodes))) as executor:
                self._patches = list(executor.map(self._build_patch, range(len(self.nodes))))
        self._radii = np.asarray([patch[3] for patch in self._patches])

    def _build_patch(self, center_index: int):
        center = self.nodes[center_index]
        distances = np.linalg.norm(self.nodes - center, axis=1)
        count = min(self.stencil_size, len(self.nodes))
        order = np.argsort(distances, kind="stable")
        # Expand deterministically until the quadratic polynomial block is full rank.
        while count <= len(self.nodes):
            ids = order[:count]
            if np.linalg.matrix_rank(polynomial_p2(self.nodes[ids])) == self.polynomial_size:
                break
            count += 1
        if count > len(self.nodes):
            raise ValueError("local stencil is not P2-unisolvent")
        kth = float(distances[ids].max())
        patch_radius = max(1.05 * kth, 1e-12)
        ids = np.flatnonzero(distances <= patch_radius)
        nodes, values = self.nodes[ids], self.values[ids]
        nonzero = distances[ids][distances[ids] > 1e-14]
        rbf_radius = self.support_multiple * max(float(np.median(nonzero)), 1e-12)
        kernel = _kernel(np.linalg.norm(nodes[:, None] - nodes[None, :], axis=2) / rbf_radius)
        poly = polynomial_p2(nodes)
        system = np.block([[kernel, poly], [poly.T, np.zeros((self.polynomial_size, self.polynomial_size))]])
        coefficients = np.linalg.solve(system, np.vstack((values, np.zeros((self.polynomial_size, values.shape[1])))))
        return nodes, coefficients, rbf_radius, patch_radius

    def _local_value(self, point: Array, patch) -> Array:
        nodes, coefficients, rbf_radius, _ = patch
        design = np.concatenate((_kernel(np.linalg.norm(nodes - point, axis=1) / rbf_radius), polynomial_p2(point[None])[0]))
        return design @ coefficients

    def evaluate(self, points: Array) -> Array:
        points = np.atleast_2d(np.asarray(points, dtype=float))
        if points.shape[1] != self.dimension:
            raise ValueError("evaluation points have the wrong intrinsic dimension")
        output = np.zeros((len(points), self.values.shape[1]))
        normalization = np.zeros(len(points))
        for index, patch in enumerate(self._patches):
            distances = np.linalg.norm(points - self.nodes[index], axis=1)
            active = np.flatnonzero(distances < self._radii[index])
            if not len(active):
                continue
            nodes, coefficients, rbf_radius, _ = patch
            query = points[active]
            design = np.column_stack((
                _kernel(np.linalg.norm(query[:, None, :] - nodes[None, :, :], axis=2) / rbf_radius),
                polynomial_p2(query),
            ))
            blending = _kernel(distances[active] / self._radii[index])
            output[active] += blending[:, None] * (design @ coefficients)
            normalization[active] += blending
        missing = np.flatnonzero(normalization <= 0.0)
        for row in missing:
            index = int(np.argmin(np.linalg.norm(self.nodes - points[row], axis=1)))
            output[row] = self._local_value(points[row], self._patches[index])
            normalization[row] = 1.0
        return output / normalization[:, None]

    def jacobian(self, points: Array, step: float) -> Array:
        points = np.atleast_2d(np.asarray(points, dtype=float))
        if step <= 0.0:
            raise ValueError("finite-difference step must be positive")
        result = np.empty((len(points), self.values.shape[1], self.dimension))
        for axis in range(self.dimension):
            plus, minus = points.copy(), points.copy()
            plus[:, axis] += step
            minus[:, axis] -= step
            result[:, :, axis] = (self.evaluate(plus) - self.evaluate(minus)) / (2.0 * step)
        return result


@dataclass
class RadialS4WendlandP2M4:
    """Permutation-equivariant radial chart reconstruction on the M=4 simplex."""

    nodes: Array
    values: Array
    delta: float
    stencil_size: int = 21
    support_multiple: float = 3.0

    def __post_init__(self) -> None:
        self.nodes = np.asarray(self.nodes, dtype=float)
        self.values = np.asarray(self.values, dtype=float)
        if self.nodes.ndim != 2 or self.nodes.shape[1] != 3:
            raise ValueError("radial S4 reconstruction requires M=4 affine coordinates")
        if self.values.shape != (len(self.nodes), 4):
            raise ValueError("radial S4 reconstruction requires four-objective values")
        if not 0.0 <= self.delta < 0.25:
            raise ValueError("delta must define a nonempty M=4 trimmed simplex")
        barycentric = np.column_stack((1.0 - self.nodes.sum(axis=1), self.nodes))
        weights = self.delta + (1.0 - 4.0 * self.delta) * barycentric
        scale = np.sum(self.values * weights, axis=1) / np.sum(weights * weights, axis=1)
        self.scalar = LocalWendlandP2ND(
            self.nodes, scale[:, None], self.stencil_size, self.support_multiple,
        )
        self.dimension = 3

    def _symmetric_scale(self, points: Array) -> Array:
        points = np.atleast_2d(np.asarray(points, dtype=float))
        barycentric = np.column_stack((1.0 - points.sum(axis=1), points))
        orbit = np.concatenate([
            barycentric[:, permutation][:, 1:]
            for permutation in M4_PERMUTATIONS
        ], axis=0)
        return self.scalar.evaluate(orbit)[:, 0].reshape(24, len(points)).mean(axis=0)

    def evaluate(self, points: Array) -> Array:
        points = np.atleast_2d(np.asarray(points, dtype=float))
        barycentric = np.column_stack((1.0 - points.sum(axis=1), points))
        weights = self.delta + (1.0 - 4.0 * self.delta) * barycentric
        return self._symmetric_scale(points)[:, None] * weights

    def jacobian(self, points: Array, step: float) -> Array:
        points = np.atleast_2d(np.asarray(points, dtype=float))
        if step <= 0.0:
            raise ValueError("finite-difference step must be positive")
        result = np.empty((len(points), 4, 3))
        for axis in range(3):
            plus, minus = points.copy(), points.copy()
            plus[:, axis] += step
            minus[:, axis] -= step
            result[:, :, axis] = (
                self.evaluate(plus) - self.evaluate(minus)
            ) / (2.0 * step)
        return result


def area_factor_nd(reconstruction: LocalWendlandP2ND, points: Array, step: float) -> Array:
    jacobian = reconstruction.jacobian(points, step)
    gram = np.einsum("noi,noj->nij", jacobian, jacobian)
    objectives = reconstruction.values.shape[1]
    return np.sqrt(np.maximum(np.linalg.det(gram), 0.0)) / np.sqrt(float(objectives))
