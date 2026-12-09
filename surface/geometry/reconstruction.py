"""Patchwise quadratically augmented C6 Wendland reconstruction on a triangle."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

Array = np.ndarray


def _poly(points: Array) -> Array:
    u, v = points[:, 0], points[:, 1]
    return np.column_stack((np.ones(len(points)), u, v, u * u, u * v, v * v))


def _kernel(radius: Array) -> Array:
    """The compactly supported two-dimensional C6 Wendland kernel."""
    r = np.clip(radius, 0.0, 1.0)
    return (1.0 - r) ** 8 * (32.0 * r**3 + 25.0 * r**2 + 8.0 * r + 1.0)


@dataclass
class LocalWendlandP2:
    """Patchwise P2-augmented C6 Wendland reconstruction.

    Each fixed local interpolant is blended with a normalized compactly
    supported C6 partition of unity.  Every active patch contains every data
    node in its support, so the blend interpolates supplied nodal values and
    reproduces quadratics.  Boundary patches only use in-simplex nodes; the
    caller supplies one-sided finite differences at simplex faces.
    """

    nodes: Array
    values: Array
    stencil_size: int = 18
    support_multiple: float = 3.0

    def __post_init__(self) -> None:
        self.nodes = np.asarray(self.nodes, dtype=float)
        self.values = np.asarray(self.values, dtype=float)
        if self.nodes.ndim != 2 or self.nodes.shape[1] != 2 or len(self.nodes) != len(self.values):
            raise ValueError("invalid triangle chart samples")
        if self.stencil_size < 6 or len(self.nodes) < 6:
            raise ValueError("quadratic augmentation requires six or more samples")
        self._patches = [self._build_patch(index) for index in range(len(self.nodes))]
        self._radii = np.asarray([patch[3] for patch in self._patches], dtype=float)

    def _build_patch(self, center_index: int) -> tuple[Array, Array, float, float]:
        """Fit a fixed local chart and return its blending-support radius."""
        center = self.nodes[center_index]
        distances = np.linalg.norm(self.nodes - center, axis=1)
        count = min(self.stencil_size, len(self.nodes))
        kth_distance = float(np.partition(distances, count - 1)[count - 1])
        # The support contains all samples used by every patch that is active.
        patch_radius = max(1.05 * kth_distance, 1e-12)
        ids = np.flatnonzero(distances <= patch_radius)
        nodes, values = self.nodes[ids], self.values[ids]
        if np.linalg.matrix_rank(_poly(nodes)) < 6:
            raise ValueError("local stencil is not P2-unisolvent")
        nonzero = distances[ids][distances[ids] > 1e-14]
        rbf_radius = self.support_multiple * max(float(np.median(nonzero)), 1e-12)
        kernel = _kernel(np.linalg.norm(nodes[:, None] - nodes[None, :], axis=2) / rbf_radius)
        poly = _poly(nodes)
        system = np.block([[kernel, poly], [poly.T, np.zeros((6, 6))]])
        coefficients = np.linalg.solve(system, np.vstack((values, np.zeros((6, values.shape[1])))))
        return nodes, coefficients, rbf_radius, patch_radius

    @staticmethod
    def _local_value(point: Array, patch: tuple[Array, Array, float, float]) -> Array:
        nodes, coefficients, rbf_radius, _ = patch
        design = np.concatenate((_kernel(np.linalg.norm(nodes - point, axis=1) / rbf_radius), _poly(point[None])[0]))
        return design @ coefficients

    def evaluate(self, points: Array) -> Array:
        points = np.atleast_2d(np.asarray(points, dtype=float))
        out = np.empty((len(points), self.values.shape[1]))
        for i, point in enumerate(points):
            distances = np.linalg.norm(self.nodes - point, axis=1)
            active = np.flatnonzero(distances < self._radii)
            if not len(active):
                # This only covers roundoff exactly at a compact-support edge.
                active = np.array([int(np.argmin(distances))])
            blending = _kernel(distances[active] / self._radii[active])
            normalizer = float(blending.sum())
            if normalizer <= 0.0:
                raise RuntimeError("partition-of-unity weights vanished")
            value = np.zeros(self.values.shape[1])
            for weight, patch_index in zip(blending, active):
                value += weight * self._local_value(point, self._patches[int(patch_index)])
            out[i] = value / normalizer
        return out

    def jacobian(self, points: Array, step: float) -> Array:
        points = np.atleast_2d(np.asarray(points, dtype=float))
        if step <= 0.0:
            raise ValueError("finite-difference step must be positive")
        result = np.empty((len(points), self.values.shape[1], 2))
        for i, point in enumerate(points):
            base = self.evaluate(point)[0]
            for axis in range(2):
                plus, minus = point.copy(), point.copy()
                plus[axis] += step
                minus[axis] -= step
                # The fixed local RBF fits extend into an ambient one-sided
                # collar.  This supplies coordinate derivatives even where a
                # coordinate axis points outside the triangular domain.
                result[i, :, axis] = (self.evaluate(plus)[0] - self.evaluate(minus)[0]) / (2.0 * step)
        return result


def area_factor(reconstruction: LocalWendlandP2, points: Array, step: float) -> Array:
    """PF area density in reference-simplex coordinates (including 1/sqrt(3))."""
    jacobian = reconstruction.jacobian(points, step)
    gram = np.einsum("nmi,nmj->nij", jacobian, jacobian)
    return np.sqrt(np.maximum(np.linalg.det(gram), 0.0)) / np.sqrt(3.0)
