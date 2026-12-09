"""Simplex meshes in intrinsic coordinates for M=2 and M=3 controls."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class TriangleMesh:
    """Reference M=3 simplex mesh with fixed corner ordering."""

    uv: Array
    triangles: Array
    corner_indices: Array
    free_indices: Array
    level: int

    @property
    def barycentric(self) -> Array:
        u, v = self.uv[:, 0], self.uv[:, 1]
        return np.column_stack((1.0 - u - v, u, v))


def triangular_lattice(level: int) -> TriangleMesh:
    """Return the equal-area level-p triangular lattice.

    There are (p+1)(p+2)/2 vertices, including the three pinned corners.
    Free vertices are ordered deterministically by increasing i then j.
    """
    if level < 1:
        raise ValueError("triangle level must be positive")
    lookup: dict[tuple[int, int], int] = {}
    points: list[tuple[float, float]] = []
    for i in range(level + 1):
        for j in range(level + 1 - i):
            lookup[i, j] = len(points)
            points.append((i / level, j / level))
    triangles: list[tuple[int, int, int]] = []
    for i in range(level):
        for j in range(level - i):
            triangles.append((lookup[i, j], lookup[i + 1, j], lookup[i, j + 1]))
            if j < level - i - 1:
                triangles.append((lookup[i + 1, j], lookup[i + 1, j + 1], lookup[i, j + 1]))
    corners = np.array([lookup[0, 0], lookup[level, 0], lookup[0, level]], dtype=int)
    mask = np.ones(len(points), dtype=bool)
    mask[corners] = False
    return TriangleMesh(
        uv=np.asarray(points, dtype=float),
        triangles=np.asarray(triangles, dtype=int),
        corner_indices=corners,
        free_indices=np.flatnonzero(mask),
        level=level,
    )



def barycentric_coordinates(uv: Array) -> Array:
    """Convert M=3 intrinsic coordinates ``(u, v)`` to barycentric weights."""
    coordinates = np.atleast_2d(np.asarray(uv, dtype=float))
    if coordinates.shape[1] != 2:
        raise ValueError("M=3 intrinsic coordinates must have two columns")
    barycentric = np.column_stack((1.0 - coordinates.sum(axis=1), coordinates))
    if np.any(barycentric < -1e-12):
        raise ValueError("coordinates lie outside the reference simplex")
    # Face-tangent numerical flows preserve the simplex analytically, but their
    # floating-point coordinates can be negative at roundoff scale. The
    # tolerance above defines what is numerical rather than a real excursion;
    # canonicalize only that accepted range and retain unit row sums.
    barycentric = np.maximum(barycentric, 0.0)
    return barycentric / barycentric.sum(axis=1, keepdims=True)


def trimmed_barycentric_coordinates(uv: Array, delta: float) -> Array:
    """Map reference-simplex coordinates to ``Delta_3^delta``."""
    if not 0.0 <= delta < 1.0 / 3.0:
        raise ValueError("delta must lie in [0, 1/3)")
    return delta + (1.0 - 3.0 * delta) * barycentric_coordinates(uv)
def signed_triangle_areas(points: Array, triangles: Array) -> Array:
    a, b, c = (points[triangles[:, k]] for k in range(3))
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def triangle_quality(points: Array, triangles: Array) -> tuple[float, float]:
    """Return minimum transported/reference cell-area ratio and edge-condition proxy."""
    areas = signed_triangle_areas(points, triangles)
    edges = np.stack((
        np.linalg.norm(points[triangles[:, 1]] - points[triangles[:, 0]], axis=1),
        np.linalg.norm(points[triangles[:, 2]] - points[triangles[:, 1]], axis=1),
        np.linalg.norm(points[triangles[:, 0]] - points[triangles[:, 2]], axis=1),
    ), axis=1)
    reference_area = 0.5 / len(triangles)
    orientation = float(np.min(areas / reference_area))
    condition = float(np.max(edges.max(axis=1) / np.maximum(edges.min(axis=1), 1e-15)))
    return orientation, condition
