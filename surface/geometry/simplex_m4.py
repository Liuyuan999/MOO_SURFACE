"""Deterministic tetrahedral reference-simplex meshes for M=4 SURFACE."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.spatial import ConvexHull

Array = np.ndarray


@dataclass(frozen=True)
class TetrahedralMesh:
    uvw: Array
    tetrahedra: Array
    corner_indices: Array
    free_indices: Array
    level: int

    @property
    def barycentric(self) -> Array:
        return np.column_stack((1.0 - self.uvw.sum(axis=1), self.uvw))


@lru_cache(maxsize=None)
def tetrahedral_lattice(level: int) -> TetrahedralMesh:
    """Return the level-p equal-volume edgewise tetrahedral simplex mesh.

    The lattice has many co-spherical point sets. Calling ``Delaunay`` on it
    without a prescribed tie break is therefore not an edgewise refinement:
    at level six Qhull returned 211 cells, including five cells with twice the
    intended volume. The unchanged mass certificate requires equal-volume
    registered reference cells.

    The infinitesimal lexicographic lifting below selects the deterministic
    Freudenthal diagonals from the degenerate Delaunay complex. Its lower hull
    contains exactly ``level**3`` unimodular tetrahedra. The invariants are
    checked explicitly below rather than trusting hull topology silently.
    """
    if not isinstance(level, int) or isinstance(level, bool) or level < 1:
        raise ValueError("tetrahedron level must be a positive integer")
    integer_points = [
        (i, j, k)
        for i in range(level + 1)
        for j in range(level + 1 - i)
        for k in range(level + 1 - i - j)
    ]
    points = np.asarray(integer_points, dtype=float) / level
    lookup = {point: index for index, point in enumerate(integer_points)}
    if level == 1:
        tetrahedra = np.array([[lookup[(0, 0, 0)], lookup[(1, 0, 0)], lookup[(0, 1, 0)], lookup[(0, 0, 1)]]], dtype=int)
    else:
        lexicographic_rank = np.arange(len(points), dtype=float)
        lexicographic_rank /= max(len(points) - 1, 1)
        lifted = np.column_stack((
            points,
            np.einsum("nd,nd->n", points, points)
            + 1.0e-8 * lexicographic_rank,
        ))
        hull = ConvexHull(lifted, qhull_options="Qt Qx")
        candidates = hull.simplices[hull.equations[:, 3] < -1.0e-10]
        matrices = points[candidates[:, 1:]] - points[candidates[:, :1]]
        determinants = np.linalg.det(matrices)
        keep = np.abs(determinants) > 1.0e-12 / level**3
        tetrahedra, determinants = candidates[keep].copy(), determinants[keep]
        negative = determinants < 0.0
        tetrahedra[negative, 1], tetrahedra[negative, 2] = (
            tetrahedra[negative, 2].copy(), tetrahedra[negative, 1].copy(),
        )
        order = np.lexsort(tuple(tetrahedra[:, axis] for axis in reversed(range(4))))
        tetrahedra = tetrahedra[order]
    corners = np.array([lookup[(0, 0, 0)], lookup[(level, 0, 0)], lookup[(0, level, 0)], lookup[(0, 0, level)]], dtype=int)
    mask = np.ones(len(points), dtype=bool)
    mask[corners] = False
    mesh = TetrahedralMesh(points, tetrahedra, corners, np.flatnonzero(mask), level)
    volumes = signed_tetrahedron_volumes(mesh.uvw, mesh.tetrahedra)
    expected_volume = 1.0 / (6.0 * level**3)
    if (
        len(tetrahedra) != level**3
        or np.any(volumes <= 0.0)
        or not np.allclose(volumes, expected_volume, rtol=2.0e-12, atol=1.0e-15)
        or not np.isclose(volumes.sum(), 1.0 / 6.0, atol=1e-12)
    ):
        raise RuntimeError(
            "edgewise tetrahedral lattice failed equal-volume, orientation, "
            "or coverage invariants"
        )
    return mesh


def signed_tetrahedron_volumes(points: Array, tetrahedra: Array) -> Array:
    cells = np.asarray(points, dtype=float)[np.asarray(tetrahedra, dtype=int)]
    return np.linalg.det(cells[:, 1:] - cells[:, :1]) / 6.0


def tetrahedron_quality(points: Array, tetrahedra: Array, reference_points: Array | None = None) -> tuple[float, float]:
    """Return minimum signed volume ratio and maximum affine condition number."""
    points = np.asarray(points, dtype=float)
    cells = np.asarray(tetrahedra, dtype=int)
    current = points[cells[:, 1:]] - points[cells[:, :1]]
    if reference_points is None:
        reference = np.full(len(cells), 1.0 / (6.0 * len(cells)))
    else:
        reference = signed_tetrahedron_volumes(reference_points, cells)
    ratios = np.linalg.det(current) / (6.0 * reference)
    conditions = np.linalg.cond(current)
    return float(np.min(ratios)), float(np.max(conditions))


def simplex_face_drift_m4(mesh: TetrahedralMesh, transported_uvw: Array) -> float:
    end = np.column_stack((1.0 - np.asarray(transported_uvw).sum(axis=1), transported_uvw))
    start = mesh.barycentric
    on_face = np.isclose(start, 0.0)
    return float(np.max(np.abs(end[on_face]))) if np.any(on_face) else 0.0
