"""Simplicial-mesh quality and fixed-face diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .simplex import TriangleMesh, signed_triangle_areas, triangle_quality

Array = np.ndarray


@dataclass(frozen=True)
class MeshDiagnostics:
    minimum_signed_area: float
    minimum_orientation_ratio: float
    maximum_edge_condition: float
    inverted_cells: int

    @property
    def orientation_preserved(self) -> bool:
        return self.inverted_cells == 0 and self.minimum_orientation_ratio > 0.0


def diagnose_triangle_mesh(points: Array, triangles: Array) -> MeshDiagnostics:
    """Measure orientation and shape quality of a triangular parameter mesh."""
    vertices = np.asarray(points, dtype=float)
    cells = np.asarray(triangles, dtype=int)
    if vertices.ndim != 2 or vertices.shape[1] != 2 or cells.ndim != 2 or cells.shape[1] != 3:
        raise ValueError("expected two-dimensional vertices and triangular connectivity")
    if not np.all(np.isfinite(vertices)):
        raise ValueError("mesh vertices must be finite")
    areas = signed_triangle_areas(vertices, cells)
    orientation, condition = triangle_quality(vertices, cells)
    return MeshDiagnostics(
        minimum_signed_area=float(areas.min()),
        minimum_orientation_ratio=orientation,
        maximum_edge_condition=condition,
        inverted_cells=int(np.count_nonzero(areas <= 0.0)),
    )


def simplex_face_drift(reference: TriangleMesh, transported_uv: Array) -> float:
    """Maximum violation of a face that a reference vertex lay on."""
    points = np.asarray(transported_uv, dtype=float)
    if points.shape != reference.uv.shape:
        raise ValueError("transported points must align with reference mesh vertices")
    start = reference.barycentric
    end = np.column_stack((1.0 - points.sum(axis=1), points))
    mask = np.isclose(start, 0.0)
    return float(np.max(np.abs(end[mask]))) if np.any(mask) else 0.0
