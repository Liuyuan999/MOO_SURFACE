"""Independent curved-cell PF-area evaluation for analytic M=3/M=4 controls."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from surface.geometry.simplex_m4 import TetrahedralMesh, tetrahedral_lattice

from surface.geometry.simplex import TriangleMesh, triangular_lattice, trimmed_barycentric_coordinates
from surface.transport.bernstein_moser import MoserMapM3

Array = np.ndarray


@dataclass(frozen=True)
class CurvedCellEvaluationM3:
    """Separate PF-cell quadrature result for one transported M=3 mesh."""

    masses: Array
    residual: float
    total_area: float
    subdivisions: int


@dataclass(frozen=True)
class CurvedCellEvaluationM4:
    """Separate PF-volume quadrature result for one transported M=4 mesh."""

    masses: Array
    residual: float
    total_volume: float
    subdivisions: int


def _trimmed_barycentric(uv: Array, delta: float) -> Array:
    reference = np.atleast_2d(np.asarray(uv, dtype=float))
    return delta + (1.0 - 3.0 * delta) * np.column_stack((1.0 - reference.sum(axis=1), reference))


def evaluate_curved_cells_m3(chart, reference_mesh: TriangleMesh, transport_map: MoserMapM3,
                              *, delta: float, subdivisions: int = 8) -> CurvedCellEvaluationM3:
    """Integrate each complete transported PF cell without using SURFACE's fit.

    Each reference cell is independently refined, every refined point is passed
    through the fitted continuous Moser map, and the known controlled chart is
    evaluated directly.  The result therefore does not reuse the reconstruction
    or density cache that drove the SURFACE update.  It is intended for analytic
    M=3 controls; learned/problem-specific charts require a separately supplied
    high-accuracy evaluator.
    """
    if not 0.0 < delta < 1.0 / 3.0 or subdivisions < 1:
        raise ValueError("invalid trimmed-simplex margin or refinement level")
    local = triangular_lattice(subdivisions)
    cells = reference_mesh.uv[reference_mesh.triangles]
    origin = cells[:, 0, :]
    edge_u = cells[:, 1, :] - origin
    edge_v = cells[:, 2, :] - origin
    local_uv = local.uv
    parameter_points = (origin[:, None, :]
                        + local_uv[None, :, 0, None] * edge_u[:, None, :]
                        + local_uv[None, :, 1, None] * edge_v[:, None, :])
    flattened = parameter_points.reshape(-1, 2)
    mapped = transport_map.apply(flattened) if hasattr(transport_map, "apply") else transport_map(flattened)
    transported = np.asarray(mapped, dtype=float).reshape(parameter_points.shape)
    objective_values = chart.objective(
        _trimmed_barycentric(transported.reshape(-1, 2), delta)
    ).reshape(len(cells), len(local_uv), -1)
    if objective_values.shape[2] != 3:
        raise ValueError("curved-cell evaluator currently supports exactly three objectives")
    triangles = local.triangles
    a = objective_values[:, triangles[:, 0], :]
    b = objective_values[:, triangles[:, 1], :]
    c = objective_values[:, triangles[:, 2], :]
    refined_areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=2)
    masses = refined_areas.sum(axis=1)
    mean_mass = float(masses.mean())
    if not np.isfinite(mean_mass) or mean_mass <= 0.0:
        raise RuntimeError("independent curved-cell quadrature has nonpositive mass")
    return CurvedCellEvaluationM3(
        masses=masses,
        residual=float(np.max(np.abs(masses / mean_mass - 1.0))),
        total_area=float(masses.sum()),
        subdivisions=subdivisions,
    )


def evaluate_curved_cells_m4(
    chart,
    reference_mesh: TetrahedralMesh,
    transport_map,
    *,
    delta: float,
    subdivisions: int = 3,
) -> CurvedCellEvaluationM4:
    """Integrate true PF 3-volume over complete transported M=4 cells.

    The quadrature refines each reference tetrahedron independently, applies
    the saved continuous transport map, and evaluates the analytic PF chart.
    It never reuses the SURFACE reconstruction or density estimate.
    """
    if not 0.0 < delta < 1.0 / 4.0 or subdivisions < 1:
        raise ValueError("invalid trimmed-simplex margin or refinement level")
    local = tetrahedral_lattice(subdivisions)
    cells = reference_mesh.uvw[reference_mesh.tetrahedra]
    local_barycentric = local.barycentric
    parameter_points = np.einsum("na,cad->cnd", local_barycentric, cells)
    flattened = parameter_points.reshape(-1, 3)
    mapped = (
        transport_map.apply(flattened)
        if hasattr(transport_map, "apply")
        else transport_map(flattened)
    )
    transported = np.asarray(mapped, dtype=float).reshape(parameter_points.shape)
    barycentric = np.column_stack((
        1.0 - transported.reshape(-1, 3).sum(axis=1),
        transported.reshape(-1, 3),
    ))
    weights = delta + (1.0 - 4.0 * delta) * barycentric
    objective_values = chart.objective(weights).reshape(len(cells), len(local.uvw), -1)
    if objective_values.shape[2] != 4:
        raise ValueError("curved-cell evaluator currently supports exactly four objectives")
    tetrahedra = local.tetrahedra
    a = objective_values[:, tetrahedra[:, 0], :]
    edges = np.stack(
        [objective_values[:, tetrahedra[:, axis], :] - a for axis in (1, 2, 3)],
        axis=3,
    )
    gram = np.einsum("ctoi,ctoj->ctij", edges, edges)
    refined_volumes = np.sqrt(np.maximum(np.linalg.det(gram), 0.0)) / 6.0
    masses = refined_volumes.sum(axis=1)
    mean_mass = float(masses.mean())
    if not np.isfinite(mean_mass) or mean_mass <= 0.0:
        raise RuntimeError("independent curved-cell quadrature has nonpositive mass")
    return CurvedCellEvaluationM4(
        masses=masses,
        residual=float(np.max(np.abs(masses / mean_mass - 1.0))),
        total_volume=float(masses.sum()),
        subdivisions=subdivisions,
    )
