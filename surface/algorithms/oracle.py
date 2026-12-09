"""Controlled oracle ladder with deliberately separate transport assumptions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from surface.geometry.mesh import diagnose_triangle_mesh, simplex_face_drift
from surface.geometry.simplex import TriangleMesh, triangular_lattice, trimmed_barycentric_coordinates
from surface.runtime.work import WorkCounters
from surface.transport.bernstein_moser import BernsteinMoser, MoserMapM3
from surface.transport.certificates import TransportCertificate

Array = np.ndarray
Density = Callable[[Array], Array]
ReferenceTransport = Callable[[Array], Array]


@dataclass(frozen=True)
class OracleM3Result:
    """A fixed oracle-designed M=3 set and the provenance of its transport."""

    weights: Array
    decisions: Array
    objectives: Array
    work: WorkCounters
    transport_mode: str
    certificate: TransportCertificate | None
    face_drift: float
    minimum_orientation_ratio: float
    maximum_cell_condition: float


def _solve_oracle_grid(chart, mesh: TriangleMesh, reference_uv: Array, *, delta: float,
                       inner_steps: int | None, transport_mode: str,
                       certificate: TransportCertificate | None) -> OracleM3Result:
    points = np.asarray(reference_uv, dtype=float)
    if points.shape != mesh.uv.shape:
        raise ValueError("oracle transport must return one intrinsic point per reference vertex")
    weights = trimmed_barycentric_coordinates(points, delta)
    corners, free = mesh.corner_indices, mesh.free_indices
    corner_decisions, corner_objectives = chart.solve(weights[corners], None, None)
    free_decisions, free_objectives = chart.solve(weights[free], None, inner_steps)
    decisions = np.empty((len(weights), np.asarray(free_decisions).shape[1]), dtype=float)
    objectives = np.empty((len(weights), np.asarray(free_objectives).shape[1]), dtype=float)
    decisions[corners], objectives[corners] = corner_decisions, corner_objectives
    decisions[free], objectives[free] = free_decisions, free_objectives
    diagnostics = diagnose_triangle_mesh(points, mesh.triangles)
    return OracleM3Result(
        weights=weights,
        decisions=decisions,
        objectives=objectives,
        work=WorkCounters(
            scalarized_solves=len(weights), terminal_solves=len(free),
            gradient_steps=len(free) * int(inner_steps or 0),
        ),
        transport_mode=transport_mode,
        certificate=certificate,
        face_drift=simplex_face_drift(mesh, points),
        minimum_orientation_ratio=diagnostics.minimum_orientation_ratio,
        maximum_cell_condition=diagnostics.maximum_edge_condition,
    )


def run_oracle_j_m3(chart, *, mesh_level: int, exact_normalized_density: Density,
                    numerical_transport: BernsteinMoser, delta: float = 0.01,
                    inner_steps: int | None = None) -> tuple[OracleM3Result, MoserMapM3]:
    """Exact density plus numerical MEQ: the manuscript's Oracle-J level.

    ``exact_normalized_density`` is deliberately a required callable.  Its
    normalization and analytical provenance belong to the controlled task
    adapter; this routine does not estimate or relabel a finite-difference
    density as exact. This is a controlled diagnostic, not a baseline for
    general ZDT, DTLZ, engineering, or application suites.
    """
    mesh = triangular_lattice(mesh_level)
    transported, certificate, map_ = numerical_transport.transport_with_map(mesh, exact_normalized_density)
    transported[mesh.corner_indices] = mesh.uv[mesh.corner_indices]
    return (
        _solve_oracle_grid(
            chart, mesh, transported, delta=delta, inner_steps=inner_steps,
            transport_mode="oracle_j_exact_density_numerical_meq", certificate=certificate,
        ),
        map_,
    )


def run_oracle_transport_m3(chart, *, mesh_level: int, reference_transport: ReferenceTransport,
                             delta: float = 0.01, inner_steps: int | None = None) -> OracleM3Result:
    """Exact/reference map level of the oracle ladder.

    The caller supplies a documented reference transport.  This prevents an
    approximate Moser solve from being presented as an exact transport oracle.
    """
    mesh = triangular_lattice(mesh_level)
    transported = np.asarray(reference_transport(mesh.uv.copy()), dtype=float)
    transported[mesh.corner_indices] = mesh.uv[mesh.corner_indices]
    return _solve_oracle_grid(
        chart, mesh, transported, delta=delta, inner_steps=inner_steps,
        transport_mode="oracle_transport_reference_map", certificate=None,
    )
