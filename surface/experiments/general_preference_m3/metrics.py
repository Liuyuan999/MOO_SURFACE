"""Independent target-mass metrics for preference-weighted M=3 fronts."""

from __future__ import annotations

import numpy as np

from surface.geometry.simplex import triangular_lattice, trimmed_barycentric_coordinates


def target_cell_masses_m3(
    chart, mesh, transport_map, profile, *, delta: float, normalizer: float,
    subdivisions: int = 16,
) -> np.ndarray:
    """Integrate theta(PF)J over complete transported cells independently."""
    local = triangular_lattice(subdivisions)
    cells = mesh.uv[mesh.triangles]
    origin = cells[:, 0, :]
    edge_u = cells[:, 1, :] - origin
    edge_v = cells[:, 2, :] - origin
    parameter = (
        origin[:, None, :]
        + local.uv[None, :, 0, None] * edge_u[:, None, :]
        + local.uv[None, :, 1, None] * edge_v[:, None, :]
    )
    mapped = transport_map.apply(parameter.reshape(-1, 2))
    weights = trimmed_barycentric_coordinates(mapped, delta)
    values = chart.objective(weights).reshape(len(cells), len(local.uv), 3)
    theta = profile(values.reshape(-1, 3)).reshape(values.shape[:2])
    refined = local.triangles
    a, b, c = (values[:, refined[:, index], :] for index in range(3))
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=2)
    masses = np.sum(areas * theta[:, refined].mean(axis=2), axis=1) / normalizer
    return masses


def target_mass_metrics(masses: np.ndarray) -> dict[str, float]:
    masses = np.asarray(masses, dtype=float)
    scaled = masses / np.mean(masses)
    return {
        "r_theta": float(np.max(np.abs(len(masses) * masses / np.sum(masses) - 1.0))),
        "cv_theta": float(np.std(masses) / np.mean(masses)),
        "target_mass_total": float(np.sum(masses)),
        "target_mass_min": float(np.min(masses)),
        "target_mass_max": float(np.max(masses)),
    }

