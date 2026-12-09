import numpy as np
import torch

from surface.transport.bernstein_moser_nd import simplex_points
from surface.transport.finite_oracle_design import (
    balanced_sinkhorn_lloyd,
    laguerre_capacity_lloyd_torch,
    project_simplex,
    sliced_rearrangement,
    sliced_rearrangement_torch,
    soft_voronoi_mass_descent,
    support_points,
    weighted_lloyd,
)


def _fixture():
    intrinsic = simplex_points(128, 4, seed=3)
    cloud = np.column_stack((1.0 - intrinsic.sum(axis=1), intrinsic))
    weights = np.exp(2.0 * np.sum((cloud - 0.25) ** 2, axis=1))
    initial = np.vstack((np.eye(4), np.full((1, 4), 0.25)))
    return cloud, weights / weights.sum(), initial


def test_project_simplex():
    values = np.array(((1.2, -0.1, -0.1), (0.2, 0.3, 0.9)))
    projected = project_simplex(values)
    assert np.all(projected >= 0.0)
    assert np.allclose(projected.sum(axis=1), 1.0)


def test_finite_designs_preserve_simplex_and_corners():
    cloud, weights, initial = _fixture()
    chart = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    chart_t = lambda x: x / torch.linalg.vector_norm(x, dim=1, keepdim=True)
    results = [
        weighted_lloyd(cloud, weights, initial, chart=chart, iterations=2),
        sliced_rearrangement(cloud, weights, initial, iterations=2, directions_per_iteration=3),
        sliced_rearrangement_torch(
            cloud, weights, initial, iterations=2,
            directions_per_iteration=3, device="cpu",
        ),
        balanced_sinkhorn_lloyd(
            cloud, weights, initial, chart_torch=chart_t,
            outer_iterations=2, sinkhorn_iterations=4,
            entropy_factors=(0.2, 0.05), device="cpu",
        ),
        laguerre_capacity_lloyd_torch(
            cloud, weights, initial, chart_torch=chart_t,
            outer_iterations=2, dual_steps=2, batch_size=32,
            device="cpu",
        ),
        support_points(cloud, weights, initial, chart_torch=chart_t, iterations=2, device="cpu"),
        soft_voronoi_mass_descent(
            cloud, weights, initial, chart_torch=chart_t,
            iterations=4, temperature_factors=(0.2, 0.05), device="cpu",
        ),
    ]
    for result in results:
        assert result.barycentric.shape == initial.shape
        assert np.all(result.barycentric >= -1.0e-12)
        assert np.allclose(result.barycentric.sum(axis=1), 1.0)
        assert np.allclose(result.barycentric[:4], np.eye(4))
