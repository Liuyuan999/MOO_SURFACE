import numpy as np
import pytest
import torch

from surface.geometry.reconstruction_nd import LocalWendlandP2ND
from surface.transport.density_m4 import ContinuousReconstructionDensityM4
from surface.geometry.simplex_m4 import tetrahedral_lattice
from surface.transport.cuda_certificate_m4 import (
    TorchAnalyticDensityM4,
    TorchContinuousReconstructionDensityM4,
    certify_m4_cuda,
    identity_tensor_map_m4,
)


def test_batched_identity_certificate_is_numerically_exact():
    mesh = tetrahedral_lattice(2)
    density = TorchAnalyticDensityM4(kind="uniform", normalizer=1.0 / 6.0)
    result = certify_m4_cuda(
        identity_tensor_map_m4, mesh, density,
        samples=(16, 32), seed=1101, device="cpu",
    )
    assert result["minimum_orientation_ratio"] == pytest.approx(1.0, abs=1e-14)
    assert result["maximum_face_drift"] == 0.0
    assert result["independent_mass_residual_high"] < 1e-9
    assert result["mass_refinement_disagreement"] < 1e-9
    assert result["flat_mass_residual"] < 1e-14
    assert result["flat_mass_cv"] < 1e-14


def test_torch_dtlz2_density_matches_numpy_formula():
    rng = np.random.default_rng(19)
    barycentric = rng.dirichlet(np.ones(4), size=32)
    xyz = barycentric[:, 1:]
    delta = 0.01
    weights = delta + (1.0 - 4.0 * delta) * barycentric
    coordinate = (1.0 - 4.0 * delta) * np.array((
        (-1.0, -1.0, -1.0), (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
    ))
    norm = np.linalg.norm(weights, axis=1)
    image = weights / norm[:, None]
    derivative = (
        np.eye(4)[None] - image[:, :, None] * image[:, None, :]
    ) / norm[:, None, None]
    jacobian = np.einsum("nom,mi->noi", derivative, coordinate)
    gram = np.einsum("noi,noj->nij", jacobian, jacobian)
    expected = np.sqrt(np.maximum(np.linalg.det(gram), 0.0))
    density = TorchAnalyticDensityM4(kind="dtlz2", normalizer=1.0, delta=delta)
    actual = density(torch.as_tensor(xyz, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)


def test_torch_continuous_density_matches_registered_numpy_evaluator():
    mesh = tetrahedral_lattice(2)
    barycentric = mesh.barycentric
    values = np.column_stack((
        barycentric[:, 0] + 0.1 * barycentric[:, 1] ** 2,
        barycentric[:, 1] + 0.1 * barycentric[:, 2] ** 2,
        barycentric[:, 2] + 0.1 * barycentric[:, 3] ** 2,
        barycentric[:, 3] + 0.1 * barycentric[:, 0] ** 2,
    ))
    reconstruction = LocalWendlandP2ND(mesh.uvw, values, stencil_size=10)
    density = ContinuousReconstructionDensityM4.empty(
        alpha=0.2, finite_difference_step=0.125,
    ).append(reconstruction, samples=1024, seed=71)
    tensor_density = TorchContinuousReconstructionDensityM4.from_density(
        density, device=torch.device("cpu"), evaluation_batch_size=64,
    )
    rng = np.random.default_rng(29)
    points = rng.dirichlet(np.ones(4), size=48)[:, 1:]
    expected = density(points)
    actual = tensor_density(torch.as_tensor(points, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-11)
