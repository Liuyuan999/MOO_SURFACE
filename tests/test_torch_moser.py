"""Parity tests for the optional Torch Bernstein--Moser backend."""

from __future__ import annotations

import unittest

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - exercised only without the GPU extra
    torch = None

from surface.geometry.simplex import triangular_lattice
from surface.transport.bernstein_moser import BernsteinMoser, _field_matrix
from surface.transport.density import DampedCacheDensityM3, PiecewiseLinearDensityM3


@unittest.skipIf(torch is None, "Torch GPU extra is not installed")
class TorchMoserTests(unittest.TestCase):
    def test_density_and_divergence_match_numpy(self) -> None:
        from surface.transport.torch_moser import TorchDensityM3, divergence_matrix

        rng = np.random.default_rng(11)
        cache_mesh = triangular_lattice(7)
        cache = PiecewiseLinearDensityM3.from_area_samples(
            7, rng.random(len(cache_mesh.uv)) + 0.25,
        )
        density = DampedCacheDensityM3((cache,), 0.2)
        uv = rng.dirichlet(np.ones(3), 500)[:, 1:]
        points = torch.tensor(uv, dtype=torch.float64)
        torch_density = TorchDensityM3(
            density, device=torch.device("cpu"), dtype=torch.float64,
        )
        np.testing.assert_allclose(
            torch_density(points).numpy(), density(uv), rtol=2e-14, atol=2e-14,
        )
        numpy_matrix, _ = _field_matrix(6, uv)
        np.testing.assert_allclose(
            divergence_matrix(6, points).numpy(), numpy_matrix,
            rtol=2e-13, atol=2e-13,
        )

    def test_complete_transport_matches_numpy(self) -> None:
        from surface.transport.torch_moser import TorchBernsteinMoser

        mesh = triangular_lattice(4)
        cache_mesh = triangular_lattice(8)
        u, v = cache_mesh.uv.T
        cache = PiecewiseLinearDensityM3.from_area_samples(
            8, 1.0 + 0.4 * u + 0.2 * v + 0.15 * u * v,
        )
        density = DampedCacheDensityM3((cache,), 0.2)
        options = {
            "degree": 5,
            "collocation_points": 512,
            "flow_steps": 8,
            "regularization": 1e-10,
            "certificate_subdivisions": 2,
        }
        numpy_points, numpy_certificate, numpy_map = BernsteinMoser(
            **options,
        ).transport_with_map(mesh, density)
        torch_points, torch_certificate, torch_map = TorchBernsteinMoser(
            **options, device="cpu",
        ).transport_with_map(mesh, density)
        np.testing.assert_allclose(
            torch_map.coefficients, numpy_map.coefficients, rtol=2e-6, atol=2e-8,
        )
        np.testing.assert_allclose(
            torch_points, numpy_points, rtol=2e-7, atol=2e-9,
        )
        for field in (
            "compatibility_shift",
            "heldout_divergence_error",
            "mass_defect",
            "min_orientation_ratio",
            "max_cell_condition",
            "face_drift",
        ):
            self.assertTrue(np.isclose(
                getattr(torch_certificate, field),
                getattr(numpy_certificate, field),
                rtol=2e-5,
                atol=2e-8,
            ), field)


if __name__ == "__main__":
    unittest.main()

