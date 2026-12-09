"""Regression and invariant tests for the currently implemented controlled core."""

from __future__ import annotations

import unittest

import numpy as np

from surface.baselines.uniform import fixed_grid
from surface.benchmarks.controlled.m3 import make_m3_chart
from surface.controlled import DTLZ2Chart, QuadraticLSChart, run_surface_1d
from surface.geometry.reconstruction import LocalWendlandP2
from surface.algorithms.surface_m3 import run_surface_m3
from surface.transport.density import PiecewiseLinearDensityM3
from surface.geometry.simplex import signed_triangle_areas, triangular_lattice
from surface.evaluation.pf_area import evaluate_curved_cells_m3
from surface.transport.bernstein_moser import BernsteinMoser


class ControlledCoreTests(unittest.TestCase):
    def test_m2_dtlz2_trace_is_finite_and_keeps_trimmed_endpoints(self) -> None:
        trace = run_surface_1d(DTLZ2Chart(), free_probes=8, rounds=3, alpha=0.2, delta=0.01, inner_steps=None)
        self.assertTrue(np.isfinite(trace.residual).all())
        self.assertTrue(np.isfinite(trace.final_values).all())
        self.assertAlmostEqual(trace.final_weights[0], 0.01)
        self.assertAlmostEqual(trace.final_weights[-1], 0.99)

    def test_surface_m2_matches_explicit_surf(self) -> None:
        from surface.algorithms.surf import run_surf_1d

        parameters = dict(free_probes=8, rounds=3, alpha=0.2, delta=0.01, inner_steps=None)
        surface_trace = run_surface_1d(DTLZ2Chart(), **parameters)
        surf_trace = run_surf_1d(DTLZ2Chart(), **parameters)
        for name in ("residual", "density_error", "decision_error", "coupled_error", "final_weights", "final_values"):
            np.testing.assert_allclose(getattr(surface_trace, name), getattr(surf_trace, name), atol=1e-12)

    def test_m2_quadratic_fixed_steps_use_declared_zero_initialization(self) -> None:
        chart = QuadraticLSChart()
        weights = np.array((0.25, 0.75))
        decisions, _ = chart.scalar_solve(weights, None, 1)
        target = chart.exact_decision(weights)
        np.testing.assert_allclose(decisions, 0.5 * target)
        self.assertGreater(float(np.max(np.abs(decisions - target))), 0.0)
        exact, _ = chart.scalar_solve(weights, None, None)
        np.testing.assert_allclose(exact, target)

    def test_analytic_m3_jacobian_density_is_independent_and_normalized(self) -> None:
        from surface.benchmarks.controlled.m3 import AnalyticAreaDensityM3, exact_area_factor, exact_objective_jacobian
        from surface.geometry.charts import area_density_from_jacobian, finite_difference_jacobian

        chart = make_m3_chart("dtlz2_m3")
        probes = np.array(((0.2, 0.2), (0.5, 0.2), (0.15, 0.55)))
        analytic = exact_objective_jacobian(chart, probes)
        numerical = finite_difference_jacobian(
            type("Chart", (), {"objective": lambda _, uv: chart.objective(0.01 + 0.97 * np.column_stack((1.0 - uv.sum(axis=1), uv)))})(),
            probes,
        )
        np.testing.assert_allclose(analytic, numerical, rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(exact_area_factor(chart, probes), area_density_from_jacobian(analytic))
        density = AnalyticAreaDensityM3(chart, quadrature_order=12)
        self.assertLess(density.normalization_disagreement, 1e-6)
        self.assertTrue(np.all(density(probes) > 0.0))
    def test_m3_uniform_and_oracle_modes_keep_initial_or_pinned_grid(self) -> None:
        from surface.algorithms.oracle import run_oracle_j_m3, run_oracle_transport_m3
        from surface.baselines.uniform import fixed_m3_grid

        chart = make_m3_chart("dtlz2_m3")
        mesh = triangular_lattice(3)
        uniform = fixed_m3_grid(chart, mesh_level=3)
        np.testing.assert_allclose(uniform.weights, 0.01 + 0.97 * mesh.barycentric)
        self.assertEqual(uniform.work.scalarized_solves, len(mesh.uv))
        reference = run_oracle_transport_m3(chart, mesh_level=3, reference_transport=lambda uv: uv)
        np.testing.assert_allclose(reference.weights, uniform.weights)
        oracle_j, _ = run_oracle_j_m3(
            chart, mesh_level=3, exact_normalized_density=lambda uv: np.full(len(uv), 2.0),
            numerical_transport=BernsteinMoser(degree=4, collocation_points=100, flow_steps=3),
        )
        self.assertLess(oracle_j.face_drift, 1e-10)
        self.assertGreater(oracle_j.minimum_orientation_ratio, 0.0)
    def test_uniform_never_adapts_its_grid(self) -> None:
        weights = np.linspace(0.01, 0.99, 10)
        chart = DTLZ2Chart()
        result = fixed_grid(weights, lambda w, _: chart.scalar_solve(w, None, None))
        np.testing.assert_array_equal(result.weights, weights)

    def test_m3_level_10_has_63_free_and_66_total_points(self) -> None:
        mesh = triangular_lattice(10)
        self.assertEqual(len(mesh.uv), 66)
        self.assertEqual(len(mesh.free_indices), 63)
        self.assertTrue(np.all(signed_triangle_areas(mesh.uv, mesh.triangles) > 0.0))


    def test_patchwise_wendland_interpolates_and_reproduces_quadratics(self) -> None:
        mesh = triangular_lattice(4)
        u, v = mesh.uv[:, 0], mesh.uv[:, 1]
        values = np.column_stack((1.0 + 2.0 * u - v + u * v, u * u - 3.0 * v * v))
        reconstruction = LocalWendlandP2(mesh.uv, values, stencil_size=8)
        np.testing.assert_allclose(reconstruction.evaluate(mesh.uv), values, atol=1e-10)
        probes = np.array(((0.2, 0.2), (0.55, 0.1), (0.1, 0.65)))
        expected = np.column_stack((1.0 + 2.0 * probes[:, 0] - probes[:, 1] + probes.prod(axis=1),
                                    probes[:, 0] ** 2 - 3.0 * probes[:, 1] ** 2))
        np.testing.assert_allclose(reconstruction.evaluate(probes), expected, atol=1e-9)

    def test_piecewise_linear_cache_has_exact_unit_mass(self) -> None:
        mesh = triangular_lattice(5)
        raw = 1.0 + mesh.uv[:, 0] + 2.0 * mesh.uv[:, 1]
        cache = PiecewiseLinearDensityM3.from_area_samples(5, raw)
        triangle_mass = (0.5 / 25.0) * cache.values[mesh.triangles].mean(axis=1)
        self.assertAlmostEqual(float(triangle_mass.sum()), 1.0, places=12)
        np.testing.assert_allclose(cache(mesh.uv), cache.values, atol=1e-12)
    def test_m3_controlled_chart_has_three_objectives(self) -> None:
        mesh = triangular_lattice(4)
        _, values = make_m3_chart("dtlz2_m3").solve(mesh.barycentric)
        self.assertEqual(values.shape, (len(mesh.uv), 3))
        np.testing.assert_allclose(np.linalg.norm(values, axis=1), 1.0)

    def test_small_moser_transport_preserves_faces_and_orientation(self) -> None:
        mesh = triangular_lattice(4)
        density = lambda uv: 2.0 * (1.0 + 0.2 * (uv[:, 0] - uv[:, 1]))
        _, cert = BernsteinMoser(degree=4, collocation_points=100, flow_steps=4).transport(mesh, density)
        self.assertGreater(cert.min_orientation_ratio, 0.0)
        self.assertLess(cert.face_drift, 1e-10)
        self.assertTrue(np.isfinite(cert.mass_defect))
        self.assertLess(cert.heldout_divergence_error, 2e-2)

    def test_small_m3_surface_loop_reconstructs_and_transports(self) -> None:
        trace = run_surface_m3(
            make_m3_chart("dtlz2_m3"),
            mesh_level=3,
            rounds=1,
            alpha=0.2,
            cache_level=3,
            transport=BernsteinMoser(degree=4, collocation_points=100, flow_steps=3),
            stencil_size=8,
        )
        self.assertTrue(np.isfinite(trace.final_values).all())
        self.assertTrue(np.all(trace.orientations > 0.0))
        self.assertTrue(np.all(trace.face_drifts < 1e-10))
        self.assertEqual(trace.corner_solves, 3)
        self.assertEqual(trace.free_solves, 2 * len(triangular_lattice(3).free_indices))
        self.assertGreaterEqual(float(trace.final_weights.min()), 0.01 - 1e-12)
        np.testing.assert_allclose(trace.final_weights[triangular_lattice(3).corner_indices],
                                   np.array(((0.98, 0.01, 0.01), (0.01, 0.98, 0.01), (0.01, 0.01, 0.98))))
        self.assertIsNotNone(trace.final_transport_map)
        evaluation = evaluate_curved_cells_m3(
            make_m3_chart("dtlz2_m3"), triangular_lattice(3), trace.final_transport_map,
            delta=0.01, subdivisions=3,
        )
        self.assertEqual(len(evaluation.masses), len(triangular_lattice(3).triangles))
        self.assertTrue(np.isfinite(evaluation.masses).all())
        self.assertGreater(evaluation.total_area, 0.0)


if __name__ == "__main__":
    unittest.main()
