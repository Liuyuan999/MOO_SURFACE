"""Tests for shared contracts, reproducibility utilities, metrics, and solvers."""

from __future__ import annotations
import json

import tempfile
import unittest
from pathlib import Path

import numpy as np

from surface.api.solver import SolverRequest
from surface.benchmarks.controlled.m3 import make_m3_chart
from surface.geometry.simplex import barycentric_coordinates
from surface.evaluation.admission import assess_admission
from surface.evaluation.common import (
    hypervolume_2d_minimization, inverted_generational_distance,
    smooth_uniformity, uniformity,
)
from surface.runtime.artifacts import write_json_atomic, write_npz_atomic, write_yaml_atomic
from surface.runtime.config import resolve_config
from surface.runtime.seeds import SeedLedger
from surface.runtime.work import WorkCounters
from surface.solvers.analytic import AnalyticChartSolver
from surface.solvers.linear import WeightedQuadraticSolver
from surface.solvers.mdp import KLSoftValueIteration


class ArchitectureCoreTests(unittest.TestCase):
    def test_work_seed_config_and_atomic_artifacts(self) -> None:
        self.assertEqual(
            WorkCounters(scalarized_solves=2, terminal_solves=1) + WorkCounters(scalarized_solves=3),
            WorkCounters(scalarized_solves=5, terminal_solves=1),
        )
        seeds = SeedLedger(7)
        self.assertEqual(seeds.seed("solver", 2), SeedLedger(7).seed("solver", 2))
        self.assertNotEqual(seeds.seed("solver", 2), seeds.seed("evaluator", 2))
        resolved = resolve_config({
            "benchmark": "dtlz2_m3", "mesh_level": 3, "rounds": 1, "alpha": 0.2,
            "density_cache_level": 3,
            "transport": {"degree": 4, "collocation_points": 100, "flow_steps": 3, "certificate_subdivisions": 2},
            "evaluation": {"curved_cell_subdivisions": [2, 3]},
        })
        self.assertEqual(resolved["benchmark"], "dtlz2_m3")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json_atomic(root / "data.json", {"a": 1})
            write_yaml_atomic(root / "data.yaml", {"a": 1})
            write_npz_atomic(root / "data.npz", x=np.array([1, 2]))
            self.assertEqual((root / "data.json").read_text(), '{\n  "a": 1\n}\n')
            np.testing.assert_array_equal(np.load(root / "data.npz")["x"], np.array([1, 2]))

    def test_barycentric_coordinates_canonicalize_only_roundoff(self) -> None:
        coordinates = np.array(((0.5, 0.5 + 5e-13), (0.2, 0.3)))
        weights = barycentric_coordinates(coordinates)
        self.assertTrue(np.all(weights >= 0.0))
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=0.0)
        self.assertEqual(weights[0, 0], 0.0)
        with self.assertRaisesRegex(ValueError, "outside"):
            barycentric_coordinates(np.array(((0.5, 0.5 + 2e-12),)))

    def test_controlled_component_sweep_values_are_validated(self) -> None:
        resolved = resolve_config({
            "benchmark": "dtlz2_m3",
            "mesh_level": 5,
            "free_probes": 18,
            "rounds": 10,
            "alpha": [0.2, 0.5, 1.0],
            "density_cache_level": 100,
            "reconstruction_stencil": 18,
            "transport": {
                "degree": 12, "collocation_points": 131072,
                "flow_steps": 144, "certificate_subdivisions": 6,
            },
            "evaluation": {"curved_cell_subdivisions": [8, 16]},
        })
        self.assertEqual(resolved["alpha"], [0.2, 0.5, 1.0])
        with self.assertRaises(ValueError):
            resolve_config({**resolved, "alpha": [0.2, 0.2]})
        with self.assertRaises(ValueError):
            resolve_config({**resolved, "alpha": [0.2, 1.2]})

    def test_oracle_methods_are_controlled_diagnostics_only(self) -> None:
        common = {
            "mesh_level": 3,
            "method": "oracle_j",
            "oracle": {"analytic_normalization_quadrature_order": 16},
            "transport": {
                "degree": 4, "collocation_points": 100,
                "flow_steps": 3, "certificate_subdivisions": 2,
            },
            "evaluation": {"curved_cell_subdivisions": [2, 3]},
        }
        self.assertEqual(resolve_config({"benchmark": "radial_m3", **common})["method"], "oracle_j")
        with self.assertRaisesRegex(ValueError, "not general benchmark baselines"):
            resolve_config({"benchmark": "dtlz4_m3", **common})

    def test_common_metrics_and_admission_preserve_status(self) -> None:
        points = np.array(((1.0, 5.0), (3.0, 3.0)))
        self.assertAlmostEqual(hypervolume_2d_minimization(points, np.array((6.0, 6.0))), 11.0)
        self.assertAlmostEqual(inverted_generational_distance(points, points), 0.0)
        decision = assess_admission("candidate", {"mesh": True, "reference": False}, required=("mesh", "reference"))
        self.assertFalse(decision.admitted)
        self.assertEqual(decision.report_status, "candidate: diagnostics_failed")

    def test_umod_uniformity_indicators_match_ordered_pair_source_definition(self) -> None:
        points = np.array(((0.0, 0.0), (1.0, 0.0), (0.0, 2.0)))
        self.assertAlmostEqual(uniformity(points), 1.0)
        distances = np.array((1.0, 2.0, np.sqrt(5.0)))
        expected = -np.log(2.0 * np.exp(-20.0 * distances).sum()) / 20.0
        self.assertAlmostEqual(smooth_uniformity(points), expected)
        self.assertTrue(np.isfinite(smooth_uniformity(points * 1e6)))
        with self.assertRaisesRegex(ValueError, "at least two"):
            uniformity(np.zeros((1, 2)))
        with self.assertRaisesRegex(ValueError, "sensitivity"):
            smooth_uniformity(points, 0.0)

    def test_m4_tetrahedral_mesh_geometry(self) -> None:
        from surface.geometry.simplex_m4 import (
            signed_tetrahedron_volumes, simplex_face_drift_m4,
            tetrahedral_lattice, tetrahedron_quality,
        )
        for level, expected_vertices, expected_cells in ((1, 4, 1), (2, 10, 8), (4, 35, 64), (6, 84, 216)):
            mesh = tetrahedral_lattice(level)
            self.assertEqual((len(mesh.uvw), len(mesh.tetrahedra)), (expected_vertices, expected_cells))
            self.assertAlmostEqual(float(signed_tetrahedron_volumes(mesh.uvw, mesh.tetrahedra).sum()), 1.0 / 6.0)
            volumes = signed_tetrahedron_volumes(mesh.uvw, mesh.tetrahedra)
            np.testing.assert_allclose(volumes, 1.0 / (6.0 * level**3), rtol=2e-12, atol=1e-15)
            self.assertAlmostEqual(tetrahedron_quality(mesh.uvw, mesh.tetrahedra, mesh.uvw)[0], 1.0)
            self.assertLessEqual(simplex_face_drift_m4(mesh, mesh.uvw), 2e-15)
        from surface.geometry.reconstruction_nd import LocalWendlandP2ND, area_factor_nd
        mesh = tetrahedral_lattice(4)
        u = mesh.uvw
        values = np.column_stack((u[:, 0] ** 2 + u[:, 1], u[:, 1] ** 2 + u[:, 2], u[:, 2] ** 2 + u[:, 0], u[:, 0] * u[:, 1] + u[:, 2]))
        reconstruction = LocalWendlandP2ND(u, values, stencil_size=21)
        np.testing.assert_allclose(reconstruction.evaluate(u), values, atol=1e-12)
        query = np.array(((0.2, 0.15, 0.1),))
        density = area_factor_nd(reconstruction, query, 1e-5)
        self.assertTrue(np.all(np.isfinite(density)))

        from surface.transport.density_m4 import (
            DampedCacheDensityM4, PiecewiseLinearDensityM4, TorchDampedCacheDensityM4,
        )
        cache = PiecewiseLinearDensityM4.from_area_samples(4, np.ones(len(mesh.uvw)))
        self.assertAlmostEqual(cache.unnormalized_integral, 1.0 / 6.0)
        np.testing.assert_allclose(cache(mesh.uvw), 6.0, atol=1e-12)
        damped = DampedCacheDensityM4((cache,), 0.5)
        np.testing.assert_allclose(damped(mesh.uvw), 6.0, atol=1e-12)
        second = PiecewiseLinearDensityM4.from_area_samples(
            4, 1.0 + 0.1 * mesh.uvw[:, 0],
        )
        grouped = DampedCacheDensityM4((cache, second), 0.5)
        legacy = 0.5 * (0.5 * np.full(len(mesh.uvw), 6.0) + 0.5 * cache(mesh.uvw)) + 0.5 * second(mesh.uvw)
        np.testing.assert_allclose(grouped(mesh.uvw), legacy, atol=1e-12)

        import torch
        tensor_grouped = TorchDampedCacheDensityM4.from_density(
            grouped, device=torch.device("cpu"),
        )
        np.testing.assert_allclose(
            tensor_grouped(torch.as_tensor(query)).numpy(), grouped(query), atol=1e-12,
        )
        from surface.transport.bernstein_moser_m4 import (
            field_matrix_m4, torch_velocity_m4,
        )
        _, fields = field_matrix_m4(4, query, include_divergences=False)
        coefficients = np.arange(fields.shape[2], dtype=float) * 1e-3
        expected = np.einsum("ndc,c->nd", fields, coefficients)
        actual = torch_velocity_m4(4, torch.as_tensor(query), torch.as_tensor(coefficients))
        np.testing.assert_allclose(actual.numpy(), expected, atol=1e-14)
    def test_analytic_and_quadratic_solver_contracts(self) -> None:
        request = SolverRequest(weights=np.array(((0.4, 0.3, 0.3),)), terminal=True)
        analytic = AnalyticChartSolver(make_m3_chart("dtlz2_m3")).solve(request)
        self.assertEqual(analytic.work.terminal_solves, 1)
        self.assertAlmostEqual(float(np.linalg.norm(analytic.objectives[0])), 1.0)
        solver = WeightedQuadraticSolver(np.array(((0.0,), (1.0,))))
        exact = solver.solve(SolverRequest(weights=np.array(((0.25, 0.75),))))
        np.testing.assert_allclose(exact.decisions, np.array(((0.75,),)))
        inexact = solver.solve(SolverRequest(weights=np.array(((0.25, 0.75),)), inner_steps=1))
        np.testing.assert_allclose(inexact.decisions, exact.decisions)

    def test_kl_soft_value_iteration(self) -> None:
        transitions = np.array((((1.0,), (1.0,)),))
        rewards = np.array(((((1.0, 0.0), (0.0, 1.0))),))
        solver = KLSoftValueIteration(
            transitions, rewards, np.array(((0.5, 0.5),)), discount=0.0, temperature=0.5,
        )
        result = solver.solve(np.array((1.0, 0.0)))
        self.assertGreater(result.policy[0, 0], result.policy[0, 1])
        self.assertLess(result.bellman_residual, 1e-8)


    def test_m3_cli_surface_bundle_and_reference_oracle(self) -> None:
        from surface.cli.run import run

        base = {
            "benchmark": "radial_m3",
            "implementation_status": "first_party_official_in_development",
            "mesh_level": 3,
            "free_probes": 7,
            "delta": 0.01,
            "rounds": 1,
            "alpha": 0.2,
            "kappa": 0.5,
            "density_cache_level": 3,
            "transport": {
                "kind": "bernstein_moser",
                "degree": 4,
                "collocation_points": 100,
                "flow_steps": 3,
                "regularization": 1e-10,
                "certificate_subdivisions": 1,
            },
            "evaluation": {
                "independent_curved_cell": "required",
                "curved_cell_subdivisions": [1, 2],
            },
            "comparison": {"protocol": "matched_count", "methods": ["uniform", "surface"]},
        }
        with tempfile.TemporaryDirectory() as directory:
            bundle = run(dict(base, output_root=directory, tag="small-bundle"))
            summary = json.loads((bundle / "summary.json").read_text())
            self.assertEqual([entry["method"] for entry in summary], ["uniform", "surface"])
            self.assertTrue(all(
                Path(entry["run_dir"]).joinpath("trace.npz").is_file() for entry in summary
            ))
            self.assertEqual(
                bundle.relative_to(directory).parts[:5],
                ("controlled", "radial_m3", "m3", "matched_count", "matched_method_bundle"),
            )
            surface_run = Path(next(
                entry["run_dir"] for entry in summary if entry["method"] == "surface"
            ))
            with np.load(surface_run / "trace.npz") as trace:
                self.assertEqual(
                    len(trace["curved_cell_mass_trajectory_subdivision_1"]), base["rounds"]
                )

            sweep = dict(base, mesh_level=[2], output_root=directory, tag="small-resolution")
            sweep.pop("free_probes")
            sweep_run = run(sweep)
            sweep_summary = json.loads((sweep_run / "summary.json").read_text())
            self.assertEqual(
                [(entry["mesh_level"], entry["method"]) for entry in sweep_summary],
                [(2, "uniform"), (2, "surface")],
            )

            oracle = dict(base)
            oracle.update({
                "benchmark": "dtlz2_m3",
                "method": "oracle_transport",
                "tag": "small-reference-oracle",
                "output_root": directory,
                "oracle": {
                    "analytic_normalization_quadrature_order": 8,
                    "reference_transport": {
                        "kind": "triangle_rosenblatt",
                        "marginal_grid_size": 129,
                        "quadrature_order": 8,
                        "inverse_iterations": 24,
                    },
                },
            })
            oracle["comparison"] = {"protocol": "matched_count"}
            oracle_run = run(oracle)
            metrics = json.loads((oracle_run / "metrics.json").read_text())
            self.assertEqual(metrics["method"], "oracle_transport")
            self.assertLess(metrics["maximum_face_drift"], 1e-12)
            self.assertGreater(metrics["minimum_orientation_ratio"], 0.0)


if __name__ == "__main__":
    unittest.main()
