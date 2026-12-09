import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from surface.algorithms.general_synthetic import GeneralSurfaceSettings, run_surface_shared, run_uniform_shared
from surface.cli.run_priority_smoke import run_suite as run_priority_suite
from surface.cli.evaluate_pf_area_suite import evaluate_suite as evaluate_pf_area_suite
from surface.cli.analyze_convergence import convergence_index
from surface.api.solver import SolverRequest, SolverResult
from surface.solvers.synthetic_tchebysheff import (
    SyntheticFullRayTchebysheffSolver,
    SyntheticTchebysheffSettings,
)
from surface.baselines.gahss_subset import _match_selected
from surface.baselines.umod_population import UMODPopulationBaseline, UMODSettings, _angles_to_preferences, _preferences_to_angles
from surface.evaluation.reference_fronts import canonical_reference_front, reference_hypervolume_point
from surface.benchmarks.synthetic.objective import make_objective_problem
from surface.evaluation.synthetic_pf_area import (
    PFMetricUnavailable,
    native_pf_area_certificate,
    pf_area_voronoi_certificate,
)
from surface.geometry.simplex import triangular_lattice, trimmed_barycentric_coordinates
from surface.runtime.work import WorkCounters


class _CurveSolver:
    def solve(self, request: SolverRequest) -> SolverResult:
        w = request.weights
        t = w[:, 0]
        decisions = t[:, None]
        objectives = np.column_stack((t, (1.0 - t) ** 2))
        return SolverResult(
            decisions,
            objectives,
            WorkCounters(
                scalarized_solves=len(w),
                terminal_solves=len(w) if request.terminal else 0,
                objective_evaluations=len(w),
                environment_steps=len(w) * int(request.inner_steps or 0),
            ),
        )


class _SimplexSolver:
    def solve(self, request: SolverRequest) -> SolverResult:
        weights = request.weights
        return SolverResult(
            weights[:, :2],
            weights,
            WorkCounters(
                scalarized_solves=len(weights),
                terminal_solves=len(weights) if request.terminal else 0,
                objective_evaluations=len(weights),
            ),
        )


class PriorityBaselineTests(unittest.TestCase):
    def test_convergence_index_requires_a_persistent_admissible_plateau(self):
        values = [1.0, 0.8, 0.7, 0.701, 0.7, 0.7]
        self.assertEqual(convergence_index(values, [True] * len(values)), 5)
        self.assertIsNone(convergence_index(values, [True] * 5 + [False]))

    def test_gahss_rows_map_back_and_preserve_repeated_selections(self):
        candidates = np.array([[0.0, 1.0], [0.5, 0.4], [1.0, 0.0]])
        selected = candidates[[2, 0, 2]]
        np.testing.assert_array_equal(_match_selected(candidates, selected), [2, 0, 2])

    def test_umod_angle_round_trip(self):
        import torch

        weights = torch.tensor([[0.2, 0.3, 0.5], [0.7, 0.2, 0.1]], dtype=torch.float64)
        angles = _preferences_to_angles(weights, torch)
        recovered = _angles_to_preferences(angles, torch)
        np.testing.assert_allclose(recovered.numpy(), weights.numpy(), atol=1e-12)

    def test_umod_large_scale_dtlz3_update_stays_finite_and_records_scale(self):
        settings = UMODSettings(
            population_size=8,
            evaluation_budget=32,
            seed=0,
            reference_partitions=7,
            update_interval_generations=2,
            pfl_training_epochs=5,
            preference_update_steps=5,
            n_neighbors=3,
        )
        problem = make_objective_problem("dtlz3", n_obj=2, n_var=10)
        result = UMODPopulationBaseline(settings, n_obj=2).run(problem)
        self.assertTrue(np.all(np.isfinite(result.weights)))
        self.assertTrue(np.all(np.isfinite(result.objectives)))
        history = result.metadata["history"]
        self.assertTrue(history["pfl_objective_scales"])
        self.assertTrue(np.all(np.isfinite(history["pfl_objective_scales"])))
        self.assertGreater(max(history["pfl_objective_scales"]), 1.0)
        self.assertTrue(np.all(np.isfinite(history["pfl_normalized_training_losses"])))

    def test_canonical_references_cover_m2_m3_and_m4(self):
        cases = (("zdt3", 2), ("dtlz2", 3), ("dtlz5", 4), ("dtlz7", 4))
        for name, objectives in cases:
            with self.subTest(name=name, objectives=objectives):
                problem = make_objective_problem(name, n_obj=objectives, n_var=10)
                front, metadata = canonical_reference_front(problem, partitions=8)
                self.assertEqual(front.shape[1], objectives)
                self.assertTrue(np.all(np.isfinite(front)))
                self.assertGreater(len(front), 1)
                self.assertTrue(np.all(reference_hypervolume_point(front) > np.max(front, axis=0)))
                self.assertTrue(metadata["independent_of_methods"])

    def test_known_synthetic_full_ray_solutions_are_certified(self):
        cases = (
            ("zdt1", 2), ("zdt2", 2), ("zdt4", 2),
            ("dtlz5", 2), ("dtlz6", 2),
            ("dtlz1", 3), ("dtlz2", 3), ("dtlz3", 3), ("dtlz4", 3),
            ("dtlz1", 4), ("dtlz2", 4), ("dtlz3", 4), ("dtlz4", 4),
        )
        for name, objectives in cases:
            with self.subTest(name=name):
                problem = make_objective_problem(name, n_obj=objectives, n_var=10)
                settings = SyntheticTchebysheffSettings(
                    reference_point=(0.0,) * objectives,
                    weight_margin=0.01,
                    seed=0,
                    differential_evolution_maxiter=0,
                    differential_evolution_popsize=1,
                    local_maxiter=5,
                    tolerance=1e-8,
                    parallel_workers=2,
                )
                solver = SyntheticFullRayTchebysheffSolver(problem, settings)
                weights = np.full((objectives + 1, objectives), 0.01)
                for index in range(objectives):
                    weights[index, index] = 1.0 - 0.01 * (objectives - 1)
                weights[-1] = 1.0 / objectives
                warm = np.full((len(weights), problem.n_var), 0.25)
                result = solver.solve(SolverRequest(weights=weights, warm_starts=warm, terminal=True))
                self.assertEqual(result.work.objective_evaluations, len(weights))
                for slot in result.diagnostics["slots"]:
                    self.assertTrue(slot["analytic_global_solution"])
                    self.assertIn("independently exact", slot["local_message"])
                    self.assertTrue(slot["solution_success"])
                    self.assertLessEqual(slot["epigraph_violation"], 1e-12)
                    self.assertLessEqual(slot["ray_activity_spread"], 1e-8)
    def test_independent_pf_area_certificates_cover_regular_m2_m3(self):
        coordinate = np.linspace(0.01, 0.99, 8)
        m2_weights = np.column_stack((coordinate, 1.0 - coordinate))
        m2 = native_pf_area_certificate(
            "dtlz1", m2_weights, low_resolution=2, high_resolution=4,
        )
        self.assertLess(m2["residual_high"], 1e-12)
        self.assertLess(m2["mass_refinement_disagreement"], 1e-12)

        mesh = triangular_lattice(3)
        m3_weights = trimmed_barycentric_coordinates(mesh.uv, 0.01)
        m3 = native_pf_area_certificate(
            "dtlz1", m3_weights, low_resolution=2, high_resolution=4,
        )
        self.assertLess(m3["residual_high"], 1e-12)
        self.assertLess(m3["mass_refinement_disagreement"], 1e-12)

        approximation = np.column_stack((coordinate, 1.0 - coordinate)) * 0.5
        common = pf_area_voronoi_certificate(
            "dtlz1", approximation, low_samples=1024, high_samples=4096,
        )
        self.assertEqual(common["status"], "independently_evaluated")
        self.assertTrue(np.isfinite(common["residual_high"]))
        with self.assertRaises(PFMetricUnavailable):
            native_pf_area_certificate("zdt3", m2_weights)

    def test_priority_runner_persists_transport_and_pf_area_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            source_snapshot = Path(directory) / "source_snapshot"
            shutil.copytree(Path.cwd() / "surface", source_snapshot / "surface")
            snapshot_file = source_snapshot / "surface/algorithms/general_synthetic.py"
            snapshot_file.write_text(
                snapshot_file.read_text(encoding="utf-8") + "\n# immutable snapshot test\n",
                encoding="utf-8",
            )
            expected_source_hash = hashlib.sha256(snapshot_file.read_bytes()).hexdigest()
            config = {
                "benchmark": "pf_area_artifact_test",
                "implementation_status": "test_not_reportable",
                "tag": "pf-area-unit",
                "artifact_namespace": "unit_pf_area",
                "cell_status": "test_passed",
                "blocked_status": "test_blocked",
                "failed_status": "test_failed",
                "output_root": directory,
                "require_complete_catalog": False,
                "fail_on_algorithm_error": True,
                "methods": ["surface"],
                "seeds": [3],
                "reference_partitions": {"2": 3},
                "reference_front_partitions": 8,
                "evaluation_budgets": {"2": 64},
                "shared_scalarized": {
                    "delta": 0.01,
                    "rounds": 1,
                    "alpha": 1.0,
                    "cache_level": 4,
                    "reconstruction_stencil": 4,
                    "reconstruction_support_multiple": 3.0,
                    "inverse_cdf_grid_size": 65,
                    "solver": {
                        "reference_point_by_dimension": {"2": [0.0, 0.0]},
                        "differential_evolution_maxiter": 0,
                        "differential_evolution_popsize": 1,
                        "local_maxiter": 20,
                        "tolerance": 1e-8,
                    },
                    "transport": {
                        "degree": 2,
                        "collocation_points": 16,
                        "flow_steps": 2,
                        "certificate_subdivisions": 1,
                    },
                },
                "problems": [
                    {"name": "dtlz1", "objectives": [2], "decision_variables": 5},
                ],
            }
            suite = run_priority_suite(
                config, root=Path.cwd(), source_root=source_snapshot,
            )
            summary = json.loads((suite / "summary.json").read_text())
            run_dir = Path(summary["runs"][0]["run_dir"])
            suite_manifest = json.loads((suite / "manifest.json").read_text())
            run_manifest = json.loads((run_dir / "manifest.json").read_text())
            source_key = "surface/algorithms/general_synthetic.py"
            self.assertEqual(suite_manifest["source_sha256"], run_manifest["source_sha256"])
            self.assertEqual(suite_manifest["source_sha256"][source_key], expected_source_hash)
            self.assertTrue((run_dir / "terminal_transport_state.npz").is_file())
            metadata = json.loads((run_dir / "method_metadata.json").read_text())
            self.assertEqual(
                metadata["terminal_transport_state"]["kind"], "m2_inverse_cdf",
            )
            metrics = json.loads((run_dir / "metrics.json").read_text())
            self.assertEqual(
                metrics["native_pf_area"]["status"], "independently_evaluated",
            )
            self.assertEqual(
                metrics["pf_area_voronoi"]["status"], "independently_evaluated",
            )
            analysis = evaluate_pf_area_suite(suite)
            self.assertTrue((analysis / "pf_area_evaluation.json").is_file())
            self.assertTrue((analysis / "PF_AREA_REPORT.md").is_file())


    def test_surface_m3_records_transport_convergence(self):
        settings = GeneralSurfaceSettings(
            objectives=3,
            partitions=2,
            rounds=1,
            alpha=0.2,
            delta=0.01,
            cache_level=2,
            reconstruction_stencil=6,
            transport_degree=2,
            transport_collocation_points=32,
            transport_flow_steps=2,
            transport_certificate_subdivisions=1,
        )
        surface = run_surface_shared(_SimplexSolver(), settings)
        self.assertEqual(len(surface.weights), 6)
        self.assertIn("_terminal_transport_map", surface.metadata)
        self.assertIn("_terminal_transport_state", surface.metadata)
        self.assertEqual(surface.metadata["_terminal_transport_state"]["kind"], "m3_bernstein_moser")
        self.assertEqual(
            [item["round"] for item in surface.metadata["convergence_checkpoints"]],
            [0, 1],
        )
        self.assertEqual(len(surface.metadata["update_diagnostics"]), 1)
        self.assertTrue(np.all(np.isfinite(surface.objectives)))
        certificate = native_pf_area_certificate(
            "dtlz1",
            surface.weights,
            transport_map=surface.metadata["_terminal_transport_map"],
            low_resolution=1,
            high_resolution=2,
        )
        self.assertLess(certificate["residual_high"], 1e-10)

    def test_surface_m4_records_selected_transport_certificate(self):
        settings = GeneralSurfaceSettings(
            objectives=4,
            partitions=2,
            rounds=1,
            alpha=0.5,
            delta=0.01,
            cache_level=2,
            reconstruction_stencil=10,
            transport_backend="torch",
            transport_device="cpu",
            transport_degree=3,
            transport_collocation_points=32,
            transport_flow_steps=2,
            transport_certificate_samples_low=2,
            transport_certificate_samples_high=4,
        )
        surface = run_surface_shared(_SimplexSolver(), settings)
        self.assertEqual(len(surface.weights), 10)
        self.assertEqual(surface.metadata["transport_selection"]["variant"], "ultra")
        self.assertEqual(
            surface.metadata["_terminal_transport_state"]["kind"],
            "m4_bernstein_moser_cached_density",
        )
        certificate = surface.metadata["transport_certificates"][0]
        self.assertGreater(certificate["min_orientation_ratio"], 0.0)
        self.assertLessEqual(certificate["face_drift"], 1e-10)
        self.assertTrue(np.all(np.isfinite(surface.objectives)))
        pf_certificate = native_pf_area_certificate(
            "dtlz1",
            surface.weights,
            transport_map=surface.metadata["_terminal_transport_map"],
            low_resolution=1,
            high_resolution=2,
        )

    def test_uniform_and_surface_share_count_and_solver_contract_m2(self):
        settings = GeneralSurfaceSettings(
            objectives=2,
            partitions=7,
            rounds=2,
            alpha=0.2,
            delta=0.01,
            inverse_cdf_grid_size=257,
        )
        uniform = run_uniform_shared(_CurveSolver(), settings)
        surface = run_surface_shared(_CurveSolver(), settings)
        self.assertEqual(len(uniform.weights), 8)
        self.assertEqual(len(surface.weights), 8)
        np.testing.assert_allclose(uniform.weights[[0, -1]], surface.weights[[0, -1]])
        self.assertFalse(np.allclose(uniform.weights[1:-1], surface.weights[1:-1]))
        self.assertEqual(uniform.work.scalarized_solves, 8)
        self.assertEqual(surface.work.scalarized_solves, 2 + 3 * 6)
        checkpoints = surface.metadata["convergence_checkpoints"]
        self.assertEqual([item["round"] for item in checkpoints], [0, 1, 2])
        self.assertEqual(checkpoints[-1]["phase"], "terminal")
        times = [item["cumulative_wall_time_seconds"] for item in checkpoints]
        self.assertEqual(times, sorted(times))
        self.assertTrue(all(value >= 0.0 for value in times))
        updates = surface.metadata["update_diagnostics"]
        self.assertEqual([item["round"] for item in updates], [1, 2])
        self.assertTrue(all(item["density_change_sup"] >= 0.0 for item in updates))
        self.assertTrue(all(item["weight_displacement_max"] >= 0.0 for item in updates))


    def test_uniform_and_surface_match_exact_cumulative_inner_budget(self):
        settings = GeneralSurfaceSettings(
            objectives=2,
            partitions=7,
            rounds=2,
            alpha=0.2,
            delta=0.01,
            inverse_cdf_grid_size=257,
            matched_inner_steps_per_returned_point=17,
        )
        uniform = run_uniform_shared(_CurveSolver(), settings)
        surface = run_surface_shared(_CurveSolver(), settings)
        self.assertEqual(uniform.work.environment_steps, 8 * 17)
        self.assertEqual(surface.work.environment_steps, 8 * 17)
        self.assertEqual(
            surface.metadata["inner_solver_budget"]["free_round_steps"], [6, 6],
        )
        self.assertEqual(surface.metadata["inner_solver_budget"]["free_terminal_steps"], 5)


if __name__ == "__main__":
    unittest.main()
