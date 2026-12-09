"""Correctness and artifact tests for finite MO-Gymnasium MDP experiments."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from surface.benchmarks.mogym.tabular import make_tabular_momdp
    from surface.benchmarks.mogym.policy_logits import MOGymPolicyLogitProblem
    from surface.evaluation.mogym_pf_area import (
        PFAreaReference,
        evaluate_pf_area_metrics,
        environment_normalized_hypervolume,
        exact_componentwise_return_bounds,
        fruit_tree_soft_chart_area_factors,
        soft_policy_chart_point,
    )
    from surface.cli.run_finite_mdp import run_suite
    from surface.solvers.mdp_policy import (
        KLMOPolicySolver,
        TorchPolicyGradientMOSolver,
        evaluate_policy,
    )
    from surface.api.solver import SolverRequest
except ModuleNotFoundError:
    make_tabular_momdp = None


@unittest.skipIf(make_tabular_momdp is None, "mo-gymnasium is not installed")
class FiniteMDPTests(unittest.TestCase):
    def test_exact_tabular_models_are_stochastic_and_source_locked(self) -> None:
        expected = {"deep_sea_treasure": 2, "resource_gathering": 3, "fruit_tree": 6}
        for name, objectives in expected.items():
            with self.subTest(name=name):
                model = make_tabular_momdp(name, discount=0.99)
                self.assertEqual(model.objectives, objectives)
                np.testing.assert_allclose(model.transitions.sum(axis=2), 1.0)
                self.assertTrue(np.all(model.transitions >= 0.0))
                self.assertEqual(model.known_pareto_front.shape[1], objectives)
                self.assertEqual(len(model.source_sha256), 64)
                self.assertTrue(Path(model.source_file).is_file())
                np.testing.assert_allclose(
                    model.transitions[model.terminal_state, :, model.terminal_state], 1.0,
                )

    def test_pf_area_evaluator_reports_robust_mass_residuals(self) -> None:
        candidates = np.array(((0.0, 0.0), (1.0, 1.0)))
        one_scramble = np.array((
            (0.00, 0.00), (0.05, 0.00), (0.00, 0.05), (1.00, 1.00),
        ))
        returns = np.vstack((one_scramble, one_scramble))
        reference = PFAreaReference(
            weights=np.full((8, 2), 0.5),
            vector_returns=returns,
            area_factors=np.ones(8),
            scramble_ids=np.repeat(np.arange(2), 4),
            bellman_residuals=np.zeros(8),
            policy_evaluation_residuals=np.zeros(8),
            samples_per_scramble=4,
            scrambles=2,
            seed=7,
        )
        metrics, masses = evaluate_pf_area_metrics(candidates, reference)
        np.testing.assert_allclose(masses, ((0.75, 0.25), (0.75, 0.25)))
        self.assertAlmostEqual(metrics["pf_area_voronoi_residual"], 0.5)
        self.assertAlmostEqual(metrics["pf_area_mass_l1_residual"], 0.5)
        self.assertAlmostEqual(metrics["pf_area_mass_rms_residual"], 0.5)
        self.assertAlmostEqual(metrics["pf_area_mass_cv"], 0.5)
        self.assertGreater(metrics["pf_area_fill_distance"], 0.0)
        self.assertEqual(
            metrics["pf_area_voronoi_max_reporting_status"],
            "raw_diagnostic_not_high_dimensional_headline",
        )

    def test_fruit_tree_exact_leaf_return_matches_official_front(self) -> None:
        model = make_tabular_momdp("fruit_tree", discount=0.999)
        self.assertEqual(model.transitions.shape, (64, 2, 64))
        policy = np.zeros((64, 2))
        policy[:, 0] = 1.0
        np.testing.assert_allclose(
            evaluate_policy(model, policy).initial_return,
            model.known_pareto_front[0],
        )

    def test_batched_fruit_tree_jacobian_matches_implicit_evaluator(self) -> None:
        model = make_tabular_momdp("fruit_tree", discount=0.999)
        weights = np.random.default_rng(47).dirichlet(np.ones(6), size=3)
        returns, jacobians, areas = fruit_tree_soft_chart_area_factors(
            model, weights, temperature=0.5,
        )
        for index, weight in enumerate(weights):
            reference = soft_policy_chart_point(model, weight, temperature=0.5)
            np.testing.assert_allclose(
                returns[index], reference.vector_return, rtol=1e-12, atol=1e-12,
            )
            np.testing.assert_allclose(
                jacobians[index], reference.affine_jacobian, rtol=1e-11, atol=1e-11,
            )
            self.assertAlmostEqual(areas[index], reference.area_factor, places=8)

    def test_implicit_soft_chart_jacobian_matches_finite_difference(self) -> None:
        model = make_tabular_momdp("deep_sea_treasure", discount=0.999)
        weight = np.array((0.5, 0.5))
        point = soft_policy_chart_point(model, weight, temperature=1.5)
        epsilon = 1e-5
        direction = np.array((epsilon, -epsilon))
        plus = soft_policy_chart_point(
            model, weight + direction, temperature=1.5,
        ).vector_return
        minus = soft_policy_chart_point(
            model, weight - direction, temperature=1.5,
        ).vector_return
        finite_difference = (plus - minus) / (2.0 * epsilon)
        np.testing.assert_allclose(
            point.affine_jacobian[:, 0], finite_difference, rtol=1e-7, atol=1e-8,
        )
        self.assertGreater(point.area_factor, 0.0)

    def test_environment_hv_uses_exact_feasible_component_bounds(self) -> None:
        model = make_tabular_momdp("deep_sea_treasure", discount=0.999)
        lower, upper, residual = exact_componentwise_return_bounds(model)
        self.assertEqual(lower.shape, (2,))
        self.assertEqual(upper.shape, (2,))
        self.assertTrue(np.all(upper > lower))
        self.assertLess(residual, 1e-10)
        result = environment_normalized_hypervolume(model.known_pareto_front, model)
        self.assertTrue(np.isfinite(result["hypervolume_normalized_environment_returns"]))
        self.assertGreater(result["hypervolume_normalized_environment_returns"], 0.0)
        self.assertLess(result["maximum_normalized_bound_violation"], 1e-10)
        np.testing.assert_allclose(result["componentwise_return_lower_bounds"], lower)
        np.testing.assert_allclose(result["componentwise_return_upper_bounds"], upper)

    def test_policy_logit_problem_matches_independent_evaluation(self) -> None:
        model = make_tabular_momdp("deep_sea_treasure", discount=0.999)
        problem = MOGymPolicyLogitProblem.create(model, device="cpu")
        decisions = np.random.default_rng(7).uniform(-6.0, 6.0, (3, problem.n_var))
        self.assertLess(problem.verify(decisions), 1e-9)
        self.assertEqual(problem.decode(decisions).shape, (3, 63, 4))

    def test_resource_gathering_enemy_transition_matches_official_probability(self) -> None:
        model = make_tabular_momdp("resource_gathering", discount=0.99)
        labels = {tuple(label): index for index, label in enumerate(model.state_labels[:-1])}
        state = labels[(1, 1, 0, 0)]
        action_right = 3
        enemy_alive = labels[(1, 2, 0, 0)]
        self.assertAlmostEqual(model.transitions[state, action_right, model.terminal_state], 0.1)
        self.assertAlmostEqual(model.transitions[state, action_right, enemy_alive], 0.9)
        np.testing.assert_allclose(model.rewards[state, action_right], (-0.1, 0.0, 0.0))

    def test_soft_solver_has_independent_vector_return_and_regularized_value_checks(self) -> None:
        model = make_tabular_momdp("deep_sea_treasure", discount=0.99)
        solver = KLMOPolicySolver(model, temperature=0.1, tolerance=1e-10)
        result = solver.solve(SolverRequest(weights=np.array(((0.7, 0.3),)), terminal=True))
        policy = result.decisions.reshape(1, len(model.transitions), -1)[0]
        independent = evaluate_policy(model, policy)
        np.testing.assert_allclose(result.objectives[0], -independent.initial_return, atol=1e-12)
        slot = result.diagnostics["slots"][0]
        self.assertTrue(slot["solution_success"])
        self.assertLess(slot["regularized_value_discrepancy"], 1e-8)
        self.assertLess(slot["policy_evaluation_linear_residual"], 1e-10)

    def test_exact_soft_solver_uses_policy_warm_start(self) -> None:
        model = make_tabular_momdp("deep_sea_treasure", discount=0.999)
        solver = KLMOPolicySolver(model, temperature=1.5, tolerance=1e-11)
        first = solver.solve(SolverRequest(weights=np.array(((0.5, 0.5),))))
        second = solver.solve(SolverRequest(
            weights=np.array(((0.51, 0.49),)), warm_starts=first.decisions,
        ))
        self.assertTrue(second.diagnostics["warm_starts_supported"])
        self.assertTrue(second.diagnostics["slots"][0]["warm_start_used"])
        self.assertLessEqual(second.diagnostics["slots"][0]["bellman_residual"], 1e-11)

    def test_dst_style_policy_update_is_differentiable_and_warm_started(self) -> None:
        model = make_tabular_momdp("deep_sea_treasure", discount=0.999)
        solver = TorchPolicyGradientMOSolver(
            model,
            temperature=1.5,
            learning_rate=0.02,
            inner_steps=2,
            endpoint_steps=3,
            tolerance=1e-12,
            device="cpu",
        )
        weights = np.array(((1.0, 0.0), (0.0, 1.0), (0.5, 0.5)))
        first = solver.solve(SolverRequest(weights=weights, terminal=False))
        policies = first.decisions.reshape(3, len(model.transitions), -1)
        np.testing.assert_allclose(policies.sum(axis=2), 1.0, atol=1e-6)
        self.assertEqual(first.work.gradient_steps, 8)
        self.assertEqual(first.diagnostics["solver"], "linked_dst_policy_logit_adam")
        self.assertTrue(first.diagnostics["slots"][2]["warm_start_used"])
        second = solver.solve(SolverRequest(
            weights=weights[2:],
            warm_starts=first.decisions[2:],
            inner_steps=1,
            terminal=True,
        ))
        self.assertEqual(second.work.gradient_steps, 1)
        self.assertTrue(second.diagnostics["slots"][0]["solution_success"])

    def test_small_m2_and_m3_suites_write_complete_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            common = {
                "benchmark": "finite_mdp_policy",
                "implementation_status": "unit_preflight_not_reportable",
                "artifact_namespace": "finite_mdp_unit",
                "output_root": directory,
                "methods": ["uniform", "surface"],
                "seeds": [7],
                "solver": {
                    "discount": 0.95,
                    "temperature": 0.2,
                    "tolerance": 1e-9,
                    "max_iterations": 10000,
                },
            }
            dst = {
                **common,
                "tag": "dst-unit",
                "environment": "deep_sea_treasure",
                "surface": {
                    "partitions": 5,
                    "rounds": 1,
                    "alpha": 0.5,
                    "delta": 0.01,
                    "inverse_cdf_grid_size": 129,
                },
                "evaluation_reference": {"partitions": 8, "tolerance": 1e-9},
            }
            resource = {
                **common,
                "tag": "resource-unit",
                "environment": "resource_gathering",
                "surface": {
                    "partitions": 2,
                    "rounds": 1,
                    "alpha": 0.2,
                    "delta": 0.01,
                    "cache_level": 2,
                    "reconstruction_stencil": 6,
                    "transport": {
                        "backend": "torch",
                        "device": "cpu",
                        "degree": 2,
                        "collocation_points": 32,
                        "flow_steps": 2,
                        "certificate_subdivisions": 1,
                    },
                },
                "evaluation_reference": {"partitions": 4, "tolerance": 1e-9},
            }
            for config in (dst, resource):
                suite = run_suite(config, root=Path.cwd())
                summary = json.loads((suite / "summary.json").read_text())
                self.assertEqual(summary["cells"], 2)
                self.assertTrue((suite / "known_front.npz").is_file())
                self.assertTrue((suite / "regularized_policy_reference.npz").is_file())
                self.assertTrue((suite / "model.json").is_file())
                self.assertTrue((suite / "REPORT.md").is_file())
                for row in summary["runs"]:
                    run = Path(row["run_dir"])
                    self.assertTrue((run / "trace.npz").is_file())
                    self.assertTrue((run / "metrics.json").is_file())
                    self.assertTrue((run / "admission.json").is_file())


if __name__ == "__main__":
    unittest.main()
