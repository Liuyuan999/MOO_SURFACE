"""Integration tests for pinned Pymoo problems and population baselines."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from surface.baselines.pymoo_population import PymooPopulationBaseline, PymooPopulationSettings
from surface.benchmarks.synthetic.objective import make_objective_problem
from surface.cli.run_population import run_suite


class PymooBaselineTests(unittest.TestCase):
    def test_every_configured_problem_constructs_and_evaluates(self) -> None:
        names = ("zdt1", "zdt2", "zdt3", "zdt4", "zdt6")
        names += tuple(f"dtlz{index}" for index in range(1, 8))
        for name in names:
            n_obj = 2 if name.startswith("zdt") else 3
            with self.subTest(name=name):
                problem = make_objective_problem(name, n_obj=n_obj, n_var=10)
                midpoint = (problem.lower_bounds + problem.upper_bounds)[None, :] / 2.0
                objectives = problem.evaluate(midpoint)
                self.assertEqual(objectives.shape, (1, n_obj))
                self.assertTrue(np.all(np.isfinite(objectives)))

    def test_three_classical_algorithms_complete_small_run(self) -> None:
        problem = make_objective_problem("zdt1", n_obj=2, n_var=10)
        for algorithm in ("moead", "nsga3", "smsemoa"):
            with self.subTest(algorithm=algorithm):
                settings = PymooPopulationSettings(
                    algorithm=algorithm,
                    population_size=8,
                    evaluation_budget=16,
                    seed=7,
                    reference_partitions=7,
                )
                result = PymooPopulationBaseline(settings, n_obj=2).run(problem)
                self.assertEqual(result.decisions.shape, (8, 10))
                self.assertEqual(result.objectives.shape, (8, 2))
                self.assertGreaterEqual(result.work.objective_evaluations, 16)
                self.assertEqual(result.metadata["reporting_status"], "smoke_only_not_reportable")

    def test_runner_writes_complete_append_only_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = {
                "benchmark": "synthetic_smoke_test",
                "implementation_status": "official_dependency_available_smoke_only",
                "tag": "unit",
                "output_root": directory,
                "methods": ["moead", "nsga3", "smsemoa"],
                "seeds": [3],
                "reference_partitions": {"2": 7},
                "evaluation_budgets": {"2": 16},
                "operators": {
                    "sbx_probability": 0.5,
                    "sbx_eta": 20.0,
                    "offspring": 2,
                    "pm_probability": 0.9,
                    "pm_eta": 20.0,
                    "moead_neighbors": 3,
                    "moead_neighbor_mating_probability": 0.3,
                },
                "problems": [
                    {"name": "zdt1", "objectives": [2], "decision_variables": 10},
                ],
            }
            suite = run_suite(config, root=Path.cwd())
            summary = json.loads((suite / "summary.json").read_text())
            self.assertEqual(summary["cells"], 3)
            self.assertEqual(summary["failures"], 0)
            for row in summary["runs"]:
                run_dir = Path(row["run_dir"])
                self.assertTrue((run_dir / "trace.npz").is_file())
                self.assertTrue((run_dir / "manifest.json").is_file())
                self.assertTrue((run_dir / "metrics.json").is_file())


if __name__ == "__main__":
    unittest.main()
