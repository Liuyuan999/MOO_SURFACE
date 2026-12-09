"""Tests for source-aware finite-MDP policy-update decision reports."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import yaml

from surface.cli.analyze_finite_mdp_policy import PINNED_DST_COMMIT, analyze


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class FiniteMDPAnalysisTests(unittest.TestCase):
    def _suite(self, root: Path, methods: tuple[str, ...]) -> Path:
        suite = root / "suite"
        suite.mkdir()
        (suite / "config.resolved.yaml").write_text(yaml.safe_dump({
            "environment": "resource_gathering",
            "methods": ["uniform", "surface"],
            "seeds": [101],
            "solver": {
                "kind": "linked_policy_logit_adam",
                "source_commit": PINNED_DST_COMMIT,
                "inner_steps": 100,
            },
            "surface": {"rounds": 1},
            "method_solver": {"uniform": {"inner_steps": 100}},
        }), encoding="utf-8")
        records = []
        for method in methods:
            run = root / method
            run.mkdir()
            _write_json(run / "metrics.json", {
                "solver": "linked_dst_policy_logit_adam",
                "returned_points": 21,
                "igd_normalized_return": 0.1,
                "fill_distance_normalized_return": 0.2,
                "spacing_normalized_return": 0.01,
                "hypervolume_normalized_return": 0.5,
                "evaluation_reference_coverage_at_0p05": 0.3,
                "maximum_regularized_value_discrepancy": 1e-8,
                "maximum_policy_return_re_evaluation_discrepancy": 0.0,
                "maximum_policy_evaluation_linear_residual": 1e-14,
                "maximum_policy_gradient_norm": 1e-5,
                "work": {"gradient_steps": 100, "scalarized_solves": 21},
                "chart": {
                    "duplicate_return_vectors_tolerance_1e-10": 0,
                    "minimum_chart_tangent_singular_value": 1e-3,
                },
            })
            _write_json(run / "admission.json", {"admitted": True, "checks": {}})
            metadata = {"solver_protocol": {"source_commit": PINNED_DST_COMMIT}}
            if method == "surface":
                metadata["transport_certificates"] = [{
                    "min_orientation_ratio": 0.8,
                    "face_drift": 1e-14,
                    "mass_defect": 0.02,
                    "max_cell_condition": 2.0,
                }]
            _write_json(run / "method_metadata.json", metadata)
            records.append({"method": method, "seed": 101, "run_dir": str(run)})
        _write_json(suite / "matrix_status.json", records)
        return suite

    def test_incomplete_suite_is_not_decidable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            suite = self._suite(Path(directory), ("uniform",))
            output = analyze(suite)
            result = json.loads((output / "policy_update_decision.json").read_text())
            self.assertEqual(result["decision"]["status"], "incomplete_not_decidable")
            self.assertEqual(result["decision"]["missing_cells"][0]["method"], "surface")

    def test_complete_admitted_suite_is_approved_as_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            suite = self._suite(Path(directory), ("uniform", "surface"))
            output = analyze(suite)
            result = json.loads((output / "policy_update_decision.json").read_text())
            self.assertEqual(
                result["decision"]["status"], "approved_preflight_not_reportable",
            )
            surface = next(row for row in result["rows"] if row["method"] == "surface")
            self.assertEqual(surface["transport_rounds"], 1)
            self.assertAlmostEqual(surface["maximum_mass_defect"], 0.02)
            work = result["decision"]["work_comparison"]
            self.assertTrue(work["configured_adaptation_budget_matched"])
            self.assertAlmostEqual(
                work["executed_gradient_work_ratio_surface_to_uniform"], 1.0,
            )


if __name__ == "__main__":
    unittest.main()
