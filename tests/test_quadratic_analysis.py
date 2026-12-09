"""Tests for source-indexed quadratic exact/inexact analysis."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from surface.cli.analyze_quadratic import analyze_quadratic


def _config(inner_steps):
    return {
        "benchmark": "quadratic_ls_m3",
        "mesh_level": 2,
        "free_probes": 3,
        "delta": 0.01,
        "rounds": 1,
        "alpha": 0.2,
        "inner_steps": inner_steps,
        "transport": {"degree": 2},
        "density_cache_level": 4,
        "evaluation": {"curved_cell_subdivisions": [1, 2]},
        "comparison": {"protocol": "matched_count", "methods": ["uniform", "surface"]},
    }


def _metric(method: str, inner_steps: int | None):
    return {
        "inner_steps": inner_steps,
        "method": method,
        "run_dir": f"/runs/{method}-{inner_steps}",
        "gradient_steps": 0 if inner_steps is None else inner_steps,
        "terminal_max_decision_error": 0.0,
        "terminal_max_scalarized_objective_gap": 0.0,
        "independent_curved_cell_residuals": {"1": 0.02, "2": 0.01},
        "curved_cell_refinement_disagreement": 0.001,
        "terminal_density_sup_error_on_evaluation_grid": 0.01 if method == "surface" else None,
        "heldout_divergence_error": 0.01 if method == "surface" else None,
        "maximum_mass_defect": 0.01 if method == "surface" else None,
        "minimum_orientation_ratio": 0.8,
        "maximum_face_drift": 1e-15 if method == "surface" else None,
        "maximum_cell_condition": 2.0,
    }


class QuadraticAnalysisTests(unittest.TestCase):
    def test_matched_exact_inexact_analysis_writes_all_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inexact, exact = root / "inexact", root / "exact"
            inexact.mkdir()
            exact.mkdir()
            (inexact / "config.resolved.yaml").write_text(
                yaml.safe_dump(_config([1, 2, 4, 8, 16]))
            )
            exact_config = _config(None)
            exact_config["comparison"]["protocol"] = "matched_count_exact_reference"
            (exact / "config.resolved.yaml").write_text(yaml.safe_dump(exact_config))
            inexact_rows = [
                _metric(method, steps)
                for steps in (1, 2, 4, 8, 16)
                for method in ("uniform", "surface")
            ]
            exact_rows = [_metric(method, None) for method in ("uniform", "surface")]
            (inexact / "summary.json").write_text(json.dumps(inexact_rows))
            (exact / "summary.json").write_text(json.dumps(exact_rows))
            output = analyze_quadratic(inexact, exact)
            payload = json.loads(
                (output / "quadratic_exact_inexact.json").read_text()
            )
            self.assertEqual(payload["decision"]["status"], "approved")
            self.assertEqual(len(payload["rows"]), 12)
            for name in (
                "quadratic_exact_inexact.csv",
                "quadratic_exact_inexact.png",
                "REPORT.md",
            ):
                self.assertTrue((output / name).is_file())

    def test_protocol_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inexact, exact = root / "inexact", root / "exact"
            inexact.mkdir()
            exact.mkdir()
            left, right = _config([1, 2, 4, 8, 16]), _config(None)
            right["alpha"] = 0.5
            (inexact / "config.resolved.yaml").write_text(yaml.safe_dump(left))
            (exact / "config.resolved.yaml").write_text(yaml.safe_dump(right))
            (inexact / "summary.json").write_text("[]")
            (exact / "summary.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "alpha"):
                analyze_quadratic(inexact, exact)

    def test_gpu_backend_is_execution_provenance_not_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inexact, exact = root / "inexact", root / "exact"
            inexact.mkdir()
            exact.mkdir()
            left, right = _config([1, 2, 4, 8, 16]), _config(None)
            right["transport"].update({"backend": "torch", "device": "cuda"})
            (inexact / "config.resolved.yaml").write_text(yaml.safe_dump(left))
            (exact / "config.resolved.yaml").write_text(yaml.safe_dump(right))
            (inexact / "summary.json").write_text(json.dumps([
                _metric(method, steps)
                for steps in (1, 2, 4, 8, 16)
                for method in ("uniform", "surface")
            ]))
            (exact / "summary.json").write_text(json.dumps([
                _metric(method, None) for method in ("uniform", "surface")
            ]))
            output = analyze_quadratic(inexact, exact)
            payload = json.loads((output / "quadratic_exact_inexact.json").read_text())
            self.assertEqual(payload["decision"]["status"], "approved")
            self.assertTrue(payload["decision"]["protocol_checks"]["transport"])


if __name__ == "__main__":
    unittest.main()
