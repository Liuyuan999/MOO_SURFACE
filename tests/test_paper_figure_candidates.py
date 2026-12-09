from __future__ import annotations

import unittest

from surface.cli.build_paper_figure_candidates import _anchor_ratios, _water_effects


class PaperFigureCandidateTests(unittest.TestCase):
    def test_anchor_ratios_use_common_solver_surface_over_uniform(self) -> None:
        rows = []
        for method, residual, igd, hv in (("surface", 1, 2, 6), ("uniform", 4, 4, 3)):
            rows.append({
                "environment": "task", "method": method, "deterministic_anchor": "True",
                "pf_area_voronoi_residual_mean": str(residual), "area_weighted_igd_mean": str(igd),
                "hypervolume_normalized_environment_returns_mean": str(hv),
            })
        self.assertEqual(_anchor_ratios(rows)["task"], {"residual": 0.25, "igd": 0.5, "hv": 2.0})

    def test_water_effects_pair_by_seed(self) -> None:
        rows = []
        for method, hv, count, spacing in (("uniform", 10, 4, 2), ("surface", 11, 6, 3)):
            rows.append({"method": method, "seed": "7", "hypervolume": str(hv), "nondominated_policies": str(count), "return_space_spacing": str(spacing)})
        value = _water_effects(rows)[0]
        self.assertAlmostEqual(value["hv_percent"], 10.0)
        self.assertEqual(value["nondominated_delta"], 2.0)
        self.assertEqual(value["spacing_ratio"], 1.5)


if __name__ == "__main__":
    unittest.main()
