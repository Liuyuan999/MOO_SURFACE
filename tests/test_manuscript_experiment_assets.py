from __future__ import annotations

import unittest

import numpy as np

from surface.cli.build_manuscript_experiment_assets import _average_ranks, _rank_summary


class ManuscriptExperimentAssetTests(unittest.TestCase):
    def test_average_ranks_preserve_ties(self) -> None:
        ranks = _average_ranks([2.0, 1.0, 1.0, 4.0])
        np.testing.assert_allclose(ranks, [3.0, 1.5, 1.5, 4.0])

    def test_rank_summary_emits_across_group_standard_deviations(self) -> None:
        methods = ("surface", "uniform", "umod", "deagng", "lmpfe", "subset", "nsga3", "smsemoa", "moead", "moead_awa")
        rows = []
        fields = ("mass_max_relative_deviation_mean", "area_weighted_igd_mean", "pf_area_fill_distance_mean", "normalized_hypervolume_gap_mean")
        for task_index, benchmark in enumerate(("zdt1", "zdt2")):
            for method_index, method in enumerate(methods):
                row = {"benchmark": benchmark, "objectives": 2, "returned_points": 11, "method": method}
                for field_index, field in enumerate(fields):
                    row[field] = float(method_index if task_index == 0 else len(methods) - method_index) + 0.01 * field_index
                rows.append(row)
        summary = _rank_summary(rows)
        self.assertTrue(all("coverage_rank_sample_std" in row for row in summary))
        self.assertTrue(all("normalized_hypervolume_gap_mean_rank_sample_std" in row for row in summary))


if __name__ == "__main__":
    unittest.main()
