"""Smoke tests for the pinned official MO-Gymnasium adapter."""

from __future__ import annotations

import unittest

try:
    from surface.benchmarks.mogym.adapter import ENVIRONMENTS, make_environment, provenance
except ModuleNotFoundError:
    ENVIRONMENTS = {}
    make_environment = None
    provenance = None


@unittest.skipIf(make_environment is None, "mo-gymnasium is not installed")
class MOGymAdapterTests(unittest.TestCase):
    def test_all_pinned_environments_construct_and_reset(self) -> None:
        expected_dimensions = {
            "deep_sea_treasure": 2,
            "resource_gathering": 3,
            "fruit_tree": 6,
            "minecart": 3,
            "water_reservoir": 2,
        }
        for name, dimension in expected_dimensions.items():
            with self.subTest(name=name):
                env = make_environment(name)
                env.reset(seed=7)
                self.assertEqual(env.unwrapped.reward_space.shape, (dimension,))
                self.assertEqual(provenance(name).package_version, "1.3.2")
                env.close()


if __name__ == "__main__":
    unittest.main()
