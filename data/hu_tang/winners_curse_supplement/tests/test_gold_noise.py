"""Regression checks for removal of shared incumbent noise from within-generation spread."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import numpy as np
from analyze_e1 import within_gold_noise


class GoldNoiseTests(unittest.TestCase):
    def test_identical_candidates_have_no_selection_noise(self):
        # The incumbent varies by item, but that shared component cannot distinguish candidates.
        candidates = np.tile([1, 0, 1, 1, 0, 0], (4, 1))
        incumbent = np.array([0, 1, 1, 0, 0, 1])
        differences = candidates - incumbent
        self.assertEqual(within_gold_noise(differences, {0: [0, 1, 2, 3]}), 0.0)
        self.assertGreater(np.mean(differences ** 2) - differences.mean() ** 2, 0.0)

    def test_changing_incumbent_does_not_change_within_noise(self):
        rng = np.random.default_rng(91)
        candidates = rng.binomial(1, .55, (7, 80))
        groups = {0: [0, 1, 2], 1: [3, 4, 5, 6]}
        shared = rng.binomial(1, .6, (1, 80))
        for weighting in ("dof", "candidates"):
            self.assertAlmostEqual(within_gold_noise(candidates, groups, weighting),
                                   within_gold_noise(candidates - shared, groups, weighting), places=14)

    def test_variable_pool_sizes_match_pairwise_noise_identity(self):
        rng = np.random.default_rng(27)
        candidates = rng.binomial(1, .5, (8, 100))
        groups = {0: [0, 1], 1: [2, 3, 4, 5, 6], 2: [7]}
        for weighting in ("dof", "candidates"):
            numer = denom = 0.0
            for indices in groups.values():
                if len(indices) < 2:
                    continue
                pairs = [np.var(candidates[a] - candidates[b]) / 2
                         for j, a in enumerate(indices) for b in indices[j + 1:]]
                weight = len(indices) - 1 if weighting == "dof" else len(indices)
                numer += weight * np.mean(pairs) / candidates.shape[1]
                denom += weight
            self.assertAlmostEqual(within_gold_noise(candidates, groups, weighting), numer / denom, places=14)


if __name__ == "__main__":
    unittest.main()
