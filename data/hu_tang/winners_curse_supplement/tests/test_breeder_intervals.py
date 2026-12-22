"""The plotted winner's-curse estimate and its bootstrap must use the same splits."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from analyze_e1 import fresh_split_analysis, ratio_ci
from fig_breeder import plot_ratio_intervals
import matplotlib.pyplot as plt


class BreederIntervalTests(unittest.TestCase):
    def test_bootstrap_center_matches_reported_200_split_ratio(self):
        rng = np.random.default_rng(8)
        rows = []
        for generation, candidates in ((1, 2), (2, 3), (3, 4)):
            incumbent = rng.integers(0, 2, 300, dtype=np.int16)
            for _ in range(candidates):
                candidate = rng.integers(0, 2, 300, dtype=np.int16)
                rows.append(dict(run="test", gen=generation, cg=candidate, inc_g=incumbent))
        results = fresh_split_analysis(rows, n_list=(16, 32), reps=200)
        self.assertEqual(len(results), 2)
        for result in results:
            clusters = np.asarray(result["per_gen_excess"])
            self.assertEqual(clusters.shape, (3, 2))
            center, _, _ = ratio_ci(clusters)
            self.assertAlmostEqual(center, result["ratio"], places=12)

    def test_interval_endpoints_are_not_reflected_around_points(self):
        figure, axis = plt.subplots()
        try:
            # Deliberately put one point above and one below its interval.
            plot_ratio_intervals(axis, [0.3, 0.6], [0.9, -0.1], [[0.1, 0.2], [0.4, 0.5]], "C0", "o")
            segments = axis.collections[0].get_segments()
            np.testing.assert_allclose(segments[0], [[0.3, 0.1], [0.3, 0.2]])
            np.testing.assert_allclose(segments[1], [[0.6, 0.4], [0.6, 0.5]])
            np.testing.assert_allclose(axis.lines[0].get_ydata(), [0.9, -0.1])
        finally:
            plt.close(figure)

    def test_identical_candidates_have_finite_observable_estimate(self):
        scores = np.zeros(300, dtype=np.int16)
        rows = [dict(run="test", gen=1, cg=scores, inc_g=scores) for _ in range(4)]
        with np.errstate(all="raise"):
            result = fresh_split_analysis(rows, n_list=(16,), reps=3)[0]
        self.assertEqual(result["h2_obs"], 0.0)
        self.assertEqual(result["h2_obs_sd"], 0.0)


if __name__ == "__main__":
    unittest.main()
