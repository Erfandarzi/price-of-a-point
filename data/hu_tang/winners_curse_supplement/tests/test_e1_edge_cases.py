"""Edge cases for the legacy centered diagnostic and empirical-effect predictor."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from analyze_e1 import fresh_split_analysis, nonparam_prediction, subsample_analysis


def row(selection, gold, incumbent_selection=None, gen=1):
    return dict(run="test", gen=gen, cd=np.asarray(selection, dtype=np.int16),
                inc_d=np.zeros(len(selection), dtype=np.int16) if incumbent_selection is None
                else np.asarray(incumbent_selection, dtype=np.int16),
                cg=np.asarray(gold, dtype=np.int16), inc_g=np.zeros(len(gold), dtype=np.int16))


class LegacyDiagnosticTests(unittest.TestCase):
    def test_centered_prediction_is_invariant_to_incumbent_noise(self):
        selection = [np.r_[np.ones(6), np.zeros(24)], np.r_[np.ones(18), np.zeros(12)]]
        gold = [np.r_[np.ones(30), np.zeros(270)], np.r_[np.ones(270), np.zeros(30)]]
        a = [row(d, g) for d, g in zip(selection, gold)]
        b = [row(d, g, np.tile([0, 1], 15)) for d, g in zip(selection, gold)]
        ma, pa = subsample_analysis(a, n_list=(10, 20), reps=20)
        mb, pb = subsample_analysis(b, n_list=(10, 20), reps=20)
        self.assertNotAlmostEqual(ma["v"], mb["v"], places=6)
        self.assertAlmostEqual(ma["vcc"], mb["vcc"], places=14)
        for x, y in zip(pa, pb):
            self.assertAlmostEqual(x["h2_pred"], y["h2_pred"], places=14)
            self.assertAlmostEqual(x["slope"], y["slope"], places=14)

    def test_singleton_does_not_enter_centered_regression(self):
        rows = [row(np.r_[np.ones(6), np.zeros(24)], np.r_[np.ones(30), np.zeros(270)]),
                row(np.r_[np.ones(18), np.zeros(12)], np.r_[np.ones(270), np.zeros(30)])]
        _, base = subsample_analysis(rows, n_list=(30,), reps=1)
        _, extra = subsample_analysis(rows + [row(np.ones(30), np.ones(300), gen=2)], n_list=(30,), reps=1)
        self.assertAlmostEqual(base[0]["slope"], 2.0)
        self.assertAlmostEqual(extra[0]["slope"], 2.0)

    def test_fresh_split_singleton_does_not_enter_centered_regression(self):
        rows = [row(np.zeros(30), np.r_[np.ones(30), np.zeros(270)]),
                row(np.zeros(30), np.r_[np.ones(270), np.zeros(30)])]
        base = fresh_split_analysis(rows, n_list=(32,), reps=20, seed=7)[0]
        extra = fresh_split_analysis(rows + [row(np.ones(30), np.ones(300), gen=2)],
                                     n_list=(32,), reps=20, seed=7)[0]
        # A singleton has no centered contrast, regardless of its raw effect.
        self.assertAlmostEqual(extra["slope"], base["slope"], places=14)
        self.assertAlmostEqual(extra["slope_sd"], base["slope_sd"], places=14)
        self.assertEqual(extra["per_gen_excess"], base["per_gen_excess"])
        self.assertEqual(extra["ratio"], base["ratio"])

    def test_fresh_split_requires_a_within_generation_contrast(self):
        with self.assertRaisesRegex(ValueError, "at least two candidates"):
            fresh_split_analysis([row(np.zeros(30), np.zeros(300))], n_list=(32,), reps=1)

    def test_zero_effect_spread_has_zero_true_selection_differential(self):
        a = np.r_[np.ones(150), np.zeros(150)]
        for b in (a, 1 - a):
            rows = [row(a[:30], a), row(b[:30], b)]
            with np.errstate(all="raise"):
                predicted = nonparam_prediction(rows, n_list=(8, 16), sims=100)
            self.assertEqual(predicted, {8: 0.0, 16: 0.0})

    def test_only_singletons_have_no_empirical_within_generation_distribution(self):
        rows = [row(np.zeros(30), np.zeros(300))]
        with self.assertRaisesRegex(ValueError, "at least two candidates"):
            nonparam_prediction(rows, n_list=(8,), sims=10)


if __name__ == "__main__":
    unittest.main()
