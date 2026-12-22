"""Regression checks for the illustrative item-level simulator (not empirical LLM data)."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np


spec = importlib.util.spec_from_file_location(
    "selection_theory", Path(__file__).resolve().parents[1] / "code" / "theory.py"
)
theory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(theory)


class FixedTransitionRng:
    """Make the noisy selection set accept a candidate with proposed effect -0.1."""

    def random(self, shape):
        # The incumbent happens to fail every selection item. The candidate fixes each one.
        return np.full(shape, 0.9 if len(shape) == 2 else 0.0)

    def standard_normal(self, shape):
        # Default f=.1 gives mu=-.175, s=.175, hence delta=-.1.
        return np.full(shape, 3 / 7)


class ItemSimulatorTests(unittest.TestCase):
    def test_population_score_uses_realized_flip_probabilities(self):
        # q=.2, f=.1, delta=-.1 imply p_up=1/18 and p_down clipped to 1.
        # The candidate's population accuracy is .9/18 + .1*(1-1) = .05.
        with patch.object(theory.np.random, "default_rng", return_value=FixedTransitionRng()):
            gold, proxy = theory.simulate_items(1, 16, 1, reps=1)
        self.assertAlmostEqual(gold[-1, 0], 0.05)
        self.assertEqual(proxy[-1, 0], 1.0)

    def test_population_accuracy_stays_in_probability_range(self):
        for fresh in (False, True):
            for initial_accuracy in (0.0, 0.1, 0.9, 1.0):
                with self.subTest(fresh=fresh, f0=initial_accuracy), np.errstate(all="raise"):
                    gold, proxy = theory.simulate_items(
                        4, 16, 25, f0=initial_accuracy, fresh=fresh, reps=500, seed=0
                    )
                for trajectory in (gold, proxy):
                    self.assertTrue(np.isfinite(trajectory).all())
                    self.assertGreaterEqual(float(trajectory.min()), 0.0)
                    self.assertLessEqual(float(trajectory.max()), 1.0)

    def test_zero_discordance_cannot_change_population_accuracy(self):
        for initial_accuracy in (0.0, 0.1, 1.0):
            with np.errstate(all="raise"):
                gold, _ = theory.simulate_items(4, 16, 5, q=0, f0=initial_accuracy, reps=10)
            np.testing.assert_array_equal(gold, initial_accuracy)

    def test_invalid_probability_inputs_are_rejected(self):
        for key in ("q", "f0"):
            for value in (-0.1, 1.1, float("nan")):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    theory.simulate_items(4, 16, 1, **{key: value})


if __name__ == "__main__":
    unittest.main()
