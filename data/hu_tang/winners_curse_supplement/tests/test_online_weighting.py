"""Closed-form regressions for heterogeneous candidate-pool noise weights."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from audit_report import shrunk_gain
from online_causal import one


class OnlineWeightingTests(unittest.TestCase):
    def test_online_noise_uses_the_spreads_degrees_of_freedom(self):
        # K=2 then K=3. The first pool has zero candidate-pair noise. The
        # second has mean pair noise 5/48 and two degrees of freedom. Its
        # pooled spread is 19/72, so h = 1 - ((2/3)*(5/48)/4)/(19/72).
        candidates = np.array([[0, 0, 0, 0], [1, 1, 1, 1],
                               [0, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0]])
        rec = one(candidates, candidates, None,
                  [np.array([0, 1]), np.array([2, 3, 4])], np.arange(4), 4)
        self.assertAlmostEqual(rec[0, 0], 1.0, places=14)
        self.assertAlmostEqual(rec[1, 0], 71 / 76, places=14)
        self.assertAlmostEqual(rec[1, 1], 1 / 3, places=14)

    def test_audit_shrinkage_matches_the_variable_pool_closed_form(self):
        def candidate(bits, name):
            return {"dbits": bits, "h": name}

        record = {"args": {"n": 4}, "gens": [
            {"inc_dbits": "0000", "accepted": False,
             "cands": [candidate("0000", "a"), candidate("1111", "b")]},
            {"inc_dbits": "0000", "accepted": True, "accepted_h": "e",
             "cands": [candidate("0000", "c"), candidate("1100", "d"),
                       candidate("1110", "e")]},
            {},  # The reported incumbent precedes the last generation.
        ]}
        # Mean effect 5/12 plus h=71/76 times the winner's excess 1/3.
        self.assertAlmostEqual(shrunk_gain(record), 83 / 114, places=14)


if __name__ == "__main__":
    unittest.main()
