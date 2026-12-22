"""Prefix selection and order must not alter Monte Carlo model predictions."""
from pathlib import Path
import contextlib
import io
import json
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import gepa_predict_val as prediction


class PrefixRandomStreamTests(unittest.TestCase):
    def test_standalone_combined_and_reversed_prefixes_are_identical(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            runs.mkdir()
            for prefix, count in (("A", 3), ("B", 5)):
                for n in (16, 64):
                    for seed in (1, 2):
                        candidates = [dict(val_score=.2 + .1 * i,
                                           gold_acc=.2 + .05 * i * (n / 16) ** .2) for i in range(count)]
                        record = dict(run="fixture", candidates=candidates, best_idx=count - 1)
                        (runs / f"{prefix}_trec_n{n}_s{seed}.json").write_text(json.dumps(record), encoding="utf-8")
            vectors = [np.roll(np.r_[np.ones(8), np.zeros(8)], i) for i in range(4)]
            with mock.patch.object(prediction, "RES", str(root)), \
                 mock.patch.object(prediction, "RUNS", str(runs)), \
                 mock.patch.object(prediction, "logs", return_value={"fixture": "fixture.log"}), \
                 mock.patch.object(prediction, "val_vectors", return_value=vectors):
                def invoke(prefixes):
                    with mock.patch.object(sys, "argv", ["gepa_predict_val.py", *prefixes]), \
                         contextlib.redirect_stdout(io.StringIO()):
                        prediction.main()
                    return {prefix: json.loads((root / f"gepa_predict_val_{prefix}.json").read_text())
                            for prefix in prefixes}
                expected = {**invoke(["A"]), **invoke(["B"])}
                self.assertEqual(invoke(["A", "B"]), expected)
                self.assertEqual(invoke(["B", "A"]), expected)


if __name__ == "__main__":
    unittest.main()
