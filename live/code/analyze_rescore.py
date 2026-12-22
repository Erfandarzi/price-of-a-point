"""Do the GSM8K confirmatory results survive re-scoring? (round-2 R3-Q4)

Uses results/rescore_gsm8k.json (seed and every final instruction re-scored R times on the confirmatory gold set, each
repetition in one batch). A run's re-scored gain is the mean over repetitions of acc(final) - acc(seed) within the
same repetition. Recomputes the GSM8K H1 (greedy n=256 minus n=16) and H4 (pilot minus greedy at n=16) seed-paired
tests with the re-scored gains and compares them with the originally logged gains. Also reports the repetition-to-
repetition spread of the seed and of the final instructions. Writes results/rescore_analysis.json.
"""
import json
import os
import re

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def bm(s):
    return (np.frombuffer(s.encode(), np.uint8) - 48).mean()


def main():
    d = json.load(open(os.path.join(RES, "rescore_gsm8k.json")))
    acc, seed = d["acc"], d["seed"]
    R = d["R"]
    rows = {}
    for run, r in d["runs"].items():
        m = re.match(r"V2d_gsm8k_(\w+)_n(\d+)_s(\d+)", run)
        rule, n, s = m.group(1), int(m.group(2)), int(m.group(3))
        rescored = float(np.mean([acc[r["final"]][k] - acc[seed][k] for k in range(R)])) * 100
        original = (r["final_gold_logged"] - bm(r["seed_gbits"])) * 100
        rows[(rule, n, s)] = dict(rescored=rescored, original=original)

    def paired(a, b, col):
        s = sorted({k[2] for k in rows if k[:2] == a} & {k[2] for k in rows if k[:2] == b})
        x = np.array([rows[a + (i,)][col] - rows[b + (i,)][col] for i in s])
        return dict(diff=float(x.mean()), se=float(x.std(ddof=1) / np.sqrt(len(x))), p=float(stats.ttest_1samp(x, 0).pvalue),
                    pairs=len(s), wins=int((x > 0).sum()))

    out = {}
    for col in ("original", "rescored"):
        out[col] = dict(H1=paired(("greedy", 256), ("greedy", 16), col), H4=paired(("pilot", 16), ("greedy", 16), col),
                        greedy16=float(np.mean([v[col] for k, v in rows.items() if k[:2] == ("greedy", 16)])),
                        greedy256=float(np.mean([v[col] for k, v in rows.items() if k[:2] == ("greedy", 256)])))
    seed_acc = np.array(acc[seed]) * 100
    finals = [np.array(acc[k]) * 100 for k in acc if k != seed]
    out["seed_acc_by_rep"] = seed_acc.tolist()
    out["final_rep_sd_mean"] = float(np.mean([f.std(ddof=1) for f in finals])) if R > 1 else None
    out["mean_abs_change_gain"] = float(np.mean([abs(v["rescored"] - v["original"]) for v in rows.values()]))
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(RES, "rescore_analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
