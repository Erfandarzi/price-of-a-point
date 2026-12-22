"""Sensitivity of the pre-registered tests (reported because the study was not powered by a prior calculation).

For each paired comparison of analyze_v2.py, the minimal detectable difference at 80% power for a two-sided paired
t-test at level alpha, given the observed standard deviation of the paired differences:
    MDE = (t_{1-alpha/2, m-1} + t_{0.8, m-1}) * sd / sqrt(m),
with alpha = 0.05 (unadjusted) and alpha = 0.05 / k (the most stringent Holm step within a family of k tests).
Writes results/power_v2.json.
"""
import json
import os

import numpy as np
from scipy import stats

from analyze_v2 import load

HERE = os.path.dirname(os.path.abspath(__file__))


def diffs(df, s, a, b, col):
    x = df[(df.setting == s) & (df.rule == a[0]) & (df.n == a[1])].set_index("seed")[col]
    y = df[(df.setting == s) & (df.rule == b[0]) & (df.n == b[1])].set_index("seed")[col]
    i = x.index.intersection(y.index)
    return (x[i] - y[i]).values


def mde(d, alpha):
    m = len(d)
    if m < 3:
        return None
    return float((stats.t.ppf(1 - alpha / 2, m - 1) + stats.t.ppf(0.8, m - 1)) * d.std(ddof=1) / np.sqrt(m))


def main():
    df = load()
    fam = {"H1": ([("V2a"), ("V2c"), ("V2d")], ("greedy", 256), ("greedy", 16), "gain"),
           "H2": (["V2a", "V2b", "V2c", "V2d"], ("greedy", 16), ("greedy", 256), "gap"),
           "H4": (["V2a", "V2b", "V2c", "V2d"], ("pilot", 16), ("greedy", 16), "gain"),
           "H5": (["V2a", "V2b", "V2c", "V2d"], ("confirm", 16), ("greedy", 16), "gain")}
    out = {}
    for h, (sets, a, b, col) in fam.items():
        k = len(sets)
        pooled = []
        for s in sets:
            d = diffs(df, s, a, b, col)
            pooled += list(d)
            out[f"{h}|{s}"] = dict(pairs=len(d), sd=float(d.std(ddof=1)) if len(d) > 1 else None,
                                   mde_05=mde(d, 0.05), mde_holm=mde(d, 0.05 / k))
        if h in ("H4", "H5"):
            d = np.array(pooled)
            out[f"{h}|pooled"] = dict(pairs=len(d), sd=float(d.std(ddof=1)), mde_05=mde(d, 0.05))
    json.dump(out, open(os.path.join(HERE, "..", "results", "power_v2.json"), "w"), indent=1)
    for k, v in out.items():
        print(k, {q: (round(x, 2) if isinstance(x, float) else x) for q, x in v.items()})


if __name__ == "__main__":
    main()
