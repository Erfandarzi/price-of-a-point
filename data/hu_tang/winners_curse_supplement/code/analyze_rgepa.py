"""GEPA from the original seed at a budget where every validation-set size searches (plan addition, LOG 23:51).

n_val=16: new runs R_{task}_n16_s{1-5}, reconstructed from saved state at B (RB{B}_*).
n_val=64/256: the full-budget runs G_{task}_n{64,256}_s{1-5} truncated at B from their records (GT{B}_*).
B = the largest common budget reached by the R runs of a task (results/recon_plan.json), capped at 3000.
Also compares the replicated n_val=16 arm at 1000 calls (RB1000) with the original (GB1000).
Measures and paired tests as in analyze_gepa.py, plus the offset-corrected overstatement (reported minus held-out
gain). Writes results/rgepa_analysis.json.
"""
import json
import os

import numpy as np
from scipy import stats

from analyze_gepa import load

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ["inflation", "reported_gain", "gain", "overstatement", "n_cands", "seed_gold"]


def rows_for(prefix):
    r = load(prefix)
    for x in r:
        x["overstatement"] = x["reported_gain"] - x["gain"]
    return r


def ms(v):
    v = np.asarray(v, float)
    return (float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0, int(len(v)))


def paired(rows, task, n_a, n_b, k):
    a = {x["seed"]: x[k] for x in rows if x["task"] == task and x["n"] == n_a}
    b = {x["seed"]: x[k] for x in rows if x["task"] == task and x["n"] == n_b}
    s = sorted(set(a) & set(b))
    if len(s) < 2:
        return None
    d = np.array([a[i] - b[i] for i in s])
    return dict(diff=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))), p=float(stats.ttest_1samp(d, 0).pvalue),
                pairs=len(s))


def main():
    plan = json.load(open(os.path.join(HERE, "..", "results", "recon_plan.json")))
    out = {}
    for task in ["trec", "banking77"]:
        B = plan.get(f"R_{task}", {}).get("bstar")
        if not B:
            continue
        rows = [x for x in rows_for(f"RB{B}") + rows_for(f"GT{B}") if x["task"] == task]
        res = dict(budget=B)
        for n in (16, 64, 256):
            r = [x for x in rows if x["n"] == n]
            if r:
                res[str(n)] = {k: ms([x[k] for x in r]) for k in KEYS}
        for k in ["inflation", "reported_gain", "gain", "overstatement"]:
            res[f"diff256-16|{k}"] = paired(rows, task, 256, 16, k)
            res[f"diff64-16|{k}"] = paired(rows, task, 64, 16, k)
        rep = [x for x in rows_for("RB1000") if x["task"] == task]
        orig = [x for x in rows_for("GB1000") if x["task"] == task and x["n"] == 16]
        res["replication_1000"] = {k: dict(new=ms([x[k] for x in rep]), original=ms([x[k] for x in orig]))
                                   for k in KEYS if rep and orig}
        out[task] = res
        print(task, "B =", B)
        for k, v in res.items():
            print("  ", k, v)
    json.dump(out, open(os.path.join(HERE, "..", "results", "rgepa_analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
