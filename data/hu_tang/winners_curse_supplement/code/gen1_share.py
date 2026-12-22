"""Share of a greedy loop's final held-out gain that was realized in generation 1 (round-2 R2-Q1).
Confirmatory (V2a-d), 14B-proposer (V2s) and Qwen3.5-4B (V3q) greedy runs; ratio of mean gains per setting and n
(undefined where the mean final gain is below 1 point). Writes results/gen1_share.json."""
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "runs")


def bm(s):
    return (np.frombuffer(s.encode(), np.uint8) - 48).mean()


res = {}
for p in glob.glob(os.path.join(RUNS, "V2[abcds]_*_greedy_n*_s*.json")) + glob.glob(os.path.join(RUNS, "V3q_*_greedy_n*_s*.json")):
    d = json.load(open(p))
    if "final_artifact" not in d:
        continue
    m = re.match(r"(V2[abcds]|V3q)_(\w+?)_greedy_n(\d+)_s", os.path.basename(p))
    g0 = bm(d["seed_gbits"])
    res.setdefault(f"{m.group(1)}_{m.group(2)}|{m.group(3)}", []).append(
        ((d["gens"][0]["gold"] - g0) * 100, (d["gens"][-1]["gold"] - g0) * 100))
out = {}
for k in sorted(res):
    a = np.array(res[k])
    g1, gT = a[:, 0].mean(), a[:, 1].mean()
    out[k] = dict(runs=len(a), gain_gen1=float(g1), gain_final=float(gT), share=float(g1 / gT) if abs(gT) >= 1 else None)
    print(k, out[k])
json.dump(out, open(os.path.join(HERE, "..", "results", "gen1_share.json"), "w"), indent=1)
