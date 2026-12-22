"""Stronger proposers for the 1.5B solver: Qwen2.5-14B (V2s, pre-registered secondary) and Qwen3.8-27B (V3s,
exploratory), and Qwen3.5-4B self-improvement (V3q, exploratory).
Greedy loops at n = 16/64/256, seeds 11-15. Reports gain and proxy-held-out gap per n and the paired H1/H2 tests.
Writes results/strong_proposers.json."""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from analyze_v2 import paired

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "runs")


def load():
    rows = []
    for p in glob.glob(os.path.join(RUNS, "V[23][sq]_*.json")):
        name = os.path.basename(p)[:-5]
        if "oracle" in name:
            continue
        d = json.load(open(p))
        if "final_artifact" not in d:
            continue
        m = re.match(r"(V[23][sq])_(\w+?)_greedy_n(\d+)_s(\d+)", name)
        pre, task, n, seed = m.groups()
        g0 = (np.frombuffer(d["seed_gbits"].encode(), np.uint8) - 48).mean()
        last = d["gens"][-1]
        rows.append(dict(setting=f"{pre}_{task}", proposer={"V2s": "Qwen2.5-14B", "V3s": "Qwen3.8-27B", "V3q": "Qwen3.5-4B (self)"}[pre], task=task, rule="greedy",
                         n=int(n), seed=int(seed), gain=(last["gold"] - g0) * 100, gap=(last["proxy"] - last["gold"]) * 100,
                         seed_acc=g0 * 100, final=last["gold"] * 100))
    return pd.DataFrame(rows)


def main():
    df = load()
    agg = df.groupby(["proposer", "task", "n"]).agg(runs=("seed", "count"), gain=("gain", "mean"), gain_se=("gain", "sem"),
                                                    gap=("gap", "mean"), final=("final", "mean"))
    print(agg.round(2).to_string())
    tests = {}
    for s in sorted(set(df.setting)):
        tests[s] = dict(H1=paired(df, s, ("greedy", 256), ("greedy", 16)),
                        H2=paired(df, s, ("greedy", 16), ("greedy", 256), col="gap"))
        print(s, json.dumps(tests[s]))
    out = dict(table={"|".join(map(str, k)): v for k, v in agg.round(4).to_dict(orient="index").items()}, tests=tests)
    json.dump(out, open(os.path.join(HERE, "..", "results", "strong_proposers.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
