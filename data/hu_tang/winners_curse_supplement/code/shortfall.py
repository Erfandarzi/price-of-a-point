"""Share of generations with fewer than K valid candidates (reviewer request: previously unscripted).
Writes results/shortfall.json."""
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "runs")
GROUPS = {"exploratory 1.5B vLLM (R1)": "R1_*", "exploratory GSM8K vLLM (R3)": "R3_*", "exploratory 7B vLLM (R2)": "R2_*",
          "exploratory 1.5B llama.cpp (E)": "E[123]_*", "confirmatory (V2a-d)": "V2[a-d]_*", "14B proposer (V2s)": "V2s_*",
          "Qwen3.5-4B (V3q)": "V3q_*"}
out = {}
for lab, pat in GROUPS.items():
    tot = short = 0
    for p in glob.glob(os.path.join(RUNS, pat + ".json")):
        d = json.load(open(p))
        if "final_artifact" not in d:
            continue
        K = d["args"].get("K", 4)
        for g in d["gens"]:
            tot += 1
            short += g.get("n_cands", K) < g.get("K", K)  # per-generation K (resolution matching shrinks K by design)
    out[lab] = dict(generations=tot, share_short=short / max(tot, 1))
    print(f"{lab:34s} generations {tot:6d}  share with < K candidates {100 * short / max(tot, 1):5.1f}%")
json.dump(out, open(os.path.join(HERE, "..", "results", "shortfall.json"), "w"), indent=1)
