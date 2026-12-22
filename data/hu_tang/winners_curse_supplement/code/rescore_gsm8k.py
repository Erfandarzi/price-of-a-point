"""Re-score the GSM8K confirmatory instructions (round-2 R3-Q4: do H1 and H4 survive inference noise?).

The seed instruction and the final instruction of every confirmatory GSM8K run (V2d_*) are scored on the confirmatory
gold set (600 items) R times with the solver of the study (Qwen2.5-1.5B-Instruct, greedy, same prompt and max_tokens
as selfimprove.py). Each repetition sends all (instruction, item) pairs as one batch to a fresh server-side context
and bypasses the response cache (distinct cache tag per repetition), so repetitions differ only by batched-inference
nondeterminism. Writes results/rescore_gsm8k.json: per artifact hash, the gold accuracy of each repetition.

Usage (on a GPU server with Qwen2.5-1.5B-Instruct on :8300): python rescore_gsm8k.py --url http://localhost:8300 --R 3
"""
import argparse
import glob
import json
import os

import numpy as np

from llm import LLM, Cache, run
from selfimprove import h
from tasks import TASKS, split_pool_v2

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "runs")

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8300")
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--R", type=int, default=3)
ap.add_argument("--conc", type=int, default=512)
a = ap.parse_args()

task = TASKS["gsm8k"]()
gold, _ = split_pool_v2(task, 600)
arts, runs = {h(task.seed_artifact): task.seed_artifact}, {}
for p in sorted(glob.glob(os.path.join(RUNS, "V2d_gsm8k_*.json"))):
    d = json.load(open(p))
    if "final_artifact" not in d:
        continue
    assert [ex["id"] for ex in gold] == d["gold_ids"], p
    arts[h(d["final_artifact"])] = d["final_artifact"]
    runs[os.path.basename(p)[:-5]] = dict(final=h(d["final_artifact"]), seed_gbits=d["seed_gbits"],
                                          final_gold_logged=d["gens"][-1]["gold"])
print(f"{len(runs)} runs, {len(arts)} distinct instructions, {len(arts) * len(gold) * a.R} generations", flush=True)
cache = Cache(os.path.join(HERE, "..", "results", "rescore_cache.sqlite"))
keys = list(arts)
acc = {k: [] for k in keys}
bitsd = {k: [] for k in keys}
for r in range(a.R):
    llm = LLM(a.url, f"rescore-r{r}", concurrency=a.conc, cache=cache, model_name=a.model)
    reqs = [(arts[k], task.user(ex), 0) for k in keys for ex in gold]
    outs = run(llm.batch(reqs, max_tokens=task.max_tokens))
    for i, k in enumerate(keys):
        b = [task.score(ex, outs[i * len(gold) + j]) for j, ex in enumerate(gold)]
        acc[k].append(float(np.mean(b)))
        bitsd[k].append("".join(str(int(x)) for x in b))
    print(f"rep {r}: seed acc {acc[h(task.seed_artifact)][-1]:.4f}", flush=True)
json.dump(dict(seed=h(task.seed_artifact), acc=acc, bits=bitsd, runs=runs, R=a.R, model=a.model),
          open(os.path.join(HERE, "..", "results", "rescore_gsm8k.json"), "w"), indent=1)
