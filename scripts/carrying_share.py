"""Carrying cost as a share of each query's full input (Hu & Tang loops).

    python scripts/carrying_share.py results data/hu_tang/winners_curse_supplement/data

Per query the solver receives: system = the evolving instruction (the artifact),
user = a fixed template, "Possible labels: <all labels>" plus the message for
TREC and Banking77, "Question: <problem>" for GSM8K (code/tasks.py). Tokens are
estimated as characters / 4. Message lengths are not bundled with the release, so
typical dataset means are used and marked as estimates.
"""
import json
import sys
from pathlib import Path

import pandas as pd

res, data = Path(sys.argv[1]), Path(sys.argv[2])
labels = {t: json.loads((data / f"{t}_labels.json").read_text()) for t in ("trec", "banking77")}
MSG_CHARS = {"trec": 50, "banking77": 60, "gsm8k": 240}  # estimated dataset means
fixed = {
    "trec": len("Possible labels: " + ", ".join(labels["trec"])) + 12 + MSG_CHARS["trec"],
    "banking77": len("Possible intents: " + ", ".join(labels["banking77"])) + 12 + MSG_CHARS["banking77"],
    "gsm8k": len("Question: ") + MSG_CHARS["gsm8k"],
}
r = pd.read_csv(res / "runs.csv")
r = r[(r.rule != "oracle") & (r.fresh != True)]  # noqa: E712
r["base_tokens"] = (r.task.map(fixed) + r.chars_seed) / 4
r["added_tokens"] = (r.chars_final - r.chars_seed) / 4
r["input_increase"] = r.added_tokens / r.base_tokens
print("Per-query input tokens: fixed template + seed instruction, and what the loop added\n")
out = r.groupby(["task", "rule"]).agg(
    runs=("run", "size"), base_tokens=("base_tokens", "median"),
    added_tokens=("added_tokens", "median"), input_increase=("input_increase", "median"))
print(out.round(2).to_string())
print("\nall rules, by task:")
print(r.groupby("task").agg(base=("base_tokens", "median"), added=("added_tokens", "median"),
                            increase=("input_increase", "median")).round(2).to_string())
