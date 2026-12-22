"""Do loops copy their practice questions into the prompt? (Hu & Tang records)

    python scripts/memorization.py data/hu_tang/winners_curse_supplement/results live/data

An item is "quoted" by an instruction if the instruction contains one of the item's rare
word 5-grams: a 5-gram that occurs in at most two questions of the whole task pool, so
generic openers ("what is the name of") never count. For each run's final instruction:
  practice quoted   share of the selection-set items (shown to the proposer as failures)
  held-out quoted   share of the 600 gold items (never shown): the chance rate
  copied share      share of the instruction's own 5-grams that are rare 5-grams of
                    practice items, i.e. how much of the prompt is copied practice text
"""
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def grams(text, k=5):
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {tuple(w[i:i + k]) for i in range(len(w) - k + 1)}


def main(results: str, pools: str) -> None:
    pool, rare = {}, {}
    for task in ("trec", "banking77", "gsm8k"):
        rows = [json.loads(l) for l in Path(pools, f"{task}.jsonl").read_text().split("\n") if l.strip()]
        pool[task] = {r["id"]: r["question"] for r in rows}
        df = collections.Counter(g for q in pool[task].values() for g in grams(q))
        rare[task] = {i: {g for g in grams(q) if df[g] <= 2} for i, q in pool[task].items()}
    out = []
    for p in sorted((Path(results) / "runs").glob("*.json")):
        rec = json.loads(p.read_text())
        if "gens" not in rec or "D_ids" not in rec:
            continue
        a = rec["args"]
        if a.get("oracle") or a.get("fresh") or a["task"] not in rare:
            continue
        task = a["task"]
        final = rec.get("final_artifact") or ""
        final = final if isinstance(final, str) else " ".join(final)
        seed_txt = rec["artifacts"].get(rec["gens"][0]["inc_h"], "")
        ig = grams(final)
        if not ig:
            continue
        R = rare[task]
        quoted = lambda ids: np.mean([bool(R.get(i, set()) & ig) for i in ids]) if ids else np.nan  # noqa: E731
        prac = set().union(*(R.get(i, set()) for i in rec["D_ids"]))
        out.append({"run": p.stem, "task": task, "n": a.get("n"),
                    "practice_quoted": quoted(rec["D_ids"]),
                    "heldout_quoted": quoted(rec["gold_ids"]),
                    "copied_share": len(ig & prac) / len(ig),
                    "grew": len(final) > len(seed_txt)})
    df = pd.DataFrame(out)
    print(f"{len(df)} runs (final instructions)\n")
    t = df.groupby(["task", "n"]).agg(runs=("run", "size"),
                                      practice_quoted=("practice_quoted", "mean"),
                                      heldout_quoted=("heldout_quoted", "mean"),
                                      copied_share_of_prompt=("copied_share", "mean"))
    print(t.round(3).to_string())
    print(f"\nall runs: practice items quoted {df.practice_quoted.mean():.1%} vs held-out items "
          f"{df.heldout_quoted.mean():.1%}; runs quoting at least one practice item: "
          f"{(df.practice_quoted > 0).mean():.0%}; mean share of prompt that is copied practice "
          f"text: {df.copied_share.mean():.1%}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
