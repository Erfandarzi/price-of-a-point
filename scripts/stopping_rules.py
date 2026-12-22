"""Can a loop stop early, using only what it can see, without losing real score?

    python scripts/stopping_rules.py data/hu_tang/winners_curse_supplement/results [explore|sealed]

Offline replay of Hu & Tang loop records (non-oracle, fixed selection set). A rule
watches the run generation by generation and may stop at the start of generation i;
the loop then deploys the incumbent it holds at that moment and has spent the checks
used before generation i. Rules see only the selection-set score of the incumbent,
which generations accepted an update, and checks spent. Never the gold set.

Compared with running the full budget (the last incumbent), per rule:
  saved      share of checks not spent
  delta      held-out score at stop minus held-out score at full budget, in points
  big_loss   share of runs where stopping cost more than 1 held-out point
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def half(name: str) -> str:
    return "explore" if hashlib.sha256(name.encode()).digest()[0] % 2 == 0 else "sealed"


def acc(bits):
    return sum(c == "1" for c in bits) / len(bits)


def load(results: Path, which: str):
    for p in sorted((results / "runs").glob("*.json")):
        if half(p.stem) != which:
            continue
        rec = json.loads(p.read_text())
        if "gens" not in rec or "seed_gbits" not in rec or len(rec.get("gens", [])) < 6:
            continue
        a = rec["args"]
        if a.get("oracle") or a.get("fresh"):
            continue
        gens = rec["gens"]
        if any(not g.get("inc_gbits") or not g.get("inc_dbits") for g in gens):
            continue
        yield p.stem, a, gens


# ---- rules: each returns the generation index to stop at (len(gens) - 1 = never stop early)
def never(gens, checks):
    return len(gens) - 1


def fixed_third(gens, checks):
    return int(np.ceil(len(gens) / 3))


def patience(k):
    def rule(gens, checks):
        quiet = 0
        for i, g in enumerate(gens):
            if i > 0:
                quiet = 0 if gens[i - 1]["accepted"] else quiet + 1
                if quiet >= k:
                    return i
        return len(gens) - 1
    rule.__name__ = f"patience_{k}"
    return rule


def reported_price(ratio=10.0, window=5):
    """Stop when the loop's OWN price per point (checks per selection-set point over the
    last `window` generations) exceeds `ratio` times its price over the first third."""
    def rule(gens, checks):
        T = len(gens)
        third = int(np.ceil(T / 3))
        sel = [acc(g["inc_dbits"]) for g in gens]
        gain0 = sel[third] - sel[0]
        if gain0 <= 0:
            return len(gens) - 1
        base = (checks[third] - checks[0]) / gain0
        for i in range(third + window, T):
            g = sel[i] - sel[i - window]
            price = (checks[i] - checks[i - window]) / g if g > 0 else np.inf
            if price > ratio * base:
                return i
        return len(gens) - 1
    rule.__name__ = f"reported_price_{int(ratio)}x"
    return rule


RULES = [never, fixed_third, patience(3), patience(5), reported_price(10.0)]


def main(results: str, which: str = "explore") -> None:
    rows = []
    for name, a, gens in load(Path(results), which):
        checks = np.array([0] + [int(g.get("evals") or 0) for g in gens])  # evals is cumulative
        gold = [acc(g["inc_gbits"]) for g in gens]
        full_i = len(gens) - 1
        for rule in RULES:
            i = rule(gens, checks)
            rows.append({"run": name, "task": a["task"], "n": a.get("n"), "rule": rule.__name__,
                         "saved": 1 - checks[i] / checks[full_i],
                         "delta": 100 * (gold[i] - gold[full_i])})
    df = pd.DataFrame(rows)
    print(f"{which} half: {df.run.nunique()} runs\n")

    def ci(x):
        rng = np.random.default_rng(0)
        x = np.asarray(x)
        b = [rng.choice(x, len(x)).mean() for _ in range(2000)]
        return f"[{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]"

    for task, d in [("all", df)] + list(df.groupby("task")):
        print(f"== {task}")
        print(f"   {'rule':20s} {'checks saved':>12s} {'held-out change (pt)':>22s} {'95% CI':>18s} {'lost >1pt':>10s}")
        for rule, e in d.groupby("rule", sort=False):
            print(f"   {rule:20s} {e.saved.mean():12.0%} {e.delta.mean():+22.2f} {ci(e.delta):>18s} "
                  f"{(e.delta < -1).mean():10.0%}")
        print()


if __name__ == "__main__":
    main(*sys.argv[1:3])
