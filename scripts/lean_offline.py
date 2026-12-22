"""Offline prototype of Lean self-improvement on the Hu & Tang loop records.

    python scripts/lean_offline.py data/hu_tang/winners_curse_supplement/results

Exploratory: both halves of these records were already used for earlier tests, so
anything found here must be confirmed in fresh, controlled runs.

The 600 gold items are split by index parity. Half A (300 items) is a fresh re-test set
a method may buy; half B (300 items) is the held-out score, untouched by every method.

Methods (all start from the same recorded run; non-oracle, fixed selection set):
  greedy_full     run the whole budget, ship the last incumbent              (standard)
  stop            patience-5 stop, ship the incumbent held at the stop
  retest_full     whole budget, then re-test every distinct incumbent on half A
                  (300 checks each) and ship the best
  lean            patience-5 stop, re-test the incumbents seen so far on half A,
                  ship the best
  lean_short      as lean, but among incumbents within 1 point of the best on half A,
                  ship the one with the shortest instruction (carrying-cost aware)

Reported per task: held-out gain over the seed on half B, checks spent relative to
greedy_full, tokens per query of the shipped instruction (chars / 4), and the share of
runs that ship something worse than the seed on half B.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RETEST = 300  # half A size


def acc(bits, parity):
    sub = bits[parity::2]
    return 100 * sum(c == "1" for c in sub) / len(sub)


def patience_stop(gens, k=5):
    quiet = 0
    for i in range(1, len(gens)):
        quiet = 0 if gens[i - 1]["accepted"] else quiet + 1
        if quiet >= k:
            return i
    return len(gens) - 1


def ship(incs, arts, short=False):
    """incs: list of (hash, gbits). Pick by half-A score; optionally shortest within 1 pt."""
    scored = [(acc(b, 0), h, b) for h, b in incs]
    top = max(s for s, _, _ in scored)
    pool = [x for x in scored if x[0] >= top - 1.0] if short else [x for x in scored if x[0] == top]
    best = min(pool, key=lambda x: (len(arts.get(x[1], "")), -x[0])) if short else pool[0]
    return best[1], best[2]


def main(results: str) -> None:
    rows = []
    for p in sorted((Path(results) / "runs").glob("*.json")):
        rec = json.loads(p.read_text())
        if "gens" not in rec or "seed_gbits" not in rec or len(rec.get("gens", [])) < 6:
            continue
        a = rec["args"]
        if a.get("oracle") or a.get("fresh"):
            continue
        gens, arts = rec["gens"], rec["artifacts"]
        if any(not g.get("inc_gbits") for g in gens):
            continue
        checks = np.array([0] + [int(g.get("evals") or 0) for g in gens])  # evals is cumulative
        full_i = len(gens) - 1
        stop_i = patience_stop(gens)
        seed_b = acc(rec["seed_gbits"], 1)

        def distinct(upto):
            seen, out = set(), []
            for g in gens[: upto + 1]:
                if g["inc_h"] not in seen:
                    seen.add(g["inc_h"])
                    out.append((g["inc_h"], g["inc_gbits"]))
            return out

        plans = {
            "greedy_full": (gens[full_i]["inc_h"], gens[full_i]["inc_gbits"], checks[full_i]),
            "stop": (gens[stop_i]["inc_h"], gens[stop_i]["inc_gbits"], checks[stop_i]),
        }
        for name, upto, short in (("retest_full", full_i, False), ("lean", stop_i, False),
                                  ("lean_short", stop_i, True)):
            incs = distinct(upto)
            h, b = ship(incs, arts, short)
            plans[name] = (h, b, checks[upto] + RETEST * len(incs))
        for name, (h, b, c) in plans.items():
            rows.append({"run": p.stem, "task": a["task"], "n": a.get("n"), "method": name,
                         "gain": acc(b, 1) - seed_b, "checks": c,
                         "checks_rel": c / checks[full_i], "tokens": len(arts.get(h, "")) / 4})
    df = pd.DataFrame(rows)
    order = ["greedy_full", "stop", "retest_full", "lean", "lean_short"]
    print(f"{df.run.nunique()} runs; held-out = gold half B (300 items), untouched by every method\n")

    rng = np.random.default_rng(0)

    def diff_ci(x, y):
        d = np.asarray(x) - np.asarray(y)
        b = [rng.choice(d, len(d)).mean() for _ in range(3000)]
        return f"{d.mean():+.2f} [{np.percentile(b, 2.5):+.2f},{np.percentile(b, 97.5):+.2f}]"

    for task, d in [("all", df)] + list(df.groupby("task")):
        w = d.pivot_table(index="run", columns="method", values=["gain", "checks_rel", "tokens"])
        print(f"== {task} ({len(w)} runs)")
        print(f"   {'method':12s} {'held-out gain':>13s} {'vs greedy_full':>22s} {'checks':>8s} "
              f"{'tokens/query':>13s} {'ships worse than seed':>22s}")
        for m in order:
            g = w["gain"][m]
            print(f"   {m:12s} {g.mean():+12.2f}  {diff_ci(g, w['gain']['greedy_full']):>22s} "
                  f"{w['checks_rel'][m].mean():8.0%} {w['tokens'][m].median():13.0f} "
                  f"{(g < 0).mean():22.0%}")
        print()


if __name__ == "__main__":
    main(sys.argv[1])
