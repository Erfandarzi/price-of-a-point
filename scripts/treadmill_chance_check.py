"""How much does treadmill.py's chance baseline move if 'already flipped' is fixed per transition?

    python scripts/treadmill_chance_check.py data/hu_tang/winners_curse_supplement/results

treadmill.py adds each flipped item to `flipped_before` while still looping over the same
transition, so later items in a transition see a larger 'already flipped' set and the chance
share is inflated. Here chance is computed both ways (same runs, same late flips); revisit
share is identical under both.
"""
import json
import sys
from pathlib import Path

import numpy as np


def main(results: str) -> None:
    agg = {}
    for p in sorted((Path(results) / "runs").glob("*.json")):
        rec = json.loads(p.read_text())
        if "gens" not in rec or "seed_gbits" not in rec or len(rec.get("gens", [])) < 6:
            continue
        a = rec["args"]
        if a.get("oracle") or a.get("fresh"):
            continue
        gens = rec["gens"]
        if any(not g.get("inc_gbits") for g in gens):
            continue
        cut = int(np.ceil(len(gens) / 3))
        seen = set()
        t = agg.setdefault(a["task"], [0, 0, 0.0, 0.0])  # late flips, reflips, chance old, chance fixed
        for i1 in range(1, len(gens)):
            b0, b1 = gens[i1 - 1]["inc_gbits"], gens[i1]["inc_gbits"]
            if b0 == b1:
                continue
            f = [k for k, (x, y) in enumerate(zip(b0, b1)) if x != y]
            n = len(b0)
            if i1 > cut:
                before = len(seen)
                for j, k in enumerate(f):
                    t[0] += 1
                    t[1] += k in seen
                    t[3] += before / n
                    t[2] += (before + sum(kk not in seen for kk in f[:j])) / n  # treadmill.py
            seen |= set(f)
    print(f"{'task':9s} {'late flips':>10s} {'revisit':>8s} {'chance (treadmill.py)':>22s} {'chance (fixed)':>15s}")
    for task, (lf, rf, co, cf) in sorted(agg.items()):
        print(f"{task:9s} {lf:10d} {rf / lf:8.1%} {co / lf:22.1%} {cf / lf:15.1%}")
    tot = np.array(list(agg.values())).sum(0)
    print(f"{'pooled':9s} {int(tot[0]):10d} {tot[1] / tot[0]:8.1%} {tot[2] / tot[0]:22.1%} {tot[3] / tot[0]:15.1%}")


if __name__ == "__main__":
    main(sys.argv[1])
