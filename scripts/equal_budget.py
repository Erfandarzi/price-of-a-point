"""Equal-budget reallocation: many cheap generations on a small selection set, or fewer
generations on a large one? Offline, from Hu & Tang greedy runs.

    python scripts/equal_budget.py results [explore|sealed]

For each task and each budget B (in verified checks), every greedy run with a fixed
selection set of size n is truncated at the last generation it could start within B, and
its incumbent's held-out gain over the seed is taken there. Runs whose full budget is
below B are excluded at that B (they cannot spend it). Reported: mean held-out gain at B
by n, with a bootstrap 95% interval over runs.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HALF = sys.argv[2] if len(sys.argv) > 2 else "explore"
r = pd.read_csv(Path(sys.argv[1]) / "runs.csv")
r = r[(r.half == HALF) & (r.rule == "greedy") & (r.fresh != True) & (r.K == 4)]  # noqa: E712
BUDGETS = [2_000, 5_000, 10_000, 20_000, 50_000]


def gain_at(traj, B):
    t = json.loads(traj)
    ok = [s for s in t if s[1] <= B]
    if t[-1][1] < B * 0.9:  # run never spent this much
        return np.nan
    return 100 * (ok[-1][2] - t[0][2])


def ci(x):
    x = np.asarray([v for v in x if not np.isnan(v)])
    if len(x) < 3:
        return "", len(x)
    rng = np.random.default_rng(0)
    b = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    return f"{x.mean():+5.1f} [{np.percentile(b, 2.5):+5.1f},{np.percentile(b, 97.5):+5.1f}]", len(x)


print(f"{HALF} half, greedy K=4 runs: held-out gain (pt) at equal budgets of verified checks\n")
for task, d in r.groupby("task"):
    print(f"== {task}")
    print("   " + f"{'n':>5s}  " + "  ".join(f"{B:>21,d}" for B in BUDGETS))
    for n, e in d.groupby("n"):
        cells = []
        for B in BUDGETS:
            s, k = ci([gain_at(t, B) for t in e.traj])
            cells.append(f"{s:>16s} ({k:2d})" if s else f"{'':>16s} ({k:2d})")
        print(f"   {int(n):5d}  " + "  ".join(cells))
    print()

# S2 (PREREG_sealed_half.md): difference in mean held-out gain at 10,000 checks
B = 10_000
rng = np.random.default_rng(0)
for task, d in r.groupby("task"):
    small = np.array([gain_at(t, B) for t in d[d.n == 16].traj])
    big = np.array([gain_at(t, B) for t in d[d.n >= (64 if task == "trec" else 256)].traj])
    small, big = small[~np.isnan(small)], big[~np.isnan(big)]
    if len(small) < 2 or len(big) < 2:
        print(f"S2 {task}: too few runs ({len(small)} vs {len(big)})")
        continue
    diffs = [rng.choice(big, len(big)).mean() - rng.choice(small, len(small)).mean() for _ in range(5000)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    label = "n >= 64" if task == "trec" else "n = 256"
    print(f"S2 {task}: {label} minus n = 16 at {B:,} checks: {big.mean() - small.mean():+.2f} pt "
          f"[{lo:+.2f}, {hi:+.2f}]  ({len(big)} vs {len(small)} runs)")
