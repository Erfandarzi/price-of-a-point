"""When do loops make their real gains? Exploration half only.

    python scripts/when_gains_happen.py results

For each task x n (non-oracle, fixed selection set), averages the incumbent's
held-out gain over runs at each generation and reports the share of the final
mean gain already reached after each third of the budget, plus the mean price
(checks per held-out point) in each third.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HALF = sys.argv[2] if len(sys.argv) > 2 else "explore"
runs = pd.read_csv(Path(sys.argv[1]) / "runs.csv")
runs = runs[(runs.half == HALF) & (runs.rule != "oracle") & (runs.fresh != True)]  # noqa: E712
print(f"half: {HALF}")
print(f"{'task':9s} {'n':>4s} {'runs':>4s} {'final gain':>10s}  share by 1/3  2/3   |  "
      f"checks per point in 1st third / 2nd / 3rd  | last 2/3 vs 1st  P1 P2")
verdicts = []
for (task, n), d in runs.groupby(["task", "n"]):
    if len(d) < 5:
        continue
    T = min(len(json.loads(t)) for t in d.traj)
    G = np.array([[100 * (s[2] - json.loads(t)[0][2]) for s in json.loads(t)[:T]] for t in d.traj])
    C = np.array([[s[1] for s in json.loads(t)[:T]] for t in d.traj]).mean(0)
    g = G.mean(0)
    i1, i2 = T // 3, 2 * T // 3
    fin = g[-1]

    def price(a, b):
        dg = g[b] - g[a]
        return f"{(C[b] - C[a]) / dg:9.0f}" if dg > 0.05 else "     none"

    share = (lambda i: f"{g[i] / fin:5.0%}") if fin > 0.05 else (lambda i: "   - ")
    # Prediction scoring (PREREG_sealed_half.md): configs with >= 5 runs and positive final gain
    p1 = p2 = ratio_s = ""
    if fin > 0.05 and g[i1] > 0.05:
        early_price = C[i1] / g[i1]
        later_gain = g[T - 1] - g[i1]
        ratio = (C[T - 1] - C[i1]) / later_gain / early_price if later_gain > 0.05 else np.inf
        ok1, ok2 = g[i1] / fin >= 0.75, ratio >= 10
        p1, p2 = ("pass" if ok1 else "FAIL"), ("pass" if ok2 else "FAIL")
        ratio_s = f"{ratio:8.0f}x" if np.isfinite(ratio) else "  no gain"
        verdicts.append((ok1, ok2))
    elif fin > 0.05:
        p1 = p2 = "n/a"
    print(f"{task:9s} {int(n):4d} {len(d):4d} {fin:+9.1f}pt  {share(i1)} {share(i2)}   |  "
          f"{price(0, i1)} {price(i1, i2)} {price(i2, T - 1)}  | {ratio_s:>10s}   {p1:4s} {p2}")
if verdicts:
    print(f"\nP1 holds in {sum(v[0] for v in verdicts)}/{len(verdicts)} configurations, "
          f"P2 in {sum(v[1] for v in verdicts)}/{len(verdicts)}")
