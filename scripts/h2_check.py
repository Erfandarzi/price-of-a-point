"""P3 (carrying cost) as pre-registered, on one half.

    python scripts/h2_check.py results sealed
"""
import sys
from pathlib import Path

import pandas as pd

half = sys.argv[2] if len(sys.argv) > 2 else "explore"
r = pd.read_csv(Path(sys.argv[1]) / "runs.csv")
r = r[(r.half == half) & (r.rule != "oracle") & (r.fresh != True)]  # noqa: E712
g = r[r.rule == "greedy"]
growth = (g.chars_final / g.chars_seed).median()
bad = ((r.chars_final > r.chars_seed) & (r.gold_last_inc < r.gold_seed)).mean()
print(f"{half}: greedy runs {len(g)}, median prompt growth {growth:.1f}x  -> "
      f"{'pass' if growth >= 5 else 'FAIL'} (>= 5x)")
print(f"{half}: runs with longer prompt and lower held-out score: {bad:.0%} of {len(r)}  -> "
      f"{'pass' if bad >= 0.10 else 'FAIL'} (>= 10%)")
