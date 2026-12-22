"""Do loops go in circles? Item histories across a run (Hu & Tang records).

    python scripts/treadmill.py data/hu_tang/winners_curse_supplement/results

For each run (non-oracle, fixed selection set), every held-out gold item has a pass/fail
history across the sequence of incumbents. A flip is a change between consecutive distinct
incumbents. Splitting the run at the first third of generations:
  early/late flips per accepted update   gross churn on held-out items
  late net change                        items gained minus items lost late
  late re-flips                          share of late flips on items that had already
                                         flipped earlier in the run (going back and forth)
  churn ratio                            gross late flips per item of late net gain
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(results: str) -> None:
    rows = []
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
        hist = [(i, g["inc_gbits"]) for i, g in enumerate(gens)]
        flipped_before = set()
        e_flips = l_flips = l_reflips = l_net = 0
        l_expected = 0.0  # chance share: items already flipped / all items, at each late flip
        e_acc = sum(bool(g["accepted"]) for g in gens[:cut])
        l_acc = sum(bool(g["accepted"]) for g in gens[cut:])
        for (i0, b0), (i1, b1) in zip(hist, hist[1:]):
            if b0 == b1:
                continue
            late = i1 > cut
            before = len(flipped_before) / len(b0)  # chance share fixed before this transition
            changed = [(k, y) for k, (x, y) in enumerate(zip(b0, b1)) if x != y]
            for k, y in changed:
                if late:
                    l_flips += 1
                    l_net += 1 if y == "1" else -1
                    l_reflips += k in flipped_before
                    l_expected += before
                else:
                    e_flips += 1
            flipped_before.update(k for k, _ in changed)
        rows.append({"run": p.stem, "task": a["task"], "n": a.get("n"),
                     "early_flips_per_acc": e_flips / e_acc if e_acc else np.nan,
                     "late_flips_per_acc": l_flips / l_acc if l_acc else np.nan,
                     "late_net": l_net, "late_flips": l_flips,
                     "late_reflip_share": l_reflips / l_flips if l_flips else np.nan,
                     "late_chance_share": l_expected / l_flips if l_flips else np.nan,
                     "late_accepts": l_acc})
    df = pd.DataFrame(rows)
    print(f"{len(df)} runs\n")
    out = df.groupby("task").agg(
        runs=("run", "size"),
        early_flips_per_update=("early_flips_per_acc", "median"),
        late_flips_per_update=("late_flips_per_acc", "median"),
        late_flips_total=("late_flips", "median"),
        late_net_items=("late_net", "median"),
        late_reflip_share=("late_reflip_share", "median"))
    print(out.round(2).to_string())
    act = df[df.late_flips > 0]
    print(f"\nruns with any late change: {len(act)}; late flips that revisit an item that had "
          f"already flipped: median {act.late_reflip_share.median():.0%}, "
          f"pooled {(act.late_reflip_share * act.late_flips).sum() / act.late_flips.sum():.0%}")
    print(f"chance share if late flips hit items at random: pooled "
          f"{(act.late_chance_share * act.late_flips).sum() / act.late_flips.sum():.0%}")
    for task, d in act.groupby("task"):
        w = d.late_flips.sum()
        print(f"   {task:9s} revisit {(d.late_reflip_share * d.late_flips).sum() / w:.0%}  "
              f"vs chance {(d.late_chance_share * d.late_flips).sum() / w:.0%}  ({len(d)} runs)")
    print(f"runs whose shipped version never changes after the first third: "
          f"{(df.late_flips == 0).mean():.0%} of {len(df)}")
    print(f"late gross flips per net item gained (pooled over runs with late net gain > 0): "
          f"{act[act.late_net > 0].late_flips.sum() / act[act.late_net > 0].late_net.sum():.1f}")


if __name__ == "__main__":
    main(sys.argv[1])
