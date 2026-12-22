"""Exploration-half analysis of the Hu & Tang measures (H1, leverage, H2).

    python scripts/explore_hu_tang.py results

Reads results/runs.csv and results/updates.csv, keeps half == "explore" only,
and prints summary tables. The sealed half is not read for anything but counts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def boot_ci(x, f=np.median, n=2000, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 3:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    s = [f(rng.choice(x, len(x))) for _ in range(n)]
    return tuple(np.percentile(s, [2.5, 97.5]))


def main(res: str) -> None:
    runs = pd.read_csv(Path(res) / "runs.csv")
    upd = pd.read_csv(Path(res) / "updates.csv")
    print(f"sealed half untouched: {int((runs.half == 'sealed').sum())} runs")
    runs = runs[runs.half == "explore"].copy()
    upd = upd[upd.half == "explore"].copy()
    loops = runs[(runs.rule != "oracle") & (runs.fresh != True)].copy()  # noqa: E712
    print(f"exploration half: {len(runs)} runs, {len(upd)} accepted updates\n")

    # ---------- What an accepted update does on held-out items ----------
    u = upd[upd.rule != "oracle"].copy()
    u["gold_change_pts"] = 100 * (u.gold_after - u.gold_before)
    u["reported_pts"] = 100 * u.sel_gain_reported
    print("1. Accepted updates (non-oracle rules), held-out effect")
    g = u.groupby("task").agg(
        updates=("run", "size"),
        reported_gain_pts=("reported_pts", "median"),
        heldout_change_pts=("gold_change_pts", "median"),
        share_net_harmful=("net_leverage", lambda s: (s < 0).mean()),
        wins_per_update=("wins_net", "median"),
        breaks_per_update=("breaks_net", "median"),
    )
    print(g.round(3).to_string(), "\n")
    by_n = u.groupby(["task", "n"]).agg(
        updates=("run", "size"), reported=("reported_pts", "median"),
        heldout=("gold_change_pts", "median"),
        harmful=("net_leverage", lambda s: (s < 0).mean()),
        breaks_per_win=("breaks_net", "sum"))
    by_n["breaks_per_win"] = by_n["breaks_per_win"] / u.groupby(["task", "n"])["wins_net"].sum()
    print("   by selection-set size n:")
    print(by_n.round(3).to_string(), "\n")

    # ---------- H1: price of a point, selection set vs held-out ----------
    loops["gold_gain_pts"] = 100 * (loops.gold_last_inc - loops.gold_seed)
    loops["sel_gain_pts"] = 100 * (loops.sel_last_inc - loops.sel_seed)
    rows = []
    for (task, n), d in loops.groupby(["task", "n"]):
        sel, gold = d.sel_gain_pts.mean(), d.gold_gain_pts.mean()
        ch = d.checks_total.mean()
        rows.append({"task": task, "n": n, "runs": len(d), "checks": round(ch),
                     "reported_gain_pts": sel, "heldout_gain_pts": gold,
                     "checks_per_reported_pt": ch / sel if sel > 0 else np.inf,
                     "checks_per_heldout_pt": ch / gold if gold > 0 else np.inf})
    t = pd.DataFrame(rows)
    t["price_ratio"] = t.checks_per_heldout_pt / t.checks_per_reported_pt
    print("2. H1: price of a point, as reported (selection set) vs real (held-out), whole runs")
    print(t.round(2).to_string(index=False), "\n")

    # ---------- price of the next point along the run (held-out vs selection) ----------
    print("3. Price of the next point along the run: checks to climb each further held-out point,")
    print("   pooled over runs of the same task and n (first passage of the incumbent's score)")
    for (task, n), d in loops.groupby(["task", "n"]):
        if len(d) < 4:
            continue
        lv = {}
        for _, r in d.iterrows():
            traj = json.loads(r.traj)
            for key, idx in (("held-out", 2), ("selection", 3)):
                base = traj[0][idx]
                if base is None:
                    continue
                first = {}
                for _, chk, gold, sel, _ in traj:
                    v = (gold, sel)[idx - 2]
                    if v is None:
                        continue
                    lvl = int(np.floor(100 * (v - base)))
                    for k in range(1, lvl + 1):
                        first.setdefault(k, chk)
                for k, chk in first.items():
                    lv.setdefault((key, k), []).append(chk)
        parts = []
        for key in ("held-out", "selection"):
            ks = sorted(k for (kk, k) in lv if kk == key)
            reach = {k: len(lv[(key, k)]) / len(d) for k in ks}
            med = {k: np.median(lv[(key, k)]) for k in ks}
            show = [k for k in (1, 2, 3, 5, 8, 12, 20) if k in med]
            parts.append(f"{key}: " + ", ".join(f"+{k}pt {med[k]:.0f} ({reach[k]:.0%})" for k in show))
        print(f"   {task:9s} n={int(n):3d}  " + " | ".join(parts))
    print("   (median checks to first reach +k points over the seed; % = share of runs that ever reach it)\n")

    # ---------- H2: carrying cost ----------
    loops["tokens_added"] = (loops.chars_final - loops.chars_seed) / 4
    loops["growth"] = loops.chars_final / loops.chars_seed
    print("4. H2: carrying cost, prompt tokens added to every future query (chars / 4)")
    h2 = loops.groupby(["task", "rule"]).agg(
        runs=("run", "size"), accepted=("n_accepted", "median"),
        tokens_added=("tokens_added", "median"), growth_x=("growth", "median"),
        heldout_gain_pts=("gold_gain_pts", "median"))
    print(h2.round(1).to_string(), "\n")
    sub = loops[loops.gold_gain_pts > 0]
    print(f"   tokens added per held-out point gained (runs with a gain): median "
          f"{(sub.tokens_added / sub.gold_gain_pts).median():.1f}, "
          f"95% CI {tuple(round(x, 1) for x in boot_ci(sub.tokens_added / sub.gold_gain_pts))}")
    print(f"   runs whose prompt grew but held-out score fell: "
          f"{((loops.tokens_added > 0) & (loops.gold_gain_pts < 0)).mean():.0%} of {len(loops)}")


if __name__ == "__main__":
    main(sys.argv[1])
