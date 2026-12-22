"""Do updates that lengthen the instruction more break more held-out items? (exploratory,
observational)

    python scripts/bloat_leverage.py data/hu_tang/winners_curse_supplement/results results/updates.csv

Accepted updates from results/updates.csv (built by hu_tang_measures.py), restricted to the 664
non-oracle, fixed-selection-set runs with every incumbent gold-scored (treadmill.py filter).
Outcomes per update, in items of the 600-item gold set and net of expected re-evaluation flips:
breaks_net and net_leverage (wins_net - breaks_net). Length change: absolute (per +100 chars,
about 25 tokens) and relative (log2 of chars_after / chars_before, i.e. per doubling); and
grow (> 0 chars) vs shrink-or-keep. Every model has run fixed effects and the selection-set
gain the loop saw (points), with standard errors clustered by run.
  A  y ~ x + sel_gain + run FE
  B  A + gold_before + log2(chars_before) + generation
  C  A, dropping updates that start from the seed instruction (each run's first update)
Within-run comparison: for runs with both kinds of update, mean(grow) - mean(shrink/keep),
averaged over runs, 95% CI by resampling runs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def kept_runs(results: Path) -> set[str]:
    keep = set()
    for p in sorted((results / "runs").glob("*.json")):
        rec = json.loads(p.read_text())
        if "gens" not in rec or "seed_gbits" not in rec or len(rec.get("gens", [])) < 6:
            continue
        a = rec["args"]
        if a.get("oracle") or a.get("fresh"):
            continue
        if any(not g.get("inc_gbits") for g in rec["gens"]):
            continue
        keep.add(p.stem)
    return keep


def fit(df, y, x, extra=""):
    d = df.dropna(subset=[y, "sel"]).copy()
    d = d[d.groupby("run").run.transform("size") > 1]   # singletons carry no within-run info
    m = smf.ols(f"{y} ~ {x} + sel{extra} + C(run)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d.run)[0]})
    b, (lo, hi) = m.params[x], m.conf_int().loc[x]
    return b, lo, hi, len(d), d.run.nunique()


def within_run(df, y, B=2000, seed=0):
    g = df.groupby(["run", "grow"])[y].mean().unstack()
    g = g.dropna()
    diff = (g[True] - g[False]).to_numpy()
    rng = np.random.default_rng(seed)
    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(B)]
    return diff.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(diff)


def main(results: str, updates: str) -> None:
    keep = kept_runs(Path(results))
    u = pd.read_csv(updates)
    u = u[u.run.isin(keep)].copy()
    u["d100"] = (u.chars_after - u.chars_before) / 100
    u["lr2"] = np.log2(u.chars_after / u.chars_before)
    u["grow"] = u.chars_after > u.chars_before
    u["sel"] = 100 * u.sel_gain_reported
    u["lcb"] = np.log2(u.chars_before)
    u = u.sort_values(["run", "gen"])
    u["first"] = u.groupby("run").cumcount() == 0
    print(f"{len(u)} accepted updates in {u.run.nunique()} runs "
          f"({len(keep)} runs kept; runs with no accepted update contribute none)\n")

    print("== Descriptives ==")
    for task, d in [("all", u)] + list(u.groupby("task")):
        s = d.groupby("grow").agg(n=("run", "size"), d_chars=("d100", lambda x: 100 * x.median()),
                                  breaks=("breaks_net", "mean"), lev=("net_leverage", "mean"),
                                  sel=("sel", "mean"))
        print(f"{task:9s} grow share {d.grow.mean():.0%}; median change +{100 * d.d100.median():.0f} chars; "
              f"first-from-seed updates {d['first'].mean():.0%}")
        for g, r in s.iterrows():
            print(f"    {'grow' if g else 'shrink/keep':11s} n={int(r.n):4d}  median d_chars {r.d_chars:+6.0f}  "
                  f"breaks_net {r.breaks:5.1f}  net_leverage {r.lev:+6.1f}  sel gain {r.sel:4.1f} pt")

    specs = [("A", "", u), ("B", " + gold_before + lcb + gen", u), ("C", "", u[~u["first"]])]
    print("\n== Run-FE regressions, 95% CI clustered by run (items of 600) ==")
    print(f"{'task':9s} {'spec':4s} {'x':10s} {'breaks_net coef [CI]':>28s} {'net_leverage coef [CI]':>30s} {'n':>5s} {'runs':>5s}")
    for task, d in [("all", u)] + list(u.groupby("task")):
        for spec, extra, base in specs:
            dd = base[base.task == task] if task != "all" else base
            dd = dd.assign(g=dd.grow.astype(int))
            for x, lab in (("d100", "+100 chars"), ("lr2", "x2 length"), ("g", "grow")):
                try:
                    out = []
                    for y in ("breaks_net", "net_leverage"):
                        b, lo, hi, n, k = fit(dd, y, x, extra)
                        out.append((b, lo, hi))
                    print(f"{task:9s} {spec:4s} {lab:10s} {out[0][0]:+7.2f} [{out[0][1]:+6.2f}, {out[0][2]:+6.2f}]      "
                          f"{out[1][0]:+7.2f} [{out[1][1]:+6.2f}, {out[1][2]:+6.2f}]   {n:5d} {k:5d}")
                except Exception as e:  # report, do not hide
                    print(f"{task:9s} {spec:4s} {lab:10s} failed: {e}")

    for title, base in (("all updates", u), ("excluding first-from-seed updates", u[~u["first"]])):
        print(f"\n== Within-run comparison: grow minus shrink/keep, runs with both kinds ({title}) ==")
        for task, d in [("all", base)] + list(base.groupby("task")):
            for y in ("breaks_net", "net_leverage", "sel"):
                m, lo, hi, k = within_run(d, y)
                print(f"{task:9s} {y:13s} {m:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]  ({k} runs)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
