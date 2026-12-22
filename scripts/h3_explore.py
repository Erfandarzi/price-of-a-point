"""H3 on the exploration half: does early net leverage forecast later real gains?

    python scripts/h3_explore.py data/hu_tang/winners_curse_supplement/results [explore|sealed]

Per run (non-oracle, fixed selection set), with the first third of generations
as "early" and the rest as "later":
  early_lev   mean net leverage (wins - breaks, in items) of accepted early updates,
              counted on gold items with EVEN index only
  later_rate  held-out gain on ODD-index gold items from the end of the early
              period to the last incumbent, in points per 10,000 checks
Splitting the gold items keeps the predictor and the outcome from sharing
measurement noise. Controls: early held-out gain (even items), number of early
accepts, and task x n x rule fixed effects. Expected sign under H3: positive.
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


def acc(bits: str, parity: int) -> float:
    sub = bits[parity::2]
    return sum(c == "1" for c in sub) / len(sub)


def lev(before: str, after: str, parity: int) -> int:
    w = b = 0
    for x, y in zip(before[parity::2], after[parity::2]):
        w += x == "0" and y == "1"
        b += x == "1" and y == "0"
    return w - b


def rows(results: Path, which: str):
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
        if any(not g.get("inc_gbits") for g in gens):
            continue
        T = len(gens)
        cut = int(np.ceil(T / 3))
        checks = np.array([0] + [int(g.get("evals") or 0) for g in gens])  # evals is cumulative
        early_levs = [lev(gens[i]["inc_gbits"], gens[i + 1]["inc_gbits"], 0)
                      for i in range(cut) if gens[i]["accepted"] and i + 1 < T]
        inc_cut, inc_end = gens[cut]["inc_gbits"], gens[-1]["inc_gbits"]
        later_checks = checks[-1] - checks[cut]
        yield {
            "run": p.stem, "task": a["task"], "n": a.get("n"), "rule": a.get("rule"),
            "cfg": f'{a["task"]}|{a.get("n")}|{a.get("rule")}|{a.get("K")}',
            "early_accepts": len(early_levs),
            "early_lev": float(np.mean(early_levs)) if early_levs else 0.0,
            "early_gain": 100 * (acc(inc_cut, 0) - acc(rec["seed_gbits"], 0)),
            "later_rate": 1e4 * 100 * (acc(inc_end, 1) - acc(inc_cut, 1)) / later_checks
            if later_checks else np.nan,
        }


def main(results: str, which: str = "explore") -> None:
    df = pd.DataFrame(list(rows(Path(results), which))).dropna()
    print(f"{which} half: {len(df)} runs in {df.cfg.nunique()} configurations")
    import statsmodels.formula.api as smf
    for label, d in (("all runs", df), ("runs with >= 1 early accept", df[df.early_accepts > 0])):
        m = smf.ols("later_rate ~ early_lev + early_gain + early_accepts + C(cfg)", data=d).fit(
            cov_type="cluster", cov_kwds={"groups": d.cfg.astype("category").cat.codes})
        b, lo, hi = m.params["early_lev"], *m.conf_int().loc["early_lev"]
        print(f"  {label:28s} n={len(d):3d}  early_lev coefficient {b:+.4f} "
              f"[{lo:+.4f}, {hi:+.4f}] (points per 10k checks, per item of early leverage)")
        bg, glo, ghi = m.params["early_gain"], *m.conf_int().loc["early_gain"]
        print(f"  {'':28s}         early_gain coefficient {bg:+.4f} [{glo:+.4f}, {ghi:+.4f}]")
    # Within-configuration rank correlation, pooled
    from scipy.stats import spearmanr
    rs = []
    for _, d in df[df.early_accepts > 0].groupby("cfg"):
        if len(d) >= 4 and d.early_lev.std() > 0 and d.later_rate.std() > 0:
            rs.append(spearmanr(d.early_lev, d.later_rate).statistic)
    if rs:
        print(f"  within-configuration Spearman (configs with >= 4 runs): mean {np.mean(rs):+.3f} "
              f"over {len(rs)} configs, share positive {np.mean(np.array(rs) > 0):.0%}")
    print("\n  by task (runs with an early accept):")
    for t, d in df[df.early_accepts > 0].groupby("task"):
        r = spearmanr(d.early_lev, d.later_rate).statistic if len(d) > 3 else np.nan
        print(f"    {t:9s} runs {len(d):3d}  raw Spearman {r:+.3f}  median early_lev "
              f"{d.early_lev.median():+.1f}  median later_rate {d.later_rate.median():+.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
