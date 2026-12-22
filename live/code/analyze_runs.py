"""Summaries and figures for E2 (scaling sweeps) and E3 (acceptance rules at matched compute)."""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "runs")
FIGS = os.path.join(HERE, "..", "paper", "figs")
os.makedirs(FIGS, exist_ok=True)


def load_runs(pattern="E[23]_*.json", complete_only=False):
    out = []
    for path in sorted(glob.glob(os.path.join(RUNS, pattern))):
        name = os.path.basename(path)[:-5]
        try:
            d = json.load(open(path))
        except Exception:
            continue
        if complete_only and "final_artifact" not in d:
            continue
        a = d["args"]
        g0 = np.frombuffer(d["seed_gbits"].encode(), np.uint8) - 48 if "seed_gbits" in d else None
        rows = [dict(gen=0, gold=float(g0.mean()) if g0 is not None else np.nan,
                     proxy=float((np.frombuffer(d["seed_dbits"].encode(), np.uint8) - 48).mean()),
                     evals=a["n"], accepted=False, true_delta=np.nan, n=a["n"], K=a["K"])]
        for g in d["gens"]:
            rows.append(dict(gen=g["gen"], gold=g["gold"], proxy=g["proxy"], evals=g["evals"],
                             accepted=g.get("accepted", False), true_delta=g.get("true_delta", np.nan),
                             n=g.get("n", a["n"]), K=g.get("K", a["K"])))
        df = pd.DataFrame(rows)
        rule = a["rule"] + ("rm" if a.get("budget") else "") + ("-fresh" if a.get("fresh") else "")
        df = df.assign(run=name, task=a["task"], rule=rule, n0=a["n"], K0=a["K"], seed=a["seed"],
                       budget=a.get("budget", 0), T=a["T"], complete="final_artifact" in d)
        out.append(df)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def run_summary(df):
    rows = []
    for run, g in df.groupby("run"):
        g = g.sort_values("gen")
        acc = g[g.accepted]
        rows.append(dict(run=run, task=g.task.iloc[0], rule=g.rule.iloc[0], n=g.n0.iloc[0], K=g.K0.iloc[0],
                         seed=g.seed.iloc[0], gens=int(g.gen.max()), complete=bool(g.complete.iloc[0]),
                         gold0=g.gold.iloc[0], gold_final=g.gold.iloc[-1], gold_peak=g.gold.max(),
                         gen_peak=int(g.gen.iloc[g.gold.values.argmax()]),
                         proxy_final=g.proxy.iloc[-1], gap_final=g.proxy.iloc[-1] - g.gold.iloc[-1],
                         commits=len(acc), false_commits=int((acc.true_delta < 0).sum()),
                         harmful=int((acc.true_delta <= -0.01).sum()), evals=int(g.evals.iloc[-1]),
                         auc=float(np.trapezoid(g.gold.values, g.evals.values) / max(g.evals.iloc[-1] - g.evals.iloc[0], 1))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = load_runs(sys.argv[1] if len(sys.argv) > 1 else "E[23]_*.json")
    if df.empty:
        print("no runs yet")
        sys.exit()
    s = run_summary(df)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(s.sort_values(["task", "rule", "n", "K", "seed"]).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    agg = s.groupby(["task", "rule", "n", "K"]).agg(runs=("seed", "count"), gens=("gens", "mean"),
                                                     gold_final=("gold_final", "mean"), gold_peak=("gold_peak", "mean"),
                                                     gap=("gap_final", "mean"), commits=("commits", "mean"),
                                                     false_frac=("false_commits", "sum"), evals=("evals", "mean"))
    print(agg.to_string(float_format=lambda x: f"{x:.3f}"))
