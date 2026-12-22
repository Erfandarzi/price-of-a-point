"""Strong-start follow-up (initial design and later extension: manuscript Appendix B).

The question is whether the central effect survives when the optimizer starts from an already good program rather
than from a one-sentence seed, where early rewrites are large, easily resolved improvements.
  GEPA  (S_*):  start = program GEPA returned in G_{task}_n256_s1; seeds 6-10; n_val 16/256; budget 3000 metric calls,
                reconstructed at 1000/2000/3000 (SB*) and at 3000 with the discovery window +6 (SB3000w6).
  Loop  (SL_*): start = final V3q seed-11 n256 instruction; Qwen3.5-4B proposes for itself; greedy, K=4, T=20,
                n = 16/256, seeds 21-24; one oracle run (n=256, T=10, seed 21) for the proposal distribution.
Measures are those of the GEPA study and the pre-registered loop study; all are relative to the start program.
Writes results/strong_start.json and paper/tab_strongstart.tex.
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

from analyze_e1 import load as load_cands
from analyze_gepa import load as load_gepa
from analyze_v2 import paired

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "runs")
TASKS = [("trec", "TREC"), ("banking77", "Banking77")]
KEYS = ["inflation", "reported_gain", "gain", "overstatement", "regret", "n_cands", "sel_is_seed"]


def bitmean(s):
    return (np.frombuffer(s.encode(), np.uint8) - 48).mean()


def ms(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return (float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0, int(len(v)))


def gepa(prefix):
    rows = load_gepa(prefix)
    for x in rows:  # offset-corrected overstatement (R1, round 2): reported minus held-out gain
        x["overstatement"] = x["reported_gain"] - x["gain"]
    out = {}
    for t, _ in TASKS:
        for n in (16, 256):
            r = [x for x in rows if x["task"] == t and x["n"] == n]
            if r:
                out[f"{t}|{n}"] = {k: ms([x[k] for x in r]) for k in KEYS}
        a = {x["seed"]: x for x in rows if x["task"] == t and x["n"] == 256}
        b = {x["seed"]: x for x in rows if x["task"] == t and x["n"] == 16}
        common = sorted(set(a) & set(b))
        if len(common) >= 2:
            for k in ["inflation", "reported_gain", "gain", "overstatement"]:
                d = np.array([a[s][k] - b[s][k] for s in common])
                out[f"{t}|diff256-16|{k}"] = dict(diff=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))),
                                                  p=float(stats.ttest_1samp(d, 0).pvalue), pairs=len(common))
    for t, _ in TASKS:  # is the returned program better than the start on held-out data?
        for n in (16, 256):
            g = [x["gain"] for x in rows if x["task"] == t and x["n"] == n]
            if len(g) >= 2:
                out[f"{t}|{n}|gain_vs_0"] = dict(p=float(stats.ttest_1samp(g, 0).pvalue))
    return out, rows


def loops(seeds=None):
    """seeds: None = all; planned seeds 21-24; replication seeds 25-28 (decided after the first four, LOG 00:49)."""
    rows = []
    for p in glob.glob(os.path.join(RUNS, "SL_*_greedy_n*_s*.json")):
        name = os.path.basename(p)[:-5]
        if seeds is not None and int(re.search(r"_s(\d+)$", name).group(1)) not in seeds:
            continue
        d = json.load(open(p))
        if "final_artifact" not in d:
            continue
        task, n, seed = re.match(r"SL_(\w+?)_greedy_n(\d+)_s(\d+)", name).groups()
        g0, d0 = bitmean(d["seed_gbits"]), bitmean(d["seed_dbits"])
        last = d["gens"][-1]
        rows.append(dict(setting=task, task=task, rule="greedy", n=int(n), seed=int(seed),
                         gain=(last["gold"] - g0) * 100, reported_gain=(last["proxy"] - d0) * 100,
                         gap=(last["proxy"] - last["gold"]) * 100,
                         overstatement=((last["proxy"] - d0) - (last["gold"] - g0)) * 100, commits=sum(bool(g["accepted"]) for g in d["gens"]),
                         start_gold=g0 * 100, gens=len(d["gens"])))
    df = pd.DataFrame(rows)
    out = {}
    if df.empty:
        return out, df
    for (t, n), g in df.groupby(["task", "n"]):
        out[f"{t}|{n}"] = {k: ms(g[k]) for k in ["gain", "reported_gain", "gap", "overstatement", "commits", "start_gold"]}
        if len(g) >= 2:
            out[f"{t}|{n}"]["gain_vs_0_p"] = float(stats.ttest_1samp(g["gain"], 0).pvalue)
    for t in sorted(set(df.task)):
        out[f"{t}|diff256-16|gain"] = paired(df, t, ("greedy", 256), ("greedy", 16))
        out[f"{t}|diff256-16|gap"] = paired(df, t, ("greedy", 256), ("greedy", 16), col="gap")
        # additional (not in the plan): offset-corrected overstatement, reported minus held-out gain
        out[f"{t}|diff256-16|overstatement"] = paired(df, t, ("greedy", 256), ("greedy", 16), col="overstatement")
    return out, df


def proposals():
    out = {}
    for t, _ in TASKS:
        rows = load_cands(f"SL_{t}_oracle_*.json")
        if not rows:
            continue
        dg = np.array([(r["cg"].astype(int) - r["inc_g"]).mean() for r in rows]) * 100
        g1 = np.array([r["gen"] == 1 for r in rows])
        out[t] = dict(cands=len(rows), frac_improve=float((dg > 0).mean()), mu=float(dg.mean()),
                      frac_g1=float((dg[g1] > 0).mean()), mu_g1=float(dg[g1].mean()),
                      frac_later=float((dg[~g1] > 0).mean()) if (~g1).any() else float("nan"),
                      mu_later=float(dg[~g1].mean()) if (~g1).any() else float("nan"),
                      frac_gt2=float((dg > 2).mean()))
    return out


def table(G, L):
    f = lambda a: f"{a[0]:+.1f}$\\pm${a[1]:.1f}"
    rows = [r"\begin{tabular}{llcccccc}", r"\toprule",
            r" & & \multicolumn{3}{c}{GEPA, $B^\star$ metric calls} & \multicolumn{3}{c}{greedy loop, 20 generations} \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
            r"Task & $n$ & reported & held-out & inflation & reported & held-out & gap \\", r"\midrule"]
    for t, tl in TASKS:
        for i, n in enumerate((16, 256)):
            g, l = G.get(f"{t}|{n}"), L.get(f"{t}|{n}")
            gc = [f(g["reported_gain"]), f(g["gain"]), f(g["inflation"])] if g else ["--"] * 3
            lc = [f(l["reported_gain"]), f(l["gain"]), f(l["gap"])] if l else ["--"] * 3
            rows.append(f"{tl if i == 0 else ''} & {n} & " + " & ".join(gc + lc) + r" \\")
        rows.append(r"\midrule")
    rows[-1] = r"\bottomrule"
    rows.append(r"\end{tabular}")
    open(os.path.join(HERE, "..", "paper", "tab_strongstart.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")


def main():
    out = dict(gepa={}, loop={}, proposals=proposals())
    prefixes = sorted({os.path.basename(p).split("_")[0] for p in glob.glob(os.path.join(RUNS, "SB*_*.json"))},
                      key=lambda s: (len(s), s))  # budgets actually reconstructed (stopping rule, LOG 00:04)
    for prefix in prefixes:
        s, rows = gepa(prefix)
        if rows:
            out["gepa"][prefix] = dict(summary=s, rows=rows)
            print("==", prefix, len(rows), "runs")
            for k, v in s.items():
                print(" ", k, {q: (tuple(round(y, 2) for y in x) if isinstance(x, tuple) else x) for q, x in v.items()})
    L, df = loops(seeds=range(21, 25))  # planned seeds (primary)
    out["loop"] = dict(summary=L, rows=df.to_dict(orient="records") if len(df) else [])
    print("== loop, planned seeds 21-24")
    for k, v in L.items():
        print(" ", k, v)
    for lab, sd in [("loop_replication", range(25, 29)), ("loop_pooled", None)]:
        Lr, dfr = loops(seeds=sd)
        out[lab] = dict(summary=Lr, rows=dfr.to_dict(orient="records") if len(dfr) else [])
        print("==", lab)
        for k, v in Lr.items():
            print(" ", k, v)
    # Two-stage inverse-normal combination test (round-3 R3): stage 1 = planned seeds 21-24, stage 2 = seeds 25-28
    # added after stage 1 was seen; equal weights (the natural choice, but set after both stages had run); one-sided
    # paired t-tests in the predicted direction
    # (larger held-out gain and smaller gap / overstatement with n=256). Valid under data-dependent extension.
    comb = {}
    s1, s2 = out["loop"]["summary"], out["loop_replication"]["summary"]
    for t, _ in TASKS:
        for col, sign in [("gain", 1), ("gap", -1), ("overstatement", -1)]:
            a, b = s1.get(f"{t}|diff256-16|{col}"), s2.get(f"{t}|diff256-16|{col}")
            if not a or not b:
                continue
            ps = []
            for st in (a, b):
                tstat = sign * st["diff"] / st["se"]
                ps.append(float(stats.t.sf(tstat, st["pairs"] - 1)))
            z = (stats.norm.isf(ps[0]) + stats.norm.isf(ps[1])) / np.sqrt(2)
            comb[f"{t}|{col}"] = dict(p_stage1=ps[0], p_stage2=ps[1], p_combined=float(stats.norm.sf(z)))
    out["loop_two_stage"] = comb
    print("== two-stage combination (one-sided)", json.dumps(comb, indent=1))
    print("== oracle proposals", json.dumps(out["proposals"], indent=1))
    plan = {}
    try:
        plan = json.load(open(os.path.join(HERE, "..", "results", "recon_plan.json")))
    except OSError:
        pass
    G = {}
    for t, _ in TASKS:  # primary GEPA budget per task: B* of the S group
        B = plan.get(f"S_{t}", {}).get("bstar")
        if B and f"SB{B}" in out["gepa"]:
            G.update({k: v for k, v in out["gepa"][f"SB{B}"]["summary"].items() if k.startswith(t + "|")})
    table(G, out["loop_pooled"]["summary"] if out["loop_pooled"]["summary"] else L)
    json.dump(out, open(os.path.join(HERE, "..", "results", "strong_start.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
