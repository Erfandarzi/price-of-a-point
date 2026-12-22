"""Direct evidence for selection-set lock-in (reviewer request).

(a) Incumbent inflation: (selection-set score - held-out score) of the incumbent, minus the same offset for the
    seed instruction, by generation and n (greedy runs, main vLLM stack). Lock-in predicts growth after commits,
    larger at small n.
(b) Bias of measured vs true candidate effects on the reused selection set, by generation (oracle runs): lock-in
    predicts negative bias after the first commits; adaptivity to D's failures predicts positive bias early.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from analyze_e1 import load

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "runs")


def inflation(pattern):
    rows = []
    for p in glob.glob(os.path.join(RUNS, pattern)):
        d = json.load(open(p))
        if "final_artifact" not in d:
            continue
        a = d["args"]
        s0 = np.frombuffer(d["seed_dbits"].encode(), np.uint8) - 48
        g0 = np.frombuffer(d["seed_gbits"].encode(), np.uint8) - 48
        off0 = s0.mean() - g0.mean()
        for g in d["gens"]:
            rows.append(dict(run=os.path.basename(p), task=a["task"], n=a["n"], gen=g["gen"],
                             infl=(g["proxy"] - g["gold"]) - off0))
    return pd.DataFrame(rows)


def reuse_bias(pattern):
    rows = load(pattern)
    out = []
    for r in rows:
        meas = (r["cd"].astype(int) - r["inc_d"]).mean()
        true = (r["cg"].astype(int) - r["inc_g"]).mean()
        out.append(dict(run=r["run"], gen=r["gen"], bias=meas - true))
    return pd.DataFrame(out)


if __name__ == "__main__":
    df = inflation("R[123]_*_greedy_n*_K4_s*.json")
    df["phase"] = pd.cut(df.gen, [-1, 0, 3, 10, 25], labels=["seed", "g1-3", "g4-10", "g11-20"])
    t = df.groupby(["n", "phase"]).infl.mean().unstack() * 100
    print("incumbent inflation (pts), greedy vLLM runs, all tasks:")
    print(t.round(1).to_string())
    # confirmatory greedy runs (all four settings, eight seeds, feedback independent of n); round-3 R1
    dc = pd.concat([inflation(f"V2{s}_*_greedy_n*.json") for s in "abcd"])
    dc["phase"] = pd.cut(dc.gen, [-1, 0, 3, 10, 25], labels=["seed", "g1-3", "g4-10", "g11-20"])
    tc = dc.groupby(["n", "phase"]).infl.mean().unstack() * 100

    def late_se(d):  # s.e. over runs of the per-run mean inflation in generations 11-20
        r = d[d.gen >= 11].groupby(["n", "run"]).infl.mean() * 100
        return r.groupby("n").agg(["mean", "sem"])
    se_e, se_c = late_se(df), late_se(dc)
    L = [r"\begin{tabular}{llccc}", r"\toprule", r"Study & $n$ & gens 1--3 & gens 4--10 & gens 11--20 \\", r"\midrule"]
    for lab, tt, se in [("exploratory", t, se_e), ("confirmatory", tc, se_c)]:
        for i, n in enumerate(tt.index):
            L.append(f"{lab if i == 0 else ''} & {n} & {tt.loc[n, 'g1-3']:.1f} & {tt.loc[n, 'g4-10']:.1f} & "
                     f"{se.loc[n, 'mean']:.1f}$\\pm${se.loc[n, 'sem']:.1f} \\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    open(os.path.join(HERE, "..", "paper", "tab_lockin.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    json.dump({str(k): v for k, v in (t.round(2).to_dict(orient="index")).items()},
              open(os.path.join(HERE, "..", "results", "lockin_inflation.json"), "w"), indent=1, default=str)
    res = {}
    for pat, lab in [("R1_trec_oracle_*.json", "1.5B TREC"), ("R1_banking77_oracle_*.json", "1.5B B77"),
                     ("R2_trec_oracle_*.json", "7B TREC"), ("R2_banking77_oracle_*.json", "7B B77"),
                     ("R3_gsm8k_oracle_*.json", "GSM8K"), ("E1_trec_oracle_*.json", "1.5B TREC lcpp"),
                     ("E1_banking77_oracle_*.json", "1.5B B77 lcpp")]:
        b = reuse_bias(pat)
        b["phase"] = pd.cut(b.gen, [0, 1, 3, 25], labels=["g1", "g2-3", "g4+"])
        m = b.groupby("phase").bias.agg(["mean", "sem", "count"]) * [100, 100, 1]
        res[lab] = m.round(2).to_dict(orient="index")
        print(lab, {k: f"{v['mean']:+.1f}±{v['sem']:.1f} (n={int(v['count'])})" for k, v in res[lab].items()})
    json.dump(res, open(os.path.join(HERE, "..", "results", "reuse_bias.json"), "w"), indent=1, default=str)
