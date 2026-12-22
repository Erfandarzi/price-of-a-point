"""Pre-registered analysis of the v2 confirmatory experiments (design and timing in manuscript Appendix B).

Hypotheses (paired by seed; two-sided tests; Holm correction within each family):
  H1 resolution: gain(n=256) - gain(n=16) > 0 in improvable settings (1.5B-TREC, 7B-TREC, GSM8K); Spearman n~gain.
  H2 self-report inflation: gap(16) - gap(256) > 0 in each of the four settings.
  H3 Goodhart: 1.5B-Banking77 greedy n=16 mean gain < 0 (one-sample t), fraction losing > 1/2 (sign test).
  H4 acceptance at low resolution: pilot - greedy at n=16 > 0 (pooled over settings; per setting Holm).
  H5 (secondary) confirm - greedy at n=16 (pooled).
Secondary: pilot vs McNemar at n=16 and 64; commits and harmful commits; stronger (14B) proposer H1/H2.
Writes results/v2_analysis.json and prints a report.
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "runs")
SETTINGS = {"V2a": "1.5B TREC", "V2b": "1.5B Banking77", "V2c": "7B TREC", "V2d": "1.5B GSM8K",
            "V2s_trec": "14B→1.5B TREC", "V2s_banking77": "14B→1.5B Banking77", "V2s_gsm8k": "14B→1.5B GSM8K"}


def load():
    rows = []
    for p in glob.glob(os.path.join(RUNS, "V2*.json")):
        name = os.path.basename(p)[:-5]
        if "oracle" in name:
            continue
        d = json.load(open(p))
        if "final_artifact" not in d:
            continue
        m = re.match(r"(V2[a-d]|V2s)_(\w+?)_(greedy|mcnemar|pilot|confirm)_n(\d+)_s(\d+)", name)
        pre, task, rule, n, seed = m.groups()
        key = pre if pre != "V2s" else f"V2s_{task}"
        g0 = (np.frombuffer(d["seed_gbits"].encode(), np.uint8) - 48).mean()
        last = d["gens"][-1]
        commits = [g for g in d["gens"] if g.get("accepted")]
        rows.append(dict(setting=key, rule=rule, n=int(n), seed=int(seed), gain=(last["gold"] - g0) * 100,
                         gap=(last["proxy"] - last["gold"]) * 100, commits=len(commits),
                         harmful=sum(1 for g in commits if g.get("true_delta", 0) < 0),
                         harmful18=sum(1 for g in commits if g.get("true_delta", 0) <= -0.018),
                         short=np.mean([g.get("n_cands", 0) < 4 for g in d["gens"]])))
    return pd.DataFrame(rows)


def paired(df, setting, a, b, col="gain"):
    """a, b: (rule, n). Returns mean diff, t-test p, n pairs."""
    x = df[(df.setting == setting) & (df.rule == a[0]) & (df.n == a[1])].set_index("seed")[col]
    y = df[(df.setting == setting) & (df.rule == b[0]) & (df.n == b[1])].set_index("seed")[col]
    s = x.index.intersection(y.index)
    if len(s) < 2:
        return None
    d = (x[s] - y[s]).values
    t = stats.ttest_1samp(d, 0.0)
    return dict(diff=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))), p=float(t.pvalue), pairs=int(len(d)),
                wins=int((d > 0).sum()))


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    m = len(ps)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj.tolist()


def main():
    df = load()
    out = {"counts": {"|".join(map(str, k)): int(v)  # str keys (JSON); serialization fix only
                      for k, v in df.groupby(["setting", "rule", "n"]).size().to_dict().items()}}
    agg = df.groupby(["setting", "rule", "n"]).agg(runs=("seed", "count"), gain=("gain", "mean"),
                                                   gain_se=("gain", "sem"), gap=("gap", "mean"),
                                                   commits=("commits", "mean"), harmful=("harmful", "sum"),
                                                   all_commits=("commits", "sum"), short=("short", "mean"))
    print(agg.round(2).to_string())
    out["table"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in agg.round(4).to_dict(orient="index").items()}
    rep = {}
    # H1
    h1 = {s: paired(df, s, ("greedy", 256), ("greedy", 16)) for s in ["V2a", "V2c", "V2d"]}
    ps = [h1[s]["p"] if h1[s] else 1.0 for s in h1]
    for s, a in zip(h1, holm(ps)):
        if h1[s]:
            h1[s]["p_holm"] = a
            g = df[(df.setting == s) & (df.rule == "greedy")]
            h1[s]["spearman"] = float(stats.spearmanr(g.n, g.gain).correlation) if len(g) > 3 else None
            h1[s]["spearman_p"] = float(stats.spearmanr(g.n, g.gain).pvalue) if len(g) > 3 else None
    rep["H1"] = h1
    # H2
    h2 = {s: paired(df, s, ("greedy", 16), ("greedy", 256), col="gap") for s in ["V2a", "V2b", "V2c", "V2d"]}
    ps = [h2[s]["p"] if h2[s] else 1.0 for s in h2]
    for s, a in zip(h2, holm(ps)):
        if h2[s]:
            h2[s]["p_holm"] = a
    rep["H2"] = h2
    # H3
    b = df[(df.setting == "V2b") & (df.rule == "greedy") & (df.n == 16)].gain
    if len(b) >= 2:
        rep["H3"] = dict(mean=float(b.mean()), se=float(b.std(ddof=1) / np.sqrt(len(b))),
                         p_t=float(stats.ttest_1samp(b, 0.0).pvalue), losing=int((b < 0).sum()), runs=int(len(b)),
                         p_sign=float(stats.binomtest(int((b < 0).sum()), int((b != 0).sum()), 0.5).pvalue)
                         if (b != 0).sum() else None)
    # H4 / H5 pooled and per setting
    for hname, rule in [("H4", "pilot"), ("H5", "confirm")]:
        per = {s: paired(df, s, (rule, 16), ("greedy", 16)) for s in ["V2a", "V2b", "V2c", "V2d"]}
        diffs = []
        for s in per:
            x = df[(df.setting == s) & (df.rule == rule) & (df.n == 16)].set_index("seed").gain
            y = df[(df.setting == s) & (df.rule == "greedy") & (df.n == 16)].set_index("seed").gain
            idx = x.index.intersection(y.index)
            diffs += list((x[idx] - y[idx]).values)
        ps = [per[s]["p"] if per[s] else 1.0 for s in per]
        for s, a in zip(per, holm(ps)):
            if per[s]:
                per[s]["p_holm"] = a
        pooled = dict(diff=float(np.mean(diffs)), se=float(np.std(diffs, ddof=1) / np.sqrt(len(diffs))),
                      p=float(stats.ttest_1samp(diffs, 0.0).pvalue), pairs=len(diffs),
                      wins=int((np.array(diffs) > 0).sum())) if len(diffs) > 2 else None
        rep[hname] = dict(pooled=pooled, per_setting=per)
    # secondary: pilot vs mcnemar, and all rules vs greedy at n=16/64
    sec = {}
    for n in [16, 64]:
        for s in ["V2a", "V2b", "V2c", "V2d"]:
            for r in ["mcnemar", "pilot", "confirm"]:
                sec[f"{s}|{r}-greedy|n{n}"] = paired(df, s, (r, n), ("greedy", n))
            sec[f"{s}|pilot-mcnemar|n{n}"] = paired(df, s, ("pilot", n), ("mcnemar", n))
    rep["secondary"] = sec
    # stronger proposer H1/H2
    rep["strong"] = {s: dict(H1=paired(df, s, ("greedy", 256), ("greedy", 16)),
                             H2=paired(df, s, ("greedy", 16), ("greedy", 256), col="gap"))
                     for s in ["V2s_trec", "V2s_banking77", "V2s_gsm8k"]}
    out["report"] = rep
    json.dump(out, open(os.path.join(HERE, "..", "results", "v2_analysis.json"), "w"), indent=1, default=str)
    for k, v in rep.items():
        print(k, json.dumps(v, default=str)[:1500])


if __name__ == "__main__":
    main()
