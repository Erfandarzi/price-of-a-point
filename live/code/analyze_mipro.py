"""Analysis of the MIPROv2 runs (design/timing: manuscript Appendix B): per task and n_val, the returned program's
inflation (validation minus held-out accuracy), reported gain (validation gain over the seed program), held-out gain,
offset-corrected overstatement (reported minus held-out gain), number of distinct candidates, and seed-paired
n_val=256 minus 16 differences (t-test). Also the overlap of the candidate sets of the two arms of a seed.
Writes results/mipro_analysis.json."""
import glob
import json
import os
import re

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "runs")
KEYS = ["inflation", "reported_gain", "gain", "overstatement", "n_distinct", "sel_is_seed"]


def load():
    rows = []
    for p in glob.glob(os.path.join(RUNS, "M_*_n*_s*.json")):
        m = re.match(r"M_(\w+?)_n(\d+)_s(\d+)\.json", os.path.basename(p))
        d = json.load(open(p))
        if "final_artifact" not in d:
            continue
        s = [c for c in d["candidates"] if "seed" in c["role"]][0]
        b = [c for c in d["candidates"] if "selected" in c["role"]][0]
        rows.append(dict(task=m.group(1), n=int(m.group(2)), seed=int(m.group(3)),
                         inflation=(b["val_score"] - b["gold_acc"]) * 100,
                         reported_gain=(b["val_score"] - s["val_score"]) * 100,
                         gain=(b["gold_acc"] - s["gold_acc"]) * 100,
                         overstatement=((b["val_score"] - s["val_score"]) - (b["gold_acc"] - s["gold_acc"])) * 100,
                         n_distinct=d["n_distinct_candidates"], sel_is_seed=int("seed" in b["role"]),
                         cand_set=sorted(json.dumps(c["instructions"]) for c in d["candidates"])))
    return rows


def kappa(K, sims=200000, seed=0):
    rng = np.random.default_rng(seed)
    return float(rng.standard_normal((sims // max(K, 1) + 1, K)).max(1).mean()) if K > 1 else 0.0


def predict():
    """Proposition 1 for each run, as in gepa_predict.py: K = distinct evaluated candidates, v_cc from the held-out
    item vectors of the scored candidates, s^2 = variance of validation scores minus v_cc/n_val."""
    res = []
    for p in sorted(glob.glob(os.path.join(RUNS, "M_*_n*_s*.json"))):
        m = re.match(r"M_(\w+?)_n(\d+)_s(\d+)\.json", os.path.basename(p))
        d = json.load(open(p))
        if "final_artifact" not in d:
            continue
        n = int(m.group(2))
        c = d["candidates"]
        # v_cc from the validation item vectors MIPROv2 itself evaluated (all candidates; round-3 R2), not held-out data
        G = np.array([[int(b) for b in x["val_bits"]] for x in c], float)
        vcc = np.mean([((G[i] - G[j] != 0).mean() - (G[i] - G[j]).mean() ** 2) / 2
                       for i in range(len(G)) for j in range(i + 1, len(G))])
        vals = np.array([x["val_score"] for x in c])
        e2 = vcc / n
        s2 = max(vals.var(ddof=1) - e2, 1e-8)
        h2 = s2 / (s2 + e2)
        K = len(c)
        pred = (1 - h2) * np.sqrt(s2 + e2) * kappa(K) * 100
        s = [x for x in c if "seed" in x["role"]][0]
        b = [x for x in c if "selected" in x["role"]][0]
        obs = ((b["val_score"] - s["val_score"]) - (b["gold_acc"] - s["gold_acc"])) * 100
        res.append(dict(task=m.group(1), n=n, seed=int(m.group(3)), K=K, h2=float(h2), pred=float(pred), obs=float(obs)))
    return res


def main():
    rows = load()
    out = {}
    for t in sorted(set(r["task"] for r in rows)):
        for n in (16, 256):
            r = [x for x in rows if x["task"] == t and x["n"] == n]
            if r:
                out[f"{t}|{n}"] = {k: (float(np.mean([x[k] for x in r])),
                                       float(np.std([x[k] for x in r], ddof=1) / np.sqrt(len(r))) if len(r) > 1 else 0.0,
                                       len(r)) for k in KEYS}
        a = {x["seed"]: x for x in rows if x["task"] == t and x["n"] == 256}
        b = {x["seed"]: x for x in rows if x["task"] == t and x["n"] == 16}
        common = sorted(set(a) & set(b))
        for k in ["inflation", "reported_gain", "gain", "overstatement"]:
            if len(common) >= 2:
                d = np.array([a[s][k] - b[s][k] for s in common])
                out[f"{t}|diff256-16|{k}"] = dict(diff=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))),
                                                  p=float(stats.ttest_1samp(d, 0).pvalue), pairs=len(common))
        out[f"{t}|same_candidates"] = [len(set(a[s]["cand_set"]) & set(b[s]["cand_set"])) / max(len(set(a[s]["cand_set"])), 1)
                                       for s in common]
    pr = predict()
    for t in sorted(set(x["task"] for x in pr)):
        for n in (16, 256):
            r = [x for x in pr if x["task"] == t and x["n"] == n]
            if r:
                out[f"{t}|{n}|prop1"] = dict(pred=float(np.mean([x["pred"] for x in r])),
                                             obs=float(np.mean([x["obs"] for x in r])),
                                             h2=float(np.mean([x["h2"] for x in r])), K=float(np.mean([x["K"] for x in r])))
    for k, v in out.items():
        print(k, v)
    P = [out[f"{t}|{n}|prop1"]["pred"] for t in ("trec", "banking77") for n in (16, 256) if f"{t}|{n}|prop1" in out]
    O = [out[f"{t}|{n}|prop1"]["obs"] for t in ("trec", "banking77") for n in (16, 256) if f"{t}|{n}|prop1" in out]
    if len(P) > 2:
        out["prop1_cell_corr"] = float(np.corrcoef(P, O)[0, 1])
        print("prop1 cell-level corr", out["prop1_cell_corr"])
    f = lambda a: f"{a[0]:+.1f}$\\pm${a[1]:.1f}"
    L = [r"\begin{tabular}{llcccccc}", r"\toprule",
         r"Task & $n_{\mathrm{val}}$ & cand. & inflation & reported gain & held-out gain & overstatement & Prop.~1 \\",
         r"\midrule"]
    for t, tl in (("trec", "TREC"), ("banking77", "Banking77")):
        for i, n in enumerate((16, 256)):
            a = out.get(f"{t}|{n}")
            if a:
                L.append(f"{tl if i == 0 else ''} & {n} & {a['n_distinct'][0]:.1f} & {f(a['inflation'])} & "
                         f"{f(a['reported_gain'])} & {f(a['gain'])} & {f(a['overstatement'])} & "
                         f"{out[f'{t}|{n}|prop1']['pred']:.1f} \\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    open(os.path.join(HERE, "..", "paper", "tab_mipro.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(dict(summary=out, prop1=pr, rows=[{k: v for k, v in r.items() if k != "cand_set"} for r in rows]),
              open(os.path.join(HERE, "..", "results", "mipro_analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
