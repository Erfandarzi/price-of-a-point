"""Proposition 1 for GEPA from quantities GEPA itself records (round-3 R2: the earlier check took v_cc from held-out
item vectors). For each reconstruction (prefix, e.g. GB1000, RB2250, GT2250, SB2750), v_cc is estimated from the
per-item validation scores that GEPA logs for every accepted candidate ("Individual valset scores for new program"),
over the pool at the reconstruction budget (the starting program's per-item scores are not logged and are left out);
s^2 is the variance of the pool's aggregate validation scores minus v_cc/n_val; K is the pool size. The observed
overstatement uses the held-out set as before. Writes results/gepa_predict_val_{prefix}.json and prints cell means.
Usage: python gepa_predict_val.py GB1000 [RB2250 ...]
"""
import ast
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
RUNS = os.path.join(RES, "runs")
IND = re.compile(r"Iteration (\d+): Individual valset scores for new program: (\{.*?\})")


def kappa(K, rng, sims=200000):
    return float(rng.standard_normal((sims // max(K, 1) + 1, K)).max(1).mean()) if K > 1 else 0.0


def logs():
    out = {}
    for p in glob.glob(os.path.join(RES, "pod*_backup", "logs", "runs", "[GSR]_*.log")) + \
            glob.glob(os.path.join(HERE, "..", "logs", "runs", "[SR]_*.log")):
        out[os.path.basename(p)[:-4]] = p
    return out


def val_vectors(path):
    with open(path, encoding="utf-8", errors="replace") as stream:
        s = stream.read()
    k = s.rfind("attempt started")
    s = s[k:] if k >= 0 else s
    vecs = []
    for m in IND.finditer(s):
        d = ast.literal_eval(m.group(2))
        vecs.append(np.array([d[i] for i in sorted(d)], float))
    return vecs


def main():
    L = logs()
    allcells = {}
    for prefix in sys.argv[1:] or ["GB1000"]:
        # Each prefix reproduces its historical standalone RNG sequence.
        # Adding or reordering other prefixes must not change this analysis.
        rng = np.random.default_rng(0)
        out = []
        for p in sorted(glob.glob(os.path.join(RUNS, prefix + "_*.json"))):
            m = re.match(prefix + r"_(\w+?)_n(\d+)_s(\d+)\.json", os.path.basename(p))
            with open(p, encoding="utf-8") as stream:
                d = json.load(stream)
            if d["run"] not in L:
                continue
            c = d["candidates"]
            n, K = int(m.group(2)), len(c)
            V = val_vectors(L[d["run"]])[:K - 1]  # accepted candidates in the pool (seed excluded)
            if len(V) < 2:
                continue
            vcc = float(np.mean([((V[i] - V[j] != 0).mean() - (V[i] - V[j]).mean() ** 2) / 2
                                 for i in range(len(V)) for j in range(i + 1, len(V))]))
            vals = np.array([x["val_score"] for x in c])
            e2 = vcc / n
            s2 = max(vals.var(ddof=1) - e2, 1e-8)
            h2 = s2 / (s2 + e2)
            pred = (1 - h2) * np.sqrt(s2 + e2) * kappa(K, rng) * 100
            sel = c[d["best_idx"]]
            obs = ((sel["val_score"] - c[0]["val_score"]) - (sel["gold_acc"] - c[0]["gold_acc"])) * 100
            out.append(dict(task=m.group(1), n=n, seed=int(m.group(3)), K=K, vcc_val=vcc, h2=h2, pred=pred, obs=obs))
        with open(os.path.join(RES, f"gepa_predict_val_{prefix}.json"), "w", encoding="utf-8") as stream:
            json.dump(out, stream, indent=1)
        for t in ["trec", "banking77", "gsm8k"]:
            for n in [16, 64, 256]:
                r = [x for x in out if x["task"] == t and x["n"] == n]
                if r:
                    P, O = np.mean([x["pred"] for x in r]), np.mean([x["obs"] for x in r])
                    se = np.std([x["obs"] for x in r], ddof=1) / np.sqrt(len(r))
                    allcells[(prefix, t, n)] = (P, O)
                    print(f"{prefix:8s} {t:9s} n={n:3d} K={np.mean([x['K'] for x in r]):5.1f} pred {P:5.1f} "
                          f"obs {O:5.1f} +- {se:.1f}  ratio {P / O if abs(O) > 1 else float('nan'):.2f}")
    P = np.array([v[0] for v in allcells.values()]); O = np.array([v[1] for v in allcells.values()])
    print("cells", len(P), "corr %.2f" % np.corrcoef(P, O)[0, 1], "MAE %.1f" % np.mean(np.abs(P - O)))


if __name__ == "__main__":
    main()
