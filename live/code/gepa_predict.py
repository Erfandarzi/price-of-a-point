"""Does the noise model predict GEPA's overstatement? (Round-2 reviewer request; exploratory.)

For each GEPA run at the common budget (GB1000_*), the returned program is the best of K pool candidates by validation
score. The selection overstatement (validation minus held-out gain of the returned program over the seed program) is
compared with the Gaussian prediction (1 - h_w^2) sigma_w kappa_K of Proposition 1, where
  v_cc  = candidate-candidate discordance, estimated from the held-out item vectors of the scored candidates,
  e^2   = v_cc / n_val (idiosyncratic validation noise),
  s^2   = variance of the pool's validation scores minus e^2 (deconvolved spread),
  kappa_K = E max of K standard normals (K = pool size).
Writes results/gepa_predict.json.
"""
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "runs")
rng = np.random.default_rng(0)


def kappa(K, sims=200000):
    return float(rng.standard_normal((sims // max(K, 1) + 1, K)).max(1).mean()) if K > 1 else 0.0


import sys
PREFIX = sys.argv[1] if len(sys.argv) > 1 else "GB1000"  # e.g. RB2250, SB2750, GT2250
out = []
for p in sorted(glob.glob(os.path.join(RUNS, PREFIX + "_*.json"))):
    m = re.match(PREFIX + r"_(\w+?)_n(\d+)_s(\d+)\.json", os.path.basename(p))
    d = json.load(open(p))
    c = d["candidates"]
    n = int(m.group(2))
    scored = [x for x in c if x.get("gold_bits")]
    B = np.array([[int(b) for b in x["gold_bits"]] for x in scored], float)
    vcc = []
    for i in range(len(B)):
        for j in range(i + 1, len(B)):
            dd = B[i] - B[j]
            vcc.append(((dd != 0).mean() - dd.mean() ** 2) / 2)
    vcc = float(np.mean(vcc)) if vcc else np.nan
    vals = np.array([x["val_score"] for x in c])
    K = len(c)
    e2 = vcc / n
    s2 = max(vals.var(ddof=1) - e2, 1e-8) if K > 1 else 0.0
    sw = np.sqrt(s2 + e2)
    h2 = s2 / (s2 + e2)
    pred = (1 - h2) * sw * kappa(K) * 100
    sel = c[d["best_idx"]]
    obs = ((sel["val_score"] - c[0]["val_score"]) - (sel["gold_acc"] - c[0]["gold_acc"])) * 100
    out.append(dict(task=m.group(1), n=n, seed=int(m.group(3)), K=K, vcc=vcc, s=float(np.sqrt(s2) * 100), h2=h2,
                    pred=pred, obs=obs))
json.dump(out, open(os.path.join(HERE, "..", "results", "gepa_predict.json" if PREFIX == "GB1000"
                                    else f"gepa_predict_{PREFIX}.json"), "w"), indent=1)
for t in ["trec", "banking77", "gsm8k"]:
    for n in [16, 64, 256]:
        r = [x for x in out if x["task"] == t and x["n"] == n]
        if r:
            print(t, n, "K=%.0f" % np.mean([x["K"] for x in r]), "h2=%.2f" % np.mean([x["h2"] for x in r]),
                  "pred %.1f" % np.mean([x["pred"] for x in r]), "obs %.1f +- %.1f" % (np.mean([x["obs"] for x in r]),
                  np.std([x["obs"] for x in r], ddof=1) / np.sqrt(len(r))))
pr = np.array([x["pred"] for x in out]); ob = np.array([x["obs"] for x in out])
print("run-level: corr %.2f, MAE %.1f pts (%d runs)" % (np.corrcoef(pr, ob)[0, 1], np.mean(np.abs(pr - ob)), len(out)))
cells = {}
for x in out:
    cells.setdefault((x["task"], x["n"]), []).append((x["pred"], x["obs"]))
P = np.array([np.mean([a for a, _ in v]) for v in cells.values()])
O = np.array([np.mean([b for _, b in v]) for v in cells.values()])
print("cell-level (task x n_val means): corr %.2f, MAE %.1f pts (%d cells)" % (np.corrcoef(P, O)[0, 1],
                                                                             np.mean(np.abs(P - O)), len(cells)))
