"""Causal (online) version of the loop-observable winner's-curse estimate (round-2 reviewers R1-Q5, R3-Q8).

The earlier estimate (online_prediction.py) pooled the within-generation spread over all generations of all oracle
runs of a setting and used fresh gold subsets as pseudo selection sets. Here everything a loop could not know at
generation t is removed:
  * the selection set is a subset A of the run's own reused selection set D (|A| = n, fixed for the whole run), on
    which the run's incumbents were selected;
  * at generation t, s^2 and v_cc are estimated from generations 1..t of that single run only, from measured effects
    on A (s^2 = within-generation spread of the measured effects minus v_cc/n, floored at 0);
  * the prediction is h_t = s^2 / (s^2 + v_cc/n); the winner's true advantage over its generation is predicted as
    h_t times its measured advantage on A.
The truth is the 600-item gold set (disjoint from D). For each setting and n we report the observed ratio
sum(true advantage) / sum(measured advantage) over all generations, the causal prediction
sum(h_t * measured) / sum(measured), the retrospective prediction from the same run's full history, and the spread of
the causal prediction across single runs (random A). Writes results/online_causal.json.
"""
import json
import os

import numpy as np

from analyze_e1 import load
from fig_breeder import SETTINGS

HERE = os.path.dirname(os.path.abspath(__file__))
NS = (16, 32, 64, 128)


def run_gens(rows):
    runs = {}
    for i, r in enumerate(rows):
        runs.setdefault(r["run"], {}).setdefault(r["gen"], []).append(i)
    return {k: [np.array(v[g]) for g in sorted(v) if len(v[g]) >= 2] for k, v in runs.items()}


def one(CD, CG, QD, gens, A, n):
    """One single-run replication on selection subset A: per generation (h_causal, measured adv, true adv)."""
    W, df, vcc_sum = 0.0, 0, 0.0
    rec = []
    for ii in gens:
        dA = CD[ii][:, A].mean(1)
        dG = CG[ii].mean(1)
        dof = len(ii) - 1
        W += ((dA - dA.mean()) ** 2).sum(); df += dof
        pair_noise = []
        for a in range(len(ii)):
            for b in range(a + 1, len(ii)):
                dd = CD[ii[a], A] - CD[ii[b], A]
                pair_noise.append(((dd != 0).mean() - dd.mean() ** 2) / 2)
        # Match the generation weights of the pooled within-generation spread;
        # pooling pairs directly would overweight generations with larger K.
        vcc_sum += dof * float(np.mean(pair_noise))
        vcc = vcc_sum / df
        s2 = max(W / df - vcc / n, 0.0)
        h = s2 / (s2 + vcc / n) if s2 + vcc / n > 0 else 0.0
        j = int(np.argmax(dA))
        rec.append((h, dA[j] - dA.mean(), dG[j] - dG.mean()))
    return np.array(rec)


def main(reps=100, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for pat, lab, _, _ in SETTINGS:
        rows = load(pat + ".json")
        if not rows:
            continue
        CD = np.stack([r["cd"].astype(np.int16) - r["inc_d"] for r in rows])
        CG = np.stack([r["cg"].astype(np.int16) - r["inc_g"] for r in rows])
        nd = CD.shape[1]
        res = []
        for n in NS:
            H, M, G, Hr, per_run, early = [], [], [], [], [], []
            for run, gens in run_gens(rows).items():
                for _ in range(reps):
                    A = rng.choice(nd, n, replace=False)
                    rec = one(CD, CG, None, gens, A, n)
                    h, m, g = rec[:, 0], rec[:, 1], rec[:, 2]
                    H.append(h); M.append(m); G.append(g); Hr.append(np.full_like(h, h[-1]))
                    per_run.append((h * m).sum() / max(m.sum(), 1e-9))
                    early.append(rec[:3])
            H, M, G, Hr = map(np.concatenate, (H, M, G, Hr))
            E = np.concatenate(early)
            res.append(dict(n=n, obs=float(G.sum() / M.sum()), causal=float((H * M).sum() / M.sum()),
                            retro=float((Hr * M).sum() / M.sum()), single_run_sd=float(np.std(per_run)),
                            early_obs=float(E[:, 2].sum() / E[:, 1].sum()),
                            early_causal=float((E[:, 0] * E[:, 1]).sum() / E[:, 1].sum()),
                            meas_adv=float(M.mean() * 100), true_adv=float(G.mean() * 100),
                            pred_adv=float((H * M).mean() * 100)))
        out[lab] = res
        print(lab, [(r["n"], round(r["obs"], 2), round(r["causal"], 2), round(r["retro"], 2),
                     round(r["single_run_sd"], 2)) for r in res], flush=True)
    cells = [r for v in out.values() for r in v]
    summ = dict(mae_causal=float(np.mean([abs(r["causal"] - r["obs"]) for r in cells])),
                bias_causal=float(np.mean([r["causal"] - r["obs"] for r in cells])),
                mae_retro=float(np.mean([abs(r["retro"] - r["obs"]) for r in cells])),
                mae_early=float(np.mean([abs(r["early_causal"] - r["early_obs"]) for r in cells])),
                bias_early=float(np.mean([r["early_causal"] - r["early_obs"] for r in cells])),
                mae_adv_pts=float(np.mean([abs(r["pred_adv"] - r["true_adv"]) for r in cells])),
                mae_naive_pts=float(np.mean([abs(r["meas_adv"] - r["true_adv"]) for r in cells])),
                sd_range_n16=[float(min(r["single_run_sd"] for r in cells if r["n"] == 16)),
                              float(max(r["single_run_sd"] for r in cells if r["n"] == 16))],
                cells=len(cells))
    for n in NS:
        c = [r for r in cells if r["n"] == n]
        summ[f"n{n}"] = dict(mae_causal=float(np.mean([abs(r["causal"] - r["obs"]) for r in c])),
                             mae_adv_pts=float(np.mean([abs(r["pred_adv"] - r["true_adv"]) for r in c])),
                             mae_naive_pts=float(np.mean([abs(r["meas_adv"] - r["true_adv"]) for r in c])))
    out["_summary"] = summ
    print(json.dumps(summ, indent=1))
    json.dump(out, open(os.path.join(HERE, "..", "results", "online_causal.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
