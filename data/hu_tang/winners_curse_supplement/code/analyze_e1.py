"""E1 analysis: test the selection model on oracle-instrumented runs.

For every candidate we know (i) item-level scores on the selection set D (n=256) and
(ii) item-level scores on a disjoint gold set. Subsampling D to size n' lets us measure,
for any n', how measured improvements relate to true (gold) improvements:
  * regression slope of gold-Delta on measured-Delta vs. predicted reliability h^2(n');
  * winner's-curse inflation of the best-of-K vs. the prediction of Proposition 1.
"""
import glob
import json
import os
import sys

import numpy as np

from theory import kappa

RUNS = os.path.join(os.path.dirname(__file__), "..", "results", "runs")


def bits(s):
    return np.frombuffer(s.encode(), dtype=np.uint8) - 48


def load(pattern):
    rows = []
    for path in sorted(glob.glob(os.path.join(RUNS, pattern))):
        d = json.load(open(path))
        run = os.path.basename(path)[:-5]
        for g in d["gens"]:
            if not g.get("cands"):
                continue
            inc_d, inc_g = bits(g["inc_dbits"]), bits(g["inc_gbits"])
            for j, c in enumerate(g["cands"]):
                if c.get("gbits") is None:
                    continue
                rows.append(dict(run=run, gen=g["gen"], j=j, cd=bits(c["dbits"]), cg=bits(c["gbits"]),
                                 inc_d=inc_d, inc_g=inc_g, inc_gold=inc_g.mean()))
    return rows


def within_gold_noise(differences, groups, weight_by="dof"):
    """Noise in within-generation spread of item-mean effects.

    Centering across candidates removes the incumbent's shared error. For each
    generation use candidate-candidate noise, equivalently half the mean pairwise
    item variance. Match the generation weights to the variance being corrected:
    K-1 for pooled sum of squares / degrees of freedom, K for the rescaled
    empirical-deviation distribution. The item moments use the same plug-in
    (population-variance) convention as the other noise estimates in this file.
    """
    if weight_by not in ("dof", "candidates"):
        raise ValueError("weight_by must be 'dof' or 'candidates'")
    C = np.asarray(differences, dtype=float)
    total = weight = 0.0
    for indices in groups.values():
        if len(indices) < 2:
            continue
        X = C[indices]
        vcc = X.var(axis=0, ddof=1).mean() - X.mean(axis=1).var(ddof=1)
        w = len(indices) - 1 if weight_by == "dof" else len(indices)
        total += w * max(float(vcc), 0.0)
        weight += w
    return total / weight / C.shape[1] if weight else 0.0


def moments(rows, within=True):
    """Selection-model parameters from gold (true) deltas, correcting for gold noise.

    within=True estimates the spread s^2 from within-generation deviations (the variance that
    selection acts on); mu is the average generation mean.
    """
    dg = np.array([(r["cg"].astype(int) - r["inc_g"]).mean() for r in rows])
    if within:
        keys = [(r["run"], r["gen"]) for r in rows]
        dev, dfree = [], 0
        for k in set(keys):
            idx = [i for i, kk in enumerate(keys) if kk == k]
            if len(idx) < 2:
                continue
            x = dg[idx]
            dev.extend((x - x.mean()).tolist())
            dfree += len(idx) - 1
        var_within = float(np.sum(np.square(dev)) / max(dfree, 1))
    else:
        var_within = None
    qg = np.array([(r["cg"] != r["inc_g"]).mean() for r in rows])
    ng = len(rows[0]["cg"])
    gold_noise = np.mean(qg - dg ** 2) / ng
    if within:
        groups = {}
        for i, r in enumerate(rows):
            groups.setdefault((r["run"], r["gen"]), []).append(i)
        C = np.stack([r["cg"].astype(float) - r["inc_g"] for r in rows])
        gold_noise = within_gold_noise(C, groups)
    qd = np.array([(r["cd"] != r["inc_d"]).mean() for r in rows])
    dd = np.array([(r["cd"].astype(int) - r["inc_d"]).mean() for r in rows])
    v = float(np.mean(qd - dd ** 2))
    mu = float(dg.mean())
    raw = var_within if var_within is not None else dg.var(ddof=1)
    s2 = float(max(raw - gold_noise, 1e-8))
    return dict(mu=mu, s2=s2, v=v, gold_noise=gold_noise, n_cands=len(rows), q=float(qd.mean()))


def subsample_analysis(rows, n_list=(16, 32, 64, 128, 256), reps=200, seed=0):
    """Legacy reused-set diagnostic; the centered slope uses candidate-pair noise.

    Its trajectory was selected on the full set, so the fresh-set reliability is
    a reference, not a calibrated prediction for these reused-set subsamples.
    """
    rng = np.random.default_rng(seed)
    m = moments(rows)
    n_full = len(rows[0]["cd"])
    out = []
    by_gen = {}
    for r in rows:
        by_gen.setdefault((r["run"], r["gen"]), []).append(r)
    dg_all = np.array([(r["cg"].astype(int) - r["inc_g"]).mean() for r in rows])
    gen_index = {}
    for i, r in enumerate(rows):
        gen_index.setdefault((r["run"], r["gen"]), []).append(i)
    gen_index = {k: np.array(v) for k, v in gen_index.items() if len(v) >= 2}
    if not gen_index:
        raise ValueError("subsample_analysis requires a generation with at least two candidates")
    D = np.stack([r["cd"].astype(float) - r["inc_d"] for r in rows])
    m["vcc"] = within_gold_noise(D, gen_index) * n_full
    for n in n_list:
        if not 0 < n <= n_full:
            raise ValueError("subsample size must be between 1 and the selection-set size")
        slopes, infl_meas, infl_true = [], [], []
        for _ in range(reps if n < n_full else 1):
            idx = rng.choice(n_full, n, replace=False) if n < n_full else np.arange(n_full)
            dh = np.array([(r["cd"][idx].astype(int) - r["inc_d"][idx]).mean() for r in rows])
            # Single-candidate generations have no within-generation contrast.
            X, Y = np.zeros_like(dh), np.zeros_like(dg_all)
            for key, ii in gen_index.items():
                X[ii] = dh[ii] - dh[ii].mean()
                Y[ii] = dg_all[ii] - dg_all[ii].mean()
            slopes.append(float((X * Y).sum() / max((X * X).sum(), 1e-12)))
            # winner's curse within each generation (best of the K candidates of that generation)
            k = 0
            for key, grp in by_gen.items():
                dhg = np.array([(r["cd"][idx].astype(int) - r["inc_d"][idx]).mean() for r in grp])
                dgg = np.array([(r["cg"].astype(int) - r["inc_g"]).mean() for r in grp])
                i = int(np.argmax(dhg))
                infl_meas.append(dhg[i])
                infl_true.append(dgg[i])
        e2 = m["vcc"] / n
        h2 = m["s2"] / (m["s2"] + e2)
        out.append(dict(n=n, slope=float(np.mean(slopes)), slope_sd=float(np.std(slopes)), h2_pred=h2,
                        best_meas=float(np.mean(infl_meas)), best_true=float(np.mean(infl_true))))
    return m, out


if __name__ == "__main__":
    pat = sys.argv[1] if len(sys.argv) > 1 else "E1_*_oracle_*.json"
    for task in ["trec", "banking77"]:
        rows = load(pat.replace("*_oracle", f"{task}_oracle"))
        if not rows:
            continue
        m, out = subsample_analysis(rows)
        print(f"== {task}: {m}")
        K = 4
        sig_pred = lambda n: np.sqrt(m["s2"] + m["vcc"] / n)
        for o in out:
            n = o["n"]
            s = sig_pred(n)
            h2 = o["h2_pred"]
            print(f"n={n:4d} slope={o['slope']:.3f}±{o['slope_sd']:.3f} pred_h2={h2:.3f} | best-of-K measured={o['best_meas']:+.4f} "
                  f"(pred {m['mu'] + s * kappa(K):+.4f}) true={o['best_true']:+.4f} (pred {m['mu'] + h2 * s * kappa(K):+.4f})")


def fresh_split_analysis(rows, n_list=(8, 16, 32, 64, 128, 256), reps=300, seed=0, K=None):
    """Clean test of Prop. 1 without selection-set reuse: split the gold set into a pseudo selection
    set A (size n) and a truth set B (the rest); regress within-generation-centered Delta_B on Delta_A,
    and measure the winner's curse of argmax_A within each generation evaluated on B.
    Per-generation excess sums retain the same splits for a cluster bootstrap of the reported ratio."""
    rng = np.random.default_rng(seed)
    ng = len(rows[0]["cg"])
    gen_index = {}
    for i, r in enumerate(rows):
        gen_index.setdefault((r["run"], r["gen"]), []).append(i)
    gen_index = {k: np.array(v) for k, v in gen_index.items() if len(v) >= 2}
    if not gen_index:
        raise ValueError("fresh_split_analysis requires a generation with at least two candidates")
    C = np.stack([r["cg"].astype(np.int16) - r["inc_g"] for r in rows])  # candidates x gold items
    Q = np.stack([(r["cg"] != r["inc_g"]) for r in rows]).astype(np.int16)
    out = []
    for n in n_list:
        if n > ng - 200:
            continue
        slopes, pred, pred_indep, pred_obs, bm, bt, pbm, pbt = [], [], [], [], [], [], [], []
        for _ in range(reps):
            perm = rng.permutation(ng)
            A, B = perm[:n], perm[n:]
            dA, dB = C[:, A].mean(1), C[:, B].mean(1)
            vA = (Q[:, A].mean(1) - dA ** 2).mean()
            # candidate-candidate discordance within generations (what selection among candidates sees)
            vcc = []
            for key, ii in gen_index.items():
                for a_ in range(len(ii)):
                    for b_ in range(a_ + 1, len(ii)):
                        dd = C[ii[a_], A] - C[ii[b_], A]
                        vcc.append(((dd != 0).mean() - dd.mean() ** 2) / 2)
            vcc = float(np.mean(vcc))
            # Singletons have no within-generation contrast and must not enter
            # the centered regression as uncentered raw effects.
            X, Y = np.zeros_like(dA), np.zeros_like(dB)
            dev, df_ = [], 0
            for key, ii in gen_index.items():
                X[ii] = dA[ii] - dA[ii].mean()
                Y[ii] = dB[ii] - dB[ii].mean()
                dev.extend(Y[ii].tolist()); df_ += len(ii) - 1
            slopes.append(float((X * Y).sum() / max((X * X).sum(), 1e-12)))
            nB = len(B)
            noiseB = within_gold_noise(C[:, B], gen_index)
            s2 = max(np.sum(np.square(dev)) / df_ - noiseB, 1e-8)
            h2 = s2 / (s2 + vcc / n)
            pred.append(h2)
            pred_indep.append(s2 / (s2 + vA / n))
            # loop-observable prediction (no gold labels): s^2 deconvolved from the within-generation spread of
            # the measured effects on A, minus the idiosyncratic noise v_cc/n estimated on A
            wA = sum(((dA[ii] - dA[ii].mean()) ** 2).sum() for ii in gen_index.values()) / df_
            s2o = max(wA - vcc / n, 0.0)
            observable_variance = s2o + vcc / n
            pred_obs.append(s2o / observable_variance if observable_variance > 0 else 0.0)
            for key, ii in gen_index.items():
                j = ii[np.argmax(dA[ii])]
                bm.append(dA[j] - dA[ii].mean())   # measured excess over generation mean
                bt.append(dB[j] - dB[ii].mean())   # true excess over generation mean
        per_generation = np.column_stack((np.asarray(bm).reshape(reps, -1).sum(axis=0),
                                          np.asarray(bt).reshape(reps, -1).sum(axis=0)))
        out.append(dict(n=n, slope=float(np.mean(slopes)), slope_sd=float(np.std(slopes)),
                        h2_pred=float(np.mean(pred)), h2_pred_indep=float(np.mean(pred_indep)), h2_obs=float(np.mean(pred_obs)),
                        h2_obs_sd=float(np.std(pred_obs)), excess_meas=float(np.mean(bm)), excess_true=float(np.mean(bt)),
                        ratio=float(np.mean(bt) / max(np.mean(bm), 1e-9)),
                        per_gen_excess=per_generation.tolist()))
    return out


def nonparam_prediction(rows, n_list=(8, 16, 32, 64, 128, 256), K=4, sims=20000, seed=0):
    """Predict the winner's true/measured excess ratio without assuming Gaussian effects: true
    within-generation deviations are resampled from their empirical distribution after
    moment-matching its variance to remove gold noise; measurement noise is N(0, v_cc/n)."""
    rng = np.random.default_rng(seed)
    gi = {}
    for i, r in enumerate(rows):
        gi.setdefault((r["run"], r["gen"]), []).append(i)
    G = np.stack([r["cg"] for r in rows]).astype(np.int16)
    INC = np.stack([r["inc_g"] for r in rows]).astype(np.int16)
    dg = (G - INC).mean(1)
    # deviations from the generation mean, rescaled by sqrt(k/(k-1)) so their variance is unbiased for s^2
    deviations = [(dg[ii] - dg[ii].mean()) * np.sqrt(len(ii) / (len(ii) - 1))
                  for ii in gi.values() if len(ii) >= 2]
    if not deviations:
        raise ValueError("nonparam_prediction requires a generation with at least two candidates")
    dev = np.concatenate(deviations)
    # shrink the empirical deviations to remove gold-set noise variance (moment-matched)
    ng = G.shape[1]
    gold_noise = within_gold_noise(G - INC, gi, weight_by="candidates")
    spread = float(dev.var())
    if spread > 0:
        lam = np.sqrt(max(spread - gold_noise, 1e-8) / spread)
        dev = dev * lam
    else:
        # Equal candidate effects have no true selection differential.
        dev = np.zeros_like(dev)
    vcc = np.mean([(((G[a] - G[b]) != 0).mean() - (dg[a] - dg[b]) ** 2) / 2
                   for ii in gi.values() for x, a in enumerate(ii) for b in ii[x + 1:]])
    out = {}
    for n in n_list:
        true = rng.choice(dev, size=(sims, K))
        meas = true + rng.normal(0, np.sqrt(vcc / n), size=(sims, K))
        k = meas.argmax(1)
        idx = np.arange(sims)
        mt = true[idx, k] - true.mean(1)
        mm = meas[idx, k] - meas.mean(1)
        measured_excess = float(mm.mean())
        # When no selection differential exists (e.g. identical candidates or
        # K=1), return the no-selection convention 0, not an undefined 0/0 ratio.
        out[n] = float(mt.mean() / measured_excess) if measured_excess > 0 else 0.0
    return out


def per_gen_excess(rows, n, reps=100, seed=0):
    """Per generation: summed (over splits) measured and true excess of the within-generation winner, for
    cluster-bootstrap CIs of the true/measured ratio."""
    rng = np.random.default_rng(seed)
    ng = len(rows[0]["cg"])
    gi = {}
    for i, r in enumerate(rows):
        gi.setdefault((r["run"], r["gen"]), []).append(i)
    C = np.stack([r["cg"].astype(np.int16) - r["inc_g"] for r in rows])
    out = []
    for key, ii in gi.items():
        if len(ii) < 2:
            continue
        ii = np.array(ii)
        mm = tt = 0.0
        for _ in range(reps):
            perm = rng.permutation(ng)
            A, B = perm[:n], perm[n:]
            dA, dB = C[ii][:, A].mean(1), C[ii][:, B].mean(1)
            j = int(np.argmax(dA))
            mm += dA[j] - dA.mean()
            tt += dB[j] - dB.mean()
        out.append((mm, tt))
    return np.array(out)


def ratio_ci(pg, B=1000, seed=1):
    rng = np.random.default_rng(seed)
    r = pg[:, 1].sum() / pg[:, 0].sum()
    bs = []
    for _ in range(B):
        s = pg[rng.integers(0, len(pg), len(pg))]
        bs.append(s[:, 1].sum() / max(s[:, 0].sum(), 1e-12))
    return float(r), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
