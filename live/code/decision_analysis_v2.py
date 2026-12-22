"""Leak-free decision-level evaluation of acceptance rules (revision after round-1 reviews).

For every generation of the oracle-instrumented (v1) runs we know each candidate's item-level scores on the gold
pool. The gold pool is split once (per setting) into halves G1 and G2:
  * priors (pilot and reference) are estimated from true effects measured on G1 only;
  * decisions are simulated on fresh pseudo selection sets A drawn from G2 (n items) and credited with the true
    effect on B = G2 \\ A.
Pilot priors come from *other* runs of the same model and task (leave-one-run-out; for 1.5B TREC/Banking77 the
other inference stack's oracle runs); GSM8K has a single oracle run and therefore no pilot. The reference
"population prior" is phase-indexed (generation 1 vs later) and estimated in-sample from the evaluated runs' own
effects on G1 (a favorable, non-deployable reference that includes the evaluated generation in single-run
phase-1 settings, but does not use the G2 decision or credit items).
Uncertainty: cluster bootstrap over generations within each setting.
Output: results/decision_v2.json and a printed summary.
"""
import json
import os
import sys

import numpy as np
from scipy import stats

import accept
from analyze_e1 import load

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = {  # evaluated pattern: pilot pattern (None = no pilot available)
    "R1_trec_oracle_*": "E1_trec_oracle_*", "E1_trec_oracle_*": "R1_trec_oracle_*",
    "R1_banking77_oracle_*": "E1_banking77_oracle_*", "E1_banking77_oracle_*": "R1_banking77_oracle_*",
    "R2_trec_oracle_*": "R2_trec_oracle_*", "R2_banking77_oracle_*": "R2_banking77_oracle_*",
    "R3_gsm8k_oracle_*": None}
RULES = ["greedy", "mcnemar05", "mcnemar20", "eprocess", "confirm", "pilot", "pilot_np", "popprior",
         "mcnemar_tuned", "thresh_tuned"]
ALPHAS = (0.01, 0.05, 0.1, 0.2, 0.3, 0.5)
TAUS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15)


def group(rows):
    runs = {}
    for r in rows:
        runs.setdefault(r["run"], {}).setdefault(r["gen"], []).append(r)
    return runs


def phase_effects(rows, items, exclude_run=None):
    """True effects on `items` for each generation, split by phase; returns dict phase -> list of arrays."""
    out = {"phase1": [], "phase2": []}
    for run, gens in group(rows).items():
        if run == exclude_run:
            continue
        for g, cs in gens.items():
            if len(cs) < 2:
                continue
            d = np.array([(c["cg"][items].astype(int) - c["inc_g"][items]).mean() for c in cs])
            out["phase1" if g == 1 else "phase2"].append(d)
    return out


def gaussian_prior(eff, n_items, rows_q=None):
    pri = {}
    for ph, arrs in eff.items():
        if not arrs:
            pri[ph] = None
            continue
        mu = float(np.mean([a.mean() for a in arrs]))
        dof = sum(len(a) - 1 for a in arrs)
        var = sum(((a - a.mean()) ** 2).sum() for a in arrs) / max(dof, 1)
        noise = 0.15 / n_items  # gold-subset noise of a paired difference (v ~ 0.15)
        pri[ph] = (mu, max(var - noise, 1e-4))
    return pri


def eprocess_pace(d, alpha=0.05, lam=0.5):
    """PACE-style sequential test with a fixed bet on win/loss items; commit iff wealth reaches 1/alpha."""
    w = 1.0
    for x in d:
        if x != 0:
            w *= 1 + lam * x
            if w >= 1 / alpha:
                return True
    return False


def mcnemar_p(incA, cA, dh):
    """Best-measured candidate and its one-sided exact McNemar p-value against the incumbent."""
    i = int(np.argmax(dh))
    b = int(np.sum((cA[i] == 1) & (incA == 0)))
    c = int(np.sum((cA[i] == 0) & (incA == 1)))
    if b + c == 0 or b <= c:
        return i, 1.0
    return i, float(stats.binom.sf(b - 1, b + c, 0.5))


def tune_on_pilot(prow, G1, n, exclude_run, reps=10, seed=7):
    """Calibrated fixed-level baselines (added after round-1 review): choose McNemar's alpha and a threshold on the
    measured gain to maximize value on the pilot runs, with selection sets drawn from G1 and credit on the rest of
    G1 (the evaluation half G2 is never used)."""
    rng = np.random.default_rng(seed)
    va, vt = np.zeros(len(ALPHAS)), np.zeros(len(TAUS))
    for run, gens in group(prow).items():
        if run == exclude_run:
            continue
        for g, cs in gens.items():
            if len(cs) < 2:
                continue
            inc = cs[0]["inc_g"]
            for _ in range(reps):
                pa = rng.permutation(G1)
                A, B = pa[:n], pa[n:]
                incA = inc[A].astype(np.int8)
                cA = [c["cg"][A].astype(np.int8) for c in cs]
                dh = np.array([x.mean() - incA.mean() for x in cA])
                i, p = mcnemar_p(incA, cA, dh)
                t = float((cs[i]["cg"][B].astype(int) - inc[B]).mean())
                va += np.array([t if p < a else 0.0 for a in ALPHAS])
                vt += np.array([t if dh[i] > tau else 0.0 for tau in TAUS])
    return ALPHAS[int(np.argmax(va))], TAUS[int(np.argmax(vt))]


COMMITS = {}  # pattern -> n -> rule -> [(committed, harmful, harmful by more than 1.8 points)]


def evaluate(pattern, pilot_pattern, ns=(16, 32, 64, 128), reps=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = load(pattern + ".json")
    prow = load(pilot_pattern + ".json") if pilot_pattern else None
    ng = len(rows[0]["cg"])
    perm = np.random.default_rng(123).permutation(ng)
    G1, G2 = perm[: ng // 2], perm[ng // 2:]
    runs = group(rows)
    res = {n: {k: {} for k in RULES + ["best"]} for n in ns}  # n -> rule -> {gen_key: [gains]}
    for run, gens in runs.items():
        pil = gaussian_prior(phase_effects(prow, G1, exclude_run=run), len(G1)) if prow else None
        pil_np = phase_effects(prow, G1, exclude_run=run) if prow else None
        pop = gaussian_prior(phase_effects(rows, G1), len(G1))
        tuned = {n: tune_on_pilot(prow, G1, n, run) for n in ns} if prow else None
        print("tuned", pattern, run, tuned, flush=True)
        for g, cs in gens.items():
            if len(cs) < 2:
                continue
            ph = "phase1" if g == 1 else "phase2"
            key = f"{run}|{g}"
            inc = cs[0]["inc_g"]
            for n in ns:
                for _ in range(reps):
                    pa = rng.permutation(G2)
                    A, B = pa[:n], pa[n:]
                    incA = inc[A].astype(np.int8)
                    cA = [c["cg"][A].astype(np.int8) for c in cs]
                    tB = np.array([(c["cg"][B].astype(int) - inc[B]).mean() for c in cs])
                    summ = [{"dhat": float(x.mean() - incA.mean()), "disc": float(np.mean(x != incA))} for x in cA]
                    dh = np.array([s["dhat"] for s in summ])
                    i = int(np.argmax(dh))
                    dec = {"greedy": i if dh[i] > 0 else None,
                           "mcnemar05": accept.McNemar(0.05).decide(incA, cA, summ),
                           "mcnemar20": accept.McNemar(0.20).decide(incA, cA, summ),
                           "eprocess": i if eprocess_pace(cA[i].astype(int) - incA.astype(int)) else None,
                           "confirm": accept.Confirm().decide(incA, cA, summ)}
                    if tuned is None:
                        dec["mcnemar_tuned"] = dec["thresh_tuned"] = "NA"
                    else:
                        _, pv = mcnemar_p(incA, cA, dh)
                        dec["mcnemar_tuned"] = i if pv < tuned[n][0] else None
                        dec["thresh_tuned"] = i if dh[i] > tuned[n][1] else None
                    gstat = accept.EmpiricalBayes()._gen_stats(incA, cA, summ)
                    for name, pri in [("pilot", pil), ("popprior", pop)]:
                        if pri is None or pri.get(ph) is None:
                            dec[name] = "NA"
                            continue
                        mu, s2 = pri[ph]
                        a = s2 + gstat["e_eta2"]
                        hw = s2 / a
                        m = dh.mean()
                        post = mu + hw * (dh - m) + hw * a / (a + len(dh) * gstat["e_c2"]) * (m - mu)
                        j = int(np.argmax(post))
                        dec[name] = j if (post[j] > 0 and dh[j] > 0) else None
                    if pil_np is None or not pil_np.get(ph):
                        dec["pilot_np"] = "NA"
                    else:  # nonparametric prior: pooled pilot true effects; heteroscedastic Gaussian noise
                        prior_pts = np.concatenate(pil_np[ph])
                        v = np.maximum(np.array([s["disc"] for s in summ]) - dh ** 2, 1.0 / n) / n
                        post = []
                        for k in range(len(dh)):
                            w = stats.norm.pdf((dh[k] - prior_pts) / np.sqrt(v[k]))
                            post.append(float((w * prior_pts).sum() / max(w.sum(), 1e-300)))
                        j = int(np.argmax(post))
                        dec["pilot_np"] = j if (post[j] > 0 and dh[j] > 0) else None
                    for k, d in dec.items():
                        if d == "NA":
                            continue
                        res[n][k].setdefault(key, []).append(0.0 if d is None else float(tB[d]))
                        # commit and harmful-commit tallies (round-2 R1-Q7); no random draws, results unchanged
                        COMMITS.setdefault(pattern, {}).setdefault(n, {}).setdefault(k, []).append(
                            (d is not None, d is not None and tB[d] < 0, d is not None and tB[d] < -0.018))
                    res[n]["best"].setdefault(key, []).append(max(0.0, float(tB.max())))
    return res


def boot_mean(per_setting, B=2000, seed=1):
    """per_setting: list of dicts gen_key -> mean gain. Mean over settings of mean over generations; cluster
    bootstrap over generations within each setting."""
    rng = np.random.default_rng(seed)
    arrs = [np.array(list(d.values())) for d in per_setting if d]
    point = float(np.mean([a.mean() for a in arrs]))
    bs = [np.mean([a[rng.integers(0, len(a), len(a))].mean() for a in arrs]) for _ in range(B)]
    return point, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


if __name__ == "__main__":
    allres = {}
    for pat, pil in SETTINGS.items():
        allres[pat] = evaluate(pat, pil)
        print("done", pat, flush=True)
    summary = {}
    ns = (16, 32, 64, 128)
    for n in ns:
        summary[n] = {}
        for k in RULES + ["best"]:
            per = [{g: np.mean(v) for g, v in allres[p][n][k].items()} for p in SETTINGS if allres[p][n][k]]
            summary[n][k] = boot_mean(per) + (len(per),)
        for base in ["greedy", "mcnemar05", "mcnemar_tuned", "thresh_tuned"]:
            for k in RULES:
                if k == base:
                    continue
                per = []
                for p in SETTINGS:
                    a, b = allres[p][n][k], allres[p][n][base]
                    common = sorted(set(a) & set(b))  # fixed order: reproducible bootstrap
                    if common:
                        per.append({g: np.mean(a[g]) - np.mean(b[g]) for g in common})
                summary[n][f"{k}-{base}"] = boot_mean(per) + (len(per),)
    out = {"summary": {str(n): v for n, v in summary.items()},
           "per_setting": {p: {str(n): {k: float(np.mean([np.mean(v) for v in allres[p][n][k].values()]))
                                        for k in RULES + ["best"] if allres[p][n][k]} for n in ns} for p in SETTINGS}}
    json.dump(out, open(os.path.join(HERE, "..", "results", "decision_v2.json"), "w"), indent=1)
    # commit rate and share of commits that are harmful, mean over settings (settings where the rule is defined)
    com = {}
    for n in ns:
        com[n] = {}
        for k in RULES:
            per = [np.array(COMMITS[p][n][k]) for p in SETTINGS if k in COMMITS.get(p, {}).get(n, {})]
            rate = [a[:, 0].mean() for a in per]
            harm = [a[a[:, 0], 1].mean() for a in per if a[:, 0].any()]
            harm18 = [a[a[:, 0], 2].mean() for a in per if a[:, 0].any()]
            com[n][k] = dict(commit_rate=float(np.mean(rate)), harmful_share=float(np.mean(harm)),
                             harmful_share_18=float(np.mean(harm18)), settings=len(per))
        print(f"n={n} commits: " + "  ".join(f"{k}={v['commit_rate']:.2f}/{v['harmful_share']:.2f}/{v['harmful_share_18']:.2f}"
                                             for k, v in com[n].items()))
    json.dump({str(n): v for n, v in com.items()}, open(os.path.join(HERE, "..", "results", "decision_v2_commits.json"), "w"),
              indent=1)
    for n in ns:
        print(f"n={n}: " + "  ".join(f"{k}={v[0]*100:+.2f}[{v[1]*100:+.2f},{v[2]*100:+.2f}]"
                                       for k, v in summary[n].items() if "-" not in k))
        print("   diffs: " + "  ".join(f"{k}={v[0]*100:+.2f}[{v[1]*100:+.2f},{v[2]*100:+.2f}]"
                                        for k, v in summary[n].items() if "-" in k and k.split('-')[0] in ("pilot", "pilot_np", "confirm", "mcnemar20", "popprior", "mcnemar_tuned", "thresh_tuned")))
