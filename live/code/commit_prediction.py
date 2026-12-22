"""How much do accepted commits in native loops overstate their gain, compared with the fresh-set model?

Proposition 1 describes the best-measured candidate of a generation on a fresh selection set, before any acceptance
filter. A greedy commit is that candidate conditioned on a positive measured gain. This script computes that
acceptance-conditioned reference value for every commit of the confirmatory greedy runs (V2a-d; native loops with
n = 16, 64, 256; eight seeds) and compares it with the observed overstatement. It is a post hoc, descriptive analysis.
  * prior (mu, s^2): the phase-indexed pilot priors frozen before the confirmatory launch (results/pilot_priors.json;
    generation 1 vs later), fitted to held-out effects of separate, oracle-instrumented exploratory runs;
  * noise: e_eta^2 = v_cc/n and e_c^2 = (v - v_cc)/n from the item vectors of that generation's candidates on the
    loop's own selection set (what the loop observes);
  * reference: Monte Carlo of the Gaussian model of Assumption 1 with the generation's K, conditioned on the greedy
    acceptance event max_k Delta_hat_k > 0 (unconditional value also reported);
  * observed: the commit's measured gain on the selection set minus its estimated held-out effect (change in the
    incumbent's accuracy on the 600 held-out items).
Commits fall into three groups. Generation-1 commits are the only ones the fresh-set model describes: the incumbent is
the seed and no earlier decision has been made on the selection set. Delayed first commits also have the seed as
incumbent, but follow one or more rejections on the same items, which condition the selection-set errors; they get the
later-generation prior although their incumbent is still the seed. Later commits are made against an incumbent that
was itself selected on the selection set. For the last two groups the model value is a fresh-set reference, not a
prediction. Intervals: 95% bootstrap over runs, conditional on the pilot prior and the fixed gold items.
Writes results/commit_prediction.json, paper/tab_commits.tex and paper/tab_commits_setting.tex.
"""
import glob
import json
import os


import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
RUNS = os.path.join(RES, "runs")
SETTINGS = {"V2a": ("qwen2.5-1.5b/trec", "1.5B TREC"), "V2b": ("qwen2.5-1.5b/banking77", "1.5B Banking77"),
            "V2c": ("qwen2.5-7b/trec", "7B TREC"), "V2d": ("qwen2.5-1.5b/gsm8k", "1.5B GSM8K")}
rng = np.random.default_rng(0)


def bits(s):
    return np.frombuffer(s.encode(), np.uint8).astype(np.int16) - 48


def predict(mu, s2, ec2, ee2, K, sims=40000):
    D = mu + np.sqrt(s2) * rng.standard_normal((sims, K))
    M = D + np.sqrt(ec2) * rng.standard_normal((sims, 1)) + np.sqrt(ee2) * rng.standard_normal((sims, K))
    k = M.argmax(1)
    over = M[np.arange(sims), k] - D[np.arange(sims), k]
    acc = M[np.arange(sims), k] > 0
    return float(over[acc].mean()) if acc.any() else float("nan"), float(over.mean())


def commits():
    pri = json.load(open(os.path.join(RES, "pilot_priors.json")))
    rows = []
    for pre, (key, lab) in SETTINGS.items():
        P = pri[key]
        for p in sorted(glob.glob(os.path.join(RUNS, f"{pre}_*_greedy_n*_s*.json"))):
            d = json.load(open(p))
            if "final_artifact" not in d:
                continue
            n = d["args"]["n"]
            run = os.path.basename(p)[:-5]
            first = True
            for g in d["gens"]:
                if not g["accepted"]:
                    continue
                cands = [c for c in g["cands"] if c.get("dbits")]
                acc = [c for c in cands if c["h"] == g["accepted_h"]]
                if not acc or len(cands) < 1:
                    continue
                inc_d, inc_g = bits(g["inc_dbits"]), bits(g["inc_gbits"])
                X = np.stack([bits(c["dbits"]) - inc_d for c in cands]).astype(float)
                v = float(np.mean([(x != 0).mean() - x.mean() ** 2 for x in X]))
                pairs = [((X[a] - X[b]) != 0).mean() / 2 - (X[a] - X[b]).mean() ** 2 / 2
                         for a in range(len(X)) for b in range(a + 1, len(X))]
                vcc = float(np.mean(pairs)) if pairs else v / 2
                mu, s2 = P["phase1"] if g["gen"] == 1 else P["phase2"]
                pc, pu = predict(mu, s2, max(v - vcc, 0.0) / n, vcc / n, len(cands))
                meas = float((bits(acc[0]["dbits"]) - inc_d).mean())
                held = float(g["gold"] - inc_g.mean())
                group = ("gen1" if g["gen"] == 1 else "delayed") if first else "later"
                rows.append(dict(setting=lab, run=run, n=n, gen=g["gen"], first=first, group=group, K=len(cands),
                                 obs=(meas - held) * 100, pred=pc * 100, pred_uncond=pu * 100, measured=meas * 100,
                                 heldout=held * 100))
                first = False
    return rows


def boot(rows, B=4000, seed=1):
    r = np.random.default_rng(seed)
    runs = sorted({x["run"] for x in rows})
    by = {u: [x for x in rows if x["run"] == u] for u in runs}
    diffs = []
    for _ in range(B):
        s = [x for u in r.choice(runs, len(runs)) for x in by[u]]
        diffs.append(np.mean([x["obs"] - x["pred"] for x in s]))
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


GROUPS = (("gen1", "generation 1"), ("delayed", "delayed first"), ("later", "later"))


def summarize(r, with_ci=True):
    o = dict(commits=len(r), runs=len({x["run"] for x in r}), obs=float(np.mean([x["obs"] for x in r])),
             pred=float(np.mean([x["pred"] for x in r])), pred_uncond=float(np.mean([x["pred_uncond"] for x in r])))
    if with_ci:
        o["ci_obs_minus_pred"] = boot(r)
    return o


def write_table(path, lines):
    open(os.path.join(HERE, "..", "paper", path), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def main():
    rows = commits()
    out = {}
    for n in (16, 64, 256):
        for g, _ in GROUPS:
            r = [x for x in rows if x["n"] == n and x["group"] == g]
            if r:
                o = out[f"{n}|{g}"] = summarize(r)
                print(f"n={n:3d} {g:8s} commits={o['commits']:3d} obs {o['obs']:5.1f} pred(accepted) {o['pred']:5.1f} "
                      f"pred(unconditional) {o['pred_uncond']:5.1f} obs-pred CI {np.round(o['ci_obs_minus_pred'], 1)}")
    for lab in [v[1] for v in SETTINGS.values()]:
        for n in (16, 64, 256):
            for g, _ in GROUPS:
                r = [x for x in rows if x["setting"] == lab and x["n"] == n and x["group"] == g]
                out[f"{lab}|{n}|{g}"] = summarize(r, with_ci=False) if r else dict(commits=0)
    json.dump(dict(summary=out, rows=rows), open(os.path.join(RES, "commit_prediction.json"), "w"), indent=1)

    L = [r"\begin{tabular}{llcccccc}", r"\toprule",
         r"$n$ & commits & number & runs & observed & model, accepted & model, unconditional & "
         r"obs.\ $-$ model (95\% CI) \\", r"\midrule"]
    for n in (16, 64, 256):
        for i, (g, name) in enumerate(GROUPS):
            o = out.get(f"{n}|{g}")
            if o:
                lo, hi = o["ci_obs_minus_pred"]
                L.append(f"{n if i == 0 else ''} & {name} & {o['commits']} & {o['runs']} & {o['obs']:.1f} & "
                         f"{o['pred']:.1f} & {o['pred_uncond']:.1f} & {o['obs'] - o['pred']:+.1f} "
                         f"[{lo:+.1f}, {hi:+.1f}] " + r"\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    write_table("tab_commits.tex", L)

    L = [r"\begin{tabular}{llccc}", r"\toprule",
         r"Setting & $n$ & generation 1 & delayed first & later \\", r"\midrule"]
    for lab in [v[1] for v in SETTINGS.values()]:
        for i, n in enumerate((16, 64, 256)):
            cells = []
            for g, _ in GROUPS:
                o = out[f"{lab}|{n}|{g}"]
                cells.append(f"{o['obs']:.1f} / {o['pred']:.1f} ({o['commits']})" if o["commits"] else "--")
            L.append(f"{lab if i == 0 else ''} & {n} & " + " & ".join(cells) + r" \\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    write_table("tab_commits_setting.tex", L)


if __name__ == "__main__":
    main()
