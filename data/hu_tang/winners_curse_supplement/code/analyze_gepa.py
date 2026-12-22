"""Analysis of the GEPA case study (initial plan at 17:57; timing/deviations in manuscript Appendix B).

For each task and validation-set size n_val (seeds 1-5, budget 4000 metric calls):
  inflation  = GEPA's validation score of its selected program - that program's gold accuracy
  gain       = gold(selected) - gold(seed program)
  regret     = max over candidates of gold accuracy - gold(selected)
  rho        = Spearman correlation of validation and gold scores across a run's candidates
Seed-paired differences n_val=256 minus n_val=16 with t-tests (exploratory). Writes results/gepa_analysis.json,
paper/tab_gepa.tex and paper/figs/gepa.pdf.
"""
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "runs")
TASKS = [("trec", "TREC"), ("banking77", "Banking77"), ("gsm8k", "GSM8K")]
NS = [16, 64, 256]


def load(prefix="GB1000"):
    rows = []
    for p in glob.glob(os.path.join(RUNS, prefix + "_*.json")):
        m = re.match(prefix + r"_(\w+?)_n(\d+)_s(\d+)\.json", os.path.basename(p))
        d = json.load(open(p))
        if "final_artifact" not in d:
            continue
        c = d["candidates"]
        sel = c[d["best_idx"]]
        ev = [x for x in c if x.get("gold_acc") is not None]  # gold-scored subset (seed, selected, top-12, random-12)
        vals = np.array([x["val_score"] for x in ev])
        golds = np.array([x["gold_acc"] for x in ev])
        rho = stats.spearmanr(vals, golds).correlation if len(c) > 2 and vals.std() > 0 and golds.std() > 0 else np.nan
        rows.append(dict(task=m.group(1), n=int(m.group(2)), seed=int(m.group(3)), n_cands=len(c),
                         inflation=(sel["val_score"] - sel["gold_acc"]) * 100,
                         gain=(sel["gold_acc"] - c[0]["gold_acc"]) * 100,
                         reported_gain=(sel["val_score"] - c[0]["val_score"]) * 100,
                         regret=(golds.max() - sel["gold_acc"]) * 100, rho=rho, seed_gold=c[0]["gold_acc"] * 100,
                         sel_is_seed=int(d["best_idx"] == 0), calls=d.get("total_metric_calls", d.get("budget")),
                         full_evals=d.get("num_full_val_evals", float("nan"))))
    return rows


def summarize(rows):
    out = {}
    for t, _ in TASKS:
        for n in NS:
            r = [x for x in rows if x["task"] == t and x["n"] == n]
            if not r:
                continue
            agg = {}
            for k in ["inflation", "gain", "reported_gain", "regret", "rho", "n_cands", "sel_is_seed", "seed_gold", "full_evals"]:
                v = np.array([x[k] for x in r], float)
                v = v[~np.isnan(v)]
                agg[k] = (float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0)
            agg["runs"] = len(r)
            out[f"{t}|{n}"] = agg
        a = {x["seed"]: x for x in rows if x["task"] == t and x["n"] == 256}
        b = {x["seed"]: x for x in rows if x["task"] == t and x["n"] == 16}
        common = sorted(set(a) & set(b))
        for k in ["inflation", "gain", "reported_gain", "regret"]:
            if len(common) >= 2:
                dd = np.array([a[s][k] - b[s][k] for s in common])
                out[f"{t}|diff256-16|{k}"] = dict(diff=float(dd.mean()), se=float(dd.std(ddof=1) / np.sqrt(len(dd))),
                                                  p=float(stats.ttest_1samp(dd, 0).pvalue), pairs=len(common))
    return out


def table(s, suffix=""):
    L = [r"\begin{tabular}{llccccc}", r"\toprule",
         r"Task & $n_{\mathrm{val}}$ & runs & inflation & reported gain & held-out gain & regret \\",
         r"\midrule"]
    for t, tl in TASKS:
        first = True
        for n in NS:
            k = f"{t}|{n}"
            if k not in s:
                continue
            a = s[k]
            f = lambda q: f"{a[q][0]:+.1f}$\\pm${a[q][1]:.1f}"
            L.append(f"{tl if first else ''} & {n} & {a['runs']} & {f('inflation')} & {f('reported_gain')} & {f('gain')} & {f('regret')} \\\\")
            first = False
        if not first:
            L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    open(os.path.join(HERE, "..", "paper", f"tab_gepa{suffix}.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def figure(rows, suffix="", prefix="GB1000"):
    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.0))
    cols = {"trec": "C0", "banking77": "C1", "gsm8k": "C3"}
    mks = {"trec": "o", "banking77": "s", "gsm8k": "D"}

    def ms(t, n, k):
        v = [x[k] for x in rows if x["task"] == t and x["n"] == n]
        return (np.mean(v), np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else (np.nan, 0)

    for i, (t, tl) in enumerate(TASKS):
        dx = (i - 1) * 0.07
        for k, ls, fill in [("reported_gain", "--", "white"), ("gain", "-", cols[t])]:
            m = [ms(t, n, k) for n in NS]
            axs[0].errorbar(np.log2(NS) + dx, [a for a, _ in m], yerr=[b for _, b in m], fmt=mks[t] + ls, ms=3,
                            lw=0.9, color=cols[t], mfc=fill, elinewidth=0.6, capsize=1.5,
                            label=f"{tl}, {'reported' if k == 'reported_gain' else 'held-out'}")
        m = [ms(t, n, "inflation") for n in NS]
        axs[1].errorbar(np.log2(NS) + dx, [a for a, _ in m], yerr=[b for _, b in m], fmt=mks[t] + "-", ms=3, lw=0.9,
                        color=cols[t], elinewidth=0.6, capsize=1.5, label=tl)
    for ax, title, yl in [(axs[0], "(a) gain of the returned program", "points over seed program"),
                          (axs[1], "(b) validation $-$ held-out, returned", "points")]:
        ax.axhline(0, color="k", lw=0.5, ls=":")
        ax.set_xticks(np.log2(NS)); ax.set_xticklabels(NS)
        ax.set_xlabel("validation-set size $n_{\mathrm{val}}$"); ax.set_title(title); ax.set_ylabel(yl)
    from matplotlib.lines import Line2D
    axs[0].legend([Line2D([0], [0], color="0.4", ls="--", marker="o", mfc="white", ms=3, lw=0.9),
                   Line2D([0], [0], color="0.4", ls="-", marker="o", ms=3, lw=0.9)],
                  ["reported by GEPA (validation)", "held-out"], frameon=False, loc="upper right", fontsize=5.5,
                  handletextpad=0.3, borderaxespad=0.1)
    axs[1].legend(frameon=False, loc="upper right", handletextpad=0.3, borderaxespad=0.1)
    for n, col in [(16, "C3"), (256, "C0")]:
        vs, gs = [], []
        for p in glob.glob(os.path.join(RUNS, f"{prefix}_trec_n{n}_s*.json")):
            for c in json.load(open(p))["candidates"]:
                if c.get("gold_acc") is not None:
                    vs.append(c["val_score"] * 100); gs.append(c["gold_acc"] * 100)
        axs[2].scatter(vs, gs, s=5, alpha=0.6, color=col, lw=0, label=f"$n_{{\mathrm{{val}}}}$={n}")
    axs[2].plot([20, 100], [20, 100], "k:", lw=0.7)
    axs[2].set_xlabel("validation accuracy (%)"); axs[2].set_ylabel("held-out accuracy (%)")
    axs[2].set_title("(c) TREC candidates"); axs[2].legend(frameon=False, loc="lower right")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(os.path.join(HERE, "..", "paper", "figs", f"gepa{suffix}.pdf"))
    fig.savefig(os.path.join(HERE, "..", "paper", "figs", f"gepa{suffix}.png"), dpi=160)


def main():
    out = {}
    for prefix, suffix in [("GB1000", ""), ("G", "_full")]:  # primary: common budget 1000; secondary: full 4000
        rows = load(prefix)
        if prefix == "G":  # full-budget secondary analysis: TREC and Banking77 only (GSM8K runs stopped early)
            rows = [r for r in rows if r["task"] != "gsm8k"]
        if not rows:
            continue
        s = summarize(rows)
        out[prefix] = dict(rows=rows, summary=s)
        table(s, suffix)
        figure(rows, suffix, prefix)
        print("==", prefix)
        for k, v in s.items():
            print(k, {q: (round(x[0], 2), round(x[1], 2)) if isinstance(x, tuple) else x for q, x in v.items()})
    json.dump(out, open(os.path.join(HERE, "..", "results", "gepa_analysis.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
