"""Main results figure: held-out (solid) vs selection-set score (dashed) of greedy self-improvement for
several selection-set sizes n, one panel per (model, task); plus final held-out vs n."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_runs import FIGS, load_runs, run_summary

plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})

PANELS = [("R1_trec_greedy_*", "trec", "1.5B, TREC"), ("R2_trec_greedy_*", "trec", "7B, TREC"),
          ("R3_gsm8k_greedy_*", "gsm8k", "1.5B, GSM8K"), ("R1_banking77_greedy_*", "banking77", "1.5B, Banking77")]
EXTRA = [("R2_banking77_greedy_*", "7B, Banking77")]
NS = [16, 64, 256]
COLS = {16: "#d62728", 32: "#ff7f0e", 64: "#2ca02c", 128: "#17becf", 256: "#1f77b4"}


def main():
    fig, axs = plt.subplots(1, len(PANELS) + 1, figsize=(7.6, 1.9),
                            gridspec_kw={"width_ratios": [1] * len(PANELS) + [1.1]})
    summ = []
    for ax, (pat, task, title) in zip(axs, PANELS):
        df = load_runs(pat + ".json")
        if df.empty:
            ax.set_title(title + " (pending)")
            continue
        df = df[df.complete & (df.rule == "greedy") & (df.K0 == 4)]
        for n in NS:
            d = df[df.n0 == n]
            if d.empty:
                continue
            gold = d.pivot_table(index="gen", columns="run", values="gold")
            prox = d.pivot_table(index="gen", columns="run", values="proxy")
            ax.plot(gold.index, gold.mean(axis=1) * 100, color=COLS[n], lw=1.2, label=f"$n$={n}")
            ax.plot(prox.index, prox.mean(axis=1) * 100, color=COLS[n], lw=0.9, ls="--")
        ax.set_title(f"({'abcd'[len(summ)]}) {title}")
        ax.set_xlabel("generation")
        if ax is axs[0]:
            ax.set_ylabel("accuracy (%)")
            ax.legend(frameon=False, loc="lower right")
        s = run_summary(df)
        s["panel"] = title
        summ.append(s)
    for pat, title in EXTRA:
        df = load_runs(pat + ".json")
        df = df[df.complete & (df.rule == "greedy") & (df.K0 == 4)]
        if not df.empty:
            s = run_summary(df); s["panel"] = title; summ.append(s)
    ax = axs[-1]
    for s, mk in zip(summ, ["o", "^", "D", "s", "v"]):
        s = s.assign(paired_gain=s.gold_final - s.gold0)
        agg = s.groupby("n").agg(m=("gold_final", "mean"), se=("paired_gain", "sem"), g0=("gold0", "mean"))
        ax.errorbar(agg.index, (agg.m - agg.g0) * 100, yerr=agg.se.fillna(0) * 100, marker=mk, ms=3, lw=1,
                    capsize=1.5, label=s.panel.iloc[0])
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("selection-set size $n$")
    ax.set_ylabel("final held-out gain (pts)")
    ax.set_title("(e) final held-out gain")
    ax.legend(frameon=False, fontsize=5.5, loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.5)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(os.path.join(FIGS, "main.pdf"))
    fig.savefig(os.path.join(FIGS, "main.png"), dpi=160)
    print("saved")


if __name__ == "__main__":
    main()
