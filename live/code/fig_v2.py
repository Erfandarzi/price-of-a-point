"""Figure: pre-registered confirmatory (v2) experiments. Reads results/runs/V2*.json via analyze_v2.load()."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_v2 import load

FIGS = os.path.join(os.path.dirname(__file__), "..", "paper", "figs")
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})
SETS = [("V2a", "1.5B TREC", "C0", "o"), ("V2b", "1.5B Banking77", "C1", "s"), ("V2c", "7B TREC", "C2", "^"),
        ("V2d", "1.5B GSM8K", "C3", "D")]
STRONG = [("V2s_trec", "TREC", "C0", "o"), ("V2s_banking77", "Banking77", "C1", "s"), ("V2s_gsm8k", "GSM8K", "C3", "D")]
NS = [16, 64, 256]


def mse(x):
    x = np.asarray(x, float)
    return (x.mean(), x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else ((x.mean(), 0.0) if len(x) else (np.nan, 0))


def curve(ax, df, key, col, mk, lab, what="gain", dx=0.0):
    g = df[(df.setting == key) & (df.rule == "greedy")]
    m = [mse(g[g.n == n][what]) for n in NS]
    ax.errorbar(np.log2(NS) + dx, [a for a, _ in m], yerr=[b for _, b in m], fmt=mk + "-", ms=3, lw=0.9,
                color=col, label=lab, elinewidth=0.6, capsize=1.5)


def main():
    df = load()
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.95))
    for i, (key, lab, col, mk) in enumerate(SETS):
        curve(axs[0], df, key, col, mk, lab, "gain", dx=(i - 1.5) * 0.06)
        curve(axs[1], df, key, col, mk, lab, "gap", dx=(i - 1.5) * 0.06)
    for ax, t, yl in [(axs[0], "(a) greedy: held-out gain", "points over seed"),
                      (axs[1], "(b) greedy: proxy $-$ held-out", "points")]:
        ax.axhline(0, color="k", lw=0.5, ls=":")
        ax.set_xticks(np.log2(NS)); ax.set_xticklabels(NS); ax.set_xlabel("selection-set size $n$")
        ax.set_title(t); ax.set_ylabel(yl)
    axs[1].legend(*axs[0].get_legend_handles_labels(), frameon=False, loc="upper right", handletextpad=0.3, borderaxespad=0.1)
    # (c) rules minus greedy at n=16 and 64, per setting (paired by seed)
    rules = [("mcnemar", "McNemar .05", "C7"), ("confirm", "select-confirm", "C5"), ("pilot", "pilot Bayes gate", "C4")]
    xs = []
    for j, n in enumerate([16, 64]):
        for i, (key, lab, col, mk) in enumerate(SETS):
            base = df[(df.setting == key) & (df.rule == "greedy") & (df.n == n)].set_index("seed").gain
            for r, (rule, rl, rc) in enumerate(rules):
                x = df[(df.setting == key) & (df.rule == rule) & (df.n == n)].set_index("seed").gain
                idx = x.index.intersection(base.index)
                if len(idx) == 0:
                    continue
                m, se = mse((x[idx] - base[idx]).values)
                pos = j * 5 + i + (r - 1) * 0.25
                axs[2].errorbar(pos, m, yerr=se, fmt=mk, ms=2.8, color=rc, elinewidth=0.6, capsize=0,
                                label=rl if (i == 0 and j == 0) else None)
        xs.append(j * 5 + 1.5)
    axs[2].axhline(0, color="k", lw=0.5, ls=":")
    axs[2].axvline(4, color="0.8", lw=0.5)
    axs[2].set_xticks(xs); axs[2].set_xticklabels(["$n=16$", "$n=64$"])
    axs[2].set_ylabel("points"); axs[2].set_title("(c) rule $-$ greedy")
    axs[2].legend(frameon=False, loc="lower right", handletextpad=0.2, borderaxespad=0.1, fontsize=5.3)
    for i, (key, lab, col, mk) in enumerate(STRONG):
        curve(axs[3], df, key, col, mk, lab + ", 14B", "gain", dx=(i - 1) * 0.06)
    try:  # exploratory Qwen3.8-27B proposer (V3s), dashed
        from analyze_strong import load as load_strong
        ds = load_strong()
        ds = ds[ds.proposer == "Qwen3.8-27B"]
        for i, (key, lab, col, mk) in enumerate(STRONG):
            g = ds[ds.task == key.split("_")[1]]
            if len(g):
                m = [mse(g[g.n == n].gain) for n in NS]
                axs[3].errorbar(np.log2(NS) + (i - 1) * 0.06 + 0.03, [a for a, _ in m], yerr=[b for _, b in m],
                                fmt=mk + "--", ms=3, lw=0.9, color=col, mfc="white", label=lab + ", Qwen3.8",
                                elinewidth=0.6, capsize=1.5)
    except Exception as e:  # noqa: BLE001
        print("no 32B runs:", e)
    axs[3].axhline(0, color="k", lw=0.5, ls=":")
    axs[3].set_xticks(np.log2(NS)); axs[3].set_xticklabels(NS); axs[3].set_xlabel("selection-set size $n$")
    axs[3].set_title("(d) stronger proposers"); axs[3].set_ylabel("held-out gain (points)")
    axs[3].legend(frameon=False, loc="center right", handletextpad=0.3, borderaxespad=0.1, fontsize=4.8, ncol=1)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(os.path.join(FIGS, "v2.pdf")); fig.savefig(os.path.join(FIGS, "v2.png"), dpi=160)
    print(df.groupby(["setting", "rule", "n"]).size().to_string())


if __name__ == "__main__":
    main()
