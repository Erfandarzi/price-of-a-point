"""Figure 2: the winner's curse is predictable across models, tasks and inference stacks."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_e1 import fresh_split_analysis, load, nonparam_prediction, ratio_ci

FIGS = os.path.join(os.path.dirname(__file__), "..", "paper", "figs")
RES = os.path.join(os.path.dirname(__file__), "..", "results")
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})

SETTINGS = [("R1_trec_oracle_*", "1.5B TREC", "C0", "o"), ("R1_banking77_oracle_*", "1.5B Banking77", "C1", "s"),
            ("R2_trec_oracle_*", "7B TREC", "C2", "^"), ("R2_banking77_oracle_*", "7B Banking77", "C4", "v"),
            ("R3_gsm8k_oracle_*", "1.5B GSM8K", "C3", "D"), ("E1_trec_oracle_*", "1.5B TREC (llama.cpp)", "C5", "P"),
            ("E1_banking77_oracle_*", "1.5B Banking77 (llama.cpp)", "C7", "X"),
            ("V3q_trec_oracle_*", "Qwen3.5-4B TREC", "C8", "*"), ("V3q_banking77_oracle_*", "Qwen3.5-4B Banking77", "C9", "h")]


def plot_ratio_intervals(ax, predicted, observed, intervals, color, marker, label=None):
    """Draw literal CI endpoints, even if a percentile interval excludes its point estimate."""
    bounds = np.asarray(intervals)
    ax.vlines(predicted, bounds[:, 0], bounds[:, 1], color=color, linewidth=0.5)
    ax.plot(predicted, observed, linestyle="none", marker=marker, ms=3, color=color, label=label)


def main():
    data = {}
    for pat, lab, col, mk in SETTINGS:
        rows = load(pat + ".json")
        if not rows:
            continue
        res = fresh_split_analysis(rows, reps=200)
        npred = nonparam_prediction(rows)
        cis = [ratio_ci(np.asarray(r["per_gen_excess"])) for r in res]
        data[lab] = dict(n=[r["n"] for r in res], obs=[r["ratio"] for r in res], gauss=[r["h2_pred"] for r in res],
                         nonpar=[npred[r["n"]] for r in res], cands=len(rows),
                         ci=[[c[1], c[2]] for c in cis])
    json.dump(data, open(os.path.join(RES, "breeder_all.json"), "w"), indent=1)
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.45))
    for pat, lab, col, mk in SETTINGS:
        if lab not in data:
            continue
        d = data[lab]
        plot_ratio_intervals(axs[0], d["nonpar"], d["obs"], d["ci"], col, mk, label=lab)
        plot_ratio_intervals(axs[1], d["gauss"], d["obs"], d["ci"], col, mk)
    for ax, t in zip(axs[:2], ["(a) empirical effect distribution", "(b) Gaussian: $h_w^2=s^2/(s^2+v_{cc}/n)$"]):
        ax.plot([0, 1], [0, 1], "k:", lw=0.7)
        ax.set_xlim(-0.02, 1); ax.set_ylim(-0.02, 1)
        ax.set_xlabel("implied by noise model")
        ax.set_title(t)
    axs[0].set_ylabel("observed true / measured\nselection differential")
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=5, fontsize=5.6,
               handletextpad=0.2, columnspacing=0.9, bbox_to_anchor=(0.5, -0.01))
    mae_np = np.mean([abs(o - p) for d in data.values() for o, p in zip(d["obs"], d["nonpar"])])
    mae_g = np.mean([abs(o - p) for d in data.values() for o, p in zip(d["obs"], d["gauss"])])
    axs[0].text(0.97, 0.03, f"MAE {mae_np:.3f}", ha="right", va="bottom", transform=axs[0].transAxes)
    axs[1].text(0.97, 0.03, f"MAE {mae_g:.3f}", ha="right", va="bottom", transform=axs[1].transAxes)
    rows = load("R1_trec_oracle_*.json")
    rng = np.random.default_rng(1)
    C = np.stack([r["cg"].astype(np.int16) - r["inc_g"] for r in rows])
    for n, col in [(16, "C3"), (128, "C0")]:
        perm = rng.permutation(C.shape[1])
        A, B = perm[:n], perm[n:]
        axs[2].scatter(C[:, A].mean(1) * 100, C[:, B].mean(1) * 100, s=5, alpha=0.6, color=col, lw=0,
                       label=f"measured on $n$={n}")
    axs[2].plot([-45, 30], [-45, 30], "k:", lw=0.7)
    axs[2].set_xlabel("measured improvement (pts)")
    axs[2].set_ylabel("true improvement (pts)")
    axs[2].set_title("(c) 1.5B TREC candidates")
    axs[2].legend(frameon=False, loc="upper left")
    fig.tight_layout(rect=[0, 0.09, 1, 1])
    fig.savefig(os.path.join(FIGS, "breeder.pdf")); fig.savefig(os.path.join(FIGS, "breeder.png"), dpi=160)
    print("MAE nonparam", round(mae_np, 3), "gauss", round(mae_g, 3))
    for k, d in data.items():
        print(k, d["cands"], "MAE np", round(np.mean(np.abs(np.array(d["obs"]) - d["nonpar"])), 3),
              "gauss", round(np.mean(np.abs(np.array(d["obs"]) - d["gauss"])), 3))


if __name__ == "__main__":
    main()
