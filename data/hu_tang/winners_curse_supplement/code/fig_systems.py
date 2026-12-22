"""Figure 3: reported versus held-out gain of the returned program or final incumbent, for every system and both
selection-set sizes, per task (dumbbells: open marker = reported gain on the selection/validation set, filled marker =
held-out gain; the segment is the overstatement), plus (c) GEPA's TREC candidates at 1000 calls.
Reads the analysis outputs; systems without results are skipped. Writes paper/figs/systems.pdf and results/systems.json.
"""
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
RUNS = os.path.join(RES, "runs")


def bm(s):
    return (np.frombuffer(s.encode(), np.uint8) - 48).mean()


def jl(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def ms(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0


def loop_from_seed():
    out = {}
    for p in glob.glob(os.path.join(RUNS, "V3q_*_greedy_n*_s*.json")):
        m = re.match(r"V3q_(\w+?)_greedy_n(\d+)_s", os.path.basename(p))
        if int(m.group(2)) not in (16, 256):
            continue
        d = json.load(open(p))
        last = d["gens"][-1]
        out.setdefault((m.group(1), int(m.group(2))), []).append(
            ((last["proxy"] - bm(d["seed_dbits"])) * 100, (last["gold"] - bm(d["seed_gbits"])) * 100))
    return {k: ms([a for a, _ in v]) + ms([b for _, b in v]) for k, v in out.items()}


def pick(S, key):  # (reported mean, se, held-out mean, se) from a summary entry of (mean, se, ...) tuples
    a = S[key]
    return (a["reported_gain"][0], a["reported_gain"][1], a["gain"][0], a["gain"][1])


def collect():
    sysd = {}
    sysd["loop, one-line seed"] = loop_from_seed()
    ss = jl("strong_start.json")
    if ss and ss.get("loop_pooled", {}).get("summary"):
        L = ss["loop_pooled"]["summary"]  # all eight seeds, as in the text
        sysd["loop, strong start"] = {(t, n): pick(L, f"{t}|{n}") for t in ("trec", "banking77") for n in (16, 256)
                                      if f"{t}|{n}" in L}
    g = jl("gepa_analysis.json")
    if g:
        S = g["GB1000"]["summary"]
        sysd["GEPA, one-line seed, 1000 calls"] = {(t, n): pick(S, f"{t}|{n}") for t in ("trec", "banking77")
                                                   for n in (16, 256)}
    r = jl("rgepa_analysis.json")
    if r:
        sysd["GEPA, one-line seed, 2250 calls"] = {(t, n): pick(r[t], str(n)) for t in ("trec", "banking77")
                                                   if t in r for n in (16, 256) if str(n) in r[t]}
    if ss and ss["gepa"]:
        d = {}
        plan = jl("recon_plan.json") or {}
        for t in ("trec", "banking77"):
            B = plan.get(f"S_{t}", {}).get("bstar")
            if B and f"SB{B}" in ss["gepa"]:
                S = ss["gepa"][f"SB{B}"]["summary"]
                d.update({(t, n): pick(S, f"{t}|{n}") for n in (16, 256) if f"{t}|{n}" in S})
        sysd["GEPA, strong start"] = d
    m = jl("mipro_analysis.json")
    if m:
        S = m["summary"]
        sysd["MIPROv2"] = {(t, n): pick(S, f"{t}|{n}") for t in ("trec", "banking77") for n in (16, 256)
                           if f"{t}|{n}" in S}
    return sysd


def main():
    sysd = collect()
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.3, "legend.fontsize": 6})
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1.0]))
    names = list(sysd)
    for ax, (t, tl) in zip(axs[:2], [("trec", "TREC"), ("banking77", "Banking77")]):
        yt, yl = [], []
        y = 0
        for name in names:
            d = sysd[name]
            if not any((t, n) in d for n in (16, 256)):
                continue
            for n, col in [(16, "C3"), (256, "C0")]:
                if (t, n) not in d:
                    continue
                rep, rse, held, hse = d[(t, n)]
                ax.plot([held, rep], [y, y], color=col, lw=1.2, solid_capstyle="butt")
                ax.errorbar(held, y, xerr=hse, fmt="o", color=col, ms=3.4, elinewidth=0.7, capsize=1.5)
                ax.errorbar(rep, y + 0.28, xerr=rse, fmt="none", ecolor=col, elinewidth=0.5, capsize=1.2, alpha=0.7)
                ax.plot(rep, y, "o", color=col, mfc="white", ms=3.4)
                y -= 1
            lab = name
            yt.append(y + 1.5); yl.append(lab)
            y -= 0.6
        ax.axvline(0, color="k", lw=0.5, ls=":")
        ax.set_yticks(yt)
        ax.set_yticklabels(yl if t == "trec" else [""] * len(yl))
        ax.set_title(f"({'a' if t == 'trec' else 'b'}) {tl}")
        ax.set_xlabel("gain over the start (points)")
        ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([0], [0], color="0.3", marker="o", mfc="white", lw=0, ms=3.4),
                   Line2D([0], [0], color="0.3", marker="o", lw=0, ms=3.4),
                   Line2D([0], [0], color="C3", lw=1.2), Line2D([0], [0], color="C0", lw=1.2)],
               ["reported gain", "held-out gain", "$n$ = 16", "$n$ = 256"], frameon=False, loc="upper center",
               ncol=4, handletextpad=0.3, borderaxespad=0.1, bbox_to_anchor=(0.36, 1.0))
    for n, col in [(16, "C3"), (256, "C0")]:
        vs, gs = [], []
        for p in glob.glob(os.path.join(RUNS, f"GB1000_trec_n{n}_s*.json")):
            for c in json.load(open(p))["candidates"]:
                if c.get("gold_acc") is not None:
                    vs.append(c["val_score"] * 100); gs.append(c["gold_acc"] * 100)
        axs[2].scatter(vs, gs, s=5, alpha=0.6, color=col, lw=0, label=f"$n_{{\\mathrm{{val}}}}$={n}")
    axs[2].plot([20, 100], [20, 100], "k:", lw=0.7)
    axs[2].set_xlabel("validation accuracy (%)"); axs[2].set_ylabel("held-out accuracy (%)")
    axs[2].set_title("(c) GEPA, TREC candidates"); axs[2].legend(frameon=False, loc="lower right")
    fig.tight_layout(w_pad=0.4, rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(HERE, "..", "paper", "figs", "systems.pdf"))
    fig.savefig(os.path.join(HERE, "..", "paper", "figs", "systems.png"), dpi=170)
    json.dump({name: {f"{k[0]}|{k[1]}": v for k, v in d.items() if k[1] != "B"} for name, d in sysd.items()},
              open(os.path.join(RES, "systems.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
