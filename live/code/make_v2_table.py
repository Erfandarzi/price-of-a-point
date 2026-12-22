"""LaTeX tables for the confirmatory (v2) runs, from results/runs/V2*.json via analyze_v2.load().
Writes paper/tab_v2_arms.tex (all arms) and paper/tab_v2_tests.tex (pre-registered tests, from v2_analysis.json)."""
import json
import os

import numpy as np

from analyze_v2 import SETTINGS, load

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, "..", "paper")
RULES = [("greedy", "Greedy"), ("mcnemar", "McNemar"), ("confirm", "Select-confirm"), ("pilot", "Pilot gate")]
TO = r"$\to$"


def fmt(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return "--"
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return f"{x.mean():+.1f}$\\pm${se:.1f}"


def arms():
    df = load()
    keys = [k for k in SETTINGS if k in set(df.setting)]
    lines = [r"\begin{tabular}{llcccccc}", r"\toprule",
             r"Setting & Rule ($n$) & runs & held-out gain & proxy$-$held-out & harmful / commits & "
             r"$\le-1.8$ pts & $<K$ cand. \\", r"\midrule"]
    for k in keys:
        first = True
        for rule, rl in RULES:
            for n in (16, 64, 256):
                g = df[(df.setting == k) & (df.rule == rule) & (df.n == n)]
                if len(g) == 0:
                    continue
                lines.append((SETTINGS[k].replace("→", TO) if first else "") +
                             f" & {rl} ({n}) & {len(g)} & {fmt(g.gain)} & {fmt(g.gap)} & "
                             f"{int(g.harmful.sum())} / {int(g.commits.sum())} & {int(g.harmful18.sum())} & "
                             f"{100 * g.short.mean():.0f}\\% \\\\")
                first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    open(os.path.join(PAPER, "tab_v2_arms.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def p(x):
    return "--" if x is None else (f"{x:.3f}" if x >= 0.001 else r"$<$0.001")


def tests():
    """Compact single-column table of the pre-registered tests: one header line per hypothesis, then settings."""
    rep = json.load(open(os.path.join(HERE, "..", "results", "v2_analysis.json")))["report"]
    L = [r"\begin{tabular}{lccc}", r"\toprule", r"Setting & difference (pts) & wins / pairs & $p$ \\"]

    def row(s, d, holm_=True):
        if not d:
            return f"{s} & -- & -- & -- \\\\"
        pv = d.get("p_holm") if holm_ else d["p"]
        return f"{s} & {d['diff']:+.1f}$\\pm${d['se']:.1f} & {d['wins']} / {d['pairs']} & {p(pv)} \\\\"

    def head(t):
        L.extend([r"\midrule", r"\multicolumn{4}{l}{\emph{" + t + r"}} \\"])

    head(r"H1: gain($n{=}256$) $-$ gain($n{=}16$), greedy")
    for s, d in rep["H1"].items():
        L.append(row(SETTINGS[s], d))
    head(r"H2: gap($n{=}16$) $-$ gap($n{=}256$), greedy")
    for s, d in rep["H2"].items():
        L.append(row(SETTINGS[s], d))
    head(r"H3: greedy gain at $n{=}16$ ($t$-test; sign test)")
    h3 = rep.get("H3")
    if h3:
        L.append(f"{SETTINGS['V2b']} & {h3['mean']:+.1f}$\\pm${h3['se']:.1f} & {h3['losing']} lose / {h3['runs']} & "
                 f"{p(h3['p_t'])}; {p(h3['p_sign'])} \\\\")
    for h, lab in [("H4", r"H4: pilot gate $-$ greedy at $n{=}16$"),
                   ("H5", r"H5: select-confirm $-$ greedy at $n{=}16$")]:
        head(lab)
        L.append(row("pooled, 32 pairs", rep[h]["pooled"], holm_=False))
        for s, d in rep[h]["per_setting"].items():
            L.append(row(SETTINGS[s], d))
    L += [r"\bottomrule", r"\end{tabular}"]
    L = [x.replace("→", TO) for x in L]
    open(os.path.join(PAPER, "tab_v2_tests.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    arms()
    if os.path.exists(os.path.join(HERE, "..", "results", "v2_analysis.json")):
        tests()
