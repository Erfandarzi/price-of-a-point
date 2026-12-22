"""Appendix table of the GEPA follow-up studies: original seed at the matched budget B (RB/GT, analyze_rgepa.py) and
strong start at B (SB, analyze_strong_start.py), with Proposition 1's predicted overstatement (gepa_predict.py run on
each prefix). Writes paper/tab_gepa_follow.tex."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def jl(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def pred(prefix, task, n):
    d = jl(f"gepa_predict_val_{prefix}.json")  # validation item vectors only (round-3 R1, R2)
    if not d:
        return None
    r = [x["pred"] for x in d if x["task"] == task and x["n"] == n]
    return float(np.mean(r)) if r else None


f = lambda a: f"{a[0]:+.1f}$\\pm${a[1]:.1f}"
L = [r"\begin{tabular}{lllcccccc}", r"\toprule",
     r"Start & Task & $n_{\mathrm{val}}$ & $B$ & cand. & reported gain & held-out gain & overstatement & Prop.~1 \\",
     r"\midrule"]
rg, ss, plan = jl("rgepa_analysis.json") or {}, jl("strong_start.json") or {}, jl("recon_plan.json") or {}
for t, tl in (("trec", "TREC"), ("banking77", "Banking77")):
    if t not in rg:
        continue
    B = rg[t]["budget"]
    for n in (16, 64, 256):
        a = rg[t].get(str(n))
        if not a:
            continue
        pre = f"RB{B}" if n == 16 else f"GT{B}"
        p = pred(pre, t, n)
        L.append(f"{'one-line seed' if (t, n) == ('trec', 16) else ''} & {tl if n == 16 else ''} & {n} & "
                 f"{B if n == 16 else ''} & {a['n_cands'][0]:.0f} & {f(a['reported_gain'])} & {f(a['gain'])} & "
                 f"{f(a['overstatement'])} & {'' if p is None else f'{p:.1f}'} \\\\")
L.append(r"\midrule")
for t, tl in (("trec", "TREC"), ("banking77", "Banking77")):
    B = plan.get(f"S_{t}", {}).get("bstar")
    S = ss.get("gepa", {}).get(f"SB{B}", {}).get("summary", {})
    for n in (16, 256):
        a = S.get(f"{t}|{n}")
        if not a:
            continue
        p = pred(f"SB{B}", t, n)
        L.append(f"{'strong start' if (t, n) == ('trec', 16) else ''} & {tl if n == 16 else ''} & {n} & "
                 f"{B if n == 16 else ''} & {a['n_cands'][0]:.0f} & {f(a['reported_gain'])} & {f(a['gain'])} & "
                 f"{f(a['overstatement'])} & {'' if p is None else f'{p:.1f}'} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(HERE, "..", "paper", "tab_gepa_follow.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
