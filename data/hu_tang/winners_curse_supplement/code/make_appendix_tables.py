"""Appendix tables: whole-run results per rule/setting (vLLM and llama.cpp stacks), allocation sweeps."""
import os

import numpy as np
import pandas as pd

from analyze_runs import load_runs, run_summary

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "paper")
RULES = [("greedy", "Greedy"), ("greedy-fresh", "Greedy, fresh $D$"), ("mcnemar", "McNemar"),
         ("eprocess", "E-process"), ("ebs", "EB gate"), ("ebsrm", "EB + RM"), ("eb", "EB, no safeguard"),
         ("ebrm", "EB + RM, no safeguard")]


def summarize(pattern):
    s = run_summary(load_runs(pattern))
    s = s[s.complete & ~s.run.str.contains("oracle")].copy()
    s["model"] = np.where(s.run.str.startswith("R2") | s.run.str.startswith("R4"), "7B", "1.5B")
    s["gain"] = (s.gold_final - s.gold0) * 100
    s["gap"] = s.gap_final * 100
    return s


def cell(d):
    if len(d) == 0:
        return "--"
    se = d.gain.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
    return f"{d.gain.mean():+.1f}{{\\scriptsize$\\pm${se:.1f}}} / {d.gap.mean():.1f} / {d.false_commits.sum()}/{d.commits.sum()}"


def cells3(d):
    if len(d) == 0:
        return None
    se = d.gain.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
    return [f"{d.gain.mean():+.1f}$\pm${se:.1f}", f"{d.gap.mean():.1f}", f"{d.false_commits.sum()} / {d.commits.sum()}",
            str(len(d))]


def rules_table(s, settings, name):
    """One row per setting and rule (vertical layout, as in the confirmatory all-arms table)."""
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Setting & Rule & runs & held-out gain & proxy$-$held-out & harmful / commits \\", r"\midrule"]
    for m, t, n in settings:
        lab = f"{m} {t.replace('banking77', 'Banking77').replace('trec', 'TREC').replace('gsm8k', 'GSM8K')}, $n{{=}}{n}$"
        first = True
        for rule, rlab in RULES:
            if rule.endswith("rm"):
                d = s[(s.model == m) & (s.task == t) & (s.rule == rule)] if n == 64 else s.iloc[0:0]
            else:
                d = s[(s.model == m) & (s.task == t) & (s.rule == rule) & (s.n == n) & (s.K == 4)]
            c = cells3(d)
            if c is None:
                continue
            lines.append(f"{lab if first else ''} & {rlab} & {c[3]} & {c[0]} & {c[1]} & {c[2]} " + r"\\")
            first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    open(os.path.join(OUT, name), "w").write("\n".join(lines) + "\n")
    return "\n".join(lines)


def alloc_table(s):
    rows = []
    for m in ["1.5B", "7B"]:
        for K, n in [(16, 16), (8, 32), (4, 64), (2, 128), (1, 256)]:
            d = s[(s.model == m) & (s.task == "trec") & (s.rule == "ebs") & (s.K == K) & (s.n == n)]
            rows.append((m, K, n, d.gain.mean() if len(d) else np.nan,
                         d.gain.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan, len(d)))
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Model & $K{\times}n=16{\times}16$ & $8{\times}32$ & $4{\times}64$ & $2{\times}128$ & $1{\times}256$ \\",
             r"\midrule"]
    for m in ["1.5B", "7B"]:
        r = [x for x in rows if x[0] == m]
        lines.append(m + " TREC & " + " & ".join(
            f"{g:+.1f}{{\\scriptsize$\\pm${se:.1f}}} ({k})" if not np.isnan(g) else "--" for _, _, _, g, se, k in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tab_alloc.tex"), "w").write("\n".join(lines) + "\n")
    return "\n".join(lines)


if __name__ == "__main__":
    sv = summarize("R[1-5]_*.json")
    print(rules_table(sv, [("1.5B", "trec", 16), ("1.5B", "trec", 64), ("1.5B", "banking77", 16),
                           ("1.5B", "banking77", 64), ("1.5B", "gsm8k", 16), ("1.5B", "gsm8k", 64)], "tab_runs_vllm_a.tex"))
    print(rules_table(sv, [("7B", "trec", 16), ("7B", "trec", 64), ("7B", "banking77", 16), ("7B", "banking77", 64)],
                      "tab_runs_vllm_b.tex"))
    sl = summarize("E[234]_*.json")
    print(rules_table(sl, [("1.5B", "trec", 16), ("1.5B", "trec", 64), ("1.5B", "banking77", 16),
                           ("1.5B", "banking77", 64)], "tab_runs_llamacpp.tex"))
    print(alloc_table(sv))
    g = sl[(sl.rule == "greedy") & (sl.K == 4)].groupby(["task", "n"]).agg(runs=("seed", "count"), gain=("gain", "mean"),
                                                                            gap=("gap", "mean"))
    print(g.round(2).to_string())
