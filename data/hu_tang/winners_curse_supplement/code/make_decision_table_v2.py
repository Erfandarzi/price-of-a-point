"""LaTeX table: leak-free per-decision value of acceptance rules with 95% cluster-bootstrap CIs
(from results/decision_v2.json, produced by decision_analysis_v2.py)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "..", "results", "decision_v2.json")))["summary"]
ns = ["16", "32", "64", "128"]
rows = [("greedy", "Greedy keep-if-better"), ("mcnemar05", r"McNemar, $\alpha{=}.05$"),
        ("mcnemar20", r"McNemar, $\alpha{=}.20$"), ("eprocess", "PACE e-process"),
        ("confirm", "Select-then-confirm"), ("mcnemar_tuned", r"McNemar, pilot-tuned $\alpha$"),
        ("thresh_tuned", r"Threshold on $\hat\Delta$, pilot-tuned"), ("pilot", "Pilot-calibrated Bayes gate"),
        ("pilot_np", r"\quad nonparametric prior"), ("popprior", r"Bayes gate, in-sample prior$^\dagger$"),
        ("best", "Best candidate (oracle)")]
diffs = [("pilot-greedy", "Pilot gate $-$ greedy"), ("mcnemar_tuned-greedy", r"Tuned McNemar $-$ greedy"),
         ("pilot-mcnemar05", r"Pilot gate $-$ McNemar $.05$"),
         ("mcnemar_tuned-mcnemar05", r"Tuned McNemar $-$ McNemar $.05$"),
         ("pilot-mcnemar_tuned", r"Pilot gate $-$ tuned McNemar")]


def cell(v):
    return f"{v[0]*100:+.2f} {{\\scriptsize[{v[1]*100:+.2f}, {v[2]*100:+.2f}]}}"


lines = [r"\begin{tabular}{l" + "c" * len(ns) + "}", r"\toprule",
         "Rule & " + " & ".join(f"$n{{=}}{n}$" for n in ns) + r" \\", r"\midrule"]
for k, name in rows:
    if k in ("popprior", "best"):
        pass
    lines.append(name + " & " + " & ".join(cell(d[n][k]) for n in ns) + r" \\")
lines.append(r"\midrule")
for k, name in diffs:
    lines.append(name + " & " + " & ".join(cell(d[n][k]) for n in ns) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(HERE, "..", "paper", "tab_decisions.tex"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
