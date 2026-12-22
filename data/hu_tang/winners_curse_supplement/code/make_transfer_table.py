"""LaTeX table for the prior-transfer analysis (results/transfer_v2.json from transfer_analysis.py)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "..", "results", "transfer_v2.json")))
ns = ["16", "32", "64", "128"]
rows = [("greedy", "Greedy"), ("mcnemar05", r"McNemar $.05$"), ("mcnemar_tuned", r"McNemar, tuned $\alpha$"),
        ("thresh_tuned", r"Threshold, tuned"), ("pilot", "Pilot Bayes gate"),
        ("pilot-greedy", r"Pilot gate $-$ greedy"), ("pilot-mcnemar05", r"Pilot gate $-$ McNemar $.05$")]
names = {"cross_model": "Pilot from the other model (same task; 4 settings)",
         "cross_task": "Pilot from the other task (same model; 5 settings)"}


def cell(v):
    return f"{v[0]*100:+.2f} {{\scriptsize[{v[1]*100:+.2f}, {v[2]*100:+.2f}]}}"


L = [r"\begin{tabular}{lcccc}", r"\toprule", "Rule & " + " & ".join(f"$n{{=}}{n}$" for n in ns) + r" \\"]
for m in ["cross_model", "cross_task"]:
    L += [r"\midrule", r"\multicolumn{5}{l}{\emph{" + names[m] + r"}} \\"]
    for k, lab in rows:
        L.append(lab + " & " + " & ".join(cell(d[m][n][k]) for n in ns) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(HERE, "..", "paper", "tab_transfer.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
