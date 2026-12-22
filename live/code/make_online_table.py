"""Table of reported-gain estimators (results/audit_report.json) -> paper/tab_online.tex."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
a = json.load(open(os.path.join(HERE, "..", "results", "audit_report.json")))["summary"]
names = [("self", "self-report (selection set)", "0"), ("shrunk", r"shrinkage by the loop's own $\hat h_w^2$", "0"),
         ("audit16", "audit, 16 items", "32"), ("audit32", "audit, 32 items", "64"),
         ("audit64", "audit, 64 items", "128"), ("audit128", "audit, 128 items", "256")]
L = [r"\begin{tabular}{lcccc}", r"\toprule",
     r"Estimate of the gain & extra evals & $n=16$ & $n=64$ & $n=256$ \\", r"\midrule"]
for k, lab, ev in names:
    L.append(f"{lab} & {ev} & " + " & ".join(f"{a[f'n{n}']['bias_' + k]:+.1f} / {a[f'n{n}']['rmse_' + k]:.1f}"
                                             for n in (16, 64, 256)) + r" \\")
L += [r"\midrule", "runs & & " + " & ".join(str(a[f"n{n}"]["runs"]) for n in (16, 64, 256)) + r" \\",
      "mean true gain & & " + " & ".join(f"{a[f'n{n}']['truth']:.1f}" for n in (16, 64, 256)) + r" \\",
      r"\bottomrule", r"\end{tabular}"]
open(os.path.join(HERE, "..", "paper", "tab_online.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
