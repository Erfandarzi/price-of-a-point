"""Reconstruction plan for the follow-up GEPA runs (stopping rule described in manuscript Appendix B).

For each (kind, task) group of runs (S = strong start, R = original seed, n_val=16), B* is the largest multiple of
`step` calls reached by every run of the group, capped at `cap`. Prints one gepa_budget.py argument line per
reconstruction: budget 1000, B*, 2000 and 3000 where B* reaches them, and B* with the +6 discovery window.
Also writes results/recon_plan.json with every run's total calls and the group's B*.
"""
import argparse
import glob
import json
import os
import pickle
import re

HERE = os.path.dirname(os.path.abspath(__file__))
GLOGS = os.path.join(HERE, "..", "results", "gepa_logs")

ap = argparse.ArgumentParser()
ap.add_argument("--kinds", default="SR")
ap.add_argument("--step", type=int, default=250)
ap.add_argument("--cap", type=int, default=3000)
ap.add_argument("--k", type=int, default=3)
a = ap.parse_args()
calls, groups = {}, {}
for d in sorted(glob.glob(os.path.join(GLOGS, "*_*_n*_s*"))):
    run = os.path.basename(d)
    m = re.match(rf"([{a.kinds}])_(\w+?)_n(\d+)_s(\d+)$", run)
    if not m:
        continue
    try:
        st = pickle.load(open(os.path.join(d, "gepa_state.bin"), "rb"))
        calls[run] = int(st["total_num_evals"])
    except Exception as e:  # unreadable state: report, leave out
        calls[run] = None
        print(f"# {run}: state unreadable ({e})")
        continue
    groups.setdefault((m.group(1), m.group(2)), []).append(run)
plan = {}
for (kind, task), runs in sorted(groups.items()):
    bstar = min(min(calls[r] for r in runs) // a.step * a.step, a.cap)
    budgets = sorted(({bstar} if bstar > 0 else set()) | {b for b in (1000, 2000, 3000) if b <= bstar})
    if not budgets:
        print(f"# {kind}_{task}: no run reached {a.step} calls")
        continue
    plan[f"{kind}_{task}"] = dict(runs=runs, bstar=bstar, budgets=budgets, calls={r: calls[r] for r in runs})
    for r in runs:
        for b in budgets:
            print(f"{r} --budget {b} --k {a.k}")
        print(f"{r} --budget {bstar} --window 6 --k {a.k}")
json.dump(plan, open(os.path.join(HERE, "..", "results", "recon_plan.json"), "w"), indent=1)
