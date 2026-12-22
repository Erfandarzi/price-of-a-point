"""Check GEPA budget reconstructions against the released run logs (round-2 R3, Weakness 3).

The state files of the original n_val=16 GEPA runs were lost, but every run's log is released. DSPy logs each
evaluation ("dspy.evaluate.evaluate: Average Metric: a / m"), so summing m over the last attempt reproduces GEPA's
metric-call count, and each accepted candidate's line "Val aggregate for new program: x" follows its full validation
pass. A candidate's discovery count (as GEPA records it, before the full pass) is therefore the running count at that
line minus n_val. This script rebuilds, from the log alone, every candidate's validation score and discovery count,
and compares the pool at budget B, the selected candidate and its validation score with the reconstruction in
results/runs/GB{B}_*.json (or a GT/RB/SB file). Validated first on runs whose reconstruction came from saved state.
Usage: python verify_gepa_logs.py [--budget 1000]
"""
import argparse
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
EV = re.compile(r"dspy\.evaluate\.evaluate: Average Metric: [0-9.]+ / (\d+) ")
BASE = re.compile(r"Iteration 0: Base program full valset score: ([0-9.]+)")
NEW = re.compile(r"Iteration (\d+): Val aggregate for new program: ([0-9.]+)")


REFL = re.compile(r"Iteration \d+: Proposed new text for ")


def reflections(path, budget):
    """Reflection calls (proposed rewrites) made in iterations that started below `budget` metric calls."""
    s = open(path, encoding="utf-8", errors="replace").read()
    k = s.rfind("attempt started")
    s = s[k:] if k >= 0 else s
    calls, n = 0, 0
    for line in re.split(r"[\r\n]", s):
        m = EV.search(line)
        if m:
            calls += int(m.group(1))
        elif REFL.search(line) and calls < budget:
            n += 1
    return n


def parse(path, n_val):
    s = open(path, encoding="utf-8", errors="replace").read()
    k = s.rfind("attempt started")
    s = s[k:] if k >= 0 else s
    calls, cands = 0, []
    for line in re.split(r"[\r\n]", s):
        m = EV.search(line)
        if m:
            calls += int(m.group(1))
            continue
        m = BASE.search(line)
        if m:
            cands.append(dict(val=float(m.group(1)), disc=0))
            continue
        m = NEW.search(line)
        if m:
            cands.append(dict(val=float(m.group(2)), disc=calls - n_val, it=int(m.group(1))))
    return cands, calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--prefix", default="GB")
    a = ap.parse_args()
    logs = {}
    for p in glob.glob(os.path.join(RES, "pod*_backup", "logs", "runs", "[GSR]_*.log")) + \
            glob.glob(os.path.join(RES, "..", "logs", "runs", "[SR]_*.log")):
        logs[os.path.basename(p)[:-4]] = p
    out = {}
    for rp in sorted(glob.glob(os.path.join(RES, "runs", f"{a.prefix}{a.budget}_*.json"))):
        d = json.load(open(rp))
        run = d["run"]
        if run not in logs:
            out[run] = "no log"
            continue
        cands, calls = parse(logs[run], d["n_val"])
        pool = [c for c in cands if c["disc"] <= a.budget]
        vals_log = [round(c["val"], 6) for c in pool]
        vals_rec = [round(c["val_score"], 6) for c in d["candidates"]]
        disc_rec = [c["discovery_calls"] for c in d["candidates"]]
        sel_log = max(range(len(pool)), key=lambda i: pool[i]["val"]) if pool else None
        res = dict(pool_log=len(pool), pool_rec=len(vals_rec), same_vals=vals_log == vals_rec,
                   same_disc=[c["disc"] for c in pool] == disc_rec, sel_log=sel_log, sel_rec=d["best_idx"],
                   same_sel=sel_log == d["best_idx"], log_calls=calls,
                   reflections=reflections(logs[run], a.budget), task=d["task"], n_val=d["n_val"])
        out[run] = res
        print(run, res, flush=True)
    ok = [r for r in out.values() if isinstance(r, dict)]
    summ = dict(runs=len(ok), same_pool_and_vals=sum(r["same_vals"] for r in ok),
                same_disc=sum(r["same_disc"] for r in ok), same_selection=sum(r["same_sel"] for r in ok),
                no_log=[k for k, v in out.items() if v == "no log"])
    refl = {}
    for r in ok:
        refl.setdefault(f"{r['task']}|{r['n_val']}", []).append(r["reflections"])
    summ["reflections_mean"] = {k: sum(v) / len(v) for k, v in sorted(refl.items())}
    print(summ)
    json.dump(dict(summary=summ, runs=out), open(os.path.join(RES, f"verify_gepa_logs_{a.prefix}{a.budget}.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
