"""Price of a real point on HyperAgents (DGM-H) archives.

    python scripts/hyperagents_price.py ../clade-value/data/raw/hyperagents

Per run, generations are replayed in id order. Verified checks: every train and
validation question scored for every node (the loop pays for both). The deployed
agent at each point is the fully evaluated node with the best TRAIN accuracy so far
(the meta-agent only sees train results); its VALIDATION accuracy is the held-out
score. Validation is cleanly held out only where parents were chosen at random
(exps_parentselect/hyp_random_*); elsewhere parent choice used validation, so the
held-out score there is mildly optimistic, which works against finding a plateau.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

DOMAINS = {"paper_review_eval": "paper_review_eval_val", "imo_grading_eval": "imo_grading_eval_val"}


def report(path: Path):
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    if "question_ids_passed" not in d:
        return None
    p, f = len(d["question_ids_passed"]), len(d["question_ids_failed"])
    return (p / (p + f), p + f) if p + f else None


def run_traj(run: Path):
    ids = ["initial"] + sorted((q.name[4:] for q in run.glob("gen_*") if q.name[4:].isdigit()), key=int)
    dom = next((t for t in DOMAINS if any((run / f"gen_{i}" / t / "report.json").exists() for i in ids)), None)
    if dom is None:
        return None, None
    full = 0
    nodes = []
    for i in ids:
        tr = report(run / f"gen_{i}" / dom / "report.json")
        va = report(run / f"gen_{i}" / DOMAINS[dom] / "report.json")
        nodes.append((i, tr, va))
        if tr:
            full = max(full, tr[1])
    checks, best, traj = 0, None, []
    for i, tr, va in nodes:
        checks += (tr[1] if tr else 0) + (va[1] if va else 0)
        if tr and va and tr[1] == full and va[1] >= full:
            if best is None or tr[0] > best[0]:
                best = (tr[0], va[0])
        if best is not None:
            traj.append((checks, best[1], best[0]))
    return dom, traj


def main(root: str) -> None:
    fams = {}
    for arch in sorted(Path(root).glob("*/*/archive.jsonl")):
        run = arch.parent
        dom, traj = run_traj(run)
        if not traj or len(traj) < 9:
            continue
        fam = run.parent.name + ("/random" if "hyp_random" in run.name else
                                 "/modify" if "hyp_modify" in run.name else "")
        fams.setdefault(fam, []).append(traj)
    print(f"{'family':28s} {'runs':>4s} {'held-out gain':>13s} {'by 1/3':>7s} {'by 2/3':>7s}  | "
          f"checks per held-out point: 1st third / last two thirds   (reported gain)")
    for fam, trajs in sorted(fams.items()):
        T = min(len(t) for t in trajs)
        G = np.array([[100 * (s[1] - t[0][1]) for s in t[:T]] for t in trajs])
        S = np.array([[100 * (s[2] - t[0][2]) for s in t[:T]] for t in trajs])
        C = np.array([[s[0] for s in t[:T]] for t in trajs]).mean(0)
        g, sg = G.mean(0), S.mean(0)
        i1, i2 = T // 3, 2 * T // 3
        fin = g[-1]
        share = (lambda i: f"{g[i] / fin:6.0%}") if fin > 0.5 else (lambda i: "     -")
        p1 = f"{C[i1] / g[i1]:8.0f}" if g[i1] > 0.5 else "    none"
        later = g[-1] - g[i1]
        p2 = f"{(C[-1] - C[i1]) / later:8.0f}" if later > 0.5 else "    none"
        print(f"{fam:28s} {len(trajs):4d} {fin:+12.1f}pt {share(i1)} {share(i2)}  | "
              f"{p1} / {p2}   ({sg[-1]:+.1f}pt)")


if __name__ == "__main__":
    main(sys.argv[1])
