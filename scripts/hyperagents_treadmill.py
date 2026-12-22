"""Do HyperAgents runs go in circles on held-out questions? (exploratory)

    python scripts/hyperagents_treadmill.py ../clade-value/data/raw/hyperagents

Prediction (written in RESULTS_DEEP.md before this was run): main exps runs (flat price) have
a lower late revisit share relative to chance than the parentselect and transfercont families
(vertical price).

Runs, domains and the deployed agent follow scripts/hyperagents_price.py exactly: nodes in id
order, deployed agent = fully evaluated node with the best train accuracy so far, held-out =
its validation questions, run kept if the deployed trajectory has >= 9 points. A flip is a
validation question whose pass/fail state differs between consecutive distinct deployed agents
(compared on the questions both were scored on). Late = the later agent's position in the node
order is > ceil(nodes/3), as treadmill.py. Revisit = the question had flipped in an earlier
transition of the same run; chance = share of the compared questions that had flipped before
the transition (computed once per transition, before it). Pooled over a family's late flips;
ratio = revisit / chance; 95% CI by resampling runs (2,000 draws).
Secondary: the same along parent->child pairs in generation order (both scored on the run's
largest validation set), where 'flipped before' means in any earlier pair of the run.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

DOMAINS = {"paper_review_eval": "paper_review_eval_val", "imo_grading_eval": "imo_grading_eval_val"}


def report(path: Path):
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    if "question_ids_passed" not in d:
        return None
    p, f = set(d["question_ids_passed"]), set(d["question_ids_failed"])
    return (p, f) if p or f else None


def acc(r):
    return len(r[0]) / (len(r[0]) + len(r[1]))


def size(r):
    return len(r[0]) + len(r[1])


def flips(a, b):
    """Validation questions whose state differs between reports a and b; compared set."""
    q = (a[0] | a[1]) & (b[0] | b[1])
    return {x for x in q if (x in a[0]) != (x in b[0])}, q, {x for x in q if x in b[0] and x not in a[0]}


def walk(pairs, cut):
    """pairs: (position of later agent, report before, report after) in order."""
    seen = set()
    out = dict(late_changes=0, early_changes=0, late_flips=0, reflips=0, chance=0.0, net=0)
    for pos, a, b in pairs:
        f, q, wins = flips(a, b)
        late = pos > cut
        if late:
            out["late_changes"] += 1
            out["late_flips"] += len(f)
            out["reflips"] += len(f & seen)
            out["chance"] += len(f) * len(seen & q) / len(q)
            out["net"] += 2 * len(wins) - len(f)
        else:
            out["early_changes"] += 1
        seen |= f
    return out


def run_stats(run: Path):
    ids = ["initial"] + sorted((q.name[4:] for q in run.glob("gen_*") if q.name[4:].isdigit()), key=int)
    dom = next((t for t in DOMAINS if any((run / f"gen_{i}" / t / "report.json").exists() for i in ids)), None)
    if dom is None:
        return None
    nodes = [(i, report(run / f"gen_{i}" / dom / "report.json"),
              report(run / f"gen_{i}" / DOMAINS[dom] / "report.json")) for i in ids]
    full = max((size(tr) for _, tr, _ in nodes if tr), default=0)
    cut = int(np.ceil(len(ids) / 3))
    # deployed sequence (hyperagents_price.py rule)
    best, best_tr, traj_len, dep = None, None, 0, []
    for pos, (i, tr, va) in enumerate(nodes):
        if tr and va and size(tr) == full and size(va) >= full:
            if best is None or acc(tr) > best_tr:
                if best is not None:
                    dep.append((pos, best, va))
                best, best_tr = va, acc(tr)
        if best is not None:
            traj_len += 1
    if traj_len < 9:
        return None
    d = walk(dep, cut)
    d["val_size"] = max(size(va) for _, _, va in nodes if va)
    # parent -> child pairs in generation order, both on the run's largest validation set
    pos_of = {str(i): p for p, (i, _, _) in enumerate(nodes)}
    vmax = d["val_size"]
    pc = []
    for pos, (i, tr, va) in enumerate(nodes):
        if i == "initial" or not va or size(va) != vmax:
            continue
        meta = run / f"gen_{i}" / "metadata.json"
        if not meta.exists():
            continue
        par = json.loads(meta.read_text()).get("parent_genid")
        pp = pos_of.get(str(par))
        if pp is None:
            continue
        pva = nodes[pp][2]
        if pva and size(pva) == vmax:
            pc.append((pos, pva, va))
    d["pc"] = walk(pc, cut)
    d["pc_pairs"] = len(pc)
    return d


def pooled(rs, key=None):
    g = (lambda r: r[key]) if key else (lambda r: r)
    lf = sum(g(r)["late_flips"] for r in rs)
    if not lf:
        return np.nan, np.nan, np.nan
    rev = sum(g(r)["reflips"] for r in rs) / lf
    ch = sum(g(r)["chance"] for r in rs) / lf
    return rev, ch, rev / ch if ch else np.nan


def boot_ratio(rs, key=None, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        s = [rs[j] for j in rng.integers(0, len(rs), len(rs))]
        r = pooled(s, key)[2]
        if np.isfinite(r):
            out.append(r)
    return (np.percentile(out, 2.5), np.percentile(out, 97.5)) if out else (np.nan, np.nan)


def main(root: str) -> None:
    fams = defaultdict(list)
    for arch in sorted(Path(root).glob("*/*/archive.jsonl")):
        run = arch.parent
        d = run_stats(run)
        if d is None:
            continue
        fam = run.parent.name + ("/random" if "hyp_random" in run.name else
                                 "/modify" if "hyp_modify" in run.name else "")
        fams[fam].append(d)
        if fam == "exps":
            fams[f"exps [val {d['val_size']}]"].append(d)
    print("== Deployed-agent sequence ==")
    print(f"{'family':26s} {'runs':>4s} {'late chg/run':>12s} {'no late chg':>11s} {'late flips':>10s} "
          f"{'flips/chg':>9s} {'late net':>8s} {'revisit':>7s} {'chance':>7s} {'ratio [95% CI]':>20s} "
          f"{'runs w/ late flips':>18s} {'flips/net':>9s}")
    for fam, rs in sorted(fams.items()):
        lc = sum(r["late_changes"] for r in rs)
        lf = sum(r["late_flips"] for r in rs)
        net = sum(r["net"] for r in rs)
        rev, ch, ratio = pooled(rs)
        lo, hi = boot_ratio(rs)
        print(f"{fam:26s} {len(rs):4d} {lc / len(rs):12.2f} {np.mean([r['late_changes'] == 0 for r in rs]):11.0%} "
              f"{lf:10d} {lf / lc if lc else np.nan:9.2f} {net:8d} {rev:7.1%} {ch:7.1%} "
              f"{ratio:6.2f} [{lo:4.2f}, {hi:4.2f}] {sum(r['late_flips'] > 0 for r in rs):12d}/{len(rs)} "
              f"{lf / net if net > 0 else np.nan:9.1f}")
    print("\n== Parent -> child pairs in generation order (secondary) ==")
    print(f"{'family':26s} {'runs':>4s} {'late pairs':>10s} {'late flips':>10s} {'flips/pair':>10s} "
          f"{'revisit':>7s} {'chance':>7s} {'ratio [95% CI]':>20s}")
    for fam, rs in sorted(fams.items()):
        lc = sum(r["pc"]["late_changes"] for r in rs)
        lf = sum(r["pc"]["late_flips"] for r in rs)
        rev, ch, ratio = pooled(rs, "pc")
        lo, hi = boot_ratio(rs, "pc")
        print(f"{fam:26s} {len(rs):4d} {lc:10d} {lf:10d} {lf / lc if lc else np.nan:10.2f} {rev:7.1%} "
              f"{ch:7.1%} {ratio:6.2f} [{lo:4.2f}, {hi:4.2f}]")


if __name__ == "__main__":
    main(sys.argv[1])
