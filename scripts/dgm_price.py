"""Price of a real point on Darwin Gödel Machine SWE-bench archives.

    python scripts/dgm_price.py ../clade-value/data/raw/dgm/swe

DGM scores nodes in stages on different task subsets, so all outcomes are restricted
to the tasks shared by the stage-2 evaluations (the most common task universe), split
in half by a stable hash: half A plays the selection set, half B the held-out set.
Replaying generations in order, the deployed agent is the node with the best A score
among nodes scored on at least 80% of the universe; its B score is the held-out score.
Verified checks: every task the loop evaluated, for every node, in any stage.
"""
import collections
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "clade-value" / "src"))
from cladevalue.adapters.dgm import outcomes, read_jsonl_concat  # noqa: E402
import json  # noqa: E402


def side(task: str) -> str:
    return "A" if hashlib.md5(("ruler" + task).encode()).digest()[0] % 2 == 0 else "B"


def run_traj(run: Path):
    gens = read_jsonl_concat(run / "dgm_metadata.jsonl")
    meta = {p.parent.name: json.loads(p.read_text()) for p in run.glob("*/metadata.json")}
    res = {n: outcomes(m.get("overall_performance") or {}) for n, m in meta.items()}
    count = collections.Counter(t for n, r in res.items() for t in r if n != "initial")
    sizes = collections.Counter(len(r) for r in res.values() if r)
    # universe: tasks evaluated by at least half of the nodes that reached stage 2
    stage2 = [r for r in res.values() if len(r) >= 40]
    universe = {t for t, c in collections.Counter(t for r in stage2 for t in r).items()
                if c >= 0.5 * len(stage2)}
    order = ["initial"] + [c for g in gens for c in sorted(g["children"]) if c in meta]
    checks, best, traj = 0, None, []
    for n in order:
        r = res.get(n) or {}
        checks += len(r) if n != "initial" else 0
        u = {t: v for t, v in r.items() if t in universe}
        if len(u) < 0.8 * len(universe):
            continue
        a = [v for t, v in u.items() if side(t) == "A"]
        b = [v for t, v in u.items() if side(t) == "B"]
        if not a or not b:
            continue
        cand = (np.mean(a), np.mean(b))
        if best is None or cand[0] > best[0]:
            best = cand
        traj.append((checks, best[1], best[0]))
    return len(universe), traj


def main(root: str) -> None:
    print(f"{'run':24s} {'universe':>8s} {'held-out':>9s} {'reported':>9s} {'by 1/3':>7s}  "
          f"{'checks/pt 1st third':>19s} {'rest':>8s}")
    for mf in sorted(Path(root).glob("*/dgm_metadata.jsonl")):
        U, tr = run_traj(mf.parent)
        if len(tr) < 4:
            print(f"{mf.parent.name:24s} too few fully scored nodes ({len(tr)})")
            continue
        T = tr[-1][0]
        at = lambda c: [t for t in tr if t[0] <= c][-1]  # noqa: E731
        g0, v0 = tr[0][1], tr[0][2]
        early = 100 * (at(T / 3)[1] - g0)
        fin, rep = 100 * (tr[-1][1] - g0), 100 * (tr[-1][2] - v0)
        share = f"{early / fin:6.0%}" if fin > 0.5 else "     -"
        p1 = f"{(T / 3) / early:10.0f}" if early > 0.5 else "      none"
        later = fin - early
        p2 = f"{(2 * T / 3) / later:8.0f}" if later > 0.5 else "    none"
        print(f"{mf.parent.name:24s} {U:8d} {fin:+8.1f}pt {rep:+8.1f}pt {share}  {p1:>19s} {p2:>8s}"
              f"   ({len(tr)} scored nodes, {T:,} checks)")


if __name__ == "__main__":
    main(sys.argv[1])
