"""Price of a real point for GEPA and MIPROv2 (Hu & Tang release).

    python scripts/optimizers_price.py data/hu_tang/winners_curse_supplement/results/runs

GEPA (G_* and S_* records with per-candidate discovery_calls): the deployed program
at budget c is the candidate with the best selection (val) score among those found by
c metric calls; its gold accuracy (600 items) is the held-out score. Reported per family:
held-out and reported gain at the end, share of the final held-out gain reached by a
third of the budget, checks per held-out point in the first third vs the rest, and the
instruction growth (carrying cost, characters / 4).

MIPROv2 (M_* records) has no discovery order, so only endpoints are reported: the final
program's reported and held-out gain over the seed, and its instruction growth.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np


def text(instr):
    if isinstance(instr, dict):
        return " ".join(instr.values())
    return " ".join(instr) if isinstance(instr, list) else str(instr or "")


def gepa_traj(rec):
    cands = sorted(rec["candidates"], key=lambda c: (c.get("discovery_calls") or 0, c["idx"]))
    total = rec.get("total_metric_calls") or rec.get("total_calls_run")
    best, out = None, []
    for c in cands:
        if c.get("gold_acc") is None or c.get("val_score") is None:
            continue
        if best is None or c["val_score"] > best["val_score"]:
            best = c
        out.append((c.get("discovery_calls") or 0, best["gold_acc"], best["val_score"],
                    len(text(best["instructions"]))))
    return total, out


def at(traj, c):
    ok = [t for t in traj if t[0] <= c]
    return ok[-1] if ok else traj[0]


def main(runs_dir: str) -> None:
    fams = {}
    for p in sorted(Path(runs_dir).glob("*.json")):
        m = re.match(r"^(G|S)_(\w+?)_n(\d+)_s\d+$", p.stem)
        if not m:
            continue
        rec = json.loads(p.read_text())
        if "candidates" not in rec or not rec["candidates"] or "discovery_calls" not in rec["candidates"][0]:
            continue
        total, traj = gepa_traj(rec)
        if not total or len(traj) < 3:
            continue
        fams.setdefault(f"GEPA-{m.group(1)} {m.group(2)} n={m.group(3)}", []).append((total, traj))

    print("GEPA: deployed = best selection score so far; held-out = 600-item gold accuracy\n")
    print(f"{'family':26s} {'runs':>4s} {'held-out':>9s} {'reported':>9s} {'by 1/3':>7s}  "
          f"{'checks/pt 1st third':>19s} {'rest':>8s}  {'tokens added':>12s}")
    for fam, rs in sorted(fams.items()):
        T = np.median([t for t, _ in rs])
        grid = [T / 3, T]
        g0 = np.mean([tr[0][1] for _, tr in rs])
        v0 = np.mean([tr[0][2] for _, tr in rs])
        g13 = np.mean([at(tr, T / 3)[1] for _, tr in rs])
        gT = np.mean([at(tr, T)[1] for _, tr in rs])
        vT = np.mean([at(tr, T)[2] for _, tr in rs])
        add = np.median([(at(tr, T)[3] - tr[0][3]) / 4 for _, tr in rs])
        fin, early = 100 * (gT - g0), 100 * (g13 - g0)
        share = f"{early / fin:6.0%}" if fin > 0.5 else "     -"
        p1 = f"{(T / 3) / early:10.0f}" if early > 0.5 else "      none"
        later = fin - early
        p2 = f"{(2 * T / 3) / later:8.0f}" if later > 0.5 else "    none"
        print(f"{fam:26s} {len(rs):4d} {fin:+8.1f}pt {100 * (vT - v0):+8.1f}pt {share}  "
              f"{p1:>19s} {p2:>8s}  {add:12.0f}")

    print("\nMIPROv2 endpoints: final program vs seed")
    print(f"{'family':22s} {'runs':>4s} {'held-out':>9s} {'reported':>9s} {'tokens added':>12s}")
    mfam = {}
    for p in sorted(Path(runs_dir).glob("M_*.json")):
        rec = json.loads(p.read_text())
        cands = rec.get("candidates") or []
        seed = next((c for c in cands if c.get("role") == "seed"), None)
        fin_t = text(rec.get("final_artifact"))
        fin = next((c for c in cands if text(c.get("instructions")) == fin_t), None)
        if not seed or not fin or fin.get("gold_acc") is None:
            continue
        key = re.sub(r"_s\d+$", "", p.stem)
        mfam.setdefault(key, []).append((100 * (fin["gold_acc"] - seed["gold_acc"]),
                                         100 * (fin["val_score"] - seed["val_score"]),
                                         (len(fin_t) - len(text(seed["instructions"]))) / 4))
    for k, v in sorted(mfam.items()):
        a = np.array(v)
        print(f"{k:22s} {len(a):4d} {a[:, 0].mean():+8.1f}pt {a[:, 1].mean():+8.1f}pt {np.median(a[:, 2]):12.0f}")


if __name__ == "__main__":
    main(sys.argv[1])
