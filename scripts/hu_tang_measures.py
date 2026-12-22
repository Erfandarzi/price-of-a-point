"""Per-run and per-update measures on the Hu & Tang (arXiv 2610.09239) loop records.

    python scripts/hu_tang_measures.py data/hu_tang/winners_curse_supplement/results results

Writes results/updates.csv (one row per accepted update) and results/runs.csv
(one row per loop run). Every run is assigned to the exploration half or the
sealed confirmation half by a hash of its file name; downstream analyses must
use only the exploration half until the H3 test is written down.

Definitions (see PLAN.md):
  verified checks  the loop's own evaluations, including those on the separate pool
                   the editor studies (checks.py); gold-set scoring is the
                   measuring instrument and is not counted
  held-out score   incumbent accuracy on the 600-item gold set (inc_gbits)
  selection score  incumbent accuracy on the selection set D (inc_dbits)
  net leverage     per accepted update: gold items 0->1 minus 1->0, before vs
                   after, each net of the expected re-evaluation flips
  carrying cost    incumbent instruction length (characters; tokens ~ chars / 4)
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

from checks import checks_after

# Mean fraction of items that differ between repeated evaluations of one fixed
# instruction (results/nondeterminism.json). The worst 1.5B backend per task is
# used, so the noise correction is conservative.
FLIP_RATE = {"trec": 0.0055, "banking77": 0.0, "gsm8k": 0.0922}


def half(name: str) -> str:
    return "explore" if hashlib.sha256(name.encode()).digest()[0] % 2 == 0 else "sealed"


def bits_mean(b: str | None) -> float | None:
    return None if not b else sum(c == "1" for c in b) / len(b)


def flips(before: str, after: str) -> tuple[int, int]:
    wins = sum(a == "0" and b == "1" for a, b in zip(before, after))
    breaks = sum(a == "1" and b == "0" for a, b in zip(before, after))
    return wins, breaks


def main(results_dir: str, out_dir: str) -> None:
    runs_dir = Path(results_dir) / "runs"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    upd_rows, run_rows = [], []
    for p in sorted(runs_dir.glob("*.json")):
        rec = json.loads(p.read_text())
        if "gens" not in rec or "seed_gbits" not in rec or not rec["gens"]:
            continue  # GEPA / MIPROv2 / reconstruction records
        a = rec["args"]
        task, name = a["task"], p.stem
        rule = a.get("rule", "?")
        if a.get("oracle"):
            rule = "oracle"
        fr = FLIP_RATE.get(task, 0.0)
        gens = rec["gens"]
        arts = rec["artifacts"]
        checks, spent = 0, checks_after(a, gens)
        traj = []  # (gen, cumulative checks, gold, selection score, instruction chars)
        for i, g in enumerate(gens):
            gold, sel = bits_mean(g["inc_gbits"]), bits_mean(g["inc_dbits"])
            traj.append((g["gen"], checks, gold, sel, len(arts.get(g["inc_h"], ""))))
            checks = spent[i]
            if g["accepted"] and i + 1 < len(gens) and gens[i + 1]["inc_gbits"]:
                before, after = g["inc_gbits"], gens[i + 1]["inc_gbits"]
                w, b = flips(before, after)
                n = len(before)
                n0, n1 = before.count("0"), before.count("1")
                acc = next((c for c in g["cands"] if c.get("h") == g["accepted_h"]), None)
                # Expected spurious flips: each item flips with probability fr between
                # two evaluations; split by the item's starting state.
                noise_w, noise_b = fr * n0, fr * n1
                upd_rows.append({
                    "run": name, "half": half(name), "task": task, "rule": rule,
                    "n": a.get("n"), "K": a.get("K"), "gen": g["gen"], "checks_before": traj[-1][1],
                    "gold_before": bits_mean(before), "gold_after": bits_mean(after),
                    # the selection-set gain the loop saw when it accepted this update
                    "sel_gain_reported": acc.get("dhat") if acc else None,
                    "wins": w, "breaks": b, "n_gold": n,
                    "wins_net": w - noise_w, "breaks_net": b - noise_b,
                    "net_leverage": (w - noise_w) - (b - noise_b),
                    "chars_before": len(arts.get(g["inc_h"], "")),
                    "chars_after": len(arts.get(g["accepted_h"], "")),
                })
        # final state: the last generation's incumbent plus its accepted update, if any
        last = gens[-1]
        fin_h = last["accepted_h"] if last["accepted"] else last["inc_h"]
        run_rows.append({
            "run": name, "half": half(name), "task": task, "rule": rule, "n": a.get("n"),
            "K": a.get("K"), "T": len(gens), "fresh": a.get("fresh"),
            "checks_total": checks, "gold_seed": bits_mean(rec["seed_gbits"]),
            "sel_seed": bits_mean(rec["seed_dbits"]),
            "gold_last_inc": traj[-1][2], "sel_last_inc": traj[-1][3],
            "n_accepted": sum(bool(g["accepted"]) for g in gens),
            "chars_seed": traj[0][4], "chars_final": len(arts.get(fin_h, "")),
            "traj": json.dumps(traj),
        })
    for fname, rows in (("updates.csv", upd_rows), ("runs.csv", run_rows)):
        with (out / fname).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"{len(run_rows)} loop runs, {len(upd_rows)} accepted updates with gold before/after")
    print("halves:", {h: sum(r['half'] == h for r in run_rows) for h in ('explore', 'sealed')})


if __name__ == "__main__":
    main(*sys.argv[1:3])
