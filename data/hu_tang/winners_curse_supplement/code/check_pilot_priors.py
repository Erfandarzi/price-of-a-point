"""Recompute the phase-indexed pilot priors with pilot_priors.py's code and compare them with the frozen file
results/pilot_priors.json (frozen at 15:54 on the day of the confirmatory launch), without overwriting it.

One source run, E1_trec_oracle_s2 (llama.cpp oracle run, 20 generations), was still running when the priors were
frozen. Its record gives the elapsed time of every generation; the run finished writing at 16:01:13 with generation 20
at 8617 s, so generations up to 17 (8103 s) had been written at 15:54:16 and generation 18 (8295 s) had not. The
frozen 1.5B-TREC prior is reproduced exactly from those 17 generations, and the check below applies that cut.
"""
import json
import os

from analyze_e1 import load
from pilot_priors import FROZEN_GENERATION_CUTS, SOURCES, phase_prior

HERE = os.path.dirname(os.path.abspath(__file__))
CUT = FROZEN_GENERATION_CUTS


def main():
    frozen = json.load(open(os.path.join(HERE, "..", "results", "pilot_priors.json")))
    worst = 0.0
    for key, pats in SOURCES.items():
        rows = []
        for p in pats:
            rows += [r for r in load(p + ".json") if r["gen"] <= CUT.get(r["run"], 10 ** 9)]
        new = phase_prior(rows, historical=True)
        for phase in ("phase1", "phase2"):
            d = max(abs(a - b) for a, b in zip(new[phase], frozen[key][phase]))
            worst = max(worst, d)
            print(key, phase, "recomputed", [round(x, 5) for x in new[phase]], "frozen",
                  [round(x, 5) for x in frozen[key][phase]])
    print("largest absolute difference:", worst)
    if worst > 1e-9:
        raise SystemExit("recomputed priors differ from the frozen file")


if __name__ == "__main__":
    main()
