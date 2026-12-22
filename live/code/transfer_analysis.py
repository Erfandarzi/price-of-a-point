"""Does a pilot calibrated on another model or another task transfer? (Reviewer request; exploratory.)
Re-runs the leak-free decision-level evaluation of decision_analysis_v2.py with pilot runs from a different model
(same task) or a different task (same model). Writes results/transfer_v2.json."""
import json
import os

import numpy as np

from decision_analysis_v2 import boot_mean, evaluate

HERE = os.path.dirname(os.path.abspath(__file__))
MAPS = {
    "cross_model": {"R1_trec_oracle_*": "R2_trec_oracle_*", "R2_trec_oracle_*": "R1_trec_oracle_*",
                    "R1_banking77_oracle_*": "R2_banking77_oracle_*",
                    "R2_banking77_oracle_*": "R1_banking77_oracle_*"},
    "cross_task": {"R1_trec_oracle_*": "R1_banking77_oracle_*", "R1_banking77_oracle_*": "R1_trec_oracle_*",
                   "R2_trec_oracle_*": "R2_banking77_oracle_*", "R2_banking77_oracle_*": "R2_trec_oracle_*",
                   "R3_gsm8k_oracle_*": "R1_trec_oracle_*"},
}
KEYS = ["greedy", "mcnemar05", "pilot", "mcnemar_tuned", "thresh_tuned"]


def main():
    out = {}
    ns = (16, 32, 64, 128)
    for mname, mp in MAPS.items():
        allres = {p: evaluate(p, pil) for p, pil in mp.items()}
        summ = {}
        for n in ns:
            summ[n] = {k: boot_mean([{g: np.mean(v) for g, v in allres[p][n][k].items()} for p in mp])
                       for k in KEYS}
            for k in ["pilot", "mcnemar_tuned", "thresh_tuned"]:
                for base in ["greedy", "mcnemar05"]:
                    per = []
                    for p in mp:
                        a, b = allres[p][n][k], allres[p][n][base]
                        per.append({g: np.mean(a[g]) - np.mean(b[g]) for g in sorted(set(a) & set(b))})
                    summ[n][f"{k}-{base}"] = boot_mean(per)
            per_setting = {p: {k: float(np.mean([np.mean(v) for v in allres[p][n][k].values()])) for k in KEYS}
                           for p in mp}
            summ[n]["per_setting"] = per_setting
            print(mname, n, "  ".join(f"{k}={v[0]*100:+.2f}[{v[1]*100:+.2f},{v[2]*100:+.2f}]"
                                      for k, v in summ[n].items() if k != "per_setting"), flush=True)
        out[mname] = {str(n): v for n, v in summ.items()}
    json.dump(out, open(os.path.join(HERE, "..", "results", "transfer_v2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
