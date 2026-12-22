"""Freeze the phase-indexed pilot priors for the pre-registered v2 experiments.

Source: v1 oracle-instrumented runs (true effects measured on the v1 gold set, which is disjoint from the v2 gold
set). Phase 1 = first generation (candidates rewrite the one-line seed); phase 2 = later generations.
mu = mean of per-generation mean true effects; s2 = pooled within-generation variance of true effects minus the
gold-set sampling variance of a paired difference.
"""
import json
import os

import numpy as np

from analyze_e1 import load, within_gold_noise

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = {"qwen2.5-1.5b/trec": ["R1_trec_oracle_*", "E1_trec_oracle_*"],
           "qwen2.5-1.5b/banking77": ["R1_banking77_oracle_*", "E1_banking77_oracle_*"],
           "qwen2.5-7b/trec": ["R2_trec_oracle_*"],
           "qwen2.5-1.5b/gsm8k": ["R3_gsm8k_oracle_*"]}


FROZEN_GENERATION_CUTS = {"E1_trec_oracle_s2": 17}  # records available at the original freeze


def phase_prior(rows, *, historical=False):
    """Fit a phase prior; historical=True exactly reproduces the frozen estimator.

    The original estimator subtracted candidate-incumbent gold noise from a
    within-generation variance. That subtracts too much shared noise and yields
    a smaller prior variance. Preserve it explicitly when reconstructing
    what the confirmatory runs actually used; new fits use candidate-candidate
    noise with the same degrees-of-freedom weights as their variance estimator.
    """
    gens = {}
    for r in rows:
        gens.setdefault((r["run"], r["gen"]), []).append(r)
    out = {}
    for phase, sel in [("phase1", lambda g: g == 1), ("phase2", lambda g: g >= 2)]:
        means, dev2, dof, noise = [], 0.0, 0, []
        corrected_noise_sum = 0.0
        for (run, g), cs in gens.items():
            if not sel(g) or len(cs) < 2:
                continue
            d = np.array([(c["cg"].astype(int) - c["inc_g"]).mean() for c in cs])
            q = np.array([(c["cg"] != c["inc_g"]).mean() for c in cs])
            means.append(d.mean())
            dev2 += float(((d - d.mean()) ** 2).sum())
            dof += len(d) - 1
            noise.append(np.mean(q - d ** 2) / len(cs[0]["cg"]))
            C = np.stack([c["cg"].astype(float) - c["inc_g"] for c in cs])
            corrected_noise_sum += (len(cs) - 1) * within_gold_noise(C, {0: list(range(len(cs)))})
        noise_mean = float(np.mean(noise)) if historical else corrected_noise_sum / max(dof, 1)
        s2 = max(dev2 / max(dof, 1) - noise_mean, 1e-4)
        out[phase] = [float(np.mean(means)), float(s2)]
        out[phase + "_n_gens"] = len(means)
    return out


if __name__ == "__main__":
    pri = {}
    for key, pats in SOURCES.items():
        rows = []
        for p in pats:
            rows += [r for r in load(p + ".json")
                     if r["gen"] <= FROZEN_GENERATION_CUTS.get(r["run"], 10 ** 9)]
        pri[key] = phase_prior(rows, historical=True)  # preserve the estimator used before launch
        print(key, {k: (round(v[0], 4), round(v[1], 5)) if isinstance(v, list) else v for k, v in pri[key].items()})
    path = os.path.join(HERE, "..", "results", "pilot_priors.json")
    json.dump(pri, open(path, "w"), indent=1)
    print("written", path)
