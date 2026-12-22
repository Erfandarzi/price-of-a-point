"""Proposal-distribution statistics of all oracle-instrumented runs (v1 self-proposers and the v2 14B proposer):
number of candidates, fraction truly improving, mean true effect, within-generation s, v, v_cc/v, excess kurtosis.
Writes results/proposal_stats.json and paper/tab_proposals.tex."""
import json
import os

import numpy as np
from scipy import stats

from analyze_e1 import load, moments

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = [("R1_trec_oracle_*", "1.5B TREC", "1.5B"), ("R1_banking77_oracle_*", "1.5B Banking77", "1.5B"),
        ("R3_gsm8k_oracle_*", "1.5B GSM8K", "1.5B"), ("R2_trec_oracle_*", "7B TREC", "7B"),
        ("R2_banking77_oracle_*", "7B Banking77", "7B"), ("E1_trec_oracle_*", "1.5B TREC (llama.cpp)", "1.5B"),
        ("E1_banking77_oracle_*", "1.5B Banking77 (llama.cpp)", "1.5B"),
        ("V2s_trec_oracle_*", "1.5B TREC", "14B"), ("V2s_banking77_oracle_*", "1.5B Banking77", "14B"),
        ("V2s_gsm8k_oracle_*", "1.5B GSM8K", "14B"),
        ("V3s_trec_oracle_*", "1.5B TREC", "Qwen3.8-27B"), ("V3s_banking77_oracle_*", "1.5B Banking77", "Qwen3.8-27B"),
        ("V3s_gsm8k_oracle_*", "1.5B GSM8K", "Qwen3.8-27B"), ("V3q_trec_oracle_*", "Qwen3.5-4B TREC", "Qwen3.5-4B"),
        ("V3q_banking77_oracle_*", "Qwen3.5-4B Banking77", "Qwen3.5-4B")]


def vcc_ratio(rows):
    gi = {}
    for i, r in enumerate(rows):
        gi.setdefault((r["run"], r["gen"]), []).append(i)
    vcc, v = [], []
    for ii in gi.values():
        for a in range(len(ii)):
            ra = rows[ii[a]]
            d = ra["cg"].astype(int) - ra["inc_g"]
            v.append((d != 0).mean() - d.mean() ** 2)
            for b in range(a + 1, len(ii)):
                dd = ra["cg"].astype(int) - rows[ii[b]]["cg"].astype(int)
                vcc.append(((dd != 0).mean() - dd.mean() ** 2) / 2)
    return float(np.mean(vcc) / np.mean(v)) if vcc else float("nan")


def main():
    out = {}
    for pat, lab, prop in SETS:
        rows = load(pat + ".json")
        if not rows:
            continue
        m = moments(rows)
        dg = np.array([(r["cg"].astype(int) - r["inc_g"]).mean() for r in rows])
        keys = [(r["run"], r["gen"]) for r in rows]
        dev = []
        for k in set(keys):
            idx = [i for i, kk in enumerate(keys) if kk == k]
            if len(idx) >= 2:
                dev += list(dg[idx] - dg[idx].mean())
        g1 = np.array([dg[i] for i, r in enumerate(rows) if r["gen"] == 1])  # first rewrite of the seed
        gl = np.array([dg[i] for i, r in enumerate(rows) if r["gen"] > 1])
        out[f"{prop}|{lab}"] = dict(proposer=prop, setting=lab, cands=len(rows), runs=len(set(r["run"] for r in rows)),
                                    frac_improve=float((dg > 0).mean()), mu=m["mu"] * 100, s=np.sqrt(m["s2"]) * 100,
                                    v=m["v"], vcc_over_v=vcc_ratio(rows), kurt=float(stats.kurtosis(dev)),
                                    frac_g1=float((g1 > 0).mean()), mu_g1=float(g1.mean() * 100),
                                    frac_later=float((gl > 0).mean()), mu_later=float(gl.mean() * 100))
        print(out[f"{prop}|{lab}"], flush=True)
    json.dump(out, open(os.path.join(HERE, "..", "results", "proposal_stats.json"), "w"), indent=1)
    L = [r"\begin{tabular}{llcccccccc}", r"\toprule",
         r" & & & \multicolumn{2}{c}{generation 1} & \multicolumn{2}{c}{later generations} & & & \\",
         r"Proposer & Solver, task & cand. & better & $\mu$ & better & $\mu$ & $s$ & $v_{cc}/v$ & exc.\ kurt. \\",
         r"\midrule"]
    for k, d in out.items():
        L.append(f"{d['proposer']} & {d['setting']} & {d['cands']} & {d['frac_g1']*100:.0f}\% & {d['mu_g1']:+.1f} & "
                 f"{d['frac_later']*100:.0f}\% & {d['mu_later']:+.1f} & "
                 f"{d['s']:.1f} & {d['vcc_over_v']:.2f} & {d['kurt']:.1f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(HERE, "..", "paper", "tab_proposals.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
