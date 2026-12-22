"""How should a loop report its gain? (round-2 R1-Q6: estimate the incumbent's inflation within the loop.)

For every non-oracle greedy/gate run of the confirmatory study (V2a-d, all arms), the 14B-proposer runs (V2s) and the
Qwen3.5-4B runs (V3q), we compare three reports of the gain of the incumbent after generation T-1 over the seed
(the last incumbent whose per-item gold vector is recorded):
  self-report   selection-set score of the incumbent minus that of the seed (what the loop sees);
  shrinkage     the same sum over commits, but each committed candidate's measured advantage over its generation's mean
                is shrunk by the causal h_t of online_causal.py (s^2 and v_cc from generations 1..t of this run on its
                selection set); no extra evaluations;
  audit(m)      the gain on m audit items that are never used for selection (a random subset of one half of the gold
                set), scored for the seed and the incumbent only.
Truth is the gain on the other half of the gold set (300 items). Repeated over 50 random halvings/audit draws.
Cost of the audit: 2m evaluations if the seed and the final incumbent are scored, against K*n*T for the loop.
Writes results/audit_report.json.
"""
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "runs")
MS = (16, 32, 64, 128)


def bits(s):
    return np.frombuffer(s.encode(), np.uint8).astype(np.int16) - 48


def shrunk_gain(d):
    """Model-based estimate of the gain after generation T-1 from selection-set data only."""
    n = d["args"]["n"]
    W, df, vs, total = 0.0, 0, 0.0, 0.0
    for g in d["gens"][:-1]:
        cands = [c for c in g.get("cands") or [] if c.get("dbits")]
        if len(cands) < 2:
            if g["accepted"] and cands:  # a single candidate: no within-generation information, count as measured
                total += (bits(cands[0]["dbits"]) - bits(g["inc_dbits"])).mean()
            continue
        inc = bits(g["inc_dbits"])
        D = np.stack([bits(c["dbits"]) - inc for c in cands])
        dA = D.mean(1)
        dof = len(dA) - 1
        W += ((dA - dA.mean()) ** 2).sum(); df += dof
        pair_noise = []
        for a in range(len(cands)):
            for b in range(a + 1, len(cands)):
                dd = D[a] - D[b]
                pair_noise.append(((dd != 0).mean() - dd.mean() ** 2) / 2)
        # Use the same degrees-of-freedom weights as the accumulated spread.
        vs += dof * float(np.mean(pair_noise))
        vcc = vs / df
        s2 = max(W / df - vcc / n, 0.0)
        h = s2 / (s2 + vcc / n) if s2 + vcc / n > 0 else 0.0
        if g["accepted"]:
            j = [c["h"] for c in cands].index(g["accepted_h"]) if g.get("accepted_h") in [c["h"] for c in cands] \
                else int(np.argmax(dA))
            total += dA.mean() + h * (dA[j] - dA.mean())
    return total


def main(reps=50, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in sorted(glob.glob(os.path.join(RUNS, "V2[abcds]_*.json")) + glob.glob(os.path.join(RUNS, "V3q_*.json"))):
        name = os.path.basename(p)[:-5]
        if "oracle" in name:
            continue
        m = re.match(r"(V2[abcds]|V3q)_(\w+?)_(\w+)_n(\d+)_s(\d+)", name)
        pre, task, rule, n, s = m.groups()
        d = json.load(open(p))
        if "final_artifact" not in d or len(d["gens"]) < 2:
            continue
        last = d["gens"][-1]  # incumbent entering the last generation = after generation T-1
        g0, gT = bits(d["seed_gbits"]), bits(last["inc_gbits"])
        self_rep = bits(last["inc_dbits"]).mean() - bits(d["seed_dbits"]).mean()
        shr = shrunk_gain(d)
        ng = len(g0)
        errs = {k: [] for k in ["self", "shrunk"] + [f"audit{m_}" for m_ in MS]}
        truths = []
        for _ in range(reps):
            perm = rng.permutation(ng)
            P, T = perm[:ng // 2], perm[ng // 2:]
            truth = (gT[T] - g0[T]).mean()
            truths.append(truth)
            errs["self"].append(self_rep - truth)
            errs["shrunk"].append(shr - truth)
            for m_ in MS:
                A = P[:m_]
                errs[f"audit{m_}"].append((gT[A] - g0[A]).mean() - truth)
        rows.append(dict(setting=f"{pre}_{task}", rule=rule, n=int(n), seed=int(s), truth=float(np.mean(truths)) * 100,
                         **{f"bias_{k}": float(np.mean(v)) * 100 for k, v in errs.items()},
                         **{f"mse_{k}": float(np.mean(np.square(v))) * 1e4 for k, v in errs.items()}))
    out = {}
    keys = ["self", "shrunk"] + [f"audit{m_}" for m_ in MS]
    for n in (16, 64, 256):
        r = [x for x in rows if x["n"] == n]
        out[f"n{n}"] = dict(runs=len(r), truth=float(np.mean([x["truth"] for x in r])),
                            **{f"bias_{k}": float(np.mean([x[f"bias_{k}"] for x in r])) for k in keys},
                            **{f"rmse_{k}": float(np.sqrt(np.mean([x[f"mse_{k}"] for x in r]))) for k in keys})
        o = out[f"n{n}"]
        print(f"n={n} runs={o['runs']} truth={o['truth']:.1f} | " + "  ".join(
            f"{k}: bias {o['bias_' + k]:+.1f} rmse {o['rmse_' + k]:.1f}" for k in keys), flush=True)
    for st in sorted(set(x["setting"] for x in rows)):
        r = [x for x in rows if x["setting"] == st and x["n"] == 16 and x["rule"] == "greedy"]
        if r:
            print(st, "greedy n16:", {k: round(float(np.mean([x[f"bias_{k}"] for x in r])), 1) for k in ["self", "shrunk", "audit64"]})
    json.dump(dict(summary=out, rows=rows), open(os.path.join(HERE, "..", "results", "audit_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
