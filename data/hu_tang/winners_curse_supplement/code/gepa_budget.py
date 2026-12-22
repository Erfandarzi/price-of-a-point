"""GEPA at a common budget of B metric calls, reconstructed exactly from a run's saved state.

GEPA returns the candidate with the highest aggregate validation score among those it has discovered, and a
candidate's validation scores are fixed when it is discovered. The program GEPA would return with budget B is
therefore the best-by-validation candidate among those discovered within B metric calls (num_metric_calls_by_discovery
<= B). The run must have used at least B calls. This script reconstructs that pool for one run, and scores on the
600-item gold set the seed program, the selected program, the five best other candidates by validation score and five
others drawn at random from the pool.

Usage: python gepa_budget.py --run G_trec_n16_s1 --budget 1000   -> results/runs/GB1000_trec_n16_s1.json
"""
import argparse
import json
import os
import pickle
import random
import re
import time

try:
    import resource
    _s, _h = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (_h, _h))
except (ImportError, ValueError, OSError):
    pass

import dspy

from gepa_study import NOTHINK, build
from tasks import split_pool_v2

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "runs")
GLOGS = os.path.join(HERE, "..", "results", "gepa_logs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--task_url", default="http://localhost:8100")
    ap.add_argument("--task_model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--window", type=int, default=0, help="also include candidates discovered up to budget+window calls")
    a = ap.parse_args()
    t0 = time.time()
    m = re.match(r"([GSR])_(\w+?)_n(\d+)_s(\d+)$", a.run)
    kind, task_name, n_val, seed = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
    st = pickle.load(open(os.path.join(GLOGS, a.run, "gepa_state.bin"), "rb"))
    if st["total_num_evals"] < a.budget:
        raise RuntimeError(f"{a.run}: only {st['total_num_evals']} metric calls < budget {a.budget}")
    disc = st["num_metric_calls_by_discovery"]
    pool = [i for i in range(len(st["program_candidates"])) if disc[i] <= a.budget + a.window]
    val = {i: sum(st["prog_candidate_val_subscores"][i].values()) / len(st["prog_candidate_val_subscores"][i])
           for i in pool}
    sel = max(pool, key=lambda i: val[i])  # first maximum, as GEPA's best_idx
    others = [i for i in pool if i not in (0, sel)]
    top = sorted(others, key=lambda i: -val[i])[:a.k]
    rest = [i for i in others if i not in top]
    random.Random(11 + seed).shuffle(rest)
    chosen = [0, sel] + top + rest[:a.k]

    task, prog, to_ex, out_field = build(task_name)
    gold, _ = split_pool_v2(task, 600)
    goldx = [to_ex(ex) for ex in gold]
    max_tok = 1024 if task_name == "gsm8k" else 256
    dspy.configure(lm=dspy.LM(f"openai/{a.task_model}", api_base=a.task_url + "/v1", api_key="local",
                              temperature=0.0, max_tokens=max_tok, extra_body=NOTHINK, num_retries=10))

    def score_pred(ex, pred):
        o = getattr(pred, out_field, None)
        return task.score(ex.raw, "" if o is None else str(o))

    # unparseable answers are wrong answers (score 0, as in GEPA's own metric); never abort on them
    ev = dspy.Evaluate(devset=goldx, metric=lambda g, p, t=None: score_pred(g, p), num_threads=a.threads,
                       display_progress=False, failure_score=0.0, provide_traceback=False, max_errors=10**9)
    cands = []
    for i in pool:
        rec = dict(idx=i, parent=st["parent_program_for_candidate"][i], val_score=val[i], discovery_calls=disc[i],
                   instructions=st["program_candidates"][i], gold_acc=None, gold_bits=None,
                   role=("seed" if i == 0 else "selected" if i == sel else "top" if i in top else
                         "random" if i in chosen else None))
        if i in chosen:
            p = prog.deepcopy()
            for name, pred in p.named_predictors():
                if name in st["program_candidates"][i]:
                    pred.signature = pred.signature.with_instructions(st["program_candidates"][i][name])
            r = ev(p)
            bits = "".join(str(int(s)) for _, _, s in r.results)
            rec.update(gold_acc=sum(map(int, bits)) / len(bits), gold_bits=bits)
        cands.append(rec)
    by = {c["idx"]: c for c in cands}
    out = dict(run=a.run, budget=a.budget, task=task_name, n_val=n_val, seed=seed, n_candidates=len(pool),
               best_idx=sel, candidates=cands, seed_gold=by[0]["gold_acc"], seed_val=by[0]["val_score"],
               best_val=by[sel]["val_score"], best_gold=by[sel]["gold_acc"], total_calls_run=st["total_num_evals"],
               elapsed=time.time() - t0, final_artifact=by[sel]["instructions"])
    tag = f"{kind}B{a.budget}" + (f"w{a.window}" if a.window else "")
    json.dump(out, open(os.path.join(RUNS, f"{tag}_{task_name}_n{n_val}_s{seed}.json"), "w"), indent=1)
    print(f"[{a.run}@{a.budget}] pool={len(pool)} seed_gold={out['seed_gold']:.3f} sel_val={out['best_val']:.3f} "
          f"sel_gold={out['best_gold']:.3f}", flush=True)


if __name__ == "__main__":
    main()
