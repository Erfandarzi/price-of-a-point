"""Second optimizer: DSPy MIPROv2, instruction-only, instrumented with the held-out set (round-2 R3: generality).

MIPROv2 (Opsahl-Ong et al., 2024) proposes K candidate instructions with a prompt model (grounded in a summary of
the training data, the program and random tips), then searches over them with Bayesian optimization, scoring each
trial on the validation set, and returns the program with the best validation score. We run it instruction-only (no
demonstrations) with full validation-set evaluation in every trial (minibatch=False), so that the returned program
is the best of the evaluated candidates on the n_val validation items. Same task and prompt models, data splits
(training pool of 256, validation set nested across n_val for a seed) and gold set as the GEPA study.

Usage: python mipro_study.py --task trec --n_val 16 --seed 1 --out M_trec_n16_s1
Writes results/runs/<out>.json with the validation and held-out scores of the seed program, the returned program and
up to `k_gold` other evaluated candidates.
"""
import argparse
import json
import os
import random
import time

import dspy
from dspy.teleprompt import MIPROv2

from gepa_study import NOTHINK, build
from tasks import split_pool_v2

try:
    import resource
    _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (_hard, _hard))
except (ImportError, ValueError, OSError):
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "runs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--n_val", type=int, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--K", type=int, default=16, help="num_candidates (instructions proposed)")
    ap.add_argument("--trials", type=int, default=24)
    ap.add_argument("--k_gold", type=int, default=4, help="other evaluated candidates scored on the gold set")
    ap.add_argument("--n_train", type=int, default=256)
    ap.add_argument("--task_url", default="http://localhost:8100")
    ap.add_argument("--refl_url", default="http://localhost:8200")
    ap.add_argument("--task_model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--refl_model", default="Qwen/Qwen3.8-27B-FP8")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    task, prog, to_ex, out_field = build(a.task)
    gold, rest = split_pool_v2(task, 600)
    rng = random.Random(1000 + a.seed)
    idx = list(range(len(rest)))
    rng.shuffle(idx)
    train = [to_ex(rest[i]) for i in idx[:a.n_train]]
    val = [to_ex(rest[i]) for i in idx[a.n_train:a.n_train + a.n_val]]  # same nested sets as the GEPA study
    goldx = [to_ex(ex) for ex in gold]
    max_tok = 1024 if a.task == "gsm8k" else 256
    task_lm = dspy.LM(f"openai/{a.task_model}", api_base=a.task_url + "/v1", api_key="local", temperature=0.0,
                      max_tokens=max_tok, extra_body=NOTHINK, num_retries=10)
    prompt_lm = dspy.LM(f"openai/{a.refl_model}", api_base=a.refl_url + "/v1", api_key="local", temperature=1.0,
                        max_tokens=4096, extra_body=NOTHINK, num_retries=10)
    dspy.configure(lm=task_lm)

    def metric(g, p, trace=None):
        o = getattr(p, out_field, None)
        return float(task.score(g.raw, "" if o is None else str(o)))

    opt = MIPROv2(metric=metric, prompt_model=prompt_lm, task_model=task_lm, max_bootstrapped_demos=0,
                  max_labeled_demos=0, auto=None, num_candidates=a.K, num_threads=a.threads, seed=a.seed,
                  init_temperature=1.0, track_stats=True, max_errors=10**9)
    optimized = opt.compile(prog.deepcopy(), trainset=train, valset=val, num_trials=a.trials, minibatch=False,
                            requires_permission_to_run=False, fewshot_aware_proposer=False)

    def instr(p):
        return [pr.signature.instructions for pr in p.predictors()]

    def evaluate(p, devset):
        ev = dspy.Evaluate(devset=devset, metric=metric, num_threads=a.threads, display_progress=False,
                           failure_score=0.0, provide_traceback=False, max_errors=10**9)
        bits = "".join(str(int(s)) for _, _, s in ev(p).results)
        return sum(map(int, bits)) / len(bits), bits

    # distinct evaluated candidates (by instruction text) with MIPRO's validation score
    seen = {}
    for c in getattr(optimized, "candidate_programs", []) or []:
        key = json.dumps(instr(c["program"]))
        if key not in seen or c["score"] > seen[key]["mipro_val"]:
            seen[key] = dict(program=c["program"], mipro_val=float(c["score"]))
    seed_key, sel_key = json.dumps(instr(prog)), json.dumps(instr(optimized))
    rest = [k for k in seen if k not in (seed_key, sel_key)]
    random.Random(7 + a.seed).shuffle(rest)
    head = [seed_key] if sel_key == seed_key else [seed_key, sel_key]
    order = head + rest
    progs = {k: v["program"] for k, v in seen.items()}
    progs.update({seed_key: prog, sel_key: optimized})
    cands = []
    for j, key in enumerate(order):
        p = progs[key]
        v, vbits = evaluate(p, val)  # cached calls: identical to the scores MIPRO saw
        role = "+".join(r for r, k in (("seed", seed_key), ("selected", sel_key)) if k == key) or "other"
        rec = dict(role=role, instructions=instr(p), val_score=v, val_bits=vbits,
                   mipro_val=seen.get(key, {}).get("mipro_val"), gold_acc=None)
        if j < len(head) + a.k_gold:
            g, gbits = evaluate(p, goldx)
            rec.update(gold_acc=g, gold_bits=gbits)
        cands.append(rec)
    out = dict(args=vars(a), n_distinct_candidates=len(seen), candidates=cands, elapsed=time.time() - t0,
               final_artifact=instr(optimized))
    json.dump(out, open(os.path.join(RUNS, f"{a.out}.json"), "w"), indent=1)
    s = [c for c in cands if "seed" in c["role"]][0]
    b = [c for c in cands if "selected" in c["role"]][0]
    print(f"[{a.out}] distinct={len(seen)} seed val/gold={s['val_score']:.3f}/{s['gold_acc']:.3f} "
          f"sel val/gold={b['val_score']:.3f}/{b['gold_acc']:.3f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
