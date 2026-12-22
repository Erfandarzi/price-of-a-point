"""GEPA case study: a widely used reflective prompt optimizer, instrumented with a held-out set.

GEPA (Agrawal et al., 2025; DSPy implementation, dspy.GEPA) evolves the instruction of a DSPy program. It proposes
rewrites by reflecting on minibatches of training examples with textual feedback, and keeps a pool of candidates
selected on a validation set that is reused throughout the run (its Pareto set). Here the task model is
Qwen3.5-4B and the reflection model Qwen3.8-27B (both non-thinking). For each task, validation-set size n_val and
seed, GEPA runs with a fixed budget of metric calls, and every candidate it produces is scored on the 600-item gold
set of the confirmatory study, which GEPA never sees. The training (feedback) pool has 256 items, disjoint from the
validation set and the gold set.

Usage: python gepa_study.py --task trec --n_val 64 --seed 1 --budget 4000 --out G_trec_n64_s1
Writes results/runs/<out>.json (with key "final_artifact" on completion) and GEPA state under results/gepa_logs/<out>.
"""
import argparse
import json
import os
import random
import time

import dspy
from dspy.teleprompt import GEPA

from tasks import TASKS, split_pool_v2

try:  # litellm leaks sockets under many threads; the default soft limit of 1024 open files is exhausted mid-run
    import resource
    _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (_hard, _hard))
except (ImportError, ValueError, OSError):
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "runs")
GLOGS = os.path.join(HERE, "..", "results", "gepa_logs")
NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}}


def build(task_name):
    task = TASKS[task_name]()
    if task_name == "gsm8k":
        sig = dspy.Signature("question -> answer", task.seed_artifact)
        prog = dspy.ChainOfThought(sig)
        to_ex = lambda ex: dspy.Example(question=ex["question"], answer=ex["answer"], raw=ex).with_inputs("question")
        out_field = "answer"
    else:
        sig = dspy.Signature("options, question -> label", task.seed_artifact)
        prog = dspy.Predict(sig)
        opts = ", ".join(task.labels)
        to_ex = lambda ex: dspy.Example(options=opts, question=ex["question"], label=ex["answer"],
                                        raw=ex).with_inputs("options", "question")
        out_field = "label"
    return task, prog, to_ex, out_field


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--n_val", type=int, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--budget", type=int, default=4000, help="GEPA max_metric_calls")
    ap.add_argument("--n_train", type=int, default=256)
    ap.add_argument("--task_url", default="http://localhost:18101")
    ap.add_argument("--refl_url", default="http://localhost:18102")
    ap.add_argument("--task_model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--refl_model", default="Qwen/Qwen3.8-27B-FP8")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init_file", default=None, help="JSON {predictor_name: instruction} to start from")
    a = ap.parse_args()
    t0 = time.time()
    task, prog, to_ex, out_field = build(a.task)
    if a.init_file:  # strong start: replace the one-sentence seed instruction(s)
        init = json.load(open(a.init_file, encoding="utf-8"))
        for name, pred in prog.named_predictors():
            if name in init:
                pred.signature = pred.signature.with_instructions(init[name])
    gold, rest = split_pool_v2(task, 600)
    rng = random.Random(1000 + a.seed)
    idx = list(range(len(rest)))
    rng.shuffle(idx)
    train = [to_ex(rest[i]) for i in idx[:a.n_train]]
    val = [to_ex(rest[i]) for i in idx[a.n_train:a.n_train + a.n_val]]  # nested across n_val for a seed
    goldx = [to_ex(ex) for ex in gold]

    max_tok = 1024 if a.task == "gsm8k" else 256
    task_lm = dspy.LM(f"openai/{a.task_model}", api_base=a.task_url + "/v1", api_key="local", temperature=0.0,
                      max_tokens=max_tok, extra_body=NOTHINK, num_retries=10)
    refl_lm = dspy.LM(f"openai/{a.refl_model}", api_base=a.refl_url + "/v1", api_key="local", temperature=1.0,
                      max_tokens=4096, extra_body=NOTHINK, num_retries=10)
    dspy.configure(lm=task_lm)

    def score_pred(ex, pred):
        out = getattr(pred, out_field, None)
        return task.score(ex.raw, "" if out is None else str(out))

    def metric(gold_ex, pred, trace=None, pred_name=None, pred_trace=None):
        s = score_pred(gold_ex, pred)
        if s:
            fb = "Correct."
        else:
            got = getattr(pred, out_field, None)
            fb = f"Incorrect. The correct {out_field} is {gold_ex.raw['answer']}; the program output was {got!r}."
        return dspy.Prediction(score=float(s), feedback=fb)

    log_dir = os.path.join(GLOGS, a.out)
    os.makedirs(log_dir, exist_ok=True)
    opt = GEPA(metric=metric, max_metric_calls=a.budget, reflection_lm=refl_lm, num_threads=a.threads,
               track_stats=True, log_dir=log_dir, seed=a.seed, reflection_minibatch_size=3)
    optimized = opt.compile(prog, trainset=train, valset=val)
    res = optimized.detailed_results
    if max(res.val_aggregate_scores) == 0.0 or len(res.candidates) < 2 and res.total_metric_calls >= a.budget:
        # every validation call failed (e.g. endpoint down) or the budget was burnt without a single proposal:
        # treat as an infrastructure failure so that the queue retries the run instead of recording it
        raise RuntimeError(f"degenerate GEPA run: val scores {res.val_aggregate_scores[:3]}, "
                           f"{len(res.candidates)} candidates, {res.total_metric_calls} calls")

    ev = dspy.Evaluate(devset=goldx, metric=lambda g, p, t=None: score_pred(g, p), num_threads=a.threads,
                       display_progress=False, failure_score=0.0, provide_traceback=False)
    # Gold-score the seed program, the selected program, the 12 best candidates by validation score and 12 others
    # drawn at random (a run with n_val=16 accumulates ~150 candidates; scoring all on 600 items is unaffordable).
    n_all = len(res.candidates)
    order = sorted(range(n_all), key=lambda i: -res.val_aggregate_scores[i])
    chosen = {0, res.best_idx} | set(order[:12])
    others = [i for i in range(n_all) if i not in chosen]
    random.Random(7 + a.seed).shuffle(others)
    chosen |= set(others[:12])
    cands = []
    for i, c in enumerate(res.candidates):
        rec = dict(idx=i, parents=res.parents[i], val_score=res.val_aggregate_scores[i],
                   val_subscores={str(k): v for k, v in res.val_subscores[i].items()},
                   discovery_calls=res.discovery_eval_counts[i],
                   instructions=[p.signature.instructions for p in c.predictors()],
                   gold_acc=None, gold_bits=None, gold_sample=("top" if i in order[:12] else "random")
                   if i not in (0, res.best_idx) else ("seed" if i == 0 else "selected"))
        if i in chosen:
            r = ev(c)
            bits = "".join(str(int(s)) for _, _, s in r.results)
            rec.update(gold_acc=sum(map(int, bits)) / len(bits), gold_bits=bits)
        cands.append(rec)
    out = dict(args=vars(a), n_candidates=len(cands), best_idx=res.best_idx, total_metric_calls=res.total_metric_calls,
               num_full_val_evals=res.num_full_val_evals, candidates=cands,
               seed_gold=cands[0]["gold_acc"], best_val=cands[res.best_idx]["val_score"],
               best_gold=cands[res.best_idx]["gold_acc"], gold_ids=[ex["id"] for ex in gold],
               val_ids=[ex.raw["id"] for ex in val], train_ids=[ex.raw["id"] for ex in train],
               elapsed=time.time() - t0, final_artifact=cands[res.best_idx]["instructions"])
    json.dump(out, open(os.path.join(RUNS, a.out + ".json"), "w"), indent=1)
    print(f"[{a.out}] seed_gold={out['seed_gold']:.3f} best_val={out['best_val']:.3f} best_gold={out['best_gold']:.3f} "
          f"cands={len(cands)} calls={res.total_metric_calls} {out['elapsed']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
