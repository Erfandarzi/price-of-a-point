"""Truncate a completed full-budget GEPA run (G_*.json) at B metric calls from its candidate records.

The saved JSON of a full-budget run lists every candidate with its discovery count, its validation scores and, for the
gold-scored subset (seed, selected, 12 best and 12 random others at the full budget), its gold accuracy. The program
GEPA would have returned with budget B is the best-by-validation candidate discovered within B calls (first maximum,
as in gepa_budget.py). Writes results/runs/GT{B}_{task}_n{n}_s{seed}.json in the format of gepa_budget.py; raises if
the selected candidate has no gold score.

Usage: python gepa_truncate.py --budget 2000 [--window 6]
"""
import argparse
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "runs")

ap = argparse.ArgumentParser()
ap.add_argument("--budget", type=int, required=True)
ap.add_argument("--window", type=int, default=0)
ap.add_argument("--tasks", default="trec,banking77")
ap.add_argument("--task_url", default=None, help="score selected candidates that lack a gold score (as gepa_budget.py)")
ap.add_argument("--task_model", default="Qwen/Qwen3.5-4B")
ap.add_argument("--threads", type=int, default=32)
a = ap.parse_args()


def score(task_name, instructions, a):
    import dspy
    from gepa_study import NOTHINK, build
    from tasks import split_pool_v2
    task, prog, to_ex, out_field = build(task_name)
    gold, _ = split_pool_v2(task, 600)
    goldx = [to_ex(ex) for ex in gold]
    dspy.configure(lm=dspy.LM(f"openai/{a.task_model}", api_base=a.task_url + "/v1", api_key="local", temperature=0.0,
                              max_tokens=1024 if task_name == "gsm8k" else 256, extra_body=NOTHINK, num_retries=10))

    def metric(g, p, t=None):
        o = getattr(p, out_field, None)
        return task.score(g.raw, "" if o is None else str(o))
    ev = dspy.Evaluate(devset=goldx, metric=metric, num_threads=a.threads, display_progress=False, failure_score=0.0,
                       provide_traceback=False, max_errors=10**9)
    p = prog.deepcopy()
    for name, pred in p.named_predictors():
        if name in instructions:
            pred.signature = pred.signature.with_instructions(instructions[name])
    return "".join(str(int(s)) for _, _, s in ev(p).results)

for p in sorted(glob.glob(os.path.join(RUNS, "G_*_n*_s*.json"))):
    m = re.match(r"G_(\w+?)_n(\d+)_s(\d+)\.json", os.path.basename(p))
    task, n, seed = m.group(1), int(m.group(2)), int(m.group(3))
    if task not in a.tasks.split(",") or n == 16:
        continue
    d = json.load(open(p))
    if d.get("total_metric_calls", 0) < a.budget:
        print(f"skip {p}: {d.get('total_metric_calls')} calls < {a.budget}")
        continue
    for c in d["candidates"]:  # full-budget JSONs store instructions as a list; single-predictor programs ("self")
        if isinstance(c["instructions"], list):
            assert len(c["instructions"]) == 1, p
            c["instructions"] = {"self": c["instructions"][0]}
    pool = [c for c in d["candidates"] if c["discovery_calls"] <= a.budget + a.window]
    sel = max(pool, key=lambda c: c["val_score"])  # first maximum in index order
    if sel.get("gold_acc") is None:
        if not a.task_url:
            print(f"MISSING {p}: selected candidate {sel['idx']} at B={a.budget} has no gold score")
            continue
        sel["gold_bits"] = score(task, sel["instructions"], a)
        sel["gold_acc"] = sum(map(int, sel["gold_bits"])) / len(sel["gold_bits"])
        sel["gold_scored_here"] = True
    seed_c = d["candidates"][0]
    cands = [dict(idx=c["idx"], parent=c.get("parents"), val_score=c["val_score"], discovery_calls=c["discovery_calls"],
                  instructions=c["instructions"], gold_acc=c.get("gold_acc"), gold_bits=c.get("gold_bits"),
                  role="seed" if c["idx"] == 0 else "selected" if c is sel else None) for c in pool]
    best_pos = [i for i, c in enumerate(cands) if c["idx"] == sel["idx"]][0]
    out = dict(run=f"G_{task}_n{n}_s{seed}", budget=a.budget, task=task, n_val=n, seed=seed, n_candidates=len(pool),
               best_idx=best_pos, candidates=cands, seed_gold=seed_c["gold_acc"], seed_val=seed_c["val_score"],
               best_val=sel["val_score"], best_gold=sel["gold_acc"], total_calls_run=d.get("total_metric_calls"),
               final_artifact=sel["instructions"], truncated_from="full-budget JSON")
    tag = f"GT{a.budget}" + (f"w{a.window}" if a.window else "")
    json.dump(out, open(os.path.join(RUNS, f"{tag}_{task}_n{n}_s{seed}.json"), "w"), indent=1)
    print(f"{tag} {task} n{n} s{seed}: pool={len(pool)} sel={sel['idx']} val={sel['val_score']:.3f} gold={sel['gold_acc']:.3f}")
