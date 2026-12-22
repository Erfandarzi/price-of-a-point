"""Self-improvement loop over a natural-language artifact (system instruction).

One generation:
  1. Proposer (an LLM) sees the incumbent artifact + a few failures drawn from the
     selection set D and writes K candidate artifacts.
  2. Each candidate is scored item-by-item on D (paired with the incumbent).
  3. An acceptance rule decides whether the best-measured candidate replaces the
     incumbent.
Every artifact that ever becomes incumbent (and, in oracle mode, every candidate) is
also scored on a disjoint gold set G that the loop never sees.

All model calls are greedy for the solver, so an (artifact, item) pair is scored once
and cached; runs that revisit the same artifact reuse its scores.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import time

import numpy as np

import accept as acc_rules
from llm import LLM, run
from tasks import TASKS, split_pool, split_pool_v2

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")

PROPOSER_SYSTEM = "You are an expert prompt engineer who improves instructions for a smaller language model."

PROPOSER_TEMPLATE = """A small language model is given the following INSTRUCTION as its system prompt and then solves one task input.

TASK: {task_desc}

CURRENT INSTRUCTION:
<<<
{artifact}
>>>

Here are inputs where the model made mistakes with the current instruction:
{failures}

Write an improved INSTRUCTION that will make the model more accurate on this task in general (not only on these examples). You may add strategies, rules, definitions, or output-format requirements. Keep it under {max_words} words.
Return only the new instruction between <<< and >>>."""


def h(text):
    return hashlib.sha1(text.encode()).hexdigest()[:12]


class Scorer:
    """Scores artifacts on items via the solver LLM, with per-artifact memoization."""

    def __init__(self, task, solver):
        self.task, self.solver = task, solver
        self.mem = {}  # (artifact_hash, item_id) -> (score, output)

    def score(self, artifacts, items):
        reqs, keys = [], []
        for a in artifacts:
            ah = h(a)
            for ex in items:
                if (ah, ex["id"]) not in self.mem:
                    reqs.append((a, self.task.user(ex), 0))
                    keys.append((ah, ex))
        if reqs:
            outs = run(self.solver.batch(reqs, max_tokens=self.task.max_tokens))
            for (ah, ex), o in zip(keys, outs):
                self.mem[(ah, ex["id"])] = (self.task.score(ex, o), o)
        return [np.array([self.mem[(h(a), ex["id"])][0] for ex in items], dtype=np.int8) for a in artifacts]

    def output(self, artifact, ex):
        return self.mem[(h(artifact), ex["id"])][1]


def extract_artifact(text, max_words=180):
    """Return the instruction between <<< and >>>; None if missing, truncated, or too long."""
    i = text.find("<<<")
    if i < 0:
        return None
    rest = text[i + 3:]
    # small models often close the block with a second "<<<" instead of ">>>"; either counts,
    # but a closing marker is required (its absence means the output was truncated)
    ends = [p for p in (rest.find(">>>"), rest.find("<<<")) if p >= 0]
    if not ends:
        return None
    body = rest[:min(ends)].strip()
    if len(body) < 5 or len(body.split()) > max_words:
        return None
    return body


def propose(proposer, task, scorer, incumbent, D, d_scores, K, rng, gen, run_seed, n_fail=4, max_words=120,
            max_rounds=5):
    """Draw proposals until K distinct valid candidates exist (or max_rounds is reached)."""
    fails = [ex for ex, s in zip(D, d_scores) if s == 0]
    cands, seen = [], {incumbent}
    for rnd in range(max_rounds):
        need = K - len(cands)
        if need <= 0:
            break
        reqs = []
        for k in range(need):
            sample = rng.sample(fails, min(n_fail, len(fails))) if fails else []
            ftxt = "\n\n".join(
                f"Input: {task.user(ex)[-600:]}\nModel output: {scorer.output(incumbent, ex)[:300]}\nCorrect answer: {ex['answer']}"
                for ex in sample) or "(no mistakes found)"
            user = PROPOSER_TEMPLATE.format(task_desc=task.describe(), artifact=incumbent, failures=ftxt,
                                            max_words=max_words)
            seed = hash((run_seed, gen, k)) % (2**31) if rnd == 0 else hash((run_seed, gen, k, rnd)) % (2**31)
            reqs.append((PROPOSER_SYSTEM, user, seed))
        outs = run(proposer.batch(reqs, max_tokens=400, temperature=0.9))
        for o in outs:
            a = extract_artifact(o, max_words=int(1.5 * max_words))
            if a and a not in seen:
                cands.append(a)
                seen.add(a)
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="trec")
    ap.add_argument("--solver_url", default="http://localhost:8081")
    ap.add_argument("--solver_tag", default="qwen2.5-1.5b-q8")
    ap.add_argument("--proposer_url", default="http://localhost:8082")
    ap.add_argument("--proposer_tag", default="qwen2.5-3b-q6")
    ap.add_argument("--solver_model", default=None, help="model name field (vLLM)")
    ap.add_argument("--proposer_model", default=None)
    ap.add_argument("--conc", type=int, default=32, help="max concurrent solver requests")
    ap.add_argument("--n", type=int, default=64, help="selection set size")
    ap.add_argument("--K", type=int, default=4, help="candidates per generation")
    ap.add_argument("--T", type=int, default=20, help="generations")
    ap.add_argument("--rule", default="greedy")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--fresh", action="store_true", help="resample D every generation")
    ap.add_argument("--n_gold", type=int, default=1000)
    ap.add_argument("--oracle", action="store_true", help="score every candidate on gold")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=0,
                    help="per-generation evaluation budget B; >0 enables resolution matching (n, K adapt)")
    ap.add_argument("--rm_c", type=float, default=1.0)
    ap.add_argument("--n_min", type=int, default=16)
    ap.add_argument("--n_max", type=int, default=1024)
    ap.add_argument("--out", default=None)
    ap.add_argument("--init_file", default=None, help="start from this instruction instead of the task's seed")
    ap.add_argument("--gold_v2", action="store_true", help="fresh gold set disjoint from the v1 gold set")
    ap.add_argument("--fail_pool", type=int, default=0,
                    help="if >0, proposer failures come from a fixed feedback pool of this size (not from D)")
    ap.add_argument("--prior_key", default=None, help="key into results/pilot_priors.json for rule=pilot")
    args = ap.parse_args()

    task = TASKS[args.task]()
    if args.gold_v2:
        gold, rest = split_pool_v2(task, args.n_gold)
    else:
        gold, rest = split_pool(task, args.n_gold)  # gold split is fixed across seeds
    rng = random.Random(args.seed)
    key = os.environ.get("REMOTE_LLM_KEY")  # bearer token of our own remote vLLM server, if any
    solver = LLM(args.solver_url, args.solver_tag, concurrency=args.conc, model_name=args.solver_model,
                 api_key=key if args.solver_url.startswith("https") else None)
    proposer = LLM(args.proposer_url, args.proposer_tag, concurrency=max(8, args.conc // 4),
                   model_name=args.proposer_model,
                   api_key=key if args.proposer_url.startswith("https") else None)
    scorer = Scorer(task, solver)
    prior = None
    if args.rule == "pilot":
        prior = json.load(open(os.path.join(RESULTS, "pilot_priors.json")))[args.prior_key]
    rule = acc_rules.make(args.rule, alpha=args.alpha, prior=prior)

    F = []
    if args.fail_pool:
        F = rng.sample(rest, args.fail_pool)
        fids = {ex["id"] for ex in F}
        rest = [ex for ex in rest if ex["id"] not in fids]
    order = rng.sample(rest, min(len(rest), max(args.n_max, args.n)))  # fixed order; D is a prefix
    n_cur, K_cur = args.n, args.K
    if args.budget:
        K_cur = max(1, args.budget // n_cur)
    D = order[:n_cur]
    inc = open(args.init_file, encoding="utf-8").read().strip() if args.init_file else task.seed_artifact
    inc_d = scorer.score([inc], D)[0]
    inc_g = scorer.score([inc], gold)[0]
    tag = args.out or f"{args.task}_{args.rule}_n{args.n}_K{args.K}_T{args.T}{'_fresh' if args.fresh else ''}{'_oracle' if args.oracle else ''}_s{args.seed}"
    os.makedirs(os.path.join(RESULTS, "runs"), exist_ok=True)
    log = {"args": vars(args), "gens": [], "artifacts": {h(inc): inc},
           "D_ids": [ex["id"] for ex in D], "gold_ids": [ex["id"] for ex in gold], "F_ids": [ex["id"] for ex in F],
           "seed_dbits": "".join(map(str, inc_d.tolist())), "seed_gbits": "".join(map(str, inc_g.tolist()))}
    evals = len(D)  # solver evaluations charged to the loop (gold scoring is free)
    print(f"[{tag}] gen 0 proxy={inc_d.mean():.3f} gold={inc_g.mean():.3f}", flush=True)
    t0 = time.time()
    for gen in range(1, args.T + 1):
        if args.fresh:
            D = rng.sample(rest, args.n)
            inc_d = scorer.score([inc], D)[0]
            evals += len(D)
        rec_inc = {"inc_h": h(inc), "inc_dbits": "".join(map(str, inc_d.tolist())),
                   "inc_gbits": "".join(map(str, inc_g.tolist()))}
        if hasattr(rule, "gen"):
            rule.gen = gen
        if F:
            inc_f = scorer.score([inc], F)[0]
            cands = propose(proposer, task, scorer, inc, F, inc_f, K_cur, rng, gen, args.seed)
        else:
            cands = propose(proposer, task, scorer, inc, D, inc_d, K_cur, rng, gen, args.seed)
        rec = {"gen": gen, "n_cands": len(cands), "cands": [], "n": len(D), "K": K_cur, **rec_inc}
        if args.fresh:
            rec["D_ids"] = [ex["id"] for ex in D]
        if cands:
            c_d = scorer.score(cands, D)
            evals += len(cands) * len(D)
            c_g = scorer.score(cands, gold) if args.oracle else [None] * len(cands)
            for a, sd, sg in zip(cands, c_d, c_g):
                log["artifacts"][h(a)] = a
                rec["cands"].append({
                    "h": h(a),
                    "dbits": "".join(map(str, sd.tolist())),
                    "gbits": None if sg is None else "".join(map(str, sg.tolist())),
                    "dhat": float(sd.mean() - inc_d.mean()),
                    "disc": float(np.mean(sd != inc_d)),
                    "dgold": None if sg is None else float(sg.mean() - inc_g.mean()),
                })
            choice = rule.decide(inc_d, c_d, rec["cands"])
            rec["accepted"] = choice is not None
            if choice is not None:
                new = cands[choice]
                new_g = c_g[choice] if args.oracle else scorer.score([new], gold)[0]
                rec["accepted_h"] = h(new)
                rec["true_delta"] = float(new_g.mean() - inc_g.mean())
                inc, inc_d, inc_g = new, c_d[choice], new_g
        else:
            rec["accepted"] = False
        if args.budget and hasattr(rule, "estimates") and rule.estimates() is not None:
            mu_h, s2_h, v_h = rule.estimates()
            rec["est"] = {"mu": mu_h, "s2": s2_h, "v": v_h}
            n_new = int(np.clip(args.rm_c * v_h / max(s2_h, 1e-8), args.n_min, min(args.n_max, args.budget)))
            if args.rule == "ebs":  # safeguarded schedule: warm up 3 generations, at most double n per step
                n_new = n_cur if gen < 3 else min(n_new, 2 * n_cur)
            if n_new > len(D):  # grow the nested selection set; re-score incumbent on new items
                D = order[:n_new]
                inc_d = scorer.score([inc], D)[0]
                evals += n_new - n_cur
                n_cur = n_new
            K_cur = max(1, args.budget // n_cur)
        rec.update(proxy=float(inc_d.mean()), gold=float(inc_g.mean()), evals=evals,
                   elapsed=time.time() - t0)
        log["gens"].append(rec)
        print(f"[{tag}] gen {gen} cands={len(cands)} acc={rec['accepted']} proxy={rec['proxy']:.3f} "
              f"gold={rec['gold']:.3f} evals={evals} t={rec['elapsed']:.0f}s", flush=True)
        with open(os.path.join(RESULTS, "runs", tag + ".json"), "w", encoding="utf-8") as f:
            json.dump(log, f)
    log["final_artifact"] = inc
    with open(os.path.join(RESULTS, "runs", tag + ".json"), "w", encoding="utf-8") as f:
        json.dump(log, f)


if __name__ == "__main__":
    main()
