# Predictions for the fresh live runs (Lean confirmation)

Written 2026-12-21, before any live run beyond a 2-generation timing trial. Developed from
the offline prototype (`scripts/lean_offline.py`, exploratory, 664 released runs).

## Runs

Hu & Tang's open loop code, unchanged (`live/code/selfimprove.py`), greedy acceptance,
K = 4 candidates, T = 25 generations, 600 gold items, on a local llama.cpp server
(Qwen2.5-1.5B-Instruct, Q8_0) used as both solver and proposer. Tasks TREC and Banking77;
selection-set sizes n = 16 and n = 64; seeds 101–108, which the authors never used. That is
32 runs. Any run that crashes is rerun once with the same seed; if it fails again it is
reported and excluded.

## Methods, all computed on the same runs (paired)

Gold items are split by index parity: half A is a re-test set a method may buy (300 checks
per version re-tested), half B is the held-out score and is touched by no method.

- **Standard**: full budget, ship the last incumbent.
- **Stop only**: stop after 5 consecutive generations with no accepted update; ship the incumbent then.
- **Re-test before shipping**: full budget, re-test every distinct incumbent on half A, ship the best.
- **Lean**: patience stop, then re-test the incumbents seen so far on half A, ship the best.
- **Lean, shortest**: as Lean, but among incumbents within 1 point of the best on half A, ship the shortest instruction.

## Predictions (pooled over the 32 runs unless stated)

- **L1, cost.** Lean spends at most 35% of the standard loop's verified checks, re-test checks included.
- **L2, reliability.** Lean ships a version scoring below the seed on half B in fewer runs than the standard loop.
- **L3, re-testing pays.** Re-test before shipping has a mean held-out gain at least that of the standard loop (paired difference ≥ 0).
- **L4, small cost in score.** Lean's mean held-out change against the standard loop is no worse than −1.0 point.
- **L5, carrying cost.** The median per-query tokens (input plus output, counted by the model's own tokenizer) of the instruction Lean ships is no larger than the standard loop's.

Each prediction is scored once, as written, with bootstrap 95% intervals reported beside the
point estimates. A prediction that fails is reported as failed.
