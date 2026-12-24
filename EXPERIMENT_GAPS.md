# The biggest evidence gap in each of the three papers

23 December 2026, updated 24 December. The next step for the first two papers is in `NEXT_RUN_C02.md`. Where the two files differ, that one counts.

| Paper | Biggest gap | What closes it |
|---|---|---|
| Constant Share | Its 4% rule is barely tested at the largest workload. At 262,144 calls, 56 of 466 runs reach 4% and none goes past 10%. | 80 loops of 160 rounds |
| Version Routing | 79% of the lead across the 11 pools comes from Qwen2.5 1.5B on classification, where a linear classifier does better still. With Qwen3.5 4B, the strongest solver in the pools, the lead is gone once all versions are in, though it is 2.1 points inside single searches. | The same loops, with stronger solvers and harder tasks |
| Exit Testing | It has never run live around an optimizer that people use, only around simple loops with solvers of 1.5B to 7B. | GEPA and MIPROv2, with and without the exit test |

## 1. Constant Share

- **Runs:** 4 tasks, 2 solvers, 10 seeds. 64 selection questions, 4 rewrites a round, 160 rounds. A run makes 41,024 checks, 15.6% of 262,144 calls, and passes 4% in round 41.
- **Main test:** correct answers at 262,144 calls, stopping at 4% against all 160 rounds.
- **It can fail:** if accuracy grows with an elasticity of 5%, stopping wins by about 6%. At 14% it loses by about 6%.

## 2. Version Routing

- **Runs:** the loops above, plus 20 loops of 25 rounds for each task and solver, because long loops keep few versions. A pool counts for the main result if it has more than 64 (the first plan asked for 128).
- **Solvers:** two model families other than Qwen, the stronger one at least as accurate as Qwen3.5 4B.
- **Tasks:** TREC and MMLU-Pro for the main test, GSM8K and code for a second one.
- **Main test:** routing over all kept versions against the single best one. Both choose from the same 600 questions and are tested on at least 3,000 others.
- **New opponent:** the same labelled questions as retrieved examples in the prompt.

## 3. Exit Testing

- **Runs:** GEPA and MIPROv2 on 4 tasks, 2 solvers, 12 seeds, so 96 matched sets for each optimizer.
- **Three arms with equal calls:** the optimizer as it ships, the optimizer with an exit test on fresh questions, the optimizer with those questions added to its validation set.
- **Main test:** runs that end below their start, second arm against third.

## Where to start

The code is in this repository: `selfimprove.py`, `gepa_study.py` and `mipro_study.py` in `live/code`, with `RUNBOOK_H100.md` for the GPU setup. MMLU-Pro and code still have to be added as tasks. MMLU-Pro repeats some questions, so drop the repeats before the split. The loops take about 7 million model calls. Write the predictions down and date them before the first run, and report every run.
