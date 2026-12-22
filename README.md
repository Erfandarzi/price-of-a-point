# The price of the next point

Self-improving AI loops report how far they climbed. This project measures what each real point of
that climb costs: how many verified checks the loop spends per point of held-out score, and how much
extra inference every kept improvement adds to each future query. Paper 1 does this from public run
logs of five systems (prompt-improvement loops, GEPA, MIPROv2, the Darwin Gödel Machine and
HyperAgents) and proposes Lean self-improvement: stop early, re-test the kept versions on fresh
items, and ship the best and shortest. Paper 2 compares the lifetime price of a point across prompt
loops, reinforcement learning and weight updates.

## Status (22 Dec 2026)

Paper 1's log analysis is done, and eight pre-registered studies have run on an H100, including a
32-run replication of Lean and a 216-run scale study with compute costs; `RESULTS_H100.md`
summarises them (the raw GPU records are kept private). `live/results/` holds the five runs finished
on the laptop before the work moved to the GPU. Paper 2 is a plan, with first cost measurements in.

| File | Contents |
|---|---|
| **`RESEARCH_PROGRAM.md`** | **next experiments: the RSI scorecard, Lean RSI, Compact RSI, acceleration and scale, prompts vs weights, Compile RSI** |
| `PLAN.md` | Paper 1 plan: question, hypotheses, measures, timeline |
| `RESULTS.md` | every Paper 1 analysis on the public logs, including failed predictions |
| `RESULTS_DEEP.md` | why loops stall: contested vs unreachable items, treadmill on code agents, edit length |
| `RESULTS_H100.md` | summary of eight pre-registered GPU studies: Lean replication, scale and compute costs, improving the improver |
| `PREREG_sealed_half.md`, `PREREG_live.md` | predictions written before the sealed data and the live runs |
| `PAPER2_PLAN.md` | Paper 2 plan |
| `RUNBOOK_H100.md` | how to continue on a GPU machine |
| `LIT_REVIEW.md`, `DATA_INVENTORY.md` | related work and novelty; what each public log contains |
| `scripts/` | every analysis script |
| `results/` | derived tables (`runs.csv`, `updates.csv`) |
| `live/` | the loop code, rebuilt task pools, the live-run batch script and its results |
| `data/hu_tang/winners_curse_supplement/` | the data supplement of arXiv 2610.09239, packed |

## Quick start

```
git clone https://github.com/Erfandarzi/price-of-a-point && cd price-of-a-point
pip install pandas numpy scipy statsmodels
python data/hu_tang/winners_curse_supplement/unpack_data.py   # restores 1,058 files, SHA-256 checked
python scripts/treadmill.py data/hu_tang/winners_curse_supplement/results   # prints 664 runs
```

Every script takes its input folder as an argument. To run new loops, see `RUNBOOK_H100.md`.

## Data

`data/hu_tang/winners_curse_supplement/` is the released supplement of "The Winner's Curse in LLM
Self-Improvement Loops" (arXiv 2610.09239), redistributed unchanged under its CC BY 4.0 licence;
see its own README. HyperAgents and Darwin Gödel Machine logs are public downloads from those
projects' releases and are not included.
