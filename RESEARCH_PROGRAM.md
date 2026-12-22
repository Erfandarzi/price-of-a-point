# Does self-improvement compound? A research program

Written 22 Dec 2026, after the public-log analysis (`RESULTS.md`, `RESULTS_DEEP.md`) and eight
GPU studies, four of them pre-registered (`RESULTS_H100.md`). This file is the plan for the next round of
experiments. Each study below is written so that it can be run from this repository, has a
prediction that can fail, and turns into a named method or a law if it holds.

## The claim we want to be able to make

Self-improving AI is judged today by how far a system climbs on its own scoreboard. We propose
that every self-improving system should instead report five numbers, measured on items the loop
never saw, and we call this the **RSI scorecard**. Together they answer the question the field
actually cares about: is this system getting better at getting better, or is it plateauing,
bloating and fooling itself?

| Number | Definition | What it detects |
|---|---|---|
| **Real price** *p(s)* | verified checks spent per point of held-out score, as a function of the score *s* reached; summarised by the late-to-early price multiplier *M* = *p*(last two thirds) / *p*(first third) | plateau |
| **Carrying cost** *c* | extra inference per future query, input plus output, in tokens and in forward FLOPs (2 × parameters × tokens) | bloat |
| **Lifetime price** *L(Q)* | discovery compute *D* plus *Q* × per-query compute; *Q\** is the query volume at which two methods' lifetime prices cross | which way of improving is cheapest for a given deployment |
| **Regression risk** *r* and **inflation** *ι* | *r* = share of runs whose shipped version is worse than the start on held-out items; *ι* = reported gain / real gain | self-deception |
| **Acceleration** *α* | on a fresh task family, the checks a generation-*t* improver needs to gain *k* real points, divided by the checks the generation-0 improver needs; *α* < 1 means the improver got better at improving | recursion, the defining property of RSI |

The first four have now been measured on five public systems and three new GPU studies, and they
agree: real gains mostly arrive early and then cost 8–16 times more per point on TREC, instructions grow about 24×,
loops overstate their gains, and the one reliable lever is re-testing on fresh items with the
starting version kept as a fallback. The fifth, acceleration, has never been measured properly by
anyone. Measuring it, and pricing the alternatives to prompt loops, is what makes this
field-defining rather than another audit.

## How every study is run

Predictions, the primary comparison, the smallest effect that would count, the seeds and the
item splits are written into a `PREREG_<study>.md` file and committed **before** the first run, so
the commit hash timestamps them. Selection, re-test and evaluation items come from disjoint splits,
and an overlap audit checks for duplicate question texts across splits (the GPU runs found one on
TREC). Every run is reported, including failures. Costs are logged per call: input tokens, output
tokens, model size, and for training runs the training tokens, so that FLOPs can be computed for
every arm. At least two model families are used wherever the claim is general (Qwen2.5 plus
Llama or SmolLM2). Banking77 items from our rebuilt pool are not comparable with the original
authors' items (503 of 600 texts differ), so new Banking77 results stand on their own.

## Study 1. Lean RSI: a drop-in wrapper that dominates the standard loop

**Diagnosis from the GPU runs.** Lean v1 beat the standard loop by +1.9 points and removed every
regression (0 of 32 runs below the start, against 15 of 32), but it used 83% of the standard
loop's checks instead of the predicted 35% or less. Stopping was not the problem: the stop rule
alone used 47% of the checks. The re-test was: re-testing every distinct kept version on 300 fresh
items added 36% of the standard loop's budget. Re-testing only the two endpoints used 65% and lost
0.3 points. So the fix is a cheaper re-test, not an earlier stop.

**Method (Lean RSI).** Three parts, one per failure mode found in the logs.

1. *Stop when the price spikes.* Stop at the first of: five consecutive rejected generations, or
   the loop's own checks per accepted selection-set point exceeding 5× its value over the first
   third of the budget. Both use only information the loop sees.
2. *Race the re-test.* Put the seed and the kept versions into successive halving on fresh items:
   score all on a small batch, drop the worse half, double the batch, repeat until one remains or
   the re-test budget (fixed at 15% of the standard budget) is spent. The seed is never dropped
   before the final round, and a challenger replaces it only if it beats it by a margin *m* fixed
   in the pre-registration.
3. *Ship the shortest near-tie.* Among versions within 1 point of the best on the final re-test
   batch, ship the one with the fewest tokens.

**Predictions.** Against the standard loop, on the same seeds: total checks at most 40%; held-out
gain no more than 0.5 points lower (non-inferiority); regression risk at most 1 in 32; median
query tokens no higher; and on a task where improvement is possible (TREC, GSM8K) a gain at least
equal to standard.

**How to run.** First offline at no cost: replay parts 1 to 3 on the 664 public loop runs with
`scripts/lean_offline.py` as the starting point (re-test on the even half of the gold items,
evaluate on the odd half), and on the 32 GPU runs where per-version re-test vectors are stored.
If the offline replay meets the predictions, confirm live with 32 new runs (seeds 301 to 308,
TREC, GSM8K and Banking77, n = 16 and 64) using `live/code/selfimprove.py`.

**If it holds:** Lean RSI is a short wrapper for any loop (prompt optimizers, Darwin Gödel
Machine style code agents, autoresearch) that cuts verification compute by more than half and
removes regressions. That is the method row of the main table.

## Study 2. Compact RSI: charging rent for every added token

**Bet.** Loops accept any change that raises the selection score, so prompts grow without
limit. Charging each change for the tokens it adds, and inserting a compression proposal every
five generations (rewrite the current version shorter; accept if the selection score does not
drop), will cut the carrying cost several-fold at no loss of held-out score. The public logs show
longer edits are not generally worse on held-out items (except on Banking77), so the prediction
is about cost, and accuracy is a non-inferiority test.

**Method.** Accept a candidate only if Δselection − λ × Δtokens > 0, with λ fixed in the
pre-registration from the exchange rate observed in the logs (about 10 tokens per held-out point).

**Predictions.** Final carrying cost at most one third of the standard loop's at equal checks;
held-out score within 1 point; fewer late flips per accepted change (the treadmill measure of
`scripts/treadmill.py`).

**How to run.** Two arms, standard and compact, 16 runs each on TREC and GSM8K, same seeds,
equal check budgets. Combine with Lean RSI as a third arm if Study 1 has passed.

## Study 3. Does self-improvement accelerate, and does it switch on with scale?

This is the headline study. Every result so far comes from models of 14B parameters or fewer,
and the only test of an improver improving itself was a single rewrite, which cannot measure
acceleration.

**Design.** An *improver* is the model plus the instruction it uses to propose changes (the
editor). A *lineage* starts from the generation-0 editor and, at each generation, runs the
improvement loop on a set of training task families, then rewrites its own editor instruction
from the results; the rewrite is kept only if it raises improvement on development task families.
After each generation, the frozen editor is evaluated by running the same fixed-budget loop on
held-out task families never used in the lineage, recording checks to the first *k* real points
and gain at a fixed budget. Acceleration *α*(*t*) compares generation *t* with generation 0 on the
same held-out families.

**Controls**, each run as its own lineage: a frozen editor given the same number of turns (rules
out practice effects in evaluation); a shuffled-scorecard lineage whose editor rewrites see
scores permuted across candidates (tests whether the improvement signal matters); a random-rewrite
lineage; and fixed strong interventions (feedback retries, a small LoRA) as reference points.

**Scale.** Qwen2.5 at 1.5B, 7B, 14B, 32B and 72B, plus one other family at two sizes. 72B in BF16
needs about 145 GB, so two 80 GB GPUs or one with FP8 weights. At least three independent lineages
per size, at least three generations each, and at least six held-out task families, drawn from
independently maintained sources (coding with hidden tests, math with exact answers, text
classification, planning). Size the number of lineages from a pilot that estimates the
between-lineage variance, as the GPU handoff recommends.

**Predictions, written as two competing hypotheses.** H3a (threshold): *α* at generation 3 is
below 0.8 for at least one size of 32B or more and above 0.9 for all sizes of 7B or less, and the
shuffled-scorecard control shows no acceleration. H3b (no acceleration): *α* stays within
[0.9, 1.1] at every size. The pre-registration fixes 0.8 as the smallest effect that counts.

**If it holds:** either *The scale threshold of recursive self-improvement* or *Self-improvement
does not compound, even at 72B*. Both are results the field does not have.

## Study 4. Prompts or weights? The lifetime price and its break-even volume

**Bet.** Prompt loops are the cheapest way to find the first points and the most expensive to
carry; weight updates cost more to find and almost nothing to carry. There is a query volume *Q\**
beyond which a weight update is cheaper over a deployment's life, and it can be estimated early.
The GPU workflow study already points this way: a LoRA fine-tune on 16 examples gained 11.6
points at no extra per-query cost, more than feedback retries (7.4) or a second attempt (3.2).

**Arms**, on the same model, tasks and held-out items: the prompt loop with Lean RSI; GRPO with
the task checker as a 0/1 reward and early stopping on a validation split; and self-training (the
model's own verified answers as LoRA training data, STaR-style). Log discovery FLOPs (training at
6 × parameters × tokens, inference at 2 × parameters × tokens, checks included) and per-query FLOPs.

**Predictions.** The prompt loop has the lowest discovery cost to its first 2 points; the weight
arms have the lowest carrying cost; the weight arms solve held-out items that no prompt in any
prompt-loop run solved; *Q\** between the prompt loop and the best weight arm exists and its
estimate from the first third of each run lies within a factor of 2 of the final value.

**If it holds:** *The lifetime price of self-improvement: when to edit prompts and when to edit
weights*, with a decision rule practitioners can use.

## Study 5. Compile RSI: evolve, compile into weights, evolve again

**Bet.** The best prompt a loop finds can be distilled into a small LoRA adapter on the same
model, by training the model without the prompt to reproduce its outputs with the prompt on
unlabeled queries (context distillation; Askell et al. 2021, Snell et al. 2022). The compiled model
keeps most of the gain with almost no added tokens, and a second round of prompt improvement on top
of it reaches gains the first round could not, because it starts from a stronger and shorter base.

**Predictions.** The compiled model keeps at least 90% of the prompt's held-out gain with at most
10% of its added tokens; a second round adds at least 1 point beyond the first round's best on
TREC or GSM8K; three evolve-compile cycles give a gain per cycle that does not shrink (which would
be a weight-level form of acceleration and links to Study 3).

**How to run.** Take the best prompts from the GPU Lean runs, generate teacher outputs on the
training pool, fit rank-8 LoRA adapters as in the GPU workflow study, then rerun the loop from the
compiled model with a fresh seed instruction.

## Order and what counts as a hit

Study 1 comes first because its offline test costs nothing and it completes Paper 1's main
table. Study 3 is the headline and should start as soon as a pilot sizes it. Studies 4 and 5 are
Paper 2. A study is a hit if its pre-registered primary prediction passes on fresh seeds; it is
still publishable if it fails, because the prediction, split and failure criterion were fixed
in advance. If Study 1 hits, Paper 1 becomes *the RSI scorecard and Lean RSI*. If Study 3 hits
either way, it leads the next paper.
