# Deeper analyses on existing logs (exploratory, 2026-12-21)

Everything in this file is exploratory. The Hu & Tang records have already been used for the
confirmatory tests in `RESULTS.md`, and the HyperAgents archives were already used for the
price curves there. No model was called; every number below was produced by a script in
`scripts/` run on the released logs.

## 1. Two populations under the ceiling (Hu & Tang loops; `scripts/two_populations.py`)

**Question.** When a loop stops gaining held-out points, is the rest out of the model's reach,
or does the loop keep trading the same contested items back and forth?

**Method.** Within each task and solver model (sizes and backends never pooled), every gold
item id is followed across all runs whose gold set holds it and across every incumbent of each
run (664 runs; every item appears in at least 27 runs). An item is *locked* if no incumbent of
any run ever solves it, in the *band* if it flips in at least 20% of the runs that hold it,
*always-solved* if the seed solves it in at least 90% of runs and it is not in the band, and
*remainder* otherwise. Late flips (after the first third of generations) are scored against
classes recomputed without the run itself, so a run cannot put its own items in the band;
chance is the share of the run's items in each class, and the noise-only band is the band
expected if every flip were re-evaluation noise at the measured flip rate.

| Task | Solver | Runs | Locked | Band (noise-only) | Always | Remainder | Locked share of unsolved, seed → end | Unsolved at end, not locked | Late flips in band (chance) | Late flips in locked (chance) |
|---|---|---|---|---|---|---|---|---|---|---|
| Banking77 | 1.5B llama.cpp | 30 | 27.2% | 21.0% (0.0%) | 28.8% | 23.0% | 46.7% → 46.7% | 31.0% | 46.3% (19.4%) | 3.2% (28.0%) |
| Banking77 | 1.5B vLLM | 123 | 26.7% | 14.4% (0.0%) | 30.2% | 28.7% | 35.0% → 35.0% | 40.5% | 49.5% (16.0%) | 2.8% (24.8%) |
| Banking77 | 7B vLLM | 27 | 23.3% | 9.3% (0.0%) | 59.3% | 8.0% | 64.5% → 65.1% | 12.5% | 63.4% (9.0%) | 3.2% (23.8%) |
| Banking77 | 4B vLLM | 28 | 14.7% | 30.7% (0.0%) | 45.7% | 9.0% | 41.9% → 42.3% | 20.0% | 81.9% (30.3%) | 2.3% (14.9%) |
| GSM8K | 1.5B vLLM | 114 | 1.8% | 64.1% (34.9%) | 28.0% | 6.1% | 2.8% → 2.9% | 34.9% | 86.7% (62.5%) | 0.1% (1.4%) |
| TREC | 1.5B llama.cpp | 57 | 20.0% | 54.5% (0.0%) | 0.3% | 25.2% | 22.2% → 28.1% | 51.2% | 87.1% (53.8%) | 0.9% (20.4%) |
| TREC | 1.5B vLLM | 144 | 17.9% | 54.7% (0.0%) | 0.5% | 26.9% | 14.1% → 20.1% | 55.0% | 87.3% (55.1%) | 0.4% (16.6%) |
| TREC | 7B vLLM | 113 | 11.0% | 47.8% (0.0%) | 22.9% | 18.3% | 12.3% → 17.4% | 40.7% | 81.5% (48.9%) | 0.5% (10.2%) |
| TREC | 4B vLLM | 28 | 4.2% | 68.3% (0.0%) | 18.8% | 8.7% | 11.4% → 12.2% | 29.9% | 89.2% (67.6%) | 0.9% (4.4%) |

Class shares are of the group's items; the two "unsolved" columns are medians over runs; 1.5B
and 7B are Qwen2.5, 4B is Qwen3.5.

**Result.** On TREC the ceiling is mostly not locked items. Items that no incumbent ever
solves make up 12–28% of what a TREC run leaves unsolved, while a median 30–55% of all gold
items end a run unsolved even though some incumbent of some run solved them. On Banking77 the
locked share is larger, 35–65% of the unsolved, and it barely changes between seed and end,
whereas on TREC it rises (14.1% to 20.1% for 1.5B vLLM) as the loop takes the reachable items.
Late churn falls on a fixed contested population. On Banking77 the band holds 9–30% of a
run's items but takes 46–82% of its late flips (2.4–7.1 times chance); on TREC it holds 49–68%
and takes 82–89% (1.3–1.7 times chance). Items never solved in any other run take 0.4–3.2% of
late flips against 4–28% expected at random. The band is not re-evaluation noise on TREC or
Banking77, where noise alone puts no item in it, but on GSM8K noise alone would put 34.9% of
items in the band against 64.1% observed, so GSM8K's classes are largely noise.

**Does a larger model solve the locked items?** GEPA runs (Qwen3.5-4B task model, 27B
reflector) share gold sets with the V2 loop series.

| Loop group | Locked items (of 600) | GEPA seed solves: locked / all items | Any GEPA candidate solves: locked / all items | Locked and never solved by GEPA |
|---|---|---|---|---|
| Banking77, 1.5B vLLM | 131 | 22.1% / 64.2% | 80.2% / 95.0% | 26 |
| TREC, 1.5B vLLM | 76 | 17.1% / 49.2% | 94.7% / 99.0% | 4 |
| TREC, 7B vLLM | 46 | 10.9% / 49.2% | 93.5% / 99.0% | 3 |
| Banking77, 4B vLLM (same model as GEPA) | 88 | 1.1% / 64.2% | 67.0% / 95.0% | 29 |
| TREC, 4B vLLM (same model as GEPA) | 25 | 0.0% / 49.2% | 80.0% / 99.0% | 5 |
| GSM8K, 1.5B vLLM (one GEPA run) | 6 | 16.7% / 94.8% | 33.3% / 97.7% | 4 |

Most items locked for the 1.5B and 7B loops are within reach of some GEPA prompt (80–95%),
and the GEPA seed, which uses the same one-line instruction as the loops, solves 11–22% of
them. This does not isolate model size. With the same 4B model and the same one-line
instruction, the loop harness scores 51.0% (Banking77) and 27.0% (TREC) where GEPA's harness
scores 64.2% and 49.2%, so the two harnesses differ. The same-model rows point the same way:
GEPA prompts solve 67% (Banking77) and 80% (TREC) of the items the 4B loops never solved,
while the GEPA seed solves almost none of them. "Locked" therefore means locked for a given
model, harness and proposer, not unsolvable; only 3–5 TREC and 26–29 Banking77 items per
group are locked and also never solved by any GEPA candidate.

**Caveats.** Gold sets are not sampled per seed: each task and solver group has one or two
600-item gold sets shared by whole experiment series, so which runs see an item is tied to
the series (different n, K, acceptance rules, a 14B proposer in V2s, and two different seed
instructions for 4B). Locked shares fall as a group gains runs (27 to 144 here), so they are
not comparable across groups. The band depends on its threshold: at 10% instead of 20% it
holds 65.9% of TREC 1.5B vLLM items, at 33% it holds 43.2% (Banking77 1.5B vLLM: 27.3% and
5.2%). The 4B noise floor was never measured; the 7B vLLM rate stands in for it. "Any GEPA
candidate" is a union over many gold-scored candidates.

## 2. Treadmill on HyperAgents: prediction, written before any computation

Written 2026-12-21 21:41 EST, before any HyperAgents item-level history was read or computed.

**Prediction.** Main exps runs (flat price) have a lower late revisit share relative to
chance than the parentselect and transfercont families (vertical price).

Operationalization, fixed now. Along each run's sequence of deployed agents (the fully
evaluated node with the best train accuracy so far, as in `scripts/hyperagents_price.py`),
a flip is a validation question whose pass/fail state differs between two consecutive
distinct deployed agents; a late flip is one where the later agent comes after the first
third of the run's generations. Revisit share is the share of late flips on questions that
had already flipped earlier in the run; chance share is, at each late flip, the share of the
run's validation questions already flipped, averaged over late flips. Both are pooled over
the late flips of all runs in a family, and the measure is their ratio (revisit / chance).
The prediction holds if the ratio for exps (main) is lower than the ratio for each of
parentselect/random, parentselect/modify and transfercont. If the deployed sequence changes
too rarely after the first third to give late flips in most runs of a family, the same
measures are also computed along consecutive parent->child pairs in generation order, and
that comparison is reported alongside.

Added 21:50 EST after inspecting validation-set sizes, before computing any flip statistic:
15 of the 25 main exps runs (dgm_*, hyp_wo_oe_*, hyp_wo_selfimp_*) only ever score agents on
10 validation questions, the other 10 runs on 100, so the main family is also reported split by
validation-set size. The prediction is still judged on the whole family, as written above.

### 2. Result (`scripts/hyperagents_treadmill.py`)

**Question.** Does the family whose price stays flat go back and forth over the same
held-out questions less than the families whose price goes vertical?

**Method.** Runs, domains and the deployed agent are exactly those of
`scripts/hyperagents_price.py` (same 64 runs), and the measures are as fixed above. The
fallback rule was triggered, because only 11 of 25 main runs have any late flip, so the
parent→child version is reported alongside. Ratio CIs resample runs (2,000 draws).

| Family (price jump, from `hyperagents_price.py`) | Runs | Late changes per run | Runs with no late change | Late flips per change | Late flips per net question gained | Revisit | Chance | Ratio [95% CI] | Parent→child ratio [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| exps, main (1.5×) | 25 | 0.80 | 56% | 23.45 | 6.1 | 30.5% | 26.5% | 1.15 [0.83, 1.51] | 1.01 [1.00, 1.03] |
| main, 100 validation questions | 10 | 1.70 | 20% | 27.18 | 6.4 | 30.7% | 26.7% | 1.15 [0.84, 1.49] | 1.01 [1.00, 1.03] |
| main, 10 validation questions | 15 | 0.20 | 80% | 2.33 | 1.4 | 14.3% | 8.6% | 1.67 (7 late flips) | 1.03 [1.00, 1.67] |
| parentselect, random (8×) | 5 | 0.80 | 40% | 22.00 | 4.4 | 50.0% | 38.4% | 1.30 [1.06, 2.15] | 1.04 [1.01, 1.07] |
| parentselect, modify (39×) | 5 | 1.60 | 20% | 33.00 | 12.0 | 45.1% | 44.9% | 1.00 [0.78, 1.59] | 1.02 [1.01, 1.05] |
| transfer (1.9×) | 18 | 0.67 | 67% | 13.83 | 2.8 | 53.0% | 36.6% | 1.45 [0.91, 2.80] | 1.45 [1.28, 1.67] |
| transfercont (14×) | 11 | 1.27 | 36% | 20.93 | 11.7 | 81.6% | 50.5% | 1.61 [1.40, 2.00] | 1.14 [1.10, 1.18] |

**Result: the prediction fails as written.** The main family's ratio, 1.15, is below
parentselect/random (1.30) and transfercont (1.61) but above parentselect/modify (1.00), the
family with the steepest price jump, and the intervals of main, random and modify overlap.
Along parent→child pairs the order is the predicted one (main 1.01, modify 1.02, random 1.04,
transfercont 1.14), but there the chance share is already 84–96%, because almost every
validation question flips somewhere among hundreds of pairs, so the measure is saturated and
only transfercont stands apart. On the deployed sequence, revisiting is above chance in
transfercont and parentselect/random, while main and parentselect/modify, the flattest and the
steepest price curves, are both indistinguishable from chance, so going in circles does not
explain why one price curve stays flat and the others do not. Outside the
prediction, late churn per net question gained is highest in the two steepest families
(modify 12.0, transfercont 11.7, against 6.1 for main), but random, at 8×, churns least of
the four (4.4), so this does not line up with the price jump either. Most of the main
family's late activity comes from its 100-question runs (462 of its 469 late flips); 80% of
its 10-question runs never change the deployed agent after the first third.

**Caveats.** Domain is confounded with family: main and parentselect score paper review,
transfer and transfercont score IMO grading. The parentselect families have five runs each.
Outside the random-parent runs, validation results influenced parent choice, so validation is
not fully held out. Flips are counted on 100 (or 10) questions, so shares move in coarse
steps. The thirds here are cut on node position, not on the deployed trajectory used for the
price figures. Chance is computed once per transition, before it; `scripts/treadmill.py`
updates the "already flipped" set inside a transition, which inflates its chance share on the
Hu & Tang data from 31.7% to 35.7% pooled (`scripts/treadmill_chance_check.py`), so its
revisit-above-chance result there is slightly understated, not overstated.

## 3. Bloat vs leverage (Hu & Tang accepted updates; `scripts/bloat_leverage.py`)

**Question.** Do accepted updates that lengthen the instruction more break more held-out
items and buy less net held-out leverage?

**Method.** The 1,447 accepted updates of the 664 runs (548 runs have at least one) from
`results/updates.csv`, with outcomes in items of the 600-item gold set, net of expected
re-evaluation flips. Breaks and net leverage are regressed on the length change, per +100
characters (about 25 tokens) or per doubling, with run fixed effects, the selection-set gain
the loop saw as a control, and 95% CIs clustered by run. Specification A is exactly that; B
adds starting gold accuracy, log starting length and generation; C is A without each run's
first update, which starts from the seed instruction, a one-line instruction in every series
except the 4B SL runs (38% of updates).

| Task | Spec | Breaks per +100 chars | Net leverage per +100 chars | Net leverage per doubling | Updates (runs) |
|---|---|---|---|---|---|
| All | A | +0.68 [+0.07, +1.28] | +0.87 [−0.13, +1.87] | +1.41 [−0.18, +2.99] | 1,283 (384) |
| All | B | +0.05 [−0.69, +0.78] | +0.37 [−0.66, +1.39] | +1.71 [−3.03, +6.46] | 1,283 (384) |
| All | C | +0.58 [−0.51, +1.66] | +0.28 [−1.32, +1.89] | −0.17 [−5.49, +5.15] | 738 (223) |
| Banking77 | A | +4.03 [+2.34, +5.72] | −3.21 [−6.08, −0.33] | −3.40 [−7.00, +0.21] | 217 (82) |
| Banking77 | B | +3.41 [+1.11, +5.72] | −2.34 [−3.96, −0.71] | −8.57 [−12.95, −4.19] | 217 (82) |
| Banking77 | C | +2.78 [−1.49, +7.06] | −2.84 [−5.33, −0.35] | −8.20 [−15.20, −1.20] | 82 (29) |
| GSM8K | A | +1.15 [−0.26, +2.56] | +0.96 [−1.05, +2.97] | −0.55 [−3.80, +2.71] | 206 (70) |
| GSM8K | B | −1.65 [−3.06, −0.23] | +1.91 [−0.10, +3.93] | +4.72 [−1.71, +11.15] | 206 (70) |
| GSM8K | C | +0.16 [−1.64, +1.95] | +1.92 [−1.15, +4.99] | +2.17 [−6.49, +10.84] | 99 (33) |
| TREC | A | +0.02 [−0.62, +0.67] | +1.46 [+0.24, +2.67] | +3.63 [+1.72, +5.53] | 860 (232) |
| TREC | B | +0.18 [−0.69, +1.05] | +0.34 [−0.85, +1.54] | +3.13 [−4.30, +10.56] | 860 (232) |
| TREC | C | +0.47 [−0.84, +1.77] | +0.14 [−1.80, +2.08] | +0.27 [−7.13, +7.68] | 557 (161) |

Runs with a single update carry no within-run information and drop out of the fixed-effects
fits.

**Result.** There is no general bloat penalty. Updates usually lengthen the instruction (81%
of them, by a median 135 characters), and pooled over tasks a longer update breaks slightly
more items in A (+0.68 per 100 characters, +1.43 [+0.54, +2.33] per doubling), but the
association vanishes once starting accuracy, length and generation are controlled or once
the updates that start from the seed are dropped, and net leverage is never related to length
pooled. Banking77 is the exception: in all three specifications each extra 100 characters
goes with 2.3–3.2 fewer net held-out items, and with more breaks (significant in A and B),
which fits the earlier finding that half of Banking77's accepted updates are net harmful.
TREC shows no break cost in any specification, and its positive length–leverage association
in A disappears in B and C. GSM8K changes sign between specifications. Comparing growing and
shrinking updates within the same run, growing ones look better pooled (+12.27 [+6.31,
+18.37] items of net leverage, 193 runs), but that is entirely the first update from the seed:
without it the difference is +0.12 [−5.57, +5.76] for net leverage and +1.15 [−2.06, +4.37]
for breaks (139 runs), and no task differs from zero.

**Caveats.** This is observational. The proposer chooses length and content together, so a
long rewrite may differ in kind from a short edit; run fixed effects remove differences between
runs but not that. The selection-set gain control is the loop's own noisy estimate. GSM8K
re-evaluation flips about 9% of items, so its coefficients are noisy, and the Banking77 result
rests on 82 runs whose held-out gains are near zero.
