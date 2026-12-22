# Results so far (Hu & Tang records, 2026-12-21)

Data: the 686 loop runs and 1,538 accepted updates released with arXiv 2610.09239, every
item scored on a separate 600-item gold set. Runs were split by hash into an exploration
half (338) and a sealed half (348). Predictions for the sealed half were written in
`PREREG_sealed_half.md` before it was opened, and are scored below exactly as written.
Scripts are in `scripts/`; per-run and per-update tables in `results/`.

**Correction, 22 Dec 2026.** We misread the released check counter, `evals`, in two ways. It is a
running total, and four scripts summed it again every generation, so later checks were counted
many times; an independent audit of the GPU replication found this. It also leaves one cost out.
In 396 of the 686 runs the editor studies mistakes on a separate pool of labelled items, and the
calls that score each version on that pool are not in the counter. `scripts/checks.py` now handles
both, `tests/test_checks.py` matches it against a replay of the released loop in every generation
of all 686 runs, and every number below that involves checks has been recomputed.

| Quantity | First published | After the first fix | Now |
|---|---|---|---|
| TREC late price, sealed half | 38–61× | 10–17× | 8–16× |
| Settings where the late price is at least 10× (P2) | 7 of 9 | 7 of 9 | 5 of 9 |
| Checks saved by the patience stop (S1) | 78% | 58% | 53% |
| Checks saved by the price-based stop | 43% | 25% | 22% |
| Lean, share of the standard loop's checks | 25% | 71% | 71% |
| Re-testing every kept version, same share | 103% | 133% | 127% |

One verdict changes. S1 needed a saving of at least 70% and therefore fails; it should have been
marked as failed at the first fix. The equal-budget comparison S2 stays withdrawn, and H3, whose
coefficient the first fix had left at its old value, is still null. Carrying cost, inflation, the
treadmill and every held-out gain are unaffected.

## Tested on the sealed half

**Carrying cost (P3, passes).** Greedy loops grow their instruction a median 23.9-fold
(exploration: 9–29-fold by task). 15% of sealed runs end with a longer prompt and a lower
held-out score than their seed (exploration 18%). Across exploration runs with a real gain,
each held-out point added a median 10.2 prompt tokens to every future query (95% CI 9.3–11.0).
Still to check: the added tokens as a share of each query's full input, which includes the
label list and the message.

**The price of a real point rises steeply after the first third of the budget.** On TREC the gains
come early in every configuration on both halves: on the sealed half 83–89% of the final held-out
gain arrives in the first third of generations, and each further held-out point then costs 8–16
times as many verified checks (exploration 6–17 times, with no later gain at all in one setting).
Over all tasks, P1 (gains early) held in 7 of 9 configurations and P2 (price at least 10 times
higher) in 5 of 9. They were stated for every configuration, so **both strictly fail**. GSM8K with
256 selection items misses both (7 runs; only 33% of the gain early, price about the same early
and late), and so does Banking77 with 16 items (71% of the gain early and a 3-fold price rise,
against a total gain of +0.4 points, which is within noise). TREC with 16 and with 64 items misses
P2 alone, at 9.8 and 8.3 times.

**Carrying cost relative to the whole query.** Each query sends the instruction (the
evolving artifact) plus a fixed template. The instruction text a loop adds raises the input
per query by a median 79% on TREC, 189% on GSM8K and 5% on Banking77, where the 77-label
list dominates (`scripts/carrying_share.py`; message lengths are dataset-mean estimates,
because the release does not bundle the texts).

**Stopping early (S1, fails on the saving).** A rule the loop can apply from its own logs, stop
after five consecutive generations with no accepted update, saves 53% of verified checks for a
mean held-out change of −0.90 points (95% CI −1.28 to −0.52) against the full budget, on the
sealed half; exploration gave 52% and −0.85. S1 asked for a saving of at least 70%, so it fails.
Its other two parts hold: the loss stays within 1.5 points, and on Banking77 the rule costs
nothing (+0.18 points), because later accepted updates there are net harmful. A rule based on the
loop's own price per selection-set point saves 22% for −0.36 points. (`scripts/stopping_rules.py`)

## Withdrawn

**S2, at equal budget a larger selection set beats more generations.** This comparison rested
on the miscounted checks described above. With correct counts no 16-item run uses more than 2,832
checks, far from the 10,000 the prediction named, so it is withdrawn rather than scored. At 2,000
checks, the largest budget in the table that 16-item runs reach, the two halves disagree about
which size is best on TREC. (`scripts/equal_budget.py`)

## Generality: HyperAgents (`scripts/hyperagents_price.py`)

Deployed agent = the fully evaluated node with the best train accuracy so far; held-out
score = its validation accuracy; checks = all train and validation questions scored.

| Family | Runs | Held-out gain | Share by 1/3 | Price, 1st third → last two thirds |
|---|---|---|---|---|
| exps (main) | 25 | +12.1 pt | 39% | 350 → 514 checks (1.5×) |
| parentselect, random parents (clean) | 5 | +10.8 pt | 80% | 232 → 1,847 (8×) |
| parentselect, modify | 5 | +11.4 pt | 95% | 287 → 11,280 (39×) |
| transfer | 18 | +7.6 pt | 69% | 83 → 155 (1.9×) |
| transfer, continued | 11 | +10.5 pt | 88% | 904 → 12,976 (14×) |

**The early plateau is not universal.** HyperAgents' main runs keep making real gains
through two thirds of the budget at a nearly flat price; three of five families do go
vertical (8–39×). Held-out and reported gains are close in HyperAgents (+12.1 vs +13.4 pt
in the main runs), unlike Hu & Tang's small-selection-set loops. The defensible claim is
that price curves differ sharply between self-improvement setups, which is the
measurement's purpose, not that every loop plateaus early.

## Lean self-improvement, offline prototype (exploratory; `scripts/lean_offline.py`)

Both halves of the Hu & Tang records had already been used, so this needs confirmation in
fresh, controlled runs. The 600 gold items are split by index parity: half A is a fresh
re-test set a method may buy (300 checks per version re-tested), half B is the held-out score,
untouched by every method. 664 non-oracle, fixed-selection-set runs.

| Method | Held-out gain | vs standard (95% CI) | Checks | Tokens/query | Ships worse than seed |
|---|---|---|---|---|---|
| Standard greedy loop, full budget | +8.13 | — | 100% | 126 | 16% |
| Patience stop only | +7.21 | −0.92 [−1.22, −0.64] | 48% | 110 | 14% |
| Re-test every kept version, then ship the best | +8.75 | +0.62 [+0.44, +0.82] | 127% | 104 | 4% |
| Lean: patience stop + re-test | +7.77 | −0.37 [−0.70, −0.05] | 71% | 88 | 3% |
| Lean, shortest prompt within 1 point | +7.71 | −0.43 [−0.75, −0.11] | 71% | 80 | 2% |

By task, Lean vs the standard loop: Banking77 +0.69 [+0.38, +1.03] at 59% of the checks;
GSM8K +1.05 [+0.22, +1.86] at 74%; TREC −1.48 [−2.01, −0.99] at 78%. Re-testing before
shipping beats the standard loop on all three tasks, at about a quarter more checks. Of Lean's
71%, the shortened loop takes 48 and the re-test 23. In the GPU replication the split is 47 and
36, or 83% in all.

## More methods: GEPA, MIPROv2, DGM (no sealed half; exploratory)

`scripts/optimizers_price.py` (GEPA, MIPROv2 from the Hu & Tang release; Qwen3.5-4B task
model with a 27B reflector, so not the same setup as the loops) and `scripts/dgm_price.py`
(DGM SWE-bench; the 60 tasks most nodes share, split 30/30 into selection and held-out halves,
so single-run numbers carry roughly ±9 points of noise).

| Method | Held-out gain | Reported gain | Share by 1/3 | Price jump | Tokens added per query |
|---|---|---|---|---|---|
| GEPA, TREC, 64 items (5 runs) | +21.6 pt | +28.8 pt | 92% | 21× | 3,288 |
| GEPA, TREC, 256 items (5) | +18.1 pt | +19.5 pt | 106% | no later gain | 1,229 |
| GEPA variant S, TREC, 16 items (4) | +1.8 pt | +26.6 pt | 98% | no later gain | 2,612 |
| GEPA, Banking77, 64 items (5) | +2.9 pt | +13.4 pt | 23% | gains spread out | 3,599 |
| MIPROv2, TREC, 256 items (5) | +11.4 pt | +12.1 pt | endpoint only | endpoint only | 328 |
| MIPROv2, Banking77, 16 items (3) | −2.7 pt | +8.3 pt | endpoint only | endpoint only | 266 |
| DGM main, SWE-bench (1 run) | +31.5 pt | +27.4 pt | 82% | 9× | not measured |
| DGM without self-improvement (1) | +10.1 pt | +20.8 pt | 74% | 6× | not measured |
| DGM without the open archive (1) | −3.7 pt | +5.5 pt | — | no real gain | not measured |

GEPA shows the same early plateau on TREC, and a far larger carrying cost: 1,200–3,600
tokens added to every query (a TREC query is about 170 tokens) for real gains similar to the
simple greedy loop, which adds about 150. Small selection sets inflate reports badly in every
method (GEPA variant S: +26.6 reported for +1.8 real; MIPROv2 Banking77: +8.3 for −2.7). DGM's
code agents also buy most of their real gain early, though with a milder price jump, so the
exception is HyperAgents' main runs, not code-editing agents as a class.

## Exploration half only

**Accepted updates churn far more than they gain.** A typical accepted TREC update fixes 55
held-out items and breaks 31; on Banking77 it fixes 26 and breaks 26, and half of Banking77's
accepted updates are net harmful while the loop reported about +3 points for each.

**The reported price of a point understates the real one** by 2 times to infinitely with small
selection sets, converging to about 1 at 256 items on TREC. This restates Hu & Tang's
self-report gap in price terms and is not new on its own.

## Failed

**H3, early net leverage forecasts later gains: not supported.** Coefficient +0.029 later points
per 10,000 checks for each item of early leverage, 95% CI [−0.206, +0.264]; within-configuration
Spearman mean −0.07, positive in 35% of configurations.
Not tested on the sealed half. The likely reason is the finding above: most runs make no
held-out gain after the first third, so there is little later gain to forecast.

## Limits

One group's prompt-optimization loops, small Qwen models, three classification and math
tasks. GSM8K re-evaluation flips about 9% of items, so its item-level results are noisy.
Banking77 gains are near zero, which makes its ratios unstable. Gains-come-early is partly
anticipated by Hu & Tang's own first-generation analysis and by a 2026 meta-analysis finding
gains shrink by round three; the measured size of the price jump is what this adds.
