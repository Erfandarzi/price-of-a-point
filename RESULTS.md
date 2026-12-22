# Results so far (Hu & Tang records, 2026-12-21)

Data: the 686 loop runs and 1,538 accepted updates released with arXiv 2610.09239, every
item scored on a separate 600-item gold set. Runs were split by hash into an exploration
half (338) and a sealed half (348). Predictions for the sealed half were written in
`PREREG_sealed_half.md` before it was opened, and are scored below exactly as written.
Scripts are in `scripts/`; per-run and per-update tables in `results/`.

**Correction, 22 Dec 2026.** The released records store `evals` as a running total of checks,
and four scripts (`hu_tang_measures.py`, `stopping_rules.py`, `lean_offline.py`,
`h3_explore.py`) summed it again every generation, so later checks were counted many times.
An independent audit of the GPU replication found this; the scripts are fixed and every number
below that involves checks has been recomputed. The corrected values are smaller savings and a
smaller late price; the direction of every confirmed finding is unchanged. Old values, for the
record: TREC late price 38–61× (now 10–17×), patience stop saving 78% (now 58%), price-based stop
43% (now 25%), Lean 25% of checks (now 71%). The equal-budget comparison S2 is withdrawn: with
correct counts the 16-item runs never reach 2,000 checks, so the budgets it compared did not
exist. Carrying cost, inflation, the treadmill and every held-out gain are unaffected.

## Confirmed on the sealed half

**Carrying cost (P3, passes).** Greedy loops grow their instruction a median 23.9-fold
(exploration: 9–29-fold by task). 15% of sealed runs end with a longer prompt and a lower
held-out score than their seed (exploration 18%). Across exploration runs with a real gain,
each held-out point added a median 10.2 prompt tokens to every future query (95% CI 9.3–11.0).
Still to check: the added tokens as a share of each query's full input, which includes the
label list and the message.

**The price of a real point rises steeply after the first third of the budget.** On TREC it
holds in every configuration on both halves: 83–89% of the final held-out gain arrives in the
first third of generations, and each further held-out point then costs 10–17 times as many
verified checks (sealed half; exploration 10–18 times). Over all tasks the pre-registered
predictions held in 7 of 9 configurations for both P1 (gains early) and P2 (price at least
10 times higher). They were stated for every configuration, so **both strictly fail**. The
misses: GSM8K with 256 selection items (7 runs; only 33% of the gain early, price about the same
early and late), and Banking77 with 16 items (71% of the gain early and a 5-fold price rise,
against a total gain of +0.4 points, which is within noise).

**Carrying cost relative to the whole query.** Each query sends the instruction (the
evolving artifact) plus a fixed template. The instruction text a loop adds raises the input
per query by a median 79% on TREC, 189% on GSM8K and 5% on Banking77, where the 77-label
list dominates (`scripts/carrying_share.py`; message lengths are dataset-mean estimates,
because the release does not bundle the texts).

**Stopping early (S1, passes).** A rule the loop can apply from its own logs, stop after
five consecutive generations with no accepted update, saves 58% of verified checks for a
mean held-out change of −0.90 points (95% CI −1.28 to −0.52) against the full budget, on the
sealed half; exploration gave 57% and −0.85. On Banking77 it costs nothing (+0.18 points),
because later accepted updates there are net harmful. A rule based on the loop's own price
per selection-set point saves 25% for −0.34 points. (`scripts/stopping_rules.py`)

## Withdrawn

**S2, at equal budget a larger selection set beats more generations.** This comparison rested
on the miscounted checks described above. With correct counts the 16-item runs end below 2,000
checks, so no equal-budget comparison with the larger sets exists in these records, and the
prediction is withdrawn rather than scored. (`scripts/equal_budget.py`)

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
| Patience stop only | +7.21 | −0.92 [−1.22, −0.64] | 43% | 110 | 14% |
| Re-test every kept version, then ship the best | +8.75 | +0.62 [+0.44, +0.82] | 133% | 104 | 4% |
| Lean: patience stop + re-test | +7.77 | −0.37 [−0.70, −0.05] | 71% | 88 | 3% |
| Lean, shortest prompt within 1 point | +7.71 | −0.43 [−0.75, −0.11] | 71% | 80 | 2% |

By task, Lean vs the standard loop: Banking77 +0.69 [+0.38, +1.03] at 58% of the checks;
GSM8K +1.05 [+0.22, +1.86] at 74%; TREC −1.48 [−2.01, −0.99] at 78%. Re-testing before
shipping beats the standard loop on all three tasks, at about a third more checks. The re-test,
not the loop, is now the larger cost, which matches the GPU replication (Lean at 83% of the
standard loop's checks).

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

**H3, early net leverage forecasts later gains: not supported.** Coefficient +0.002, 95% CI
[−0.018, +0.022]; within-configuration Spearman mean −0.07, positive in 35% of configurations.
Not tested on the sealed half. The likely reason is the finding above: most runs make no
held-out gain after the first third, so there is little later gain to forecast.

## Limits

One group's prompt-optimization loops, small Qwen models, three classification and math
tasks. GSM8K re-evaluation flips about 9% of items, so its item-level results are noisy.
Banking77 gains are near zero, which makes its ratios unstable. Gains-come-early is partly
anticipated by Hu & Tang's own first-generation analysis and by a 2026 meta-analysis finding
gains shrink by round three; the measured size of the price jump is what this adds.
