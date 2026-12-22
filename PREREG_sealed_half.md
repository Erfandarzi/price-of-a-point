# Predictions for the sealed half of the Hu & Tang runs

Written 2026-12-21, before any analysis touched the sealed half (348 runs, assigned by
`sha256(run name)[0] % 2 == 1` in `scripts/hu_tang_measures.py`). Everything below was
developed on the exploration half (338 runs). The sealed half is used once, by
`scripts/when_gains_happen.py results sealed` and the H2 lines of
`scripts/explore_hu_tang.py`, and these predictions are scored as written.

Scope: non-oracle runs with a fixed selection set; configurations (task × selection-set
size n) with at least 5 such runs in the sealed half and a positive mean final held-out gain.

**P1, gains come early.** In every such configuration, at least 75% of the final mean
held-out gain is reached by the end of the first third of generations.

**P2, the price goes vertical.** In every such configuration, the checks spent per held-out
point over the last two thirds of the budget are at least 10 times the first-third price,
or the last two thirds buy no held-out gain at all.

**P3, carrying cost (H2).** Across sealed greedy runs, the median prompt grows at least
5-fold, and at least 10% of all sealed runs end with a longer prompt and a lower held-out
score than their seed.

H3 (early leverage forecasts later gains) failed on the exploration half: coefficient
+0.002, 95% CI [−0.018, +0.022]; within-configuration Spearman mean −0.07. It is not
tested on the sealed half and is reported as an exploratory null.

## Second set, written 2026-12-21 after the exploration-half stopping and budget analyses

These were developed on the exploration half with `scripts/stopping_rules.py` and
`scripts/equal_budget.py`, and are scored once on the sealed half as written.

**S1, stopping early.** The patience rule (stop after 5 consecutive generations with no
accepted update) saves at least 70% of verified checks across all sealed runs, with a mean
held-out change of no worse than -1.5 points against the full budget; on Banking77 alone the
mean change is at least 0.

**S2, buy measurement, not iterations.** On TREC, at an equal budget of 10,000 verified
checks, greedy K = 4 runs with a selection set of at least 64 items have a higher mean
held-out gain than runs with 16 items, and the bootstrap 95% interval of the difference lies
above zero. On GSM8K and Banking77 the n = 256 mean is at least the n = 16 mean (no interval
requirement).
