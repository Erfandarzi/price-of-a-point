# Results from the GPU runs (summary, 22 Dec 2026)

Eight studies ran on an H100. Four had protocols and decision rules frozen before any model call: the
Lean replication, a 24-run pilot on where to spend checks, the scale study, and the study of an
improver rewriting itself. The other four are exploratory: a rerun of the scale study with a more
tolerant parser, and three proof experiments. An earlier version of this file described all eight as
frozen in advance, which was wrong. The raw records (model responses, labels, caches, adapters) are
kept private. The archive's 3,142 checksums verify, and the Lean comparison below was recomputed
independently from its per-run table.

## The measures we set out to test, and where each stands

| Measure | Question | Evidence |
|---|---|---|
| Price of a real point | how many checks per held-out point, as the score rises | public logs of five systems (`RESULTS.md`); GPU scale study below |
| Carrying cost | extra inference every future query pays | public logs; GPU runs in tokens and estimated FLOPs |
| Lifetime price and break-even volume | setup compute plus volume times per-query compute | first measured in the GPU scale study below |
| Inflation and regression risk | reported vs real gain; chance of shipping something worse | public logs; all three GPU selection studies |
| Acceleration | does the improver get better at improving | one-rewrite test only; not yet answerable |

## Lean replication (32 runs, Qwen2.5-1.5B, TREC and Banking77, seeds 201 to 208)

| Policy | Checks | Mean held-out gain (points) | Runs ending below the seed | Median query tokens |
|---|---:|---:|---:|---:|
| Standard | 107,808 | +7.22 | 15 / 32 | 493 |
| Stop early | 51,152 | +6.77 | 13 / 32 | 461 |
| Re-test everything | 153,708 | +9.60 | 0 / 32 | 418 |
| Lean | 89,552 | +9.09 | 0 / 32 | 418 |
| Lean, no fallback to the seed | 89,552 | +7.02 | 13 / 32 | |

Lean beat the standard loop by +1.88 points [+0.35, +3.54] and never shipped a version worse than the
seed (0 of 32, against 15 of 32). Four of the five frozen predictions passed; the cost prediction
failed, because Lean used 83% of the standard loop's checks rather than at most 35%. The whole
advantage comes from keeping the starting version when nothing beats it on fresh items: on
Banking77 Lean returned the seed in all 16 runs and gained 4.7 points over the standard loop, while on
TREC the standard loop was 0.9 points ahead. Removing the fallback costs 2.1 points and brings back 13
regressions.

## Scale study (216 runs: Qwen2.5-1.5B, SmolLM2-1.7B, Qwen2.5-7B; AG News, CommonsenseQA, Emotion)

Real gains from self-improvement were close to zero: the best policy, verification, beat the
starting prompt by 17 correct answers out of 31,104. Doubling the check budget from 512 to 1,024 made
search worse (−0.23 points [−0.44, −0.04]) and changed the others by less than 0.1 point. A
pre-registered adaptive rule that chooses between search and verification lost to fixed verification
by 0.51 points, with a simultaneous interval excluding zero. Removing the fallback to the seed cost
1.05 points and raised the risk of shipping something worse by 28 percentage points. Over half of
the proposals (1,800 of 3,240) were malformed and copied their parent.

The same study gives the first lifetime-price measurement, in estimated forward FLOPs from the token
counts of all 287,976 calls:

| Doubling the check budget | Change in accuracy (points) | Extra setup TFLOPs | Change per future answer (GFLOPs) | Points per extra setup PFLOP |
|---|---:|---:|---:|---:|
| Search | −0.23 | 329 | +2.1 | −0.68 |
| Verification | +0.04 | 304 | −4.9 | +0.14 |
| Mixed | +0.09 | 310 | +5.2 | +0.30 |
| Adaptive | −0.18 | 325 | −1.4 | −0.54 |

At the margin, a petaFLOP of extra self-improvement bought at most a third of a point, and for search
it lost points. Verification chose slightly cheaper prompts, so its extra setup would be repaid after
about 62,000 future uses, but its quality change is within noise, so no reliable break-even is shown.

## Improving the improver (one rewrite; Qwen2.5 1.5B, 7B, 14B; coding, proofs, planning)

The improver rewrote its own instruction once (E1) and was compared with the original (E0) on the
same targets. E1 solved 137 of 648 against 126 for E0, a difference of +1.7 points [−0.8, +4.2], and
−0.5 against simple defaults. The one significant cell (14B coding) disappears when the answer parser
accepts prose around a correct expression, so it reflects answer format, not better programs. One
rewrite cannot measure acceleration, which needs several independent lineages over at least two
generations.

Within the same study, a small weight update gave the largest gain at no extra per-query cost: a
LoRA fine-tune on 16 examples gained 11.6 points [7.4, 15.7] over direct answering, against 7.4 for
feedback-guided retries and 3.2 for a plain second attempt, which roughly double the tokens per item.
This is the comparison Paper 2 plans at scale.

## Proofs

Whole-proof generation is at a floor: one success in 720 model-condition evaluations. In exploratory
follow-ups with a menu of legal steps and a local checker, the 14B model solved 15 of 24, but training on its own verified
proofs did not change unaided performance.

## What this means for the papers

The data support a focused claim: at open-model scale (1.5B to 14B), self-improvement loops gain
little on held-out items, extra search budget can lower accuracy, and the one reliable lever is
re-testing on fresh items with the starting version kept as a fallback, which removes regressions in
every study where it was tested. They do not support a scaling law, recursive acceleration, or a
general ranking of lifetime compute efficiency. The open question that could change the picture is
acceleration at 32B to 72B, measured with independent lineages and controls.

## Data caveat

The rebuilt Banking77 pool differs from the original authors' pool in 503 of 600 item texts despite
matching ids, so Banking77 numbers from our runs cannot be compared item by item with theirs.
