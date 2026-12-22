# Paper 1 plan: the price of the next point

Written 2026-12-21, from `LIT_REVIEW.md` and `DATA_INVENTORY.md` in this folder. Nothing here has been measured yet.

## Title options

1. **The Price of the Next Point: What Self-Improving AI Systems Pay for Real Gains**
2. **What a Real Point Costs: Pricing Self-Improvement on Held-Out Data**
3. **Early Leverage Predicts the Ceiling of Self-Improvement**, if H3 holds; this is the strongest title but the one most dependent on the result.

## The idea in three sentences

Self-improvement papers report how far a loop climbed; we report what each further point of real, held-out score cost, and how fast that price rises, because the score at which the price diverges is the loop's ceiling. Price has two parts, the verified checks spent to find an improvement and the inference cost it adds to every future query, and the second part has not been measured anywhere. The question with a forecast attached is whether the make-up of a loop's early updates, how many held-out tasks they fix for free against how many they break, predicts how steeply its price rises later.

## What is new, and what is not

Held-out score against cumulative cost already exists (Agent Plasticity, 2610.08902; SpecRSI and Janus count evaluation calls; METR's Expenditure Horizon and The RSI Tax count dollars and tokens). Decomposing an update into newly solved items and collateral regressions, net of a re-run noise floor, exists for one system (Li et al., 2612.16674, on DGM-H), and must be credited by name. Three things are ours: the marginal price as a function of score reached, counted in verified checks, computed identically on every public archive; the carrying-cost term; and the forecast in H3. The paper uses the differentiating sentences in `LIT_REVIEW.md`, section B.

## Hypotheses and what would falsify them

**H1, inflation.** The price of the next point measured on the selection set understates the held-out price, and the gap widens as score rises, so held-out ceilings arrive earlier than reported curves imply. Falsified if selection-set and held-out price curves coincide within their confidence bands.

**H2, carrying cost.** Accepted improvements add per-query inference cost that grows over a run, and counting it changes how methods rank against each other. Falsified if carrying cost stays flat or never changes a ranking.

**H3, early leverage forecasts the ceiling.** Net leverage of a run's first third of accepted updates predicts the steepness of its held-out price rise over the remaining two thirds, across runs, beyond what the early price slope and early score already predict. This is stated as a forecast on purpose: price per point is roughly checks per update divided by net points per update, so a same-period correlation would be partly an identity. Falsified if the out-of-sample incremental prediction is not positive, with its 95% interval excluding zero.

## Measures

**Price of the next point.** Verified checks spent between reaching held-out score s and s + 1 point, against s, with bootstrap intervals over runs. Primary unit: oracle checks, counted from the logs. Secondary: wall-clock time (Hu & Tang), tokens (DGM Polyglot's logged o3-mini calls; HyperAgents transcripts at characters ÷ 4, the authors' own estimate).

**Carrying cost.** Extra inference tokens per future query added by the accepted artifact: instruction length for prompt loops, scaffold and prompt size for harness loops.

**Net leverage.** Per accepted update, held-out tasks newly passing minus newly failing, each minus the expected flip count under re-evaluation of an unchanged system. The flip rate comes from repeated evaluations where they exist (Hu & Tang's 3× re-scoring, flip rate 0.076 on GSM8K; AFlow's 5 repeats per round, about 4%), and is applied symmetrically to wins and breaks (Li et al. subtract it from losses only).

## Data, in order of use

1. **Hu & Tang ancillary records** (local, 14.5 MB): 687 loops, 55,014 candidates, every item scored on the selection set and a separate 600-item gold set, gold before and after 1,558 accepted updates, evaluation counts logged, plus 252 GEPA and MIPROv2 runs. Supports all three hypotheses except token prices.
2. **HyperAgents** (local): 71 runs, about 667k per-question outcomes. Validation is held out only in the five random-parent runs (67 update pairs); elsewhere it doubles as the selection set, which is itself a test of H1. No re-evaluations, so the noise floor is borrowed.
3. **AFlow** (public): the noise-floor anchor and dollar prices per round.
4. **DGM Polyglot** (local): token-priced cross-check on its 49-task held-out set (27 nodes reached it).

autoresearch logs have no per-task outcomes or held-out split; they appear only as a one-metric illustration.

## Figures

1. Price of the next point against held-out score, all systems on one plot, selection-set curves dashed (H1).
2. Carrying cost per query across each run, and the rankings with and without it (H2).
3. Early net leverage against later price steepness, out of sample (H3).

## Timeline

| Dates | Work |
|---|---|
| 22–24 Dec | Unpack the Hu & Tang data; write the measures as one tested module on top of `cladevalue` |
| 26 Dec–3 Jan | Compute all measures on Hu & Tang and HyperAgents; noise floor from Hu & Tang and AFlow |
| 4–8 Jan | H3 forecast test, figures |
| 10 Jan | MATS application, citing the first figure |
| 11–25 Jan | Write; pre-register H3's test before opening the held-out two thirds |
| 1 Feb | arXiv, and the ICLR 2027 Agents in the Wild workshop |

## Risks

The novelty margin is thin outside H3 and the carrying cost; if H3 fails, the paper is a careful measurement study and should say so. Hu & Tang is one group's prompt-optimization setup on small Qwen models, so cross-system claims rest on HyperAgents' 67 clean pairs. Read "Better at Improving?" (OpenReview ZMmJDeDTXk) by hand before writing; it may be an anonymised version of Li et al. or of Waiting for Gödel.
