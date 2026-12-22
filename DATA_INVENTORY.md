# Data inventory for "The price of the next point"

Compiled 21 Dec 2026. Every number below was read from the artifacts themselves (local files, archive member lists, released code, or the downloaded ancillary files), unless it is explicitly attributed to a web survey. "Not found" means we looked and the item does not exist in the public release.

The paper needs two quantities. The *price of the next point* is the number of verified oracle checks (and, where available, FLOPs, tokens or dollars) spent per additional point of held-out score. The *net leverage* of an accepted update is the number of held-out tasks that newly pass minus those that newly fail, each corrected by a noise floor, i.e. the flip rate observed when an unchanged system is re-evaluated. Computing both requires per-task outcomes, a split that is not used for selection, repeated evaluations of an unchanged system, evaluation counts per node, cost logs, and parent–child lineage. The sections below check each source against these requirements.

## 1. Darwin Gödel Machine (DGM), local copy

**Where.** The DGM authors' public Google Drive folder (`1Kcu9TbIa9Z50pJ7S6hH9omzzD1pxIYZC`) holds `swe_results.zip` (1.0 GB compressed, 5.74 GB and 46,130 members uncompressed) and `polyglot_results.tar.gz` (76 MB compressed, 0.48 GB and 13,251 members uncompressed). Both archives are on disk at `rsi/clade-value/data/raw/downloads/`. A 20 MB extract sits at `rsi/clade-value/data/raw/dgm/{polyglot,swe}/<run>/<node>/` and holds 428 `metadata.json`, 465 `model_patch.diff` and six `dgm_metadata.jsonl`. There are six runs: `swe_dgm`, `swe_dgm_nodarwin` and `swe_dgm_noselfimprove`, with 83, 81 and 81 nodes that have metadata, and `polyglot_dgm`, `polyglot_dgm_nodawin` (the typo is in the release) and `polyglot_dgm_noselfimprove`, with 81, 21 and 81.

**Records.**

- `metadata.json` (one per node) holds:
  - `run_id` and `parent_commit`
  - `entry`, the task ID or diagnosis that the self-modification targeted, and `problem_statement`
  - `model_patch_exists` / `model_patch_notempty`
  - `swe_dnames`
  - `overall_performance`, with `accuracy_score`, `total_resolved_instances`, `total_submitted_instances`, `files`, `total_resolved_ids`, `total_unresolved_ids` and `total_emptypatch_ids`
  - on Polyglot only, `overall_performance_deep` for nodes that passed the staging gate.
- `dgm_metadata.jsonl` (one line per generation) holds `generation`, `selfimprove_entries` as (parent, entry) pairs, `children`, `children_compiled` and `archive`.
- The archives add, per node:
  - `self_evo.md`, the transcript of the self-modification, and the patch
  - per task, the agent transcript (`<task>.md`) and prediction (`<task>.json`)
  - on SWE-bench, the harness output `logs/run_evaluation/.../<instance>/{report.json, test_output.txt, patch.diff, eval.sh}`
  - on Polyglot, `<task>_eval.md` and `<task>_eval.sh`.

**Per-task outcomes: yes, with gaps.**

- SWE-bench: 6,570 of the 6,663 submitted task evaluations carry a task ID, spread over 111 evaluated non-root nodes.
- Polyglot is much thinner. 78 of the 179 evaluated non-root nodes report `accuracy_score = 0` with empty ID lists, which is consistent with a crashed evaluation, and many others list 9 of their 10 tasks. Only 936 of 1,790 submitted Polyglot task evaluations have an ID.

**Held-out split: none on SWE-bench, partial on Polyglot.**

On SWE-bench, evaluation is staged: 10 tasks (`small`), then 50 more (`medium`) for a total of 60, then 140 more (`big`) for top nodes, for a total of 200. Every stage feeds `overall_performance`, and that is the score `choose_selfimproves` (`score_child_prop`) uses to pick parents. No evaluated task is therefore outside selection.

On Polyglot, parent selection reads only the 10-task `small` score. A node that solves at least 4 of the 10 is also run on `polyglot/subsets/medium.json` (50 tasks, of which 49 are disjoint from `small`; `python__dominoes` is shared). That result is stored as `overall_performance_deep`, which the outer loop never reads (checked in `DGM_outer.py` and `self_improve_step.py` in `jennyzzt/dgm`). It is a genuine held-out split, but only 27 nodes have it (14, 5 and 8 across the three runs). Their entry into it is gated on the selection score. Only 11 child–parent pairs both have medium-set outcomes.

The root `initial` node is evaluated on all 225 Polyglot tasks. In both domains the self-modification `entry` is drawn from the parent's unresolved selection-set tasks, so the selection set also serves as the proposer's feedback set.

**Repeated evaluation: none.** `num_swe_evals` defaults to 1, and every node has a single `predictions/<node>_0` directory. The staged stages run disjoint task lists and merge their results. The code calls the harness on `test_task_list_more` only, and no node has a duplicated task ID, so the first 10 tasks are never re-scored. The `initial` node does appear in all three runs per domain, but its results are byte-identical copies (0 flips over 225 Polyglot tasks and 58 SWE-bench tasks), not independent re-runs. No noise floor can be computed from DGM.

**Check counts: yes.** Each node has `total_submitted_instances`, and the stage it reached follows from the 10/60/200 schedule. Each task evaluation is one verified check: hidden tests for SWE-bench, unit tests for Polyglot.

**Tokens, cost and compute: partial, Polyglot only.**

- The Polyglot task transcripts embed OpenAI Responses `ResponseUsage(input_tokens, cached_tokens, output_tokens, reasoning_tokens, total_tokens)` for every call of the `o3-mini-2025-01-31` coding agent. 2,724 of the 2,775 transcripts have it, covering 15,971 calls: 35.2M input tokens (15.8M of them cached) and 14.5M output tokens (10.0M of them reasoning).
- The self-modification transcripts (`self_evo.md`: 239 on Polyglot, 226 on SWE-bench) have no usage fields.
- The SWE-bench task transcripts have none either, so tokens there can only be estimated by re-tokenising the full message histories.
- Not found: FLOPs, dollar costs, and per-node wall-clock beyond the timestamp in `run_id`.

**Lineage: yes.** `parent_commit` per node, the generation log in `dgm_metadata.jsonl`, and the targeted `entry`.

**Caveats.**

- The Polyglot outcome gaps described above.
- 37, 44 and 50 SWE-bench nodes (in `swe_dgm`, `nodarwin` and `noselfimprove`) have no evaluation, because their patch was empty or did not compile.
- `swe_dnames` are absolute paths from the authors' machine.
- SWE-bench Verified and Exercism tasks are public, so the backbone models may have seen them.

**What can be computed.**

- Price of the next point on SWE-bench, in checks, but only against the selection score.
- Price and net leverage on Polyglot against a true held-out set, but only for 27 nodes and 11 update pairs. Eval-side token counts are logged.
- No noise floor without new runs.

## 2. HyperAgents (DGM-H), local copy

**Where.** Google Drive folder `164fKQWgLM18foOzSnpv0F_I3TNpX8u8-`, file `outputs_os.zip`: 17 GB compressed, 54.6 GB and 877,023 members uncompressed. It is on disk at `rsi/clade-value/data/raw/downloads/outputs_os.zip`. A 118 MB extract holding the `metadata.json`, `report.json` and `archive.jsonl` files is at `rsi/clade-value/data/raw/hyperagents/<family>/<run>/gen_*/`.

There are 71 runs in five families, with 7,445 generation records:

| Family | Runs | Domains | Gens per run |
|---|---|---|---|
| `exps` | 25 (`dgm`, `dgm_custom`, `hyp`, `hyp_wo_oe`, `hyp_wo_selfimp`, ×5 each) | paper review, Genesis Go2 walking | 101 |
| `exps_parentselect` | 10 (`hyp_modify`, `hyp_random`) | paper review, Genesis Go2 walking | 101 |
| `exps_transfer` | 20 | IMO grading | 51–52 |
| `exps_transfercont` | 11 | IMO grading | 201–202 |
| `exps_imoproof` | 5 | IMO proofs | 50 (one run 479) |

**Records.**

- `metadata.json` (one per generation) holds `current_genid`, `parent_genid`, `prev_patch_files` / `curr_patch_files`, `parent_agent_success`, `optimize_option`, `can_select_next_parent`, `run_eval`, `valid_parent` and `run_full_eval`.
- `archive.jsonl` (one per run) records how the archive grows.
- `report.json` (one per evaluation directory) holds `overall_accuracy`, `total_correct`, `total`, `accuracy_by_ground_truth`, `label_distribution`, `random_guess_accuracy`, `question_ids_passed` and `question_ids_failed`. IMO grading adds `normalized_mean_absolute_error`; IMO proofs use `points_percentage` and `correct_percentage`.
- The zip adds:
  - per evaluation, `predictions.csv` (`question_id, paper_text, outcome, prediction`)
  - one `agent_evals/chat_history_<qid>.md` per question: 124,410 for paper-review train, 124,320 for paper-review val, 196,160 for IMO-grading train, 186,220 for IMO-grading val, and 35,460 for IMO proofs plus the same number of grader transcripts
  - per generation, `agent_output/meta_agent_chat_history.md` and `model_patch.diff` (7,369 of each; the transcripts total 1.18 GB)
  - per run, `progress_info_*.txt` (best scores and best lineage), plots, and the authors' `calculate_total_cost.py`.

**Per-task outcomes: yes** for paper review, IMO grading and IMO proofs, as binary pass/fail per question ID. The local reports contain 666,570 task-level outcomes. Genesis Go2 walking reports only a continuous fitness (`average_fitness`, `standard_error`), with no per-task breakdown.

**Held-out split: partial.**

Paper review and IMO grading each have a 100-question train split and a 100-question val split, with no shared IDs (verified). The released code (`facebookresearch/HyperAgents`) assigns them different roles:

- The meta-agent is shown only train outputs. `generate_loop.py` deletes `*_eval_val*` and `*_eval_test*` from the copy it receives.
- Parent selection reads the val score (`select_parent`: `split = "val"` if the domain has one; the default `parent_selection` is `score_prop`).

Val is therefore the selection set and train the feedback set, and neither is held out from the loop as a whole. A test split exists in the code (`eval_test`, `analysis/plot_testevals.py`), but the release contains no `_eval_test` files. IMO proofs has only a 60-problem train split, which is also the selection set.

The clean exception is `exps_parentselect/hyp_random`, where parents are drawn uniformly at random. There val is used neither for selection nor for feedback, apart from the staging gate described next, so it acts as a held-out split. That family has 67 child–parent pairs where both nodes have 100-question val evaluations.

Evaluation is staged: 10 questions, then all 100 if every split's 10-question score is above 0. As a result many generations have only 10-question evaluations: 1,417 of the 2,080 train reports in `exps`. Child–parent pairs where both nodes have 100-question val evaluations number:

| Runs | Pairs |
|---|---|
| `exps/hyp` | 359 |
| `exps/dgm_custom` | 280 |
| `hyp_modify` | 237 |
| `hyp_random` | 67 |
| `exps_transfercont` | 1,554 |
| `exps_transfer` | 152 |
| `dgm`, `hyp_wo_oe`, `hyp_wo_selfimp` | 0 |

**Repeated evaluation: none usable.**

- When the staged evaluation is extended, `domains/harness.py` skips question IDs that already have a prediction in `predictions.csv`, so the first 10 are never re-scored. Every 100-question report has exactly 100 transcripts.
- `gen_initial` reports are byte-identical across all runs of a family (0 flips in every one of 300, 45, 55 and 190 run pairs).
- Genesis runs several RL training runs per agent, but on a continuous metric.
- Five IMO-proof evaluations were graded twice by different graders (`gradings` and `gradings_proofautograder`). That measures grader noise, not agent noise.

No noise floor can be computed from the release.

**Check counts: yes.** Each report has `total`, and staging runs 10 then 100 questions (10 then 60 for IMO proofs).

**Tokens, cost and compute: partial.** Token counts are not logged, and no member name mentions cost, token or usage. Every LLM call, however, is preserved verbatim in the meta-agent transcript and the per-question transcripts. The authors' own `calculate_total_cost.py` estimates tokens as characters ÷ 4 from those transcripts and prices them as follows: meta-agent calls at tiered Claude Sonnet 4.5 rates ($3/$15 per M tokens, $6/$22.5 above 200k), and paper-review evaluations at a flat $2.5 per M. Tokens and dollars can therefore be estimated with the authors' convention. Not found: FLOPs and wall-clock.

**Lineage: yes.** `parent_genid` per generation, `archive.jsonl`, and the best lineage in `progress_info`.

**Caveats.**

- Which parent-selection rule each run used is not recorded in the release. It has to be inferred from the run names and the code defaults.
- Generations whose patch failed to compile have metadata but no reports.
- The reported test-set results cannot be reproduced from the release.

**What can be computed.**

- Price of the next point in checks, on a split separate from the proposer's feedback, for every family.
- On a split separate from both selection and feedback, only in `hyp_random`.
- Net leverage for about 2,650 update pairs on val, of which 67 are clean.
- Tokens and dollars estimated from the transcripts.
- The noise floor must come from new re-evaluations or be borrowed from another source.

## 3. Hu & Tang, "The Winner's Curse in LLM Self-Improvement Loops" (arXiv 2610.09239)

**Where.** arXiv 2610.09239v1 (7 Oct 2026; Litao Hu and Yutong Tang). Its comments read "code and saved experimental records included as ancillary files". All 67 ancillary files (about 14.5 MB) are downloaded to `rsi/price-of-a-point/data/hu_tang/winners_curse_supplement/`:

- `README.md`, `reproduce.py` and `unpack_data.py`
- 49 files under `code/` and 7 under `tests/`
- 4 figure PDFs and two requirements files
- `scientific_data_manifest.json` (SHA-256 for 1,068 files)
- `scientific_data.tar.xz` (13.9 MB, about 330 MB unpacked; its checksum matches the manifest).

The tarball has not been extracted; to extract it, run `tar -xJf` into a fresh directory rather than the bundled script. It contains 939 JSON run records under `results/runs/`, 75 GEPA text logs, 38 `jobs_*.txt` argument lists, small inputs (`nondeterminism.json`, `rescore_gsm8k.json`, `pilot_priors`, `recon_plan`, `reference_instruction`), and `data/` (seed instructions, label lists, split manifests and `trec_duplicate_audit.json`).

**Records.**

The 687 loop records hold:

- `args` (task, solver and proposer tags, `n`, `K`, `T`, acceptance `rule`)
- `artifacts` (hash → instruction text)
- `D_ids` (selection set), `gold_ids` (600), `F_ids` (feedback set), `seed_dbits`, `seed_gbits` and `final_artifact`
- `gens`: 14,087 generations in total. Each has `gen`, `n_cands`, `n`, `K`, `inc_h`, `inc_dbits`, `inc_gbits`, `accepted`, `accepted_h`, `proxy`, `gold`, `true_delta`, `evals`, `elapsed`, and `cands[]`.
- `cands[]`: 55,014 candidates in total, each with `h`, `dbits`, `gbits`, `dhat`, `disc` and `dgold`.

The 252 GEPA and MIPROv2 records carry `candidates[]` with `parents`, `val_score`, `val_subscores` (per item), `discovery_calls`, `instructions`, `gold_acc` and `gold_bits`, plus `total_metric_calls`. The budget-truncated reconstructions (GB/GT/SB/RB) have no per-item val scores.

The tasks are TREC-50, Banking77 and GSM8K. The models are Qwen2.5-1.5B and 7B (one arm uses a 14B proposer) and Qwen3.5-4B, served on vLLM, with a llama.cpp replication. Loops run 15–25 generations with K = 1–8 candidates per generation and selection sets of 16–256 items.

**Per-task outcomes: yes.** Per-item 0/1 strings: `dbits` on the selection set and `gbits` on the 600 gold items.

**Held-out split: yes.** The 600-item gold set is disjoint by ID from the selection and feedback sets and is never used for acceptance.

- Incumbent gold bits are recorded in 14,083 of the 14,087 generations.
- 1,558 of the 1,562 accepted updates have them, so gold before and after every accepted update is available.
- Gold bits for non-accepted candidates exist only in the oracle runs (1,112 candidates), in 20–57% of GEPA candidates, and in 117 of 307 MIPROv2 candidates.
- The gold set is drawn from the pooled train+test data and reused across runs. It exists in an exploratory version and a disjoint confirmatory version.

**Repeated evaluation: yes, outside the loops.**

- `rescore_gsm8k.json` re-scores 59 candidates 3 times each on the 600 gold items (Qwen2.5-1.5B-Instruct). The mean pairwise item flip rate is 0.076 (range 0.030–0.118).
- `nondeterminism.json` gives aggregate flip rates by stack, model and task. For example, vLLM 1.5B has a mean of 0.092 on GSM8K and 0.0055 on TREC, vLLM 7B has 0.0022 on Banking77, and llama.cpp has 0.
- Inside the loops scoring is cached, so a re-scored incumbent returns identical bits.

**Check counts: yes.**

- `evals` is the cumulative number of item-level selection-set evaluations. For example, 2,304 = 9 × 256 after two generations with K = 4 and n = 256.
- Gold scoring is not counted.
- GEPA records `total_metric_calls` and per-candidate `discovery_calls`.

**Tokens, cost and compute: no.** Only wall-clock `elapsed` per generation and per run is recorded. `code/llm.py` adds up prompt and completion tokens in an in-memory `self.stats`, but no script ever reads or saves it. Every model is open-weight and was served locally. FLOPs can therefore only be approximated from model size and wall-clock time, not from token counts.

**Lineage: yes.** Each generation records the incumbent hash and the accepted hash; every candidate is a rewrite of the incumbent. GEPA has explicit `parents`; MIPROv2 has none.

**Caveats** (from the authors' README and paper):

- 12 TREC gold questions duplicate the text of items in the selection pool.
- One final gold vector was rebuilt from the response cache.
- In the exploratory runs, the proposer's failure examples came from the selection set.
- Model revisions were not pinned, and inference is not bitwise reproducible.
- The pre-registration consists of local dated notes.
- Some GEPA analyses were added after seeing results.
- Not all raw responses were kept.

**What can be computed.**

- The price of the next point in selection-set checks per gold point, for every loop.
- Net leverage for about 1,560 accepted updates on a 600-item held-out set.
- A measured item-level noise floor on GSM8K, with aggregate floors for the other task/stack cells.
- FLOPs and dollars are not available.

## 4. karpathy/autoresearch and derivatives

Sources: the web survey, plus our own check of `program.md` and issues #560 and #599.

**The upstream loop.** `program.md` has the agent append one row per experiment to `results.tsv`, with exactly the columns `commit	val_bpb	memory_gb	status	description`. Status is `keep`, `discard` or `crash`; a crash is written as val_bpb 0.000000. The file is left untracked by git.

- `train.py` prints `training_seconds`, `total_seconds`, `peak_vram_mb`, `mfu_percent`, `total_tokens_M`, `num_steps` and `num_params_M` to `run.log`, but that file is overwritten on every run.
- Agent tokens, chat and cost are not logged.
- The single metric `val_bpb` (one pinned validation shard, about 21M tokens) both decides keep/discard and is the reported result. There is no per-task breakdown and no held-out split.
- Training is capped at 300 s, so GPU time per experiment is about constant (about 5.5 min including startup). FLOPs are not constant, because the step count depends on the configuration and the hardware.
- The seed is fixed at 42, and no commit is ever re-run.

**Public real-run logs.** The repository has never committed a `results.tsv`; it has an empty `analysis.ipynb` and a `progress.png`. Issue #560 is a closed PR that proposes a noise-floor protocol and contains no data. Issue #599 (open) concerns metric gaming and contains only a synthetic two-row reproducer.

| Log | Rows | Notes |
|---|---|---|
| Discussion #32 (Karpathy's agent, H100) | 89 | deltas; absolute values can be rebuilt from 0.997900 |
| Discussion #43 | 126 | 23 keep, 1 crash |
| Discussion #108 (GB10) | 36 | only the kept rows of 194 experiments are posted |
| SakanaAI/fugu `demos/autoresearch` | 12 files, 123–170 rows each | 4 agents × 3 runs, with final `train.py` and last `run.log`. Duplication concerns: identical commit/status sequences across two agents, and runs 2–3 of `gemini31_pro` copy run 1 with an offset; only about 7 of the 12 are distinct sessions |
| aicatalyst-team/autoresearch | 198 | |
| hgnzheng/autoresearch | 52 | |
| miraklodowska/autoresearch-mlx | 85 | |
| Davidabiera/autoresearch-macos | 60 | |
| paraschopra/autoresearch-sample-efficiency-macos | 35 | |

Issue #651 contains same-commit re-runs on an Apple M4 (MPS), with spreads of 0.012–0.031 bpb. Not found: the log of Karpathy's roughly 700-experiment depth-12 run.

Popular derivatives mostly ship no logs or only a `progress.png`: miolini/autoresearch-macos, jsegov/autoresearch-win-rtx, mutable-state-inc/autoresearch-at-home, davebcn87/pi-autoresearch, uditgoenka/autoresearch and RightNow-AI/autokernel. trevin-creator/autoresearch-mlx has a 5-row TSV.

**What can be computed.**

- Experiments (= verified checks) per 0.001 bpb, the keep rate, the crash rate, and GPU-hours ≈ n × 5.5 min. The survey found about 4.3–4.5 experiments per 0.001 bpb in #32 and #43, and 8.3–9.2 in the Sakana and aicatalyst logs.
- The lineage is an implicit linear chain of kept commits.
- Net leverage cannot be measured without tasks. A held-out score cannot be measured either, because the selection metric is the reported metric.
- The noise floor has proxies only: seed-only changes inside the logs (−0.0004 to +0.0017 bpb), baselines across sessions (SD 0.0009, confounded by hardware), and #651 on MPS.

## 5. Other public archives

These verdicts come from the web survey, checked with `gh`. We also verified the AFlow archive locally: it has 6 benchmarks and 735 CSVs, most rounds have 5 repeated val CSVs, and the mean pairwise flip rate across the 5 repeats in GSM8K round 5 is 0.04.

- **AFlow** (`FoundationAgents/AFlow`, `results.tar.gz` via the README's Drive link, 49 MB): **partially usable, and the best public noise-floor source.**
  - Each round has 5 repeated val evaluations as per-problem CSVs (`question,prediction,expected_output,score,cost`). The per-row `cost` looks like a process-level running counter; the per-round `avg_cost` and `total_cost` are in `results.json`.
  - `experience.json` records the father node, before/after scores and success.
  - Val is the selection set. The test split (3 repeats) is evaluated only for the selected final round, and the starting workflow has no test run.
- **GEPA and MIPROv2** (`gepa-ai/gepa-artifact`, `experiment_runs_data.tar.gz`, 1.93 GB via Git LFS): **partially usable.**
  - Per-example pass/fail is in `metric_logs/{train,val,test}.jsonl`, but test is scored only at the end (with separate baseline runs).
  - There is a single seed.
  - Lineage presumably sits in the pickled `gepa_state.bin`, which was not opened.
  - Token counts can be rebuilt from the DSPy LM caches.
- **google-research/rrsi: aggregates only.** The repo has no runs. The project page's `regularized-rsi.com/data/evolution.js` (1.3 MB) covers 4 runs and 150 candidates, with per-round incumbent score, pass count and token cost, and per-candidate accept/reject decisions. It also has 4 repeated baseline evaluations on one held-out suite. There are no per-task outcomes.
- **ADAS** (`ShengranHu/ADAS`, `results/*.json`): **marginal.** It has 6 archives of 27–36 agents with val `fitness` and held-out `test_fitness`, but only as bootstrap-interval strings. There are no per-task outcomes, no parent links and no tokens.
- **MLE-bench** (`openai/mle-bench`, `runs/`): **not usable per step.** It holds final per-competition grading reports for at least 3 seeds, with no trajectories or tokens. It is useful only as a reference for seed-to-seed noise.
- **Not usable** (nothing per step was released):
  - SakanaAI/AI-Scientist-v2: issue #17 asks for the experiment data; the author replied "soon" in Apr 2025 and nothing has been released.
  - ShinkaEvolve: run databases are created locally only.
  - OpenEvolve: only best programs and one 2-program checkpoint.
  - SICA: `results/` is an empty placeholder.
  - AIDE: final solutions only, no journals. No "AIDE²" was found.
  - Huxley-Gödel Machine: only the best agent; issue #3 asks for the traces.
- **Not inspected:** an unofficial Hugging Face dataset, `YuhuaJiang/Hyperagents-idm-raw-results` (188 files).

## Summary table

| Source | Per-task outcomes | Held-out split | Noise floor possible | Check counting | FLOPs / tokens / $ | Lineage |
|---|---|---|---|---|---|---|
| Hu & Tang ancillary (loops + GEPA/MIPRO) | yes | yes (600-item gold) | yes (GSM8K item-level; aggregate rates elsewhere) | yes | no (wall-clock only) | yes |
| HyperAgents `outputs_os.zip` | yes (not Genesis) | partial (val is the selection set; clean only in `hyp_random`) | no | yes | partial (estimated from transcripts) | yes |
| DGM Polyglot | yes (with gaps) | partial (49-task medium set, 27 nodes) | no | yes | partial (o3-mini tokens logged; self-modification not) | yes |
| DGM SWE-bench | yes | no | no | yes | partial (transcripts only) | yes |
| AFlow `results.tar.gz` | yes | partial (test for final round only) | yes (5 val repeats per round) | yes | partial ($ per round) | yes |
| GEPA artifact | yes | partial (test at end, plus baseline) | no | yes | partial (rebuild from LM cache) | partial (pickle, unverified) |
| rrsi project data | no | partial (champion totals) | partial (4 baseline repeats) | yes | yes (token cost per round) | yes |
| ADAS `results/` | no | partial (test fitness as CI strings) | no | no | no | partial (generation only) |
| autoresearch `results.tsv` logs | no | no | partial (seed and baseline proxies; #651) | yes (1 row = 1 run) | partial (GPU-time ≈ n × 5.5 min) | partial (implicit linear chain) |

## Sources to use first, ranked

1. **Hu & Tang ancillary records.** This is the only source that has, together, per-item outcomes on both a selection set and an ID-disjoint gold set, gold scores before and after about 1,560 accepted updates, item-level check counts (`evals`), and a measured re-scoring flip rate. Both quantities can be computed directly. The only gap is that there are no token or dollar logs.
2. **HyperAgents.** This provides scale: 71 runs, about 667k task-level outcomes, and about 2,650 update pairs with 100-question val evaluations on both sides. It uses frontier-model meta-agents, and tokens and dollars can be estimated with the authors' own transcript convention. Two things need care. Held-out claims should be restricted to `hyp_random`, or train and val should be framed as feedback and selection splits. The noise floor needs a small re-evaluation or must be borrowed.
3. **AFlow.** It supplies what the first two lack: five repeated evaluations of every round's unchanged workflow on the same problems, with dollar costs. That makes it the natural source for the noise floor and for dollar-denominated prices on a validation split.
4. **DGM Polyglot.** It is small (27 nodes on a true held-out set, 11 update pairs), but it is the only RSI log with per-call token counts actually logged. It is useful as a cross-check of token-denominated prices. DGM SWE-bench and autoresearch are best kept as contrasts: their price can be computed only against the selection metric.
