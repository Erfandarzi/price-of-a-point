# Supplementary code and evidence — arXiv companion package

This copy supports the numerical results of `main_arxiv.pdf`, “The Winner's Curse in LLM Self-Improvement
Loops: Selection Noise, Lock-in, and Acceptance Rules.” It contains the experiment and analysis implementation,
all 939 saved run records, and the inputs and GEPA execution logs needed by the analysis. Original experimental
records and frozen priors are unchanged and stored using lossless compression.

## Reproduce the paper

Use Python 3.11:

```
pip install -r requirements.txt
python reproduce.py
python -m unittest discover -s tests
```

`reproduce.py` first restores `data/`, `results/` and `logs/` from `scientific_data.tar.xz`, using Python's
standard library, and verifies all 1,068 scientific files against the included SHA-256 manifest. No download or
extra extraction utility is needed. Allow about 330 MB for restored data. Existing files that differ from the
released records are rejected rather than overwritten; use a fresh extraction for reproduction.
To inspect the records or run an individual analysis script, first run `python unpack_data.py`.

The 34 analysis steps require CPU execution and no additional LLM inference. They regenerate all 18 tables and
four figures; intermediate analysis JSON and step logs are created locally. Reference figure PDFs are included under `paper/figs/`. To comply with arXiv ancillary-file guidance,
the 18 reference table `.tex` files are supplied at the root of the manuscript source archive, outside this
ancillary directory. Reproduction writes new tables to `paper/` and overwrites the figure references, so use
a fresh extracted copy for checking. Compare the regenerated tables with the manuscript-source `tab_*.tex` files.
Compare tables after line-ending normalization and figure pixels after rendering at the same resolution with the
pinned dependencies. `python reproduce.py --list` lists steps; `--only <step> ...` runs selected steps, but some
steps require outputs produced by earlier steps. Focused numerical regression tests are included.

| Paper item | Step(s) in `reproduce.py` (scripts in `code/`) |
|---|---|
| Frozen pilot priors (App. B) | `check_pilot_priors` |
| Table 1, Table 3, Figure 2 | `analyze_v2`, `make_v2_table`, `fig_v2`; `power_v2`, `shortfall` for App. B |
| Table 2 | `proposal_stats` |
| Duplicate-question sensitivity (App. B) | `duplicate_sensitivity` |
| Figure 1, Section 5.1 | `fig_breeder`, `online_causal` |
| Table 4 | `lockin_analysis` |
| Tables 5 and 6 (Section 5.2) | `commit_prediction` |
| Table 7 | `audit_report`, `make_online_table` |
| Section 5.4 loops, Table 8 | `gen1_share`, `analyze_strong`, `analyze_strong_start` |
| Tables 9 to 11 (GEPA) | `analyze_gepa`, `gepa_predict`, `gepa_predict_val`, `verify_gepa_*`, `analyze_rgepa`, `make_gepa_follow_table` |
| Table 12 (MIPROv2) | `analyze_mipro` |
| Figure 3 | `fig_systems` |
| Tables 13 and 14 | `decision_analysis_v2`, `make_decision_table_v2`, `transfer_analysis`, `make_transfer_table` |
| GSM8K re-scoring (App. B) | `analyze_rescore` |
| Tables 15 to 18, Figure 4 | `make_appendix_tables`, `fig_main` |

## Contents and scope

Code, tests and reference outputs are directly accessible after ZIP extraction. The following scientific-data
paths are restored by `unpack_data.py`; the compressed payload contains their original bytes, not regenerated data.

- `code/`: 49 Python modules covering all 34 analysis steps, their imports, experiment drivers, data preparation,
  reference/rescoring studies, and reconstruction tools.
- `results/runs/`: all 939 original run/reconstruction JSON records, including the six-call-window sensitivities.
  Item-level score vectors, evaluated instructions and recorded decisions support the reported statistics.
- `results/jobs_*.txt`: original argument lists for experimental launches; see driver mapping below.
- `results/pilot_priors.json`, `recon_plan.json`, `rescore_gsm8k.json`, `reference_instruction.json`, and
  `nondeterminism.json`: fixed analysis inputs and additional recorded evidence cited by the manuscript.
- `results/pod*_backup/logs/runs/` and `logs/runs/`: the 75 GEPA execution logs used to recover validation vectors
  and verify candidate pools, discovery counts and selections. These are scientific execution records.
- `data/`: initial and strong-start instructions, label lists and all four manifests, including the TREC
  duplicate-question audit and its explicitly qualified cache reconstruction.
- `tests/`: focused checks for the numerical corrections; `paper/figs/`: the four figure references; table references are in the manuscript source.

Planning documents and narrative working records are retained in the authors' archive and omitted from this
companion package. Study designs, timing qualifications and deviations are described in manuscript
Appendix B. Optional server orchestration, legacy analyses, saved optimizer pickles/HTML dashboards and redundant
generated results are also omitted. The released text logs suffice for the published reconstruction checks. Resuming an old optimizer run
from its original binary state requires the full archive; rerunning experiments creates new states.

## Rerun experiments

Install `requirements-experiments.txt`, rebuild benchmark pools with `python code/prep_data.py`, and run compatible
model servers using the model/settings descriptions in Appendix B. Original model revisions were not pinned.
The manifest checksums identify the dataset pools used. Models, datasets, GPU infrastructure and response caches
are not bundled. Batched model inference is not bitwise reproducible. These instructions permit a new experimental
replication; they do not guarantee the same generated responses, trajectories or numerical results.

Job files mostly contain argument lists rather than complete commands. Use `code/selfimprove.py` for the loop
families (R1–R5/E1–E4/V2/V3/SL), `code/gepa_study.py` for optimizer G/S/R jobs, and `code/mipro_study.py` for MIPRO
M jobs. `eval_reference.py` and `rescore_gsm8k.py` implement the reference-instruction and rescoring studies.
`gepa_budget.py`, `gepa_truncate.py` and `recon_plan.py` provide state-based reconstruction for new runs;
`verify_gepa_logs.py` checks the published reconstructions from the retained logs.

## Design and provenance clarifications

The frozen 1.5B-TREC prior uses 17 generations of one still-running source run and retains the historical
total-noise subtraction. The checker reproduces those historical values exactly. Post-hoc Figure 1/Table 2 use
the corrected candidate-pair subtraction. The study's preregistration refers to dated local written records,
not an independently timestamped public registration. Manuscript Appendix B identifies analyses and design
changes made after results were available.

**Timing clarification (Appendix B):** the follow-up GEPA stopping rule was set before any *held-out* score had
been seen, but interim validation scores from iteration 2 of one log had been visible.

The pre-submission analysis corrections exclude singleton generations from the centered fresh-split slope
and align diagnostic noise-subtraction weights with the degrees-of-freedom weights used for the observed spread
when candidate counts vary. These changes affect post-hoc diagnostics; historical run records, acceptance
decisions and frozen priors are unchanged.

TREC item IDs are disjoint but some question texts overlap. The provided sensitivity removes all 12 matching
gold questions. One otherwise missing final vector is cache-reconstructed; the same primary significance
conclusions also hold across every possible excluded-item success count, without relying on that reconstruction.
This package reproduces the analyses from retained score vectors and optimizer records; it does not contain a
complete immutable archive of every original generated response. Original code comments may refer to historical
`proposal/LOG.md` paths in the retained working archive; those documents are not bundled in this copy.
The arXiv companion package preserves the released analysis code, scientific records and reference outputs
without changes; its README has been adapted for the arXiv manuscript.
