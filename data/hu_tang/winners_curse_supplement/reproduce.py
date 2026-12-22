"""Regenerate the paper's tables and figures from the saved run records, on a CPU, without additional LLM inference.

Usage:  python reproduce.py            (all steps)
        python reproduce.py --list     (show the steps)
        python reproduce.py --only commit_prediction lockin_analysis

Tables are written to paper/tab_*.tex and figures to paper/figs/, overwriting the shipped figure references.
Reference table TeX files are supplied separately at the root of the arXiv manuscript source archive.
Intermediate analysis files are generated locally under results/ and step logs under paper/. Use a fresh
extracted copy to compare with the references. Steps run in order, because some read what earlier steps wrote.
"""
import argparse
import os
import subprocess
import sys
import time

from unpack_data import ensure_data

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "code")

# (step name, script and arguments, what it produces)
STEPS = [
    ("check_pilot_priors", ["check_pilot_priors.py"], "recompute the frozen pilot priors and compare"),
    ("analyze_v2", ["analyze_v2.py"], "pre-registered tests of the confirmatory study (results/v2_analysis.json)"),
    ("make_v2_table", ["make_v2_table.py"], "Tables 1 and 3"),
    ("duplicate_sensitivity", ["duplicate_sensitivity.py"], "post-hoc TREC exact-question duplicate sensitivity"),
    ("fig_v2", ["fig_v2.py"], "Figure 2"),
    ("power_v2", ["power_v2.py"], "sensitivity figures of Appendix B, deviation (vii)"),
    ("shortfall", ["shortfall.py"], "share of generations with fewer than K valid candidates"),
    ("proposal_stats", ["proposal_stats.py"], "Table 2"),
    ("fig_breeder", ["fig_breeder.py"], "Figure 1 and its mean absolute errors"),
    ("online_causal", ["online_causal.py"], "causal within-loop estimate (Section 5.1, Appendix C)"),
    ("audit_report", ["audit_report.py"], "self-report, shrinkage and audit estimates"),
    ("make_online_table", ["make_online_table.py"], "Table 7"),
    ("lockin_analysis", ["lockin_analysis.py"], "Table 4"),
    ("commit_prediction", ["commit_prediction.py"], "Tables 5 and 6"),
    ("gen1_share", ["gen1_share.py"], "share of the final gain reached after generation 1"),
    ("analyze_strong", ["analyze_strong.py"], "Qwen3.5-4B and 14B-proposer loops"),
    ("analyze_strong_start", ["analyze_strong_start.py"], "Table 8 and the stage-wise strong-start tests"),
    ("analyze_gepa", ["analyze_gepa.py"], "Tables 10 and 11"),
    ("gepa_predict", ["gepa_predict.py", "GB1000"], "Proposition 1 for GEPA at 1000 calls (held-out vectors)"),
    ("gepa_predict_val", ["gepa_predict_val.py", "GB1000", "GT2250", "RB2250", "SB2000", "SB2750"],
     "Proposition 1 from validation item vectors only"),
    ("verify_gepa_GB1000", ["verify_gepa_logs.py", "--prefix", "GB", "--budget", "1000"],
     "rebuild GEPA pools from run logs and compare with the reconstructions"),
    ("verify_gepa_RB1000", ["verify_gepa_logs.py", "--prefix", "RB", "--budget", "1000"], "same, follow-up runs"),
    ("verify_gepa_SB1000", ["verify_gepa_logs.py", "--prefix", "SB", "--budget", "1000"], "same, strong-start runs"),
    ("analyze_rgepa", ["analyze_rgepa.py"], "GEPA follow-up comparisons"),
    ("make_gepa_follow_table", ["make_gepa_follow_table.py"], "Table 9"),
    ("analyze_mipro", ["analyze_mipro.py"], "Table 12"),
    ("fig_systems", ["fig_systems.py"], "Figure 3"),
    ("decision_analysis_v2", ["decision_analysis_v2.py"], "per-decision replay (slow: bootstraps)"),
    ("make_decision_table_v2", ["make_decision_table_v2.py"], "Table 13"),
    ("transfer_analysis", ["transfer_analysis.py"], "prior transfer"),
    ("make_transfer_table", ["make_transfer_table.py"], "Table 14"),
    ("analyze_rescore", ["analyze_rescore.py"], "GSM8K re-scoring results of Appendix B"),
    ("make_appendix_tables", ["make_appendix_tables.py"], "Tables 15 to 18"),
    ("fig_main", ["fig_main.py"], "Figure 4"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.list:
        for name, cmd, what in STEPS:
            print(f"{name:24s} {' '.join(cmd):60s} {what}")
        return
    ensure_data()
    os.makedirs(os.path.join(HERE, "paper", "figs"), exist_ok=True)
    failed = []
    for name, cmd, what in STEPS:
        if a.only and name not in a.only:
            continue
        t0 = time.time()
        print(f"== {name}: {what}", flush=True)
        r = subprocess.run([sys.executable] + cmd, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding="utf-8", errors="replace")
        log = os.path.join(HERE, "paper", f"log_{name}.txt")
        open(log, "w", encoding="utf-8").write(r.stdout)
        status = "ok" if r.returncode == 0 else f"FAILED (exit {r.returncode}; see {log})"
        print(f"   {status} in {time.time() - t0:.0f}s", flush=True)
        if r.returncode:
            failed.append(name)
    print("done" if not failed else f"failed steps: {' '.join(failed)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
