"""Post-hoc sensitivity of primary v2 tests to exact-question duplicates in TREC.

Original runs and primary reported results remain unchanged. This removes 12
TREC gold items with an exact-question match anywhere in the confirmatory
selection/feedback pool, leaving 588 gold items. The audit manifest records the
pool checksum and duplicate pairs; one final score vector absent from the run
record was recovered from the existing response cache, without model inference.
Only primary-test arms need final vectors (n=16 and greedy n=256).
"""
import collections
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = ("V2a", "V2b", "V2c", "V2d")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def bits(value):
    assert value and set(value) <= {"0", "1"}
    return np.frombuffer(value.encode(), dtype=np.uint8).astype(np.int16) - 48


def sha(value):
    return hashlib.sha256(value).hexdigest()


def test(values):
    values = np.asarray(values)
    return dict(diff=float(values.mean()), se=float(stats.sem(values)),
                p=float(stats.ttest_1samp(values, 0).pvalue),
                wins=int((values > 0).sum()), pairs=len(values))


def holm(per):
    order = sorted(per, key=lambda key: per[key]["p"])
    previous = 0.0
    for i, key in enumerate(order):
        previous = max(previous, min(1.0, (len(order) - i) * per[key]["p"]))
        per[key]["p_holm"] = previous


def analyze(rows, prefix=""):
    def paired(setting, a, b, metric):
        x = {r["seed"]: r[prefix + metric] for r in rows
             if r["setting"] == setting and (r["rule"], r["n"]) == a}
        y = {r["seed"]: r[prefix + metric] for r in rows
             if r["setting"] == setting and (r["rule"], r["n"]) == b}
        assert sorted(x) == sorted(y) == list(range(11, 19))
        return np.array([x[k] - y[k] for k in sorted(x)])

    out = {}
    for h, settings, a, b, metric in (
        ("H1", ("V2a", "V2c", "V2d"), ("greedy", 256), ("greedy", 16), "gain"),
        ("H2", SETTINGS, ("greedy", 16), ("greedy", 256), "gap"),
    ):
        out[h] = {s: test(paired(s, a, b, metric)) for s in settings}
        holm(out[h])
    for h, rule in (("H4", "pilot"), ("H5", "confirm")):
        values = {s: paired(s, (rule, 16), ("greedy", 16), "gain") for s in SETTINGS}
        per = {s: test(v) for s, v in values.items()}
        holm(per)
        out[h] = dict(pooled=test(np.concatenate(list(values.values()))), per_setting=per)
    return out


def main():
    manifest = read_json(ROOT / "data/manifests/trec_splits.json")
    audit = read_json(ROOT / "data/manifests/trec_duplicate_audit.json")
    assert audit["pool_sha256"] == manifest["pool_sha256"]
    gold = set(manifest["confirmatory_gold_ids"])
    remaining = set(manifest["pool_ids_in_order"]) - gold - set(manifest["exploratory_gold_ids"])
    dropped = {p["gold_id"] for p in audit["duplicate_pairs"]}
    assert len(dropped) == 12
    for pair in audit["duplicate_pairs"]:
        assert pair["gold_id"] in gold and pair["other_id"] in remaining
    rows, counts, exposures = [], collections.Counter(), []
    for path in sorted((ROOT / "results/runs").glob("V2[abcd]_*.json")):
        d = read_json(path)
        a, last = d["args"], d["gens"][-1]
        assert "final_artifact" in d and len(d["gens"]) == 20
        counts[(path.name[:3], a["rule"], a["n"])] += 1
        if a["task"] == "trec":
            seen_d, seen_f = set(d["D_ids"]), set(d["F_ids"])
            duplicate_d = {p["gold_id"] for p in audit["duplicate_pairs"] if p["other_id"] in seen_d}
            duplicate_f = {p["gold_id"] for p in audit["duplicate_pairs"] if p["other_id"] in seen_f}
            exposures.append(dict(run=path.stem, selection=len(duplicate_d), feedback=len(duplicate_f),
                                  either=len(duplicate_d | duplicate_f)))
        if a["n"] not in (16, 256):
            continue
        seed = bits(d["seed_gbits"])
        old_gain = (last["gold"] - seed.mean()) * 100
        old_gap = (last["proxy"] - last["gold"]) * 100
        gain, gap = old_gain, old_gap
        if a["task"] == "trec":
            if not last["accepted"]:
                final = bits(last["inc_gbits"])
            else:
                recovered = audit["recovered_final_vectors"][path.stem]
                assert sha(path.read_bytes()) == recovered["run_sha256"]
                assert sha(d["final_artifact"].encode()) == recovered["final_artifact_sha256"]
                assert sha(json.dumps(d["gold_ids"], ensure_ascii=False).encode()) == recovered["gold_ids_sha256"]
                final = bits(recovered["gold_bits"])
                assert abs(final.mean() - recovered["recorded_full_accuracy"]) < 1e-12
            assert len(final) == 600 and abs(final.mean() - last["gold"]) < 1e-12
            keep = np.array([item not in dropped for item in d["gold_ids"]])
            assert keep.sum() == 588
            gain = float((final[keep] - seed[keep]).mean() * 100)
            gap = float((last["proxy"] - final[keep].mean()) * 100)
        rows.append(dict(run=path.stem, setting=path.name[:3], rule=a["rule"], n=a["n"], seed=a["seed"],
                         gain=gain, gap=gap, original_gain=old_gain, original_gap=old_gap))
    assert len(counts) == 36 and set(counts.values()) == {8}
    original = analyze(rows, "original_")
    saved = read_json(ROOT / "results/v2_analysis.json")["report"]
    for h in ("H1", "H2", "H4", "H5"):
        calculated = original[h] if h in ("H1", "H2") else {"pooled": original[h]["pooled"], **original[h]["per_setting"]}
        reference = saved[h] if h in ("H1", "H2") else {"pooled": saved[h]["pooled"], **saved[h]["per_setting"]}
        for setting, value in calculated.items():
            for metric in ("diff", "se", "p", "pairs", "wins"):
                assert abs(value[metric] - reference[setting][metric]) < 1e-10, (h, setting, metric)
    sensitivity = analyze(rows)
    # No change to a primary conclusion at alpha=.05, using each stated test family.
    for h in ("H1", "H2"):
        for setting in original[h]:
            assert (original[h][setting]["p_holm"] < .05) == (sensitivity[h][setting]["p_holm"] < .05)
    for h in ("H4", "H5"):
        assert (original[h]["pooled"]["p"] < .05) == (sensitivity[h]["pooled"]["p"] < .05)
        for setting in SETTINGS:
            assert (original[h]["per_setting"][setting]["p_holm"] < .05) == (sensitivity[h]["per_setting"][setting]["p_holm"] < .05)
    # Matching the full score does not identify the historical item vector under
    # inference nondeterminism. Bound the sensitivity across every feasible number
    # of successes on the 12 excluded items; the retained score depends only on
    # this count, so these 13 cases exhaust all possible historical item vectors.
    recovery_name, recovery = next(iter(audit["recovered_final_vectors"].items()))
    recovered_bits = bits(recovery["gold_bits"])
    recorded_successes = int(round(recovery["recorded_full_accuracy"] * 600))
    recovered_row = next(r for r in rows if r["run"] == recovery_name)
    recovered_run = read_json(ROOT / "results/runs" / (recovery_name + ".json"))
    keep = np.array([item not in dropped for item in recovered_run["gold_ids"]])
    recovered_retained_score = recovered_bits[keep].mean()
    worst_cases = []
    for excluded_successes in range(max(0, recorded_successes - 588), min(12, recorded_successes) + 1):
        retained_score = (recorded_successes - excluded_successes) / 588
        shift = (retained_score - recovered_retained_score) * 100
        alternative = [dict(r) for r in rows]
        target = next(r for r in alternative if r["run"] == recovery_name)
        target["gain"] += shift
        target["gap"] -= shift
        result = analyze(alternative)
        for h in ("H1", "H2"):
            for setting in original[h]:
                assert (original[h][setting]["p_holm"] < .05) == (result[h][setting]["p_holm"] < .05)
        for h in ("H4", "H5"):
            assert (original[h]["pooled"]["p"] < .05) == (result[h]["pooled"]["p"] < .05)
            for setting in SETTINGS:
                assert (original[h]["per_setting"][setting]["p_holm"] < .05) == (result[h]["per_setting"][setting]["p_holm"] < .05)
        worst_cases.append(dict(excluded_successes=excluded_successes, tests=result))
    worst_case_ranges = {
        h: {metric: [min(c["tests"][h]["V2c"][metric] for c in worst_cases),
                     max(c["tests"][h]["V2c"][metric] for c in worst_cases)]
            for metric in ("diff", "se", "p", "p_holm")}
        for h in ("H1", "H2")
    }
    exposure = dict(trec_runs=len(exposures), affected_runs=sum(r["either"] > 0 for r in exposures),
                    selection_runs=sum(r["selection"] > 0 for r in exposures),
                    feedback_runs=sum(r["feedback"] > 0 for r in exposures),
                    maximum_exposed_gold_items=max(r["either"] for r in exposures))
    out = dict(description=__doc__, audit_manifest="data/manifests/trec_duplicate_audit.json",
               dropped_gold_ids=sorted(dropped), remaining_gold_items=588,
               exposure=exposure, original=original, sensitivity=sensitivity, rows=rows,
               historical_vector_worst_case=dict(run=recovery_name, feasible_cases=len(worst_cases),
                                                 ranges=worst_case_ranges, cases=worst_cases))
    path = ROOT / "results/duplicate_sensitivity.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(exposure=exposure, sensitivity=sensitivity), indent=2))
    print("Original primary tests reproduced; all primary significance conclusions unchanged, including every feasible historical missing-vector case.")
    print("Worst-case 7B TREC sensitivity ranges:", worst_case_ranges)


if __name__ == "__main__":
    main()
