"""The check counter, tested against an independent replay of the released loop.

    pytest tests/test_checks.py

The replay never reads `evals`. It rebuilds the bill from what each record says happened
(items, proposals, versions held), following winners_curse_supplement/code/selfimprove.py.
Needs the unpacked records (unpack_data.py).
"""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from checks import checks_after  # noqa: E402

RUNS = ROOT / "data/hu_tang/winners_curse_supplement/results/runs"
pytestmark = pytest.mark.skipif(not RUNS.exists(), reason="records not unpacked")


@pytest.fixture(scope="module")
def loops():
    out = {}
    for p in sorted(RUNS.glob("*.json")):
        rec = json.loads(p.read_text())
        if rec.get("gens") and "seed_gbits" in rec:
            out[p.stem] = rec
    return out


def replay(args, gens):
    """Model calls after each generation. None where a selection set grew after the last record."""
    size = [len(g["inc_dbits"]) for g in gens]  # items in the selection set, as scored
    memory, total, bill = set(), size[0], []
    for i, g in enumerate(gens):
        if args.get("fresh"):
            total += size[i]
        if args.get("fail_pool") and g["inc_h"] not in memory:
            memory.add(g["inc_h"])
            total += args["fail_pool"]
        total += len(g["cands"]) * size[i]
        if i + 1 < len(gens):
            total += 0 if args.get("fresh") else size[i + 1] - size[i]
        bill.append(None if i + 1 == len(gens) and args.get("budget") else total)
    return bill


def test_all_released_loops_are_covered(loops):
    assert len(loops) == 686
    assert sum(bool(r["args"].get("fail_pool")) for r in loops.values()) == 396


def test_matches_the_replay_in_every_generation_of_every_run(loops):
    wrong = [name for name, r in loops.items()
             if any(want is not None and want != got
                    for want, got in zip(replay(r["args"], r["gens"]), checks_after(r["args"], r["gens"])))]
    assert not wrong, wrong[:5]


def test_counts_never_fall(loops):
    for name, r in loops.items():
        c = checks_after(r["args"], r["gens"])
        assert all(a <= b for a, b in zip(c, c[1:])), name


def test_runs_without_a_pool_keep_the_stored_counter(loops):
    for name, r in loops.items():
        if not r["args"].get("fail_pool"):
            assert checks_after(r["args"], r["gens"]) == [g["evals"] for g in r["gens"]], name


def test_a_version_is_charged_to_the_pool_once():
    gens = [{"inc_h": h, "evals": e} for h, e in (("a", 10), ("a", 20), ("b", 30), ("a", 40))]
    assert checks_after({"fail_pool": 256}, gens) == [266, 276, 542, 552]
    assert checks_after({"fail_pool": 0}, gens) == [10, 20, 30, 40]
    assert checks_after({}, gens) == [10, 20, 30, 40]
    assert checks_after({"fail_pool": 256}, []) == []


def test_no_other_script_reads_the_raw_counter():
    raw = re.compile(r"""["']evals["']""")
    readers = [p.name for p in (ROOT / "scripts").glob("*.py") if raw.search(p.read_text())]
    assert readers == ["checks.py"]


def test_published_tables_use_the_counter(loops):
    import csv
    csv.field_size_limit(10**9)
    with (ROOT / "results/runs.csv").open() as f:
        rows = {r["run"]: int(r["checks_total"]) for r in csv.DictReader(f)}
    assert set(rows) == set(loops)
    for name, r in loops.items():
        assert rows[name] == checks_after(r["args"], r["gens"])[-1], name
