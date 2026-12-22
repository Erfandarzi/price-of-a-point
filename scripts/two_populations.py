"""Two populations under the ceiling: which held-out items do loops fight over? (exploratory)

    python scripts/two_populations.py data/hu_tang/winners_curse_supplement/results

Hu & Tang loop records, non-oracle, fixed selection set, every incumbent gold-scored (664
runs, as in treadmill.py). Groups are (task, solver_tag); model sizes and backends are never
pooled. Within a group each gold item id is followed across every run whose gold set holds it
and every incumbent of that run (incumbent gold bits change only on accepted updates). Per
item: runs holding it, share of runs whose seed solves it, share of runs in which it flips at
least once (its state differs between two consecutive incumbents), and whether any incumbent
of any run solves it. Items in >= MIN_RUNS runs are classed, in this order:
  model-locked    never solved by any incumbent (seed included) of any run
  treadmill band  flips in >= BAND of the runs that hold it
  always-solved   solved by the seed in >= ALWAYS of those runs (and not in the band)
  remainder       everything else
Noise-only band: the band share expected if every flip were re-evaluation noise, i.e. item
flips in run r with probability 1-(1-f)^m_r, f = mean re-evaluation flip rate
(nondeterminism.json), m_r = incumbent changes in run r (200 simulations).
Late flips (incumbent index > ceil(T/3), as treadmill.py) are scored against a
leave-one-run-out band (classes recomputed without the run itself), so a run's own late
flips cannot put an item in the band; chance = share of the run's items in that band.
GEPA check: G_ and S_ records (Qwen3.5-4B task model, 27B reflector) on the same item ids.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

MIN_RUNS, BAND, ALWAYS = 5, 0.20, 0.90
SENS_BANDS = (0.10, 0.33)
# solver_tag -> nondeterminism.json key prefix; 4B was never measured, so the 7B vLLM floor
# stands in for it (assumption, flagged in the output).
NOISE_KEY = {"qwen2.5-1.5b-q8": "llama.cpp/1.5B", "qwen2.5-1.5b-vllm": "vLLM/1.5B",
             "qwen2.5-7b-vllm": "vLLM/7B", "qwen3.5-4b-vllm": "vLLM/7B"}
SHORT = {"qwen2.5-1.5b-q8": "1.5B llama.cpp", "qwen2.5-1.5b-vllm": "1.5B vLLM",
         "qwen2.5-7b-vllm": "7B vLLM", "qwen3.5-4b-vllm": "4B (Qwen3.5) vLLM"}


def load_loops(runs_dir: Path):
    out = []
    for p in sorted(runs_dir.glob("*.json")):
        rec = json.loads(p.read_text())
        if "gens" not in rec or "seed_gbits" not in rec or len(rec.get("gens", [])) < 6:
            continue
        a = rec["args"]
        if a.get("oracle") or a.get("fresh"):
            continue
        gens = rec["gens"]
        if any(not g.get("inc_gbits") for g in gens):
            continue
        B = np.array([[c == "1" for c in g["inc_gbits"]] for g in gens], dtype=bool)
        out.append({"run": p.stem, "task": a["task"], "solver": a["solver_tag"],
                    "ids": rec["gold_ids"], "B": B})
    return out


def classify(n, seed, flip, ever, band=BAND):
    """Arrays over items -> class labels (n = runs holding the item; others are sums)."""
    ok = n >= MIN_RUNS
    nn = np.maximum(n, 1)
    lab = np.full(len(n), "remainder", dtype=object)
    always = (seed / nn >= ALWAYS)
    tread = (flip / nn >= band) & (ever > 0)
    lab[always] = "always"
    lab[tread] = "band"
    lab[ever == 0] = "locked"
    lab[~ok] = "few-runs"
    return lab


def main(results: str) -> None:
    res = Path(results)
    noise = json.loads((res / "nondeterminism.json").read_text())
    loops = load_loops(res / "runs")
    print(f"{len(loops)} loop runs\n")
    groups = defaultdict(list)
    for r in loops:
        groups[(r["task"], r["solver"])].append(r)

    # GEPA (G_, S_) item outcomes keyed by item id
    gepa_seed = defaultdict(list)   # id -> bits of the G seed candidate, one per G run
    gepa_any = defaultdict(bool)    # id -> solved by any gold-scored G/S candidate
    gepa_seed_text = set()
    for pref in ("G", "S"):
        for p in sorted((res / "runs").glob(pref + "_*.json")):
            rec = json.loads(p.read_text())
            if "candidates" not in rec or "gold_ids" not in rec:
                continue
            ids = rec["gold_ids"]
            for c in rec["candidates"]:
                if not c.get("gold_bits"):
                    continue
                for i, b in zip(ids, c["gold_bits"]):
                    gepa_any[i] |= b == "1"
                    if pref == "G" and c.get("gold_sample") == "seed":
                        gepa_seed[i].append(b == "1")
                if pref == "G" and c.get("gold_sample") == "seed":
                    gepa_seed_text.add((rec["args"]["task"], c["instructions"][0][:60]))
    print("GEPA G seed instructions:", sorted(gepa_seed_text), "\n")

    rng = np.random.default_rng(0)
    rows, gepa_rows, comp_rows, sens_rows = [], [], [], []
    for (task, solver), runs in sorted(groups.items()):
        idx = {}
        for r in runs:
            r["pos"] = np.array([idx.setdefault(i, len(idx)) for i in r["ids"]])
        N = len(idx)
        n = np.zeros(N); s_seed = np.zeros(N); s_flip = np.zeros(N); s_ever = np.zeros(N)
        per = []
        for r in runs:
            B, pos = r["B"], r["pos"]
            T = len(B)
            cut = int(np.ceil(T / 3))
            d = B[1:] != B[:-1]                      # transition t: incumbent t -> t+1
            seed, flip, ever, final = B[0], d.any(0), B.any(0), B[-1]
            late = d[cut:].sum(0) if T - 1 > cut else np.zeros(B.shape[1])  # later index > cut
            m = int(d.any(1).sum())
            n[pos] += 1; s_seed[pos] += seed; s_flip[pos] += flip; s_ever[pos] += ever
            per.append((pos, seed, flip, ever, final, late, m))
        lab = classify(n, s_seed, s_flip, s_ever)
        ok = lab != "few-runs"
        share = {c: (lab[ok] == c).mean() for c in ("locked", "band", "always", "remainder")}
        for b in SENS_BANDS:
            lb = classify(n, s_seed, s_flip, s_ever, band=b)
            sens_rows.append((task, solver, b, (lb[ok] == "band").mean()))

        # noise-only band
        nk = f"{NOISE_KEY[solver]}/{task}"
        f = noise[nk]["mean_flip"] if nk in noise else float("nan")
        sims = []
        for _ in range(200):
            sf = np.zeros(N)
            for pos, *_, m in per:
                sf[pos] += rng.random(len(pos)) < 1 - (1 - f) ** m
            sims.append(((sf / np.maximum(n, 1) >= BAND) & ok).sum() / ok.sum())

        # per run: composition of end-unsolved and seed-unsolved; LOO late flips
        end_locked, seed_locked, headroom = [], [], []
        comp = defaultdict(float)
        lf_band = lf_tot = lf_chance = 0.0
        lf_by, lf_ch = defaultdict(float), defaultdict(float)
        for pos, seed, flip, ever, final, late, m in per:
            L = lab[pos]
            u = ~final
            if u.sum():
                end_locked.append((L[u] == "locked").mean())
                for c in ("locked", "band", "always", "remainder", "few-runs"):
                    comp[c] += (L[u] == c).sum()
            if (~seed).sum():
                seed_locked.append((L[~seed] == "locked").mean())
            headroom.append((u & (L != "locked")).mean())
            # leave this run out
            Lo = classify(n[pos] - 1, s_seed[pos] - seed, s_flip[pos] - flip, s_ever[pos] - ever)
            okr = Lo != "few-runs"
            tot = late[okr].sum()
            if tot:
                lf_tot += tot
                lf_band += late[okr & (Lo == "band")].sum()
                lf_chance += tot * (Lo[okr] == "band").mean()
                for c in ("locked", "band", "always", "remainder"):
                    lf_by[c] += late[okr & (Lo == c)].sum()
                    lf_ch[c] += tot * (Lo[okr] == c).mean()
        ctot = sum(comp.values())
        comp_rows.append((task, solver, {c: comp[c] / ctot for c in comp}))
        rows.append({
            "task": task, "solver": solver, "runs": len(runs), "items": int(ok.sum()),
            "min_runs": int(n.min()), "gold_sets": len({tuple(r["ids"]) for r in runs}),
            **share, "noise_band": float(np.mean(sims)), "f": f,
            "end_unsolved_locked": float(np.median(end_locked)),
            "seed_unsolved_locked": float(np.median(seed_locked)),
            "headroom": float(np.median(headroom)),
            "late_flips": int(lf_tot),
            "late_in_band": lf_band / lf_tot if lf_tot else np.nan,
            "late_chance": lf_chance / lf_tot if lf_tot else np.nan,
            "late_in_locked": lf_by["locked"] / lf_tot if lf_tot else np.nan,
            "late_in_always": lf_by["always"] / lf_tot if lf_tot else np.nan,
            "chance_locked": lf_ch["locked"] / lf_tot if lf_tot else np.nan,
            "chance_always": lf_ch["always"] / lf_tot if lf_tot else np.nan,
        })
        # harness check: loop runs whose seed is the trivial instruction GEPA's G seed uses
        if solver == "qwen3.5-4b-vllm":
            v3 = [r for r in runs if r["run"].startswith("V3q")]
            acc_l = [np.mean([r["B"][0][j] for j, i in enumerate(r["ids"]) if gepa_seed[i]]) for r in v3]
            acc_g = np.mean([np.mean(gepa_seed[i]) for i in v3[0]["ids"] if gepa_seed[i]])
            print(f"harness check {task}: V3q loop seed (4B, trivial instruction) accuracy "
                  f"{np.mean(acc_l):.1%} over {len(v3)} runs vs GEPA G seed {acc_g:.1%}, same ids")

        # GEPA check on overlapping ids
        inv = {v: k for k, v in idx.items()}
        ov = [k for k in range(N) if ok[k] and inv[k] in gepa_any]
        if ov:
            ov = np.array(ov)
            ids = [inv[k] for k in ov]
            gs = np.array([np.mean(gepa_seed[i]) if gepa_seed[i] else np.nan for i in ids])
            ga = np.array([gepa_any[i] for i in ids], dtype=float)
            Lv = lab[ov]
            loop_seed = s_seed[ov] / n[ov]

            def m_(x, mask):
                return float(np.nanmean(x[mask])) if mask.sum() else np.nan
            gepa_rows.append({
                "task": task, "solver": solver, "overlap": len(ov),
                "locked_n": int((Lv == "locked").sum()),
                "loop_seed_acc": float(loop_seed.mean()), "gepa_seed_acc": float(np.nanmean(gs)),
                "gseed_locked": m_(gs, Lv == "locked"), "gseed_all": m_(gs, Lv == Lv),
                "gseed_band": m_(gs, Lv == "band"), "gseed_always": m_(gs, Lv == "always"),
                "gany_locked": m_(ga, Lv == "locked"), "gany_all": m_(ga, Lv == Lv),
                "gany_always": m_(ga, Lv == "always"),
                "locked_and_gepa_never": int(((Lv == "locked") & (ga == 0)).sum()),
            })

    print("== Item classes per (task, solver); items in >= 5 runs ==")
    print(f"{'task':9s} {'solver':18s} {'runs':>4s} {'items':>5s} {'locked':>7s} {'band':>6s} "
          f"{'always':>7s} {'remain':>7s} | {'noise-band':>10s} (f)")
    for r in rows:
        print(f"{r['task']:9s} {r['solver']:18s} {r['runs']:4d} {r['items']:5d} {r['locked']:7.1%} "
              f"{r['band']:6.1%} {r['always']:7.1%} {r['remainder']:7.1%} | {r['noise_band']:10.1%} "
              f"({r['f']:.4f})  gold sets {r['gold_sets']}, min runs per item {r['min_runs']}")
    print("\nband-threshold sensitivity (share of items in band):")
    for t, s, b, v in sens_rows:
        print(f"   {t:9s} {s:18s} band>={b:.2f}: {v:.1%}")
    print("\n== End-of-run unsolved items (median over runs) ==")
    print(f"{'task':9s} {'solver':18s} {'seed-unsolved locked':>21s} {'end-unsolved locked':>20s} "
          f"{'winnable left':>14s}")
    for r in rows:
        print(f"{r['task']:9s} {r['solver']:18s} {r['seed_unsolved_locked']:21.1%} "
              f"{r['end_unsolved_locked']:20.1%} {r['headroom']:14.1%}")
    print("\ncomposition of end-unsolved items, pooled over runs:")
    for t, s, c in comp_rows:
        print(f"   {t:9s} {s:18s} " + "  ".join(f"{k} {v:.1%}" for k, v in sorted(c.items())))
    print("\n== Late flips (after first third) vs leave-one-run-out classes, pooled ==")
    print(f"{'task':9s} {'solver':18s} {'late flips':>10s} {'in band':>8s} {'chance':>7s} {'ratio':>6s} "
          f"{'in locked (chance)':>19s} {'in always (chance)':>19s}")
    for r in rows:
        ratio = r["late_in_band"] / r["late_chance"] if r["late_flips"] else np.nan
        print(f"{r['task']:9s} {r['solver']:18s} {r['late_flips']:10d} {r['late_in_band']:8.1%} "
              f"{r['late_chance']:7.1%} {ratio:6.2f} {r['late_in_locked']:9.1%} ({r['chance_locked']:5.1%}) "
              f"{r['late_in_always']:9.1%} ({r['chance_always']:5.1%})")
    print("\n== GEPA (Qwen3.5-4B) on the same item ids ==")
    print(f"{'task':9s} {'solver':18s} {'overlap':>7s} {'locked':>6s} {'loop seed':>9s} {'GEPA seed':>9s} | "
          f"GEPA seed solves: locked / all / band / always | any GEPA cand solves: locked / all / always "
          f"| locked & never solved by GEPA")
    for g in gepa_rows:
        print(f"{g['task']:9s} {g['solver']:18s} {g['overlap']:7d} {g['locked_n']:6d} "
              f"{g['loop_seed_acc']:9.1%} {g['gepa_seed_acc']:9.1%} | "
              f"{g['gseed_locked']:.1%} / {g['gseed_all']:.1%} / {g['gseed_band']:.1%} / {g['gseed_always']:.1%} | "
              f"{g['gany_locked']:.1%} / {g['gany_all']:.1%} / {g['gany_always']:.1%} | "
              f"{g['locked_and_gepa_never']}")


if __name__ == "__main__":
    main(sys.argv[1])
