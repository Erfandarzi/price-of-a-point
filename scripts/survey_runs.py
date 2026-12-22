"""Survey the Hu & Tang run records: families, fields, and one candidate."""
import collections
import json
import re
import sys
from pathlib import Path

runs = Path(sys.argv[1])
fam = collections.Counter(re.sub(r"_s\d+$", "", p.stem) for p in runs.glob("*.json"))
print(f"{sum(fam.values())} records in {len(fam)} families")
for k, v in sorted(fam.items()):
    print(f"  {v:3d}  {k}")

rec = json.loads((runs / "E2_banking77_greedy_n16_K4_s1.json").read_text())
c = rec["gens"][0]["cands"][0]
print("\ncandidate fields:")
for k, v in c.items():
    print(f"  {k}: {repr(v)[:100]}")
print("\ngeneration keys:", list(rec["gens"][0].keys()))

top = collections.Counter()
for p in runs.glob("*.json"):
    top[tuple(sorted(json.loads(p.read_text()).keys()))] += 1
print("\ntop-level key sets:")
for k, v in top.most_common():
    print(f"  {v:3d}  {k}")
