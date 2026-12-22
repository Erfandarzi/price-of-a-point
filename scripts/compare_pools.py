"""Compare rebuilt task pools with the authors' manifests (ids, order, label sets)."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
for t in ("trec", "banking77", "gsm8k"):
    man = json.loads((root / "data/manifests" / f"{t}_splits.json").read_text())
    rows = [json.loads(l) for l in (root / "data" / f"{t}.jsonl").read_text().split("\n") if l.strip()]
    ids = [r["id"] for r in rows]
    want = man["pool_ids_in_order"]
    same_order = ids == want
    print(f"{t}: rebuilt {len(ids)} rows, manifest {len(want)}; same ids in same order: {same_order}")
    if not same_order:
        print("   missing:", len(set(want) - set(ids)), " extra:", len(set(ids) - set(want)))
    print("   manifest keys:", [k for k in man if k != "pool_ids_in_order"][:12])
    raw = (root / "data" / f"{t}.jsonl").read_bytes()
    print("   first row bytes:", raw[:160])
orig = json.loads(Path(sys.argv[2]).read_text())
new = json.loads((root / "data" / "banking77_labels.json").read_text())
print("\nbanking77 labels: same list:", orig == new, "| orig", len(orig), "new", len(new))
if orig != new:
    print("   first differences:", [(a, b) for a, b in zip(orig, new) if a != b][:5])
