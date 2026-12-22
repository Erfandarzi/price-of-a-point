"""Restrict a rebuilt pool to the authors' manifest ids, in manifest order."""
import json
import sys
from pathlib import Path

root, task = Path(sys.argv[1]), sys.argv[2]
want = json.loads((root / "data/manifests" / f"{task}_splits.json").read_text())["pool_ids_in_order"]
path = root / "data" / f"{task}.jsonl"
rows = {r["id"]: r for r in (json.loads(l) for l in path.read_text().split("\n") if l.strip())}
with path.open("w", encoding="utf-8") as f:
    for i in want:
        f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
print(f"{task}: kept {len(want)} of {len(rows)} rows, manifest order")
