import json, sys
from pathlib import Path

def show(o, depth=0, maxd=3, key="root"):
    pad = "  " * depth
    if isinstance(o, dict):
        print(f"{pad}{key}: dict[{len(o)}]")
        if depth < maxd:
            for k, v in list(o.items())[:30]:
                show(v, depth + 1, maxd, k)
    elif isinstance(o, list):
        desc = type(o[0]).__name__ if o else "empty"
        print(f"{pad}{key}: list[{len(o)}] of {desc}")
        if o and depth < maxd and isinstance(o[0], (dict, list)):
            show(o[0], depth + 1, maxd, key + "[0]")
    else:
        s = repr(o)
        print(f"{pad}{key}: {s[:90]}")

p = Path(sys.argv[1])
show(json.loads(p.read_text()), maxd=int(sys.argv[2]) if len(sys.argv) > 2 else 3)
