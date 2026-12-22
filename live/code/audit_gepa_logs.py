"""Audit GEPA run logs for infrastructure errors (which DSPy silently scores as wrong answers).
Usage: python audit_gepa_logs.py LOGDIR  -> prints runs whose logs contain connection/file-descriptor errors."""
import glob
import os
import re
import sys

SIG = re.compile(r"Too many open files|Errno 24|APIConnectionError|ConnectError|Connection refused|InternalServerError|"
                 r"ServiceUnavailable|APITimeoutError|ReadTimeout|RemoteDisconnected")
CTX = re.compile(r"ContextWindowExceededError")
bad, ctx = {}, {}
for p in sorted(glob.glob(os.path.join(sys.argv[1], "G_*.log"))):
    lines = open(p, encoding="utf-8", errors="replace").read().splitlines()
    hits = [l.strip()[:160] for l in lines if SIG.search(l)]
    ctx[os.path.basename(p)[:-4]] = sum(1 for l in lines if l.startswith("dspy.utils.exceptions.ContextWindowExceededError"))
    if hits:
        bad[os.path.basename(p)[:-4]] = (len(hits), hits[0])
for k, (n, first) in bad.items():
    print(f"{k}\t{n}\t{first}")
print(f"{len(bad)} runs with infrastructure-error signatures", file=sys.stderr)
print("reflection context-window failures per run:", {k: v for k, v in ctx.items() if v}, file=sys.stderr)
