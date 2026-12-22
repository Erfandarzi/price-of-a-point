"""Checks (model calls) a released Hu & Tang loop run has spent after each generation.

Two facts about the records, both easy to miss:
  * `evals` is a running total, not a per-generation count.
  * `evals` leaves one cost out. With --fail_pool N the editor studies mistakes on a
    separate pool of N labelled items, and selfimprove.py scores every incumbent on that
    pool once (repeat scores come from its cache). Those calls are added here.
"""


def checks_after(args: dict, gens: list) -> list[int]:
    pool = args.get("fail_pool") or 0
    studied, out = set(), []
    for g in gens:
        studied.add(g["inc_h"])
        out.append(int(g.get("evals") or 0) + pool * len(studied))
    return out
