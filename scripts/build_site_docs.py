"""Render project documents as pages of the RSI website, in its style.

    python scripts/build_site_docs.py <project dir> <site dir>

Author names are replaced by arXiv ids (the site names no people). Re-run after a
document changes, then deploy the site.
"""
import re
import sys
from pathlib import Path

import markdown

DOCS = [  # (source file, page, nav title)
    ("RESULTS.md", "doc-results.html", "Paper 1: results so far"),
    ("RESULTS_DEEP.md", "doc-deep.html", "Paper 1: deeper analysis"),
    ("RESULTS_H100.md", "doc-h100.html", "Results from the GPU runs"),
    ("PREREG_sealed_half.md", "doc-prereg-sealed.html", "Paper 1: sealed-half predictions"),
    ("PREREG_live.md", "doc-prereg-live.html", "Paper 1: live-run predictions"),
    ("PAPER2_PLAN.md", "doc-paper2.html", "Paper 2: plan"),
    ("RUNBOOK_H100.md", "doc-runbook.html", "Runbook: picking up on an H100"),
]
NAMES = [
    (r"Hu & Tang's", "arXiv 2610.09239's"), (r"Hu & Tang", "arXiv 2610.09239"),
    (r"Li et al\.? \(2612\.16674\)", "2612.16674"), (r"Li et al\.?", "2612.16674"),
]
PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>Crutch Coefficient — {title}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400&display=swap" rel="stylesheet">
<link rel="stylesheet" href="style.css">
<style>main table {{ display:block; overflow-x:auto; }} pre {{ overflow-x:auto; background:var(--chip-todo); padding:12px; border-radius:8px; font-size:13px; }}</style>
</head>
<body>
<nav class="site"><div class="in">
  <a class="brand" href="index.html">Crutch Coefficient</a>
  <a class="p" href="index.html">Now</a>
  <a class="p on" href="papers.html">Papers</a>
  <a class="p" href="plan.html">The plan</a>
  <a class="p" href="background.html">Background</a>
  <button id="t" aria-label="Toggle colour theme">theme</button>
</div></nav>
<main>
<p class="cite"><a href="papers.html#docs">← All documents</a></p>
{body}
<footer>Working document, rendered from the project files. Exploratory results are labelled as such.</footer>
</main>
<script src="theme.js"></script>
</body>
</html>
"""


def main(project: str, site: str) -> None:
    built = []
    for src, page, title in DOCS:
        p = Path(project) / src
        if not p.exists():
            print(f"skip {src} (not written yet)")
            continue
        text = p.read_text()
        for pat, rep in NAMES:
            text = re.sub(pat, rep, text)
        body = markdown.markdown(text, extensions=["tables", "fenced_code"])
        (Path(site) / page).write_text(PAGE.format(title=title, body=body))
        built.append(page)
    print("built:", ", ".join(built))


if __name__ == "__main__":
    main(*sys.argv[1:3])
