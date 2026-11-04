"""Corpus building: choose licence-checked articles, store their full text, and write the manifest.

The pipeline, in order (each stage is a CLI command, `uv run python -m navigator.corpus <command>`):
1. probe  - a handful of known articles end to end, recording which field arrives from which service.
2. pool   - every candidate for each topic from Europe PMC search, frozen to disk and sorted.
3. gate   - a seeded sample checked against Europe PMC, NCBI's PMC Cloud record and the article's own XML.
4. report - counts and rates computed from the manifest.

Where things live (all paths derive from the project root, so the code works from any working directory):
- data/cache/  every web response, keyed by URL, so a re-run makes no network calls (git-ignored);
- data/pool/   the frozen candidate pool (git-ignored; its SHA-256 goes in the manifest);
- data/raw/    the full-text XML of every included article (git-ignored; licence-bearing);
- data/runs/   one private record per live or cached run (call counts, timings, decisions; git-ignored);
- manifest/    the committed manifest, exclusion list and attribution file.
"""

# pathlib: the type of the paths below
from pathlib import Path

# navigator: PROJECT_ROOT, resolved from the package location (and importing it loads .env)
import navigator

DATA_DIR = navigator.PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
POOL_DIR = DATA_DIR / "pool"
RAW_DIR = DATA_DIR / "raw"
RUNS_DIR = DATA_DIR / "runs"
MANIFEST_DIR = navigator.PROJECT_ROOT / "manifest"


def next_run_path(stem: str) -> Path:
    """`data/runs/<stem>_runN.json` with the first unused N, so a run never overwrites an earlier one."""
    number = 1
    while (RUNS_DIR / f"{stem}_run{number}.json").exists():
        number += 1
    return RUNS_DIR / f"{stem}_run{number}.json"
