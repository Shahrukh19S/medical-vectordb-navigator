"""Evaluation: grading the navigator's answers with a language-model judge, under rules written before the run.

Modules:
- `judge.py`: the judge call. The judge prompt and its JSON output shape (versioned and fingerprinted), every
  request setting made explicit (model, effort, output limit), a reply read back by its stop reason, and a
  usage ledger on disk that enforces a call cap and a dollar stop across restarts.
- `controls.py`: planted faults made by code from real answers (a false sentence added, the answer's fact
  swapped, the fact-holding passages removed, the answer paired with another question), so a judge can be
  tested on items whose right grade is known in advance.
- `metrics.py`: from repeated grades to reported numbers: one score per answer and metric (the median of its
  grades, with a fixed rule for blanks), shares with Wilson intervals, a mean with a seeded bootstrap
  interval, the judge's own run-to-run noise, and the cases code decides without the judge.

The answer passages, the key's checked reference and the answers themselves come from earlier stages and are
only read here. The hosted page never imports this package.
"""

# pathlib: where this package keeps its working files
from pathlib import Path

from navigator import PROJECT_ROOT

# Working files that are never committed: raw usage ledgers, saved labels and copies of sealed questions.
# Committed records hold scores, counts and fingerprints only.
DATA_DIR: Path = PROJECT_ROOT / "data" / "evaluation"
