"""Clean text: turn each manifest article's JATS XML into clean, readable text blocks, then freeze them.

Commands (`uv run python -m navigator.text <command>`), added step by step:
- inventory - count what the 500 articles' XML contains (element kinds, section titles, abstract types, boxes,
  cross-reference types), so the keep or drop rules are drawn from measured facts, not guesses;
- build - extract every article under the approved rules (`rules.py`, `extract.py`): writes the clean text to
  data/text/articles.jsonl and the counts to results/text_report.json;
- report - print the main figures of that report;
- show PMC... - print articles' clean text with their section paths, to read against the PMC page;
- audit-set - choose (from a fixed seed) and record the articles a reviewer reads in the text audit.

Where things live (all paths derive from the project root):
- data/raw/   the input: one verified XML file per manifest article (git-ignored; written by the corpus gate);
- data/text/  the frozen clean text (git-ignored: it is full article text);
- results/    committed reports that carry counts and titles only, never article text.
"""

# navigator: PROJECT_ROOT, resolved from the package location (importing it also loads .env)
import navigator

TEXT_DIR = navigator.PROJECT_ROOT / "data" / "text"
RESULTS_DIR = navigator.PROJECT_ROOT / "results"
INVENTORY_FILE = RESULTS_DIR / "text_inventory.json"
ARTICLES_FILE = TEXT_DIR / "articles.jsonl"
REPORT_FILE = RESULTS_DIR / "text_report.json"
AUDIT_SET_FILE = RESULTS_DIR / "text_audit_set.json"
