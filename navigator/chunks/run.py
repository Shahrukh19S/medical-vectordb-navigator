"""The chunk stage's runs, built on split, header and fit: the edge-case check and the stop-window record.

Each run reads the frozen clean text, loads the five tokenizers offline, and writes a small committed record of
counts and article ids only (never article text) through the leak-scanning, no-overwrite writer:

- `results/chunk_edge_set.json`   the edge-case LISTING, written before the check runs (the selection is fixed
                                  first, so the check cannot pick articles it handles well);
- `results/chunk_edge_check.json` the check: every hard rule on every edge chunk, and which cut paths ran;
- `results/chunk_window.json`     the pre-registered stop window on the full run's chunk total.

The window record refuses to be replaced without `--overwrite` like every record here, and it must exist before
the full build runs: that order is what makes it pre-registered.
"""

# json: read the clean text and audit set, write the records
import json

# math: the window's bounds are rounded outward, so the window is never narrower than plus or minus 25 percent
import math

# collections.Counter: tallies summed over articles
from collections import Counter

# dataclasses: the loaded context handed to every run
from dataclasses import dataclass

# pathlib.Path: record and input locations
from pathlib import Path

from navigator.chunks import BODY_TOKENS, HEADER_TOKENS, RESULTS_DIR
from navigator.chunks.edges import select
from navigator.chunks.fetch import snapshot_path
from navigator.chunks.fit import ModelCheck, fit_all, model_checks
from navigator.chunks.models import CANDIDATES, read_limit
from navigator.chunks.probe import probe_pmcids
from navigator.chunks.split import article_text, chunk_article
from navigator.chunks.tokens import load_all, rule_counter
from navigator.records import write_text
from navigator.text import ARTICLES_FILE, AUDIT_SET_FILE

EDGE_SET_FILE = RESULTS_DIR / "chunk_edge_set.json"
EDGE_CHECK_FILE = RESULTS_DIR / "chunk_edge_check.json"
WINDOW_FILE = RESULTS_DIR / "chunk_window.json"
WINDOW_MARGIN = 0.25  # plus or minus 25 percent around the expected total
SEED = 2026  # the project's fixed seed (the audit set used it too)

# The kinds of cut the chunker can make, and the tally key or piece kind that shows each one ran.
CUT_PATHS = {
    "whole block": "block",
    "cut at lines": "line",
    "cut at sentences": "sentence",
    "cut at a token window": "window",
    "cut inside a block": "cuts inside a block",
    "short section tail": "short chunks: a section tail",
    "short whole section": "short chunks: a whole section",
    "shortened header": "shortened headers",
    "cut title": "cut titles",
    "repeated body": "repeated bodies",
}


class RunError(Exception):
    """A run cannot go ahead (a missing listing, a broken guarantee); nothing is written."""


@dataclass
class Context:
    """Everything a run needs, loaded once: tokenizers, per-model checks and the counting rule."""

    tokenizers: dict
    checks: list[ModelCheck]
    measure: object  # the counting rule: text -> tokens, highest among the binding tokenizers
    limits: dict
    limit_sources: dict  # which settings file (or the model card) gave each limit


def load_context() -> Context:
    """Load the five tokenizers and limits offline and build the counting rule from the binding ones."""
    tokenizers = load_all()
    read = {spec.key: read_limit(snapshot_path(spec), spec) for spec in CANDIDATES}
    limits = {key: value.limit for key, value in read.items()}
    checks = model_checks(CANDIDATES, tokenizers, limits)
    measure = rule_counter(tokenizers, [c.key for c in checks if c.binds])
    return Context(tokenizers, checks, measure, limits, {key: value.source for key, value in read.items()})


def read_articles(articles_file: Path = ARTICLES_FILE) -> list[dict]:
    with open(articles_file, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def kept_words(articles: list[dict]) -> int:
    return sum(len(block["text"].split()) for article in articles for block in article["blocks"])


@dataclass
class Checked:
    """Chunks that passed every guarantee and check, with what the report needs about each one."""

    chunks: list
    tokens: list[dict]  # per chunk: tokens of each model's real input, special tokens included
    body_tokens: list[int]  # per chunk: the body under the counting rule
    header_tokens: list[int]  # per chunk: the header under the counting rule
    tally: Counter
    headroom: dict[str, int]


def chunk_and_check(articles: list[dict], context: Context) -> Checked:
    """Chunk the articles, prove the guarantees on every chunk, and run every per-model check.

    Raises RunError on a broken guarantee (a body that is not an exact slice, a body or header over its
    budget), SplitError (from the splitter) on text it cannot cut, and FitError (from `fit_all`) on a chunk that
    does not fit a model.
    """
    chunks, tally, body_tokens, header_tokens = [], Counter(), [], []
    for article in articles:
        text = article_text(article)
        article_chunks, article_tally = chunk_article(article, context.measure)
        for chunk in article_chunks:
            if text[chunk.start : chunk.end] != chunk.body:
                raise RunError(f"{chunk.id}: body is not an exact slice of {article['pmcid']}")
            body_tokens.append(context.measure(chunk.body))
            header_tokens.append(context.measure(chunk.header))
            if body_tokens[-1] > BODY_TOKENS or header_tokens[-1] > HEADER_TOKENS:
                raise RunError(f"{chunk.id}: body or header over its budget")
            tally.update(piece.kind for piece in chunk.pieces)
        chunks.extend(article_chunks)
        tally.update(article_tally)
    tokens, fit_tally, headroom = fit_all(chunks, context.checks, context.tokenizers)
    tally.update(fit_tally)
    return Checked(chunks, tokens, body_tokens, header_tokens, tally, headroom)


def edge_set(context: Context, overwrite: bool = False) -> dict:
    """Select the edge-case set by its fixed rule and write the listing (before anything is chunked)."""
    articles = read_articles()
    audit = json.loads(AUDIT_SET_FILE.read_text(encoding="utf-8"))
    probe = probe_pmcids(audit)
    low_share = [a["pmcid"] for a in audit["articles"] if not a["why"].startswith("seeded")]
    record = {
        "seed": SEED,
        "rule": "see navigator/chunks/edges.py (applied in order; probe articles and repeats skipped)",
        "excluded_probe": probe,
        "entries": select(articles, context.measure, probe, low_share, SEED),
    }
    write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", EDGE_SET_FILE, overwrite, RunError)
    return record


def edge_check(context: Context, overwrite: bool = False) -> dict:
    """Chunk every listed edge article with every check, and record which cut paths ran."""
    if not EDGE_SET_FILE.exists():
        raise RunError(f"{EDGE_SET_FILE.name} is missing: write the listing first (edge-set)")
    listing = json.loads(EDGE_SET_FILE.read_text(encoding="utf-8"))
    wanted = list(dict.fromkeys(entry["pmcid"] for entry in listing["entries"]))
    by_id = {a["pmcid"]: a for a in read_articles()}
    checked = chunk_and_check([by_id[p] for p in wanted], context)
    chunks, tally, headroom = checked.chunks, checked.tally, checked.headroom
    reached = {path: tally[key] for path, key in CUT_PATHS.items()}
    record = {
        "articles": len(wanted),
        "chunks": len(chunks),
        "all checks passed": True,  # chunk_and_check raises before this line on any failure
        "cut paths reached": reached,
        "cut paths never reached": [path for path, n in reached.items() if not n],
        "smallest headroom under each limit": headroom,
        "tally": dict(sorted(tally.items())),
    }
    write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", EDGE_CHECK_FILE, overwrite, RunError)
    return record


def window(context: Context, overwrite: bool = False) -> dict:
    """The pre-registered stop window: the probe 10's chunks per word, scaled to the whole corpus, plus or minus 25%."""
    articles = read_articles()
    probe = probe_pmcids(json.loads(AUDIT_SET_FILE.read_text(encoding="utf-8")))
    probe_articles = [a for a in articles if a["pmcid"] in set(probe)]
    checked = chunk_and_check(probe_articles, context)
    chunks, tally = checked.chunks, checked.tally
    probe_words, total_words = kept_words(probe_articles), kept_words(articles)
    expected = len(chunks) / probe_words * total_words
    record = {
        "rule": "expected = probe chunks / probe kept words x corpus kept words; window = expected +- 25 percent",
        "probe_articles": len(probe_articles),
        "probe_chunks": len(chunks),
        "probe_kept_words": probe_words,
        "corpus_kept_words": total_words,
        "expected_total": round(expected),
        "window": [math.floor(expected * (1 - WINDOW_MARGIN)), math.ceil(expected * (1 + WINDOW_MARGIN))],
        "token_window_pieces_on_probe": tally["window"],
    }
    write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", WINDOW_FILE, overwrite, RunError)
    return record
