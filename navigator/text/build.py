"""Extract every manifest article and build the clean-text report (what was kept, what was dropped, and why).

The clean text itself is article text, so it goes to the git-ignored `data/text/articles.jsonl`. The report
carries counts, section titles, section paths and a few-word label per box, never article text, so it can be
committed (`results/text_report.json`) and reviewed.

How words are counted here: KEPT words are the clean text split on whitespace; DROPPED words use the
inventory's method (an element's text pieces joined with spaces, then split), because dropped text never
becomes clean text. Both are size measures for comparing parts of the corpus.
"""

# collections: totals across articles
import collections

# hashlib: the fingerprint (SHA-256 over the clean text and the rule settings)
import hashlib

# json: one JSON object per line in the clean-text file
import json

# pathlib.Path: the raw folder and the inventory file
from pathlib import Path

# the verified reader and the extractor
from navigator import records
from navigator.corpus import RAW_DIR
from navigator.text import extract, rules
from navigator.text.checks import QualityError, corpus_checks, stop_reasons
from navigator.text.extract import MIN_CLEAN_WORDS, Article, extract_article
from navigator.text.source import read_article


class TooShortError(Exception):
    """One or more articles keep fewer than MIN_CLEAN_WORDS clean words (a stop: a person decides)."""


def extract_all(articles: list[dict], raw_dir: Path = RAW_DIR) -> list[Article]:
    """Extract every manifest article (each raw file md5-checked first); stop if any keeps too few words."""
    extracted = [extract_article(a["pmcid"], read_article(a, raw_dir)) for a in articles]
    short = [f"{a.pmcid} ({a.clean_words} words)" for a in extracted if a.clean_words < MIN_CLEAN_WORDS]
    if short:
        raise TooShortError(f"under {MIN_CLEAN_WORDS} clean words: {', '.join(short)}")
    return extracted


def checked(extracted: list[Article]) -> dict:
    """Run the quality checks; any must-be-zero check above zero stops the build (QualityError)."""
    checks = corpus_checks(extracted)
    reasons = stop_reasons(checks)
    if reasons:
        raise QualityError("; ".join(reasons))
    return checks


def rule_settings() -> dict:
    """Every setting that decides what the clean text contains, as plain data (sorted, so bytes are stable).

    Only the rules that SHAPE the text are here; the quality checks and the report's counting do not change a
    single character of it, so editing them never changes the fingerprint (a checksum covers source data and rules, never derived values).
    """
    return {
        "drop_sec_types": sorted(rules.DROP_SEC_TYPES),
        "drop_titles": rules.DROP_TITLES,
        "box_patterns": rules.BOX_PATTERNS,
        "removed_elements": sorted(extract.REMOVED),
        "spaced_elements": sorted(extract.SPACED),
        "citation_types": sorted(extract.CITATION_TYPES),
        "removed_target_types": sorted(extract.REMOVED_TARGET_TYPES),
        "footnote_types": sorted(extract.FOOTNOTE_TYPES),
        "filler_words": sorted(extract.FILLER_WORDS),
        "author_words": sorted(extract.AUTHOR_WORDS),
        "min_clean_words": MIN_CLEAN_WORDS,
    }


def fingerprint(jsonl: str) -> dict:
    """The frozen clean text's identity: SHA-256 of the text file and of the rule settings, and one over both.

    It covers the frozen data and the rules only, never derived counts, so it changes exactly when the clean
    text or a text-shaping rule changes. The chunking stage records it as its input.
    """
    text = hashlib.sha256(jsonl.encode("utf-8")).hexdigest()
    settings = hashlib.sha256(records.serialise(rule_settings()).encode("utf-8")).hexdigest()
    return {
        "articles_jsonl_sha256": text,
        "rule_settings_sha256": settings,
        "fingerprint": hashlib.sha256(f"{text} {settings}".encode()).hexdigest(),
    }


def articles_jsonl(extracted: list[Article]) -> str:
    """The frozen clean-text file: one article per line, keys sorted, so the bytes depend only on the data."""
    return "".join(json.dumps(a.record(), sort_keys=True, ensure_ascii=False) + "\n" for a in extracted)


def build_report(
    extracted: list[Article],
    known_titles: set[str] | None = None,
    checks: dict | None = None,
    frozen: dict | None = None,
) -> dict:
    """The committed report. `known_titles` are the inventory's title keys; a kept title outside them is listed
    as unreviewed (future data the keep or drop table never saw). None skips that check (tests). `checks` is the
    quality-check section (`checked`); when it is None it is computed here without stopping."""
    dropped = collections.Counter()
    counts = collections.Counter()
    sections = collections.defaultdict(lambda: {"sections": 0, "words": 0, "titles": collections.Counter()})
    boxes, unreviewed = [], set()
    for article in extracted:
        dropped.update(article.dropped_words)
        counts.update(article.counts)
        for entry in article.dropped_sections:
            reason = sections[entry["reason"]]
            reason["sections"] += 1
            reason["words"] += entry["words"]
            reason["titles"][entry["path"].rsplit(" > ", 1)[-1]] += 1
        boxes += [{"pmcid": article.pmcid, **box} for box in article.boxes]
        if known_titles is not None:
            unreviewed.update(t for t in article.kept_titles if t not in known_titles)
    return {
        "counting": "kept words = clean text split on whitespace; dropped words = the inventory's method",
        "min_clean_words": MIN_CLEAN_WORDS,
        "articles": len(extracted),
        "kept_words": sum(a.clean_words for a in extracted),
        "blocks": sum(len(a.blocks) for a in extracted),
        "dropped_words": dict(sorted(dropped.items())),
        "dropped_sections": {
            reason: {**{k: v for k, v in e.items() if k != "titles"}, "titles": dict(sorted(e["titles"].items()))}
            for reason, e in sorted(sections.items())
        },
        "boxes": sorted(boxes, key=lambda b: (b["pmcid"], b["path"], b["label"])),
        "counts": dict(sorted(counts.items())),
        "unreviewed_titles": sorted(unreviewed),
        "checks": checks if checks is not None else corpus_checks(extracted),
        # the frozen text's identity (`fingerprint`), and the settings it was made under, for the chunking stage to record
        "frozen": frozen if frozen is not None else fingerprint(articles_jsonl(extracted)),
        "rule_settings": rule_settings(),
        "per_article": {
            a.pmcid: {
                "kept_words": a.clean_words,
                "dropped_words": dict(sorted(a.dropped_words.items())),
                "blocks": len(a.blocks),
            }
            for a in extracted
        },
    }


def load_known_titles(inventory_file: Path) -> set[str]:
    """The title keys the keep or drop table was reviewed against (from the committed inventory)."""
    return set(json.loads(inventory_file.read_text(encoding="utf-8"))["section_titles"])
