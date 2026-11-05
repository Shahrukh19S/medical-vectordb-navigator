"""Automatic quality checks on the clean text: what must be zero (a stop) and what is only listed for the audit.

Stops (the build writes nothing when any is above zero):
- debris CREATED by cleaning: a bracket, separator or space left where a citation or reference was removed.
  Each block is compared with its own source text, pattern by pattern; only the excess counts, because some
  sources already contain "17mmHg,," or "(C<sub>max,</sub>)" and those are the article as written (listed);
- leftover markup (a tag shape), entity debris ("&lt;") and control characters in the clean text;
- a leak-scan hit in the clean text (emails, local paths, keys; the reviewed exceptions apply).
(A node read twice already stops inside the extractor.)

Listed, never stopped: natural repeats (a body paragraph that repeats an abstract paragraph word for word, or a
paragraph repeated inside the body), blocks under 10 words, residual untagged citations (plain "[12]" or
"(Smith et al., 2010)" with no xref: nothing marks them as citations, so they are counted, not guessed at),
articles with other scripts (CJK, Cyrillic), and the 2 percent of articles with the lowest kept share.

The report carries counts, section paths and PMC ids only, never article text.
"""

# collections: tallies per pattern
import collections

# math.ceil: how many articles make the bottom 2 percent
import math

# re: the check patterns
import re

# the shared leak scan and the extracted article type
from navigator.records import scan_for_leaks
from navigator.text.extract import Article

EN_DASH = chr(0x2013)

# Debris shapes a removal can leave; each is counted in the clean block and in its source text.
DEBRIS = {
    "empty bracket pair": re.compile(r"\(\s*[,;]?\s*\)|\[\s*[,;]?\s*\]"),
    "separator after an opening bracket": re.compile(r"[(\[]\s*[,;]"),
    "separator before a closing bracket": re.compile(r"[,;]\s*[)\]]"),
    "doubled separator": re.compile(r"[,;]\s*[,;]"),
    "space before punctuation": re.compile(r" [,;.:](?![\d.])"),
    # a range dash left between removed citations: "levels -, with" (citations tagged as "[3]-[5]")
    "dangling dash": re.compile(r" [" + EN_DASH + r"-](?:, [" + EN_DASH + r"-])*[,.;]"),
    # a range dash or a separator stranded after a sentence stop: "protein. - In", "heart., The" (both added
    # because superscript citation ranges can leave them and no other pattern names them)
    "dash after a stop": re.compile(r"[.;,] [" + EN_DASH + r"-](?= |$)"),
    # (not after an abbreviation's own stop: "Wang et al., which" is the decided narrative-citation form)
    "separator after a full stop": re.compile(
        r"(?<!\bal)(?<!\betc)(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)(?<!\bcf)(?<!\bapprox)(?<!\bInc)(?<!\bCo)(?<!\bcols)(?<!\bref)\.[,;](?= |$)"
    ),
}
# A real tag shape (name, optional attributes, closing ">"), so "P <.001, <high school" is not markup.
MARKUP = re.compile(r"</?[A-Za-z][\w:.-]*(?:\s+[\w:.-]+\s*=\s*(?:\"[^\"]*\"|'[^']*'))*\s*/?>")
ENTITY = re.compile(r"&(?:[A-Za-z]+|#\d+|#x[0-9A-Fa-f]+);")
# Control characters other than the line break a list uses (tab, newline and carriage return are allowed).
CONTROL = re.compile("[" + "".join(chr(c) for c in range(32) if c not in (9, 10, 13)) + chr(127) + "]")
UNTAGGED_NUMERIC = re.compile(r"\[\d+(?:\s*[," + EN_DASH + r"-]\s*\d+)*\]")
UNTAGGED_AUTHOR_YEAR = re.compile(
    r"\((?:[A-Z][\w'-]+(?: et al\.?| and [A-Z][\w'-]+)?,? (?:19|20)\d{2}[a-z]?(?:;\s*)?)+\)"
)
OTHER_SCRIPTS = re.compile(
    "[" + chr(0x0400) + "-" + chr(0x04FF) + chr(0x3040) + "-" + chr(0x30FF) + chr(0x4E00) + "-" + chr(0x9FFF)
    + chr(0xAC00) + "-" + chr(0xD7AF) + "]"
)  # fmt: skip

SHORT_BLOCK_WORDS = 10
LOW_SHARE_FRACTION = 0.02


class QualityError(Exception):
    """A check that must be zero is not (the build writes nothing)."""


def article_checks(article: Article) -> dict:
    """Every check for one article: counts, plus where (block paths) the listed findings are."""
    created, as_written = collections.Counter(), collections.Counter()
    created_at = []
    for block, source in zip(article.blocks, article.sources, strict=True):
        for name, pattern in DEBRIS.items():
            clean, original = len(pattern.findall(block["text"])), len(pattern.findall(source))
            as_written[name] += min(clean, original)
            if clean > original:
                created[name] += clean - original
                created_at.append({"check": name, "path": block["path"]})
    text = article.clean_text
    abstract = {b["text"] for b in article.blocks if b["path"].startswith("Abstract")}
    body = [b for b in article.blocks if not b["path"].startswith("Abstract")]
    seen, repeats = set(), []
    for block in body:
        if block["text"] in abstract:
            repeats.append({"kind": "repeats the abstract", "path": block["path"]})
        elif block["text"] in seen:
            repeats.append({"kind": "repeated in the body", "path": block["path"]})
        seen.add(block["text"])
    return {
        "debris_created": dict(created),
        "debris_created_at": created_at,
        "debris_as_written": dict(as_written),
        "markup": len(MARKUP.findall(text)),
        "entities": len(ENTITY.findall(text)),
        "control_characters": len(CONTROL.findall(text)),
        "leaks": scan_for_leaks(text),
        "untagged_numeric_citations": len(UNTAGGED_NUMERIC.findall(text)),
        "untagged_author_year_citations": len(UNTAGGED_AUTHOR_YEAR.findall(text)),
        "other_scripts": bool(OTHER_SCRIPTS.search(text)),
        "short_blocks": [
            {"path": b["path"], "words": len(b["text"].split())}
            for b in article.blocks
            if len(b["text"].split()) < SHORT_BLOCK_WORDS
        ],
        "repeats": repeats,
        "kept_share": round(article.clean_words / (article.clean_words + sum(article.dropped_words.values())), 4),
    }


def corpus_checks(extracted: list[Article]) -> dict:
    """The checks over all articles, as the report section; raises nothing (see `stop_reasons`)."""
    per = {a.pmcid: article_checks(a) for a in extracted}
    total = collections.Counter()
    for checks in per.values():
        total.update(checks["debris_created"])
    as_written = collections.Counter()
    for checks in per.values():
        as_written.update(checks["debris_as_written"])
    by_share = sorted(per, key=lambda p: (per[p]["kept_share"], p))
    low = by_share[: math.ceil(LOW_SHARE_FRACTION * len(per))]
    return {
        "stops": {
            "debris_created": dict(sorted(total.items())),
            "markup": sum(c["markup"] for c in per.values()),
            "entities": sum(c["entities"] for c in per.values()),
            "control_characters": sum(c["control_characters"] for c in per.values()),
            "leak_hits": sorted({f"{p}: {name}" for p, c in per.items() for name in c["leaks"]}),
        },
        "debris_created_at": [{"pmcid": p, **at} for p, c in per.items() for at in c["debris_created_at"]],
        "debris_as_written": dict(sorted(as_written.items())),
        "residual_untagged_citations": {
            "numeric": sum(c["untagged_numeric_citations"] for c in per.values()),
            "numeric_files": sum(1 for c in per.values() if c["untagged_numeric_citations"]),
            "author_year": sum(c["untagged_author_year_citations"] for c in per.values()),
            "author_year_files": sum(1 for c in per.values() if c["untagged_author_year_citations"]),
        },
        "other_scripts": sorted(p for p, c in per.items() if c["other_scripts"]),
        "repeats": [{"pmcid": p, **r} for p, c in per.items() for r in c["repeats"]],
        "short_blocks": [{"pmcid": p, **s} for p, c in per.items() for s in c["short_blocks"]],
        "lowest_kept_share": [{"pmcid": p, "kept_share": per[p]["kept_share"]} for p in low],
    }


def stop_reasons(checks: dict) -> list[str]:
    """Every must-be-zero check that is not zero, in words (empty list = the build may write)."""
    stops = checks["stops"]
    reasons = [f"debris created by cleaning: {name} x{n}" for name, n in stops["debris_created"].items()]
    reasons += [f"{name} x{stops[name]}" for name in ("markup", "entities", "control_characters") if stops[name]]
    reasons += [f"leak: {hit}" for hit in stops["leak_hits"]]
    return reasons
