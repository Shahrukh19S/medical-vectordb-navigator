"""Pick the edge-case set: the corpus's hardest articles for the chunker, chosen by a fixed rule before any run.

Why a second sample: the 10 probe articles are a seeded random draw, which is right for ESTIMATING (their
numbers set the stop window on the total, so nobody may steer them) but unlikely to hold the extremes. This
set is the opposite: the articles most likely to break the chunker, named by measurable criteria. It is used
only to look for breaks, never for the window.

The rule, applied in this order (an article already taken, or one of the probe 10, is skipped and the next one
on the same criterion is taken):
1. the longest block (counting-rule tokens): exercises line, sentence and whole-word cuts;
2. the longest title (counting-rule tokens): exercises the title cut;
3. the deepest section path (levels): exercises long section labels;
4. the most sub-sections inside one top-level section: exercises "+N more";
5. the longest sentence (words): exercises the whole-word fallback;
6. 5 articles with a line break inside a paragraph, drawn with the seed from all such articles;
7. the audit set's 5 lowest-kept-share (table-heavy) articles, already fixed at the clean-text stage.
Ties on a criterion are broken by PMC id, so the selection is the same on every run.
"""

# random.Random: the seeded draw for criterion 6 (its own generator, so nothing else shifts the sequence)
import random

# collections.abc.Callable: the counting rule as a function text -> tokens
from collections.abc import Callable

from navigator.chunks import LINE_JOINER, SECTION_SEPARATOR
from navigator.chunks.split import line_spans, sentence_spans

LINE_BREAK_SAMPLE = 5

# criterion name -> (how it is measured, the unit shown in the listing)
CRITERIA = {
    "longest block": "tokens",
    "longest title": "tokens",
    "deepest section path": "levels",
    "most sub-sections in one top-level section": "sub-sections",
    "longest sentence": "words",
}


def scores(article: dict, measure: Callable[[str], int]) -> dict[str, int]:
    """The article's value on each ranked criterion."""
    blocks = article["blocks"]
    subsections: dict[str, set[str]] = {}
    for block in blocks:
        top, *rest = block["path"].split(SECTION_SEPARATOR)
        if rest:
            subsections.setdefault(top, set()).add(block["path"])
    longest_sentence = 0
    for block in blocks:
        text = block["text"]
        for line in line_spans(text, 0, len(text)):
            for start, end in sentence_spans(text, *line):
                longest_sentence = max(longest_sentence, len(text[start:end].split()))
    return {
        "longest block": max(measure(block["text"]) for block in blocks),
        "longest title": measure(article["title"]),
        "deepest section path": max(block["path"].count(SECTION_SEPARATOR) + 1 for block in blocks),
        "most sub-sections in one top-level section": max((len(p) for p in subsections.values()), default=0),
        "longest sentence": longest_sentence,
    }


def has_line_break_paragraph(article: dict) -> bool:
    return any(block["kind"] == "paragraph" and LINE_JOINER in block["text"] for block in article["blocks"])


def select(
    articles: list[dict], measure: Callable[[str], int], probe: list[str], low_share: list[str], seed: int
) -> list[dict]:
    """The edge-case set as listing entries: criterion, pmcid, value and unit, in the rule's order."""
    taken = set(probe)
    entries = []
    ranked = {a["pmcid"]: scores(a, measure) for a in articles}
    for criterion, unit in CRITERIA.items():
        order = sorted(ranked, key=lambda pmcid: (-ranked[pmcid][criterion], pmcid))
        pmcid = next((p for p in order if p not in taken), None)
        if pmcid is None:
            raise ValueError(f"no article left for the criterion {criterion!r}")
        taken.add(pmcid)
        entries.append({"criterion": criterion, "pmcid": pmcid, "value": ranked[pmcid][criterion], "unit": unit})
    pool = sorted(a["pmcid"] for a in articles if has_line_break_paragraph(a) and a["pmcid"] not in taken)
    for pmcid in random.Random(seed).sample(pool, min(LINE_BREAK_SAMPLE, len(pool))):
        taken.add(pmcid)
        entries.append({"criterion": "line break inside a paragraph", "pmcid": pmcid, "value": None, "unit": None})
    for pmcid in low_share:
        if pmcid in taken:  # the rule names no "next" for a fixed list, so a repeat is listed, not replaced
            entries.append(
                {"criterion": "lowest kept share (already listed above)", "pmcid": pmcid, "value": None, "unit": None}
            )
            continue
        taken.add(pmcid)
        entries.append({"criterion": "lowest kept share", "pmcid": pmcid, "value": None, "unit": None})
    return entries
