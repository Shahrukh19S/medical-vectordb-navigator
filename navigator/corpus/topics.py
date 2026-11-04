"""The two topics and the Europe PMC query that defines each candidate pool.

Topic terms were chosen from hit counts measured before the build. The same terms decide the overlap rule: an
article matching both topics goes to the topic its TITLE alone names, else to fatty liver disease.
"""

# re: the title check uses the same terms as the search, as case-insensitive whole-phrase patterns
import re

TOPIC_TERMS = {
    "type-2-diabetes": ['"type 2 diabetes"'],
    "fatty-liver-disease": ["MASLD", "NAFLD", '"fatty liver"'],
}
TIE_BREAK_TOPIC = "fatty-liver-disease"  # overlap rule: title names both or neither -> here

# Every pool shares these filters: open access, full text in PMC, an allowed licence, not retracted, no preprints.
COMMON_FILTERS = (
    'OPEN_ACCESS:y AND IN_PMC:y AND (LICENSE:"cc by" OR LICENSE:"cc by-sa" OR LICENSE:"cc0") '
    'AND NOT PUB_TYPE:"retracted publication" AND NOT SRC:PPR'
)


# Topic relevance in an article's BODY (the off-topic check): broader than the search terms on purpose, so
# an on-topic article that writes "diabetic" or "steatosis" is still counted as discussing its topic.
RELEVANCE_PATTERNS = {
    "type-2-diabetes": re.compile(r"diabet|\bT2DM?\b", re.IGNORECASE),
    "fatty-liver-disease": re.compile(
        r"\bMASLD\b|\bNAFLD\b|\bMAFLD\b|fatty liver|\bMASH\b|\bNASH\b|steato", re.IGNORECASE
    ),
}


def relevance_mentions(topic: str, text: str | None) -> int:
    """How many times `text` mentions the topic (relevance terms, case-insensitive)."""
    return len(RELEVANCE_PATTERNS[topic].findall(text or ""))


def topic_query(topic: str) -> str:
    """The full Europe PMC query for one topic's pool."""
    terms = " OR ".join(TOPIC_TERMS[topic])
    return f"TITLE_ABS:({terms}) AND {COMMON_FILTERS}"


def _title_pattern(topic: str) -> re.Pattern[str]:
    phrases = [term.strip('"') for term in TOPIC_TERMS[topic]]
    return re.compile(r"\b(?:" + "|".join(re.escape(p) for p in phrases) + r")\b", re.IGNORECASE)


def title_names(title: str | None) -> list[str]:
    """The topics whose terms appear in `title` (none, one or both), in `TOPIC_TERMS` order."""
    return [topic for topic in TOPIC_TERMS if title and _title_pattern(topic).search(title)]


def assign_topic(title: str | None) -> str:
    """Overlap rule: the topic an article matching BOTH pools belongs to, decided by its title."""
    named = title_names(title)
    return named[0] if len(named) == 1 else TIE_BREAK_TOPIC
