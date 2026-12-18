"""The publication-type bucket rule: one bucket per article, from the types its sources list.

Why publication types and not study design: Europe PMC and PubMed give publication TYPES (labels a journal or
the National Library of Medicine attached), not a reading of how the study was done, and many articles carry
only the generic "Journal Article". So the buckets are honest about what the label says, with an
"unspecified" bucket for articles whose labels say nothing specific. No model-made labels.

Two kinds of type arrive mixed together in one list:
- PubMed publication types, given by the National Library of Medicine when it indexes an article
  ("Randomized Controlled Trial", "Review", "Journal Article");
- the publisher's own JATS article type, written into the XML before any indexing ("research-article",
  "review-article", "systematic-review"). Recent articles often have only these, because PubMed has not
  indexed them yet.
Europe PMC lite search returns them as one lowercased string joined by "; "; core search returns a list in
original case. `split_types` and `classify` casefold everything, so both forms give the same answer.

The rule works in two steps, so the configurable choices are settings, not code edits:
1. `classify` puts the types into one fixed CATEGORY (first match wins, in `CATEGORY_ORDER`);
2. `bucket_for` maps the category to a bucket using `BucketSettings`.
Fixed categories: non-articles (corrections, retraction notices, expressions of concern) are always
dropped; a randomized trial label wins over a review label, a meta-analysis or systematic review label wins
over a plain review label.
"""

# dataclasses: the settings are a small frozen record, printed into the manifest as the "rules in force"
from dataclasses import dataclass

# --- the buckets ---------------------------------------------------------------------------------------------

BUCKETS = (
    "randomized-controlled-trial",
    "meta-analysis-or-systematic-review",
    "review",
    "other-research-article",
    "unspecified",
)
NOT_AN_ARTICLE = "not_an_article"  # an exclusion reason, not a bucket

# --- type vocabularies, casefolded --------------------------------------------------------------------------
# Each set says where a spelling comes from (PubMed or publisher), because `publisher_types_count` decides whether
# publisher types may place an article in a specific bucket.

# Never an article: always dropped.
NON_ARTICLE_TYPES = {
    # PubMed
    "published erratum",
    "erratum",
    "retraction of publication",
    "retraction notice",
    "expression of concern",
    "retracted publication",  # also filtered out in the query; kept here as a second line
    # publisher (JATS article-type)
    "correction",
    "retraction",
    "expression-of-concern",
    "addendum",
}

# Commentary and other non-research items: dropped or kept in "unspecified" (`drop_commentary`). Beyond
# editorials, letters and comments, this holds the other items the pool showed (2026-11-04) that report no
# study and review no literature: meeting abstracts and reports, guidelines and consensus statements,
# lectures, media items. They are grouped so one setting covers them all, not one by one in code.
COMMENTARY_TYPES = {
    # PubMed
    "editorial",
    "letter",
    "comment",
    "news",
    "interview",
    "biography",
    "portrait",
    "personal narrative",
    # publisher
    "article-commentary",
    "letter-to-editor",
    "reply",
    "discussion",
    "book-review",
    "obituary",
    # other non-research items seen in the pool (PubMed and publisher spellings)
    "practice guideline",
    "consensus statement",
    "lecture",
    "address",
    "conference proceedings",
    "video-audio media",
    "periodical index",
    "abstract",
    "meeting-report",
    "introduction",
    "product-review",
}

# A preprint label on a record from a journal source (the query already excludes Europe PMC's preprint
# source); setting `drop_preprints`, chosen after the pool counts were reviewed.
PREPRINT_TYPES = {"preprint"}

RCT_TYPES_PUBMED = {"randomized controlled trial", "randomized controlled trial, veterinary"}

MA_SR_TYPES_PUBMED = {"meta-analysis", "network meta-analysis", "systematic review"}
MA_SR_TYPES_PUBLISHER = {"systematic-review", "meta-analysis-article"}

REVIEW_TYPES_PUBMED = {"review", "scoping review"}
REVIEW_TYPES_PUBLISHER = {"review-article", "mini-review", "narrative-review"}

# Specific research labels (anything that names a kind of original study or report).
RESEARCH_TYPES_PUBMED = {
    "clinical trial",
    "clinical trial, phase i",
    "clinical trial, phase ii",
    "clinical trial, phase iii",
    "clinical trial, phase iv",
    "controlled clinical trial",
    "pragmatic clinical trial",
    "equivalence trial",
    "multicenter study",
    "observational study",
    "comparative study",
    "evaluation study",
    "validation study",
    "twin study",
    "case reports",
    "clinical study",
    "clinical trial protocol",
    "adaptive clinical trial",
}
RESEARCH_TYPES_PUBLISHER = {
    "research-article",
    "brief-report",
    "case-report",
    "rapid-communication",
    "methods-article",
    "data-paper",
    "short-communication",
    "original-article",
    "case-study",  # the publisher spelling seen next to "case-report"
    "protocol",  # a study protocol (PubMed's spelling, "clinical trial protocol", is above)
    "dataset",  # like "data-paper"
}

# Generic labels that say nothing about the kind of article (funding tags, "journal article"). Listed so that
# every type seen in the pool is KNOWN; an unknown type is reported, never silently trusted.
GENERIC_TYPES = {
    "journal article",
    "research support, n.i.h., extramural",
    "research support, n.i.h., intramural",
    "research support, non-u.s. gov't",
    "research support, u.s. gov't, p.h.s.",
    "research support, u.s. gov't, non-p.h.s.",
    "research support, american recovery and reinvestment act",
    "english abstract",
    "historical article",
    "introductory journal article",
    "other",
    "corrected and republished article",  # the corrected full article itself; its other types decide its bucket
    "im",  # meaning not documented (1 record in the pool, 2026-11-04); treated as saying nothing specific
}

# --- categories ----------------------------------------------------------------------------------------------

CATEGORY_ORDER = (
    "non-article",
    "commentary",
    "preprint",
    "rct",
    "ma-sr",
    "ma-sr-publisher-only",
    "review",
    "review-publisher-only",
    "research",
    "research-publisher-only",
    "generic-only",
)

_CATEGORY_TO_BUCKET = {
    "rct": "randomized-controlled-trial",
    "ma-sr": "meta-analysis-or-systematic-review",
    "review": "review",
    "research": "other-research-article",
    "generic-only": "unspecified",
}


@dataclass(frozen=True)
class BucketSettings:
    """The configurable parts of the rule, chosen after reviewing the pool counts.

    publisher_types_count: True lets a publisher's own type place an article in a specific bucket
        False uses PubMed types only, so a publisher-only label falls back to the next PubMed
        label down the order, else "unspecified".
    drop_commentary: True drops editorials, letters and comments (`not_an_article`); False keeps them in
        "unspecified".
    drop_preprints: True drops records labelled "preprint" (`not_an_article`); False classifies them by
        their other types.
    """

    publisher_types_count: bool
    drop_commentary: bool
    drop_preprints: bool


def split_types(pub_types: str | list[str] | None) -> frozenset[str]:
    """Normalise either form (lite "a; b" string or core list) into a casefolded set of types."""
    if pub_types is None:
        return frozenset()
    items = pub_types.split(";") if isinstance(pub_types, str) else pub_types
    return frozenset(item.strip().casefold() for item in items if item and item.strip())


def known_types() -> set[str]:
    """Every type spelling the rule recognises (used to report, and test for, unknown types)."""
    return (
        NON_ARTICLE_TYPES
        | COMMENTARY_TYPES
        | PREPRINT_TYPES
        | RCT_TYPES_PUBMED
        | MA_SR_TYPES_PUBMED
        | MA_SR_TYPES_PUBLISHER
        | REVIEW_TYPES_PUBMED
        | REVIEW_TYPES_PUBLISHER
        | RESEARCH_TYPES_PUBMED
        | RESEARCH_TYPES_PUBLISHER
        | GENERIC_TYPES
    )


def categories(pub_types: str | list[str] | None) -> list[str]:
    """Every category the types fall into, in `CATEGORY_ORDER` (the first one is what `classify` returns).

    The "-publisher-only" categories mean the label came only from the publisher's spelling, never PubMed's,
    so `publisher_types_count=False` can skip them.
    """
    types = split_types(pub_types)
    found = []
    if types & NON_ARTICLE_TYPES:
        found.append("non-article")
    if types & COMMENTARY_TYPES:
        found.append("commentary")
    if types & PREPRINT_TYPES:
        found.append("preprint")
    if types & RCT_TYPES_PUBMED:
        found.append("rct")
    if types & MA_SR_TYPES_PUBMED:
        found.append("ma-sr")
    elif types & MA_SR_TYPES_PUBLISHER:
        found.append("ma-sr-publisher-only")
    if types & REVIEW_TYPES_PUBMED:
        found.append("review")
    elif types & REVIEW_TYPES_PUBLISHER:
        found.append("review-publisher-only")
    if types & RESEARCH_TYPES_PUBMED:
        found.append("research")
    elif types & RESEARCH_TYPES_PUBLISHER:
        found.append("research-publisher-only")
    found.append("generic-only")  # always last: the fallback when nothing above applies
    return found


def classify(pub_types: str | list[str] | None) -> str:
    """The first category the types fall into (settings-free; used for the pool report)."""
    return categories(pub_types)[0]


def bucket_for(pub_types: str | list[str] | None, settings: BucketSettings) -> str:
    """The article's bucket, or `NOT_AN_ARTICLE`, under the given settings (first match wins)."""
    for category in categories(pub_types):
        if category == "non-article":
            return NOT_AN_ARTICLE
        if category == "commentary":
            return NOT_AN_ARTICLE if settings.drop_commentary else "unspecified"
        if category == "preprint":
            if settings.drop_preprints:
                return NOT_AN_ARTICLE
            continue  # kept: classified by its other types
        if category.endswith("-publisher-only"):
            if settings.publisher_types_count:
                return _CATEGORY_TO_BUCKET[category.removesuffix("-publisher-only")]
            continue  # PubMed types only: fall through to the next label down
        return _CATEGORY_TO_BUCKET[category]
    return "unspecified"  # unreachable: "generic-only" is always present; kept for type checkers


def unknown_types(pub_types: str | list[str] | None) -> set[str]:
    """Types the rule does not recognise (they count as generic; the pool report lists them)."""
    return set(split_types(pub_types)) - known_types()
