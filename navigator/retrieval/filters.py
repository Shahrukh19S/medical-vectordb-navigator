"""Filters: narrow a search to the articles a reader asks for, by topic, study type, year range and journal.

Every passage in the index carries its article's metadata (written at the index build from the manifest), so a
filter needs no re-upload: it is a condition the hosted search applies before ranking. This module has three
jobs, all built on the same four fields:

1. Build one filter from a reader's choices, refusing any value the corpus does not contain (a typo in a journal
   name would otherwise match nothing and look like "no evidence").
2. Turn it into Pinecone's filter syntax and run the first stage with it: the meaning search AND the keyword
   search get the same filter, so the merge and the reranker only ever see filtered candidates.
3. Say, from the manifest alone (local truth, no service), whether an article satisfies the filter. The leak
   check compares every returned passage against this.

Why the topic filter reads the article's topic LIST: 31 of the 500 articles were matched to both topics when the
corpus was built. A reader filtering to "fatty liver disease" should see an article about both conditions, so a
topic matches when it is among the article's topics, not only when it is the single topic it was sampled under.

Why there is no licence filter: 499 of the 500 articles are CC BY and one is CC BY-SA, so the control would change
nothing; every citation shows its licence instead.

Why the pipeline's own first stage is not edited: it sits in a file the retrieval seal pins (its hash is part of
the sealed main score), so the filtered first stage below is new code that calls the same two search functions,
which take an optional filter and are unchanged without one.
"""

from __future__ import annotations

# json: the manifest the filter values and the local truth come from
import json

# time: each search stage is timed, as the unfiltered first stage times its own
import time

# dataclass: a filter is a small, frozen value (it can be logged, compared and reused safely)
from dataclasses import dataclass

# pathlib.Path: the manifest's location (a test can point at its own)
from pathlib import Path

# typing.Any: the hosted index handle (the real client, or a fake in tests)
from typing import Any

from navigator import retrieval as cfg
from navigator.retrieval import hybrid_pipeline, index, keywords

MANIFEST_FILE = index.ROOT / index.MANIFEST_FILE

# The stored field each choice filters on (index.ARTICLE_FIELDS writes them onto every passage).
TOPIC_FIELD = "topics"  # the article's topic list (see the module notes)
STUDY_TYPE_FIELD = "bucket"
YEAR_FIELD = "year"  # stored as a number, so a range works
JOURNAL_FIELD = "journal"

NO_MATCH = "No passages match these filters."


class FilterError(ValueError):
    """A choice names a value the corpus does not contain, or a year range is impossible."""


@dataclass(frozen=True)
class Vocabulary:
    """Every value a filter may use, read from the manifest (the page's choices come from the same lists)."""

    topics: tuple[str, ...]
    study_types: tuple[str, ...]
    years: tuple[int, int]
    journals: tuple[str, ...]


@dataclass(frozen=True)
class Filter:
    """One reader's filter. An empty tuple or None means "no condition on this field"."""

    topics: tuple[str, ...] = ()
    study_types: tuple[str, ...] = ()
    year_min: int | None = None
    year_max: int | None = None
    journals: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        """True when no field is constrained (then the search is the ordinary, unfiltered one)."""
        return (
            not (self.topics or self.study_types or self.journals) and self.year_min is None and self.year_max is None
        )


def load_articles(path: Path = MANIFEST_FILE) -> list[dict]:
    """The manifest's 500 article records."""
    return json.loads(path.read_text(encoding="utf-8"))["articles"]


def vocabulary(articles: list[dict]) -> Vocabulary:
    """The allowed values, sorted, so the page's dropdowns and the refusal below use the same list."""
    years = [int(a[YEAR_FIELD]) for a in articles]
    return Vocabulary(
        topics=tuple(sorted({t for a in articles for t in a[TOPIC_FIELD]})),
        study_types=tuple(sorted({a[STUDY_TYPE_FIELD] for a in articles})),
        years=(min(years), max(years)),
        journals=tuple(sorted({a[JOURNAL_FIELD] for a in articles})),
    )


def build(
    vocab: Vocabulary,
    topics: list[str] | tuple[str, ...] = (),
    study_types: list[str] | tuple[str, ...] = (),
    year_min: int | None = None,
    year_max: int | None = None,
    journals: list[str] | tuple[str, ...] = (),
) -> Filter:
    """A Filter from a reader's choices, after checking every value against the corpus.

    Raises:
        FilterError: an unknown topic, study type or journal; a year outside the corpus's years; a range whose
            start is after its end.
    """
    for name, chosen, allowed in (
        ("topic", topics, vocab.topics),
        ("study type", study_types, vocab.study_types),
        ("journal", journals, vocab.journals),
    ):
        unknown = sorted(set(chosen) - set(allowed))
        if unknown:
            raise FilterError(f"unknown {name}: {', '.join(unknown)}")
    low, high = vocab.years
    for year in (year_min, year_max):
        if year is not None and not low <= year <= high:
            raise FilterError(f"year {year} is outside the corpus's years {low} to {high}")
    if year_min is not None and year_max is not None and year_min > year_max:
        raise FilterError(f"the year range starts ({year_min}) after it ends ({year_max})")
    return Filter(
        topics=tuple(sorted(set(topics))),
        study_types=tuple(sorted(set(study_types))),
        year_min=year_min,
        year_max=year_max,
        journals=tuple(sorted(set(journals))),
    )


def to_pinecone(flt: Filter) -> dict | None:
    """The filter in Pinecone's metadata syntax, or None for an empty filter (then no filter is sent at all).

    Each field is one clause ($in for the value lists, $gte / $lte for years); several clauses join under $and.
    On a list field (the topics), $in matches when any of the article's topics is among those chosen.
    """
    clauses: list[dict] = []
    if flt.topics:
        clauses.append({TOPIC_FIELD: {"$in": list(flt.topics)}})
    if flt.study_types:
        clauses.append({STUDY_TYPE_FIELD: {"$in": list(flt.study_types)}})
    years = {}
    if flt.year_min is not None:
        years["$gte"] = flt.year_min
    if flt.year_max is not None:
        years["$lte"] = flt.year_max
    if years:
        clauses.append({YEAR_FIELD: years})
    if flt.journals:
        clauses.append({JOURNAL_FIELD: {"$in": list(flt.journals)}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def matches(flt: Filter, article: dict) -> bool:
    """Does this manifest article satisfy the filter? Local truth, the same meaning as `to_pinecone`."""
    if flt.topics and not set(flt.topics) & set(article[TOPIC_FIELD]):
        return False
    if flt.study_types and article[STUDY_TYPE_FIELD] not in flt.study_types:
        return False
    year = int(article[YEAR_FIELD])
    if flt.year_min is not None and year < flt.year_min:
        return False
    if flt.year_max is not None and year > flt.year_max:
        return False
    return not (flt.journals and article[JOURNAL_FIELD] not in flt.journals)


def filtered_first_stage(
    ix: Any, question: str, query_vector, number: dict[str, int], flt: Filter
) -> tuple[list[str], list[str], list[hybrid_pipeline.Step]]:
    """The first stage with a filter: meaning top 30 and keyword top 25 among the matching passages only.

    The same depths and the same two search functions as the pipeline's sealed first stage; an empty filter
    makes exactly the unfiltered calls. Fewer matching passages than a depth simply return fewer ids.
    """
    condition = to_pinecone(flt)
    start = time.perf_counter()
    dense = index.dense_search(ix, query_vector, cfg.DENSE_DEPTH, filter=condition)
    dense_step = hybrid_pipeline.Step("dense", time.perf_counter() - start, len(dense))
    start = time.perf_counter()
    hits = keywords.sparse_search(ix, keywords.query_sparse(question, number), cfg.KEYWORD_DEPTH, filter=condition)
    keyword = [chunk_id for chunk_id, _ in hits]
    return dense, keyword, [dense_step, hybrid_pipeline.Step("keyword", time.perf_counter() - start, len(keyword))]


def first_stage_for(flt: Filter):
    """A first-stage function for `citations.cited_search(first_stage=...)` that applies this filter."""

    def search(ix: Any, question: str, query_vector, number: dict[str, int]):
        return filtered_first_stage(ix, question, query_vector, number, flt)

    return search
