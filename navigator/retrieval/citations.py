"""Ranked passages with citations: what a question gets back from the navigator, before any answer is written.

A citation names exactly where a passage came from: the article (title, journal, year, PMC id, PubMed id when
the article has one, its page link and licence) and the place inside it (the section path and the start and
end character offsets of the passage in the article's cleaned text). Every field comes from the index's own
stored document, so what is cited is what was searched.

Two details of the hosted store shape this module (measured on the live index):
- numbers come back as floats (a year of 2007 returns 2007.0), so whole numbers are converted back and a
  non-whole value is refused rather than printed;
- a fetch silently leaves out an id it does not hold, so every requested id is checked to be present.

`cited_search` is the live query path used by the `ask` command: the question is encoded, the two first-stage
lists come from the index, the passages are fetched, the chosen setup runs through the same pipeline runner
the score used, and each stage is timed. Its parts are passed in, so tests run it on fakes.
"""

from __future__ import annotations

# statistics.median: the typical first-stage time over many questions
import statistics

# time.perf_counter: the live stage timings (search, fetch)
import time

# Callable: the encoder and reranker factories passed in
from collections.abc import Callable

# dataclass: one citation, one query's result
from dataclasses import dataclass, field

# typing.Any: the index object and the stored field values (tests pass fakes)
from typing import Any

from navigator import retrieval as cfg
from navigator.retrieval import hybrid_pipeline

# The stored fields a citation reads, and the ones it cannot do without (one article has no PubMed id).
CITATION_FIELDS = (
    "pmcid",
    "pmid",
    "title",
    "journal",
    "year",
    "path",
    "start",
    "end",
    "licence_family",
    "licence_version",
    "licence_url",
    "pmc_url",
)
REQUIRED = tuple(name for name in CITATION_FIELDS if name != "pmid")

# The two notices every view of the results carries (the command line, the local page and the hosted page read
# these constants, so the wording lives in one place and a test can check that no view leaves them out).
NON_DIAGNOSTIC_STATEMENT = (
    "Not medical advice: passages from research articles, for reading the evidence, not for diagnosis."
)
ATTRIBUTION_LINE = (
    "Passages come from open-access articles in PubMed Central; each citation names the article, its journal and "
    "year and its licence, and links to the source."
)
FETCH_BATCH = 100  # ids per fetch request
EXCERPT_CHARACTERS = 300  # how much of each passage the command prints


class CitationError(Exception):
    """A stored document lacks a field a citation needs, or holds a value that cannot be cited as stored."""


@dataclass(frozen=True)
class Citation:
    """Where one passage comes from."""

    chunk_id: str
    pmcid: str
    pmid: str | None
    title: str
    journal: str
    year: int
    section: str
    start: int
    end: int
    licence: str
    licence_url: str
    url: str


@dataclass
class CitedResult:
    """One query's answer passages, best first, with their citations and every stage's time."""

    question: str
    setup: str
    passages: list[tuple[Citation, str]]
    steps: list[hybrid_pipeline.Step] = field(default_factory=list)

    @property
    def seconds(self) -> float:
        return sum(step.seconds for step in self.steps)


def whole(value: Any, name: str, chunk_id: str) -> int:
    """A stored number as an int; refuses a value that is not a whole number (the store returns floats)."""
    if isinstance(value, bool) or not isinstance(value, int | float) or value != int(value):
        raise CitationError(f"{chunk_id}: {name} = {value!r} is not a whole number")
    return int(value)


def licence_label(family: str, version: str) -> str:
    """'cc-by' + '4.0' -> 'CC BY 4.0' (the form the licence deeds use)."""
    return f"{family.upper().replace('-', ' ')} {version}"


def citation(chunk_id: str, fields: dict[str, Any]) -> Citation:
    """Build one citation from a stored document's fields; refuses a document missing a required field."""
    missing = [name for name in REQUIRED if fields.get(name) in (None, "")]
    if missing:
        raise CitationError(f"{chunk_id}: missing {', '.join(missing)}")
    start, end = whole(fields["start"], "start", chunk_id), whole(fields["end"], "end", chunk_id)
    if not 0 <= start < end:
        raise CitationError(f"{chunk_id}: offsets {start} to {end} do not name a passage")
    return Citation(
        chunk_id=chunk_id,
        pmcid=fields["pmcid"],
        pmid=fields.get("pmid") or None,
        title=fields["title"],
        journal=fields["journal"],
        year=whole(fields["year"], "year", chunk_id),
        section=fields["path"],
        start=start,
        end=end,
        licence=licence_label(fields["licence_family"], fields["licence_version"]),
        licence_url=fields["licence_url"],
        url=fields["pmc_url"],
    )


def format_citation(c: Citation, rank: int) -> str:
    """One citation as two printed lines: the article, then the ids, place, licence and link."""
    ids = f"PMID {c.pmid} | {c.pmcid}" if c.pmid else c.pmcid  # an article without a PubMed id shows none
    return (
        f"{rank}. {c.title} {c.journal} ({c.year}).\n"
        f"   {ids} | section: {c.section} | characters {c.start} to {c.end} | {c.licence} | {c.url}"
    )


def fetch_fields(ix: Any, ids: list[str], fields: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """The named stored fields of every id, in batches; refuses when the store does not return an id."""
    found: dict[str, dict[str, Any]] = {}
    for start in range(0, len(ids), FETCH_BATCH):
        batch = ids[start : start + FETCH_BATCH]
        reply = ix.documents.fetch(namespace=cfg.NAMESPACE, ids=batch, include_fields=list(fields))
        for chunk_id, document in reply.documents.items():
            found[chunk_id] = {name: document.get(name) for name in fields}
    absent = [i for i in ids if i not in found]
    if absent:
        raise CitationError(f"the index did not return {len(absent)} of {len(ids)} ids, e.g. {absent[0]}")
    return found


class Resident:
    """A loaded model that stays loaded: `close()` does nothing, so `cited_search` can "release" it per question.

    `cited_search` loads a reranker for each question and releases it afterwards (the command-line path, which
    keeps the GPU free for the encoder). A long-running caller (the checks, the app) loads the model once and
    passes this wrapper instead; every other call goes to the wrapped model unchanged. `release()` really frees it.
    """

    def __init__(self, model: Any) -> None:
        self._model = model

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def close(self) -> None:
        """Keep the model loaded (the point of this wrapper)."""

    def release(self) -> None:
        """Free the wrapped model for real."""
        self._model.close()


def cited_search(
    question: str,
    setup: str,
    ix: Any,
    encode: Callable[[str], Any],
    number: dict[str, int],
    load_reranker: Callable[[str], Any] | None = None,
    first_stage: Callable[..., tuple] | None = None,
) -> CitedResult:
    """The live query path: encode, search both lists, fetch passages and citations, run the setup.

    Args:
        encode: question text -> its bge-m3 vector. The command-line path loads and releases the encoder per
            call (the reranker loads after it); the app keeps both models loaded, which was measured to fit
            on the 4 GB card (peak 2.73 GiB), so its encode returns at once.
        number: the keyword vocabulary's word -> position map (the sparse query is built from it).
        load_reranker: reranker key -> a loaded reranker, for setups that use one; the reranker is warmed
            before its timed call (so the time is the rerank, not the set-up) and released afterwards (an
            app passes a resident reranker whose release does nothing).
        first_stage: (ix, question, vector, number) -> (dense ids, keyword ids, steps). The default is the
            pipeline's own unfiltered first stage, unchanged; a filtered search passes its own (filters.py).
            When both lists come back empty (a filter no article matches), no reranker is loaded and the
            result has no passages: it is never widened into an unfiltered search.
    """
    if setup not in hybrid_pipeline.SETUPS:
        raise ValueError(f"unknown setup {setup!r}: choose one of {', '.join(hybrid_pipeline.SETUPS)}")
    search = first_stage or hybrid_pipeline.first_stage
    start = time.perf_counter()
    vector = encode(question)
    steps = [hybrid_pipeline.Step("encode", time.perf_counter() - start, 1)]
    dense, keyword, first = search(ix, question, vector, number)
    steps += first
    wanted = list(dict.fromkeys(dense + keyword))  # every id either list returned, once, in order
    if not wanted:
        return CitedResult(question, setup, [], steps)
    start = time.perf_counter()
    stored = fetch_fields(ix, wanted, (cfg.TEXT_FIELD, *CITATION_FIELDS))
    steps.append(hybrid_pipeline.Step("fetch", time.perf_counter() - start, len(stored)))
    passage_of = {i: stored[i][cfg.TEXT_FIELD] for i in wanted}

    key = hybrid_pipeline.SETUPS[setup]
    reranker = None
    if key is not None:
        if load_reranker is None:
            raise ValueError(f"setup {setup!r} needs the {key} reranker: pass load_reranker")
        start = time.perf_counter()
        reranker = load_reranker(key)
        reranker.warm()
        steps.append(hybrid_pipeline.Step(f"load:{key}", time.perf_counter() - start, 0))
    try:
        result = hybrid_pipeline.run(setup, dense, keyword, question, passage_of, {key: reranker} if key else None)
    finally:
        if reranker is not None:
            reranker.close()
    steps += result.steps
    passages = [(citation(i, stored[i]), passage_of[i]) for i in result.chunk_ids]
    return CitedResult(question, setup, passages, steps)


def percentile(values: list[float], share: float) -> float:
    """The nearest-rank percentile (share 0.95 = the value 95 percent of the runs are at or under)."""
    ordered = sorted(values)
    rank = max(1, -(-int(share * 1000) * len(ordered) // 1000))  # ceil(share x n) on integers, no float drift
    return ordered[rank - 1]


def time_first_stage(ix: Any, questions: list[str], vectors: list, number: dict[str, int]) -> dict:
    """The live first stage's time per question (meaning search, keyword search, passage fetch), models aside.

    The question vectors are made beforehand, so the times are the hosted index's (search plus network), the
    part that does not depend on the local GPU. Returns per-stage median and 95th percentile in seconds.
    """
    timings: dict[str, list[float]] = {"dense": [], "keyword": [], "fetch": []}
    for question, vector in zip(questions, vectors, strict=True):
        dense, keyword, first = hybrid_pipeline.first_stage(ix, question, vector, number)
        for step in first:
            timings[step.name].append(step.seconds)
        start = time.perf_counter()
        fetch_fields(ix, list(dict.fromkeys(dense + keyword)), (cfg.TEXT_FIELD, *CITATION_FIELDS))
        timings["fetch"].append(time.perf_counter() - start)
    return {
        "questions": len(questions),
        "seconds": {
            name: {"median": round(statistics.median(v), 4), "p95": round(percentile(v, 0.95), 4)}
            for name, v in timings.items()
        },
    }
