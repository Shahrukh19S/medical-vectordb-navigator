"""Tests for navigator/retrieval/citations.py: citations are complete, typed and printed right; the live path
runs every stage in order on fakes (no index, no GPU)."""

# SimpleNamespace: fake index replies; ClassVar: the fake reranker's shared log
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest

from navigator import retrieval as cfg
from navigator.retrieval import citations as ct

# A stored document as the hosted index returns it: numbers come back as floats.
STORED = {
    "pmcid": "PMC1858708",
    "pmid": "17472435",
    "title": "TXNIP regulates peripheral glucose metabolism in humans.",
    "journal": "PLoS medicine",
    "year": 2007.0,
    "path": "Abstract > Background",
    "start": 0.0,
    "end": 1427.0,
    "licence_family": "cc-by",
    "licence_version": "4.0",
    "licence_url": "https://creativecommons.org/licenses/by/4.0/",
    "pmc_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC1858708/",
}


def test_a_citation_carries_every_field_as_whole_numbers_and_a_readable_licence():
    c = ct.citation("b66", STORED)
    assert (c.year, c.start, c.end) == (2007, 0, 1427) and all(isinstance(x, int) for x in (c.year, c.start, c.end))
    assert c.licence == "CC BY 4.0" and c.pmid == "17472435" and c.section == "Abstract > Background"
    assert ct.licence_label("cc-by-sa", "4.0") == "CC BY SA 4.0"


def test_the_printed_citation_names_the_article_ids_place_licence_and_link():
    text = ct.format_citation(ct.citation("b66", STORED), 1)
    assert text.splitlines()[0] == "1. TXNIP regulates peripheral glucose metabolism in humans. PLoS medicine (2007)."
    assert text.splitlines()[1] == (
        "   PMID 17472435 | PMC1858708 | section: Abstract > Background | characters 0 to 1427 | CC BY 4.0 | "
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC1858708/"
    )


def test_an_article_without_a_pubmed_id_prints_none_rather_than_an_empty_or_null_one():
    stored = {k: v for k, v in STORED.items() if k != "pmid"}
    text = ct.format_citation(ct.citation("b66", stored), 2)
    assert "PMID" not in text and "None" not in text and "| PMC1858708 |" not in text
    assert text.splitlines()[1].startswith("   PMC1858708 | section:")


@pytest.mark.parametrize("name", ct.REQUIRED)
def test_a_document_missing_any_required_field_is_refused(name):
    with pytest.raises(ct.CitationError, match=f"missing {name}"):
        ct.citation("b66", {k: v for k, v in STORED.items() if k != name})


@pytest.mark.parametrize(
    "change, message",
    [({"year": 2007.5}, "year"), ({"start": "0"}, "start"), ({"start": 9.0, "end": 9.0}, "offsets")],
)
def test_a_value_that_cannot_be_cited_as_stored_is_refused(change, message):
    with pytest.raises(ct.CitationError, match=message):
        ct.citation("b66", {**STORED, **change})


class FakeIndex:
    """Answers searches with fixed ids and fetches with STORED fields; can 'lose' an id like the real store."""

    def __init__(self, lose: str | None = None):
        self.lose, self.fetched = lose, []
        self.documents = SimpleNamespace(search=self.search, fetch=self.fetch)

    def search(self, namespace, top_k, score_by):
        prefix = "d" if score_by[0]["type"] == "dense_vector" else "k"
        ids = [f"{prefix}{i:02d}" for i in range(top_k)]
        return SimpleNamespace(matches=[SimpleNamespace(id=i, score=1.0) for i in ids])

    def fetch(self, namespace, ids, include_fields):
        assert namespace == cfg.NAMESPACE and len(ids) <= ct.FETCH_BATCH
        self.fetched.append(list(ids))
        docs = {i: {**STORED, cfg.TEXT_FIELD: f"passage {i}"} for i in ids if i != self.lose}
        return SimpleNamespace(documents={i: {f: d.get(f) for f in include_fields} for i, d in docs.items()})


def test_fetch_batches_ids_and_refuses_an_id_the_store_did_not_return():
    ix = FakeIndex()
    found = ct.fetch_fields(ix, [f"x{i}" for i in range(250)], ("title",))
    assert len(found) == 250 and [len(b) for b in ix.fetched] == [100, 100, 50]
    with pytest.raises(ct.CitationError, match="did not return 1 of 3"):
        ct.fetch_fields(FakeIndex(lose="x1"), ["x0", "x1", "x2"], ("title",))


class FakeReranker:
    log: ClassVar[list[str]] = []  # shared on purpose: the order of encode / load / rerank / release

    def __init__(self, key):
        FakeReranker.log.append(f"load {key}")

    def warm(self):
        FakeReranker.log.append("warm")

    def rerank(self, question, chunk_ids, passages):
        assert passages == [f"passage {i}" for i in chunk_ids]  # the stored text is what is reranked
        FakeReranker.log.append("rerank")
        return list(reversed(chunk_ids)), 0

    def close(self):
        FakeReranker.log.append("close")


def encode(text):
    FakeReranker.log.append("encode")  # the encoder runs (and is released) before any reranker loads
    return np.zeros(cfg.DIMENSION)


def test_the_live_path_returns_the_answer_depth_with_citations_and_times_every_stage():
    FakeReranker.log = []
    result = ct.cited_search("glp-1 weight", "hybrid+medcpt-cross", FakeIndex(), encode, {"glp": 0}, FakeReranker)
    assert len(result.passages) == cfg.ANSWER_K
    assert all(isinstance(c, ct.Citation) and text == f"passage {c.chunk_id}" for c, text in result.passages)
    assert [s.name for s in result.steps] == [
        "encode", "dense", "keyword", "fetch", "load:medcpt-cross", "fuse", "rerank:medcpt-cross",
    ]  # fmt: skip
    assert FakeReranker.log == ["encode", "load medcpt-cross", "warm", "rerank", "close"]


def test_a_setup_without_a_reranker_loads_none_and_a_reranked_setup_without_a_loader_is_refused():
    FakeReranker.log = []
    result = ct.cited_search("q", "hybrid", FakeIndex(), encode, {}, FakeReranker)
    assert FakeReranker.log == ["encode"] and len(result.passages) == cfg.ANSWER_K
    with pytest.raises(ValueError, match="needs the minilm-cross reranker"):
        ct.cited_search("q", "hybrid+minilm-cross", FakeIndex(), encode, {})
    with pytest.raises(ValueError, match="unknown setup"):
        ct.cited_search("q", "hybrid+other", FakeIndex(), encode, {})


def test_first_stage_timing_reports_median_and_95th_percentile_per_stage():
    timing = ct.time_first_stage(FakeIndex(), ["a", "b", "c"], [np.zeros(cfg.DIMENSION)] * 3, {})
    assert timing["questions"] == 3 and set(timing["seconds"]) == {"dense", "keyword", "fetch"}
    assert all(set(v) == {"median", "p95"} for v in timing["seconds"].values())
    assert ct.percentile(list(range(1, 21)), 0.95) == 19 and ct.percentile([5.0], 0.95) == 5.0
    assert ct.percentile(list(range(1, 101)), 0.95) == 95
