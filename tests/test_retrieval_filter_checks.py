"""Tests for navigator/retrieval/filter_checks.py and the citations.Resident wrapper. All offline.

Two kinds of fake index are used. `FilteringIndex` applies the filter it is sent (written here, independently of
`filters.matches`, so a shared mistake would show) and is the "hosted search works" case. `IgnoringIndex` sends back
everything whatever the filter says (the "hosted search leaks" case), which the detector must catch. Counts that
describe the real corpus come from the real manifest and chunks file, counted here, not read from the module.
"""

# collections.Counter: independent counts over the real manifest
import collections

# json: the real sealed scores record and key, for the offline preview test
import json

# SimpleNamespace: the fake index's replies
from types import SimpleNamespace

import numpy as np
import pytest

from navigator import retrieval as cfg
from navigator.answer_key.key_loader import load_key
from navigator.embeddings.build import framing_words
from navigator.retrieval import citations as ct
from navigator.retrieval import filter_checks as fc
from navigator.retrieval import filters as fl
from navigator.retrieval import index


def _real_truth():
    """The manifest and the chunk-to-article map, or None before the data steps (a fresh clone has no chunks file)."""
    try:
        return fc.load_truth()
    except OSError:
        return None


REAL = _real_truth()
REAL_VOCAB = fl.vocabulary(list(REAL.articles.values())) if REAL is not None else None
needs_real = pytest.mark.skipif(REAL is None, reason="frozen chunks not present (a fresh clone before the data steps)")


def article(pmcid, journal, bucket, year, topic="t1"):
    return {
        "pmcid": pmcid,
        "journal": journal,
        "bucket": bucket,
        "year": str(year),
        "topic": topic,
        "topics": [topic],
    }


# Three small articles: a review of 2010, a trial of 2020, a review of 2021; chunk ids say which article they are in.
SMALL = fc.Truth(
    articles={
        "PMC1": article("PMC1", "J1", "review", 2010),
        "PMC2": article("PMC2", "J2", "randomized-controlled-trial", 2020, "t2"),
        "PMC3": article("PMC3", "J3", "review", 2021),
    },
    chunk_article={"c1a": "PMC1", "c1b": "PMC1", "c2a": "PMC2", "c2b": "PMC2", "c3a": "PMC3"},
)
SMALL_VOCAB = fl.vocabulary(list(SMALL.articles.values()))
ALL_CHUNKS = list(SMALL.chunk_article)


def allowed(condition, doc):
    """A tiny, independent evaluator of the filter syntax (our own, not filters.matches)."""
    if condition is None:
        return True
    if "$and" in condition:
        return all(allowed(c, doc) for c in condition["$and"])
    ((field, test),) = condition.items()
    value = doc[field]
    if "$in" in test:
        values = value if isinstance(value, list) else [value]
        return any(v in test["$in"] for v in values)
    year = int(value)
    return year >= test.get("$gte", -1) and year <= test.get("$lte", 9999)


class FilteringIndex:
    """Obeys the filter; returns the chunks in a fixed order. Records fetches."""

    obeys = True

    def __init__(self, truth=SMALL):
        self.truth = truth
        self.fetched = 0
        self.documents = SimpleNamespace(search=self.search, fetch=self.fetch)

    def search(self, namespace, top_k, score_by, filter=None, **_):
        sparse = score_by[0]["type"] == "sparse_vector"
        keep = []
        for chunk_id in sorted(self.truth.chunk_article):  # ids are hashes, so this order is arbitrary but fixed
            doc = self.truth.articles[self.truth.chunk_article[chunk_id]]
            if not self.obeys or allowed(filter, doc):
                keep.append(chunk_id)
        keep = keep[::-1] if sparse else keep  # the keyword list is in a different order from the meaning list
        return SimpleNamespace(matches=[SimpleNamespace(id=i, score=1.0) for i in keep[:top_k]])

    def fetch(self, namespace, ids, include_fields):
        self.fetched += 1
        docs = {}
        for chunk_id in ids:
            art = self.truth.articles[self.truth.chunk_article[chunk_id]]
            docs[chunk_id] = {
                cfg.TEXT_FIELD: f"passage {chunk_id}",
                "pmcid": art["pmcid"],
                "pmid": "1",
                "title": "t",
                "journal": art["journal"],
                "year": float(art["year"]),
                "path": "Methods",
                "start": 0.0,
                "end": 5.0,
                "licence_family": "cc-by",
                "licence_version": "4.0",
                "licence_url": "u",
                "pmc_url": "p",
            }
        return SimpleNamespace(documents=docs)


class IgnoringIndex(FilteringIndex):
    """The leaking hosted search: every filter is ignored."""

    obeys = False


class FakeReranker:
    def warm(self):
        pass

    def close(self):
        pass

    def rerank(self, question, chunk_ids, passages):
        return sorted(chunk_ids), 0


def live(ix, truth=SMALL):
    return fc.Live(
        ix=ix,
        encode=lambda text: np.zeros(4),
        number={"question": 0},  # a known word, so the keyword search is not empty
        reranker=FakeReranker(),
        setup="hybrid+medcpt-cross",
        truth=truth,
    )


QUESTIONS = [
    {"id": f"q{i}", "question": f"question {i}", "pmcid": "PMC1", "gold_main": "c1a", "gold_also": []} for i in range(8)
]


def case(name, **choice):
    return fc.Case(name, fl.build(SMALL_VOCAB, **choice))


# --- the cases are fixed by rule --------------------------------------------------------------------------------------


@needs_real
def test_the_leak_cases_are_twenty_unique_and_all_resolve():
    cases = fc.leak_cases(REAL_VOCAB, REAL)
    assert len(cases) == 20 and len({c.name for c in cases}) == 20
    assert (
        sum(
            1
            for c in cases
            if len(
                [x for x in (c.flt.topics, c.flt.study_types, c.flt.journals, c.flt.year_min or c.flt.year_max) if x]
            )
            == 1
        )
        == 13
    )
    assert all(fc.match_count(c.flt, REAL) > 0 for c in cases)  # a case that matched nothing would test nothing


@needs_real
def test_the_counts_agree_with_an_independent_count_over_the_manifest():
    by_bucket = collections.Counter(a["bucket"] for a in REAL.articles.values())
    cases = {c.name: c for c in fc.leak_cases(REAL_VOCAB, REAL)}
    assert fc.match_count(cases["study type review"].flt, REAL) == by_bucket["review"] == 120
    assert fc.match_count(cases["topic type-2-diabetes"].flt, REAL) == 281
    assert fc.match_count(cases["years 2020 or later"].flt, REAL) == sum(
        int(a["year"]) >= 2020 for a in REAL.articles.values()
    )


@needs_real
def test_every_planted_case_matches_no_article_and_they_differ():
    planted = fc.planted_empty_cases(REAL_VOCAB, REAL)
    assert len(planted) == fc.PLANTED_EMPTY
    assert all(fc.match_count(c.flt, REAL) == 0 for c in planted)
    assert len({c.flt.study_types for c in planted}) > 1  # not all the same study type


@needs_real
def test_the_seeded_draw_is_repeatable_and_depends_on_the_label():
    ids = [q["id"] for q in load_key("main")]
    first = fc.seeded_ids(ids, "alpha", 5)
    assert first == fc.seeded_ids(list(reversed(ids)), "alpha", 5)  # input order does not matter
    assert first != fc.seeded_ids(ids, "beta", 5) and len(set(first)) == 5


@needs_real
def test_every_question_own_filter_admits_its_own_article():
    for question in load_key("main"):
        art = REAL.articles[question["pmcid"]]
        flt = fc.own_filter(REAL_VOCAB, art)
        assert fl.matches(flt, art) and fc.match_count(flt, REAL) >= 1
        assert flt.year_min == flt.year_max == int(art["year"])  # exactly its own year, not a range around it


# --- the detector -----------------------------------------------------------------------------------------------------


def test_the_detector_flags_an_id_outside_the_filter_and_an_unknown_id():
    flt = fl.build(SMALL_VOCAB, year_max=2012)
    assert fc.violations(["c1a", "c1b"], flt, SMALL) == []
    assert fc.violations(["c1a", "c2a", "c3a"], flt, SMALL) == ["c2a", "c3a"]
    assert fc.violations(["not-a-chunk"], flt, SMALL) == ["not-a-chunk"]


def test_the_recorder_keeps_the_two_lists_the_search_returned():
    recorder = fc.Recorder(fl.build(SMALL_VOCAB, year_max=2012))
    dense, keyword, _ = recorder(FilteringIndex(), "question", np.zeros(4), {"question": 0})
    assert recorder.dense == dense == ["c1a", "c1b"]
    assert recorder.keyword == keyword == ["c1b", "c1a"]


# --- check 1 and its control ------------------------------------------------------------------------------------------


def test_a_search_that_obeys_the_filter_passes_with_zero_leaks_and_a_firing_control():
    cases = [case("old", year_max=2012), case("trials", study_types=["randomized-controlled-trial"])]
    result = fc.check_leaks(live(FilteringIndex()), cases, QUESTIONS)
    assert result["leaks"] == 0 and result["passed"] and result["control_blind_cases"] == []
    assert all(c["unfiltered_violations"] > 0 for c in result["controls"])  # the detector can fire


def test_a_search_that_ignores_the_filter_is_caught_as_leaks():
    result = fc.check_leaks(live(IgnoringIndex()), [case("old", year_max=2012)], QUESTIONS)
    assert result["leaks"] > 0 and not result["passed"]
    assert any(row["violating_ids"] for row in result["rows"])
    # each list is checked on its own: a detector that looked at only one of them would miss the others
    assert all(row["violations"]["dense"] > 0 and row["violations"]["keyword"] > 0 for row in result["rows"])
    assert all(row["violations"]["final"] > 0 for row in result["rows"])


def test_a_control_that_never_fires_marks_the_check_blind():
    # A search that only ever returns the one article the filter allows: no leak, but nothing proves the
    # detector could see one, so the check must not pass.
    class OneArticle(FilteringIndex):
        def search(self, namespace, top_k, score_by, filter=None, **_):
            reply = super().search(namespace, top_k, score_by, filter=None)
            reply.matches = [m for m in reply.matches if m.id.startswith("c1")]
            return reply

    result = fc.check_leaks(live(OneArticle()), [case("old", year_max=2012)], QUESTIONS)
    assert result["leaks"] == 0 and result["control_blind_cases"] == ["old"] and not result["passed"]


# --- check 0, check 2, check 3 ----------------------------------------------------------------------------------------


def sealed_rows(top):
    return {q["id"]: {"top_ids": list(top)} for q in QUESTIONS}


def test_identity_passes_on_equal_final_five_and_fails_on_a_difference():
    ok = fc.check_identity(live(FilteringIndex()), QUESTIONS[:2], sealed_rows(ALL_CHUNKS))
    assert ok["all_same"] and ok["questions"] == 2
    bad = fc.check_identity(live(FilteringIndex()), QUESTIONS[:2], sealed_rows(["c3a", "c2b", "c2a", "c1b", "c1a"]))
    assert not bad["all_same"]


def test_a_question_lost_under_its_own_filter_is_listed_with_where_it_was_lost():
    one = [dict(QUESTIONS[0])]
    kept = fc.check_own_filter(live(FilteringIndex()), one, sealed_rows(ALL_CHUNKS), SMALL_VOCAB)
    assert kept["lost"] == [] and kept["unchanged"] == 1

    class Drops(FilteringIndex):  # the hosted filter loses the gold passages (an approximate-filter miss)
        def search(self, namespace, top_k, score_by, filter=None, **_):
            reply = super().search(namespace, top_k, score_by, filter=filter)
            reply.matches = [m for m in reply.matches if m.id not in {"c1a"}]
            return reply

    lost = fc.check_own_filter(live(Drops()), one, sealed_rows(ALL_CHUNKS), SMALL_VOCAB)
    row = next(r for r in lost["rows"] if "loss" in r)
    assert lost["lost"] == ["q0"] and row["loss"]["by_design"] is False
    assert row["loss"]["where"] == "not returned by either filtered search" and lost["lost_not_by_design"] == ["q0"]


def test_a_loss_is_by_design_when_the_only_gold_found_was_in_another_article():
    question = {
        "id": "q0",
        "question": "question 0",
        "pmcid": "PMC1",
        "gold_main": "c1a",
        "gold_also": [{"chunk_id": "c2a"}],
    }
    sealed = {"q0": {"top_ids": ["c2a", "c3a", "c2b", "c1b", "c1a"][:3]}}  # sealed hit came from c2a (article PMC2)
    result = fc.check_own_filter(live(FilteringIndex()), [question], sealed, SMALL_VOCAB)
    # own filter = PMC1's review of 2010: c1a is returned, so the question is a hit both ways: unchanged
    assert result["unchanged"] == 1 and result["lost"] == [] and result["gained"] == []

    class OnlyElsewhere(
        FilteringIndex
    ):  # the filtered search cannot return c1a; the other gold is excluded by the filter
        def search(self, namespace, top_k, score_by, filter=None, **_):
            reply = super().search(namespace, top_k, score_by, filter=filter)
            reply.matches = [m for m in reply.matches if m.id != "c1a"]
            return reply

    lost = fc.check_own_filter(live(OnlyElsewhere()), [question], sealed, SMALL_VOCAB)
    assert lost["lost"] == ["q0"] and lost["lost_not_by_design"] == []


def test_planted_empty_cases_return_nothing_and_a_leaking_search_fails_them():
    empty = [case("empty 1", journals=["J1"], study_types=["randomized-controlled-trial"])]
    assert fc.check_empty(live(FilteringIndex()), empty, QUESTIONS)["passed"]
    result = fc.check_empty(live(IgnoringIndex()), empty, QUESTIONS)
    assert not result["passed"] and result["rows"][0]["ids"] > 0


def test_an_empty_match_never_fetches():
    ix = FilteringIndex()
    fc.check_empty(live(ix), [case("empty 1", journals=["J1"], study_types=["randomized-controlled-trial"])], QUESTIONS)
    assert ix.fetched == 0


# --- the whole run, the preview and the record ------------------------------------------------------------------------


@needs_real
def test_the_whole_run_works_end_to_end_on_the_real_corpus_with_a_fake_index():
    """Every check, wired as the live run wires them, over the real manifest and chunks (the index and model are fakes)."""
    questions = load_key("main")
    scores = json.loads((index.ROOT / fc.SCORES_FILE).read_text(encoding="utf-8"))
    setup, sealed, _ = fc.sealed_hits(scores, questions)
    big = fc.Live(
        ix=FilteringIndex(REAL),
        encode=lambda text: np.zeros(4),
        number={"question": 0},
        reranker=FakeReranker(),
        setup=setup,
        truth=REAL,
    )
    record = fc.run_all(big, questions, sealed, REAL_VOCAB)
    assert framing_words(json.dumps(record)) == [] and len(record["rules"]["module_sha256"]) == 64
    assert record["leaks"]["queries"] == 100 and record["leaks"]["leaks"] == 0 and record["leaks"]["passed"]
    assert record["own_filter"]["questions"] == 85 and record["empty"]["passed"]
    assert record["identity"]["all_same"] is False  # the fake is not the real index: the control can fail
    assert record["passed"] is False


@needs_real
def test_the_preview_rederives_the_sealed_count_and_lists_every_case():
    questions = load_key("main")
    scores = json.loads((index.ROOT / fc.SCORES_FILE).read_text(encoding="utf-8"))
    shown = fc.preview(questions, scores, REAL)
    assert shown["sealed_hit_at_five_rederived"] == sum(
        r["hit"]["5"] for r in scores["per_question"][shown["setup"]].values()
    )
    assert len(shown["leak_cases"]) == 20 and all(p["articles"] == 0 for p in shown["planted_empty"])
    assert all(len(c["questions"]) == fc.QUESTIONS_PER_COMBINATION for c in shown["leak_cases"])


# --- the wrapper that keeps a model loaded ----------------------------------------------------------------------------


def test_resident_keeps_the_model_loaded_until_released():
    class Model:
        closed = 0

        def close(self):
            self.closed += 1

        def rerank(self, *a):
            return "ranked"

    model = Model()
    resident = ct.Resident(model)
    resident.close()
    assert model.closed == 0 and resident.rerank() == "ranked"
    resident.release()
    assert model.closed == 1
