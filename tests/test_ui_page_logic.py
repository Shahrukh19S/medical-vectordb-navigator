"""Tests for navigator/ui/page_logic.py. All offline: no browser, no GPU, no network.

The fake index and reranker are the ones the filter checks use (`test_retrieval_filter_checks.py`): a small corpus
of three articles (a review of 2010, a trial of 2020, a review of 2021) whose fake index obeys the filter it is
sent. What these tests prove is the page's rules: the notices are never part of a result, no answer path on the
hosted page, the daily limit, input refusals, escaping, the stripped header, and that a filter chosen on the page
reaches the search.
"""

# threading: many readers at once must not lose a count of the daily limit
import threading

# SimpleNamespace: a fake answer chain's reply
from types import SimpleNamespace

# ClassVar: a list shared by the recording fake's instances
from typing import ClassVar

import numpy as np
import pytest
from test_retrieval_filter_checks import SMALL_VOCAB, FakeReranker, FilteringIndex

from navigator.retrieval import citations as ct
from navigator.retrieval import filters as fl
from navigator.ui import page_logic as pl

TRIAL = "randomized-controlled-trial"


def engine(ix=None, hosted=False, limit=None, answer_fn=None):
    return pl.Engine(
        ix=ix or FilteringIndex(),
        encode=lambda text: np.zeros(4),
        number={"question": 0},
        reranker=FakeReranker(),
        setup="hybrid+medcpt-cross",
        vocab=SMALL_VOCAB,
        hosted=hosted,
        cap=pl.DailyCap(limit),
        answer_fn=answer_fn,
    )


def shown(views: pl.Views) -> str:
    """Everything a search puts on the page, as one string (the tests read what a reader would see)."""
    return f"{views.answer}\n{views.passages}\n{views.times}"


def search(*args, **kwargs) -> str:
    return shown(pl.run_search(*args, **kwargs))


# --- the notices are a fixed block of the page, never part of a result ------------------------------------------------


class Boom(FilteringIndex):
    def search(self, *args, **kwargs):
        raise RuntimeError("secret-key-12345 failed")


def every_view():
    """One view for each way a search can end."""
    exhausted = engine(hosted=True, limit=1)
    exhausted.cap.take()
    return {
        "initial": shown(pl.initial_view()),
        "empty question": search(engine(), "   "),
        "question too long": search(engine(), "x" * (pl.MAX_QUESTION_CHARS + 1)),
        "unknown value": search(engine(), "a question", journals=["No such journal"]),
        "limit reached": search(exhausted, "a question"),
        "search failed": search(engine(ix=Boom()), "a question"),
        "no match": search(engine(), "a question", journals=["J1"], study_types=[TRIAL]),
        "passages": search(engine(), "a question"),
        "passages with answer": search(
            engine(answer_fn=lambda q, p: "### Answer\n\ntext"), "a question", want_answer=True
        ),
    }


def test_no_result_repeats_the_notices_because_the_page_shows_them_once_as_a_fixed_block():
    views = every_view()
    assert len(views) == 9
    repeated = [n for n, v in views.items() if ct.NON_DIAGNOSTIC_STATEMENT in v or ct.ATTRIBUTION_LINE in v]
    assert repeated == []


def test_the_fixed_notice_block_holds_both_notices_with_the_statement_first_and_bold():
    block = pl.notices_markdown()
    assert block.startswith(f"**{ct.NON_DIAGNOSTIC_STATEMENT}**") and block.endswith(ct.ATTRIBUTION_LINE)


def test_the_views_really_differ_so_the_check_above_is_not_vacuous():
    views = every_view()
    assert "no passages match" in views["no match"].lower() and "best passages" in views["passages"]
    assert "used up" in views["limit reached"] and "Type a question" in views["empty question"]
    assert "Answer" in views["passages with answer"] and "Answer" not in views["passages"]
    assert (
        "characters; the limit is" in views["question too long"] and "best passages" not in views["question too long"]
    )


def test_a_failure_shows_a_plain_message_and_never_the_error_text():
    view = search(engine(ix=Boom()), "a question")
    assert "did not complete" in view and "secret-key-12345" not in view and "RuntimeError" not in view


# --- hosted mode has no answer path ------------------------------------------------------------------------------------


def test_the_hosted_engine_never_calls_an_answer_even_when_one_is_asked_for():
    called = []
    hosted = engine(hosted=True, limit=5, answer_fn=None)
    view = search(hosted, "a question", want_answer=True)
    assert "best passages" in view and "Answer" not in view and called == []


def test_a_local_engine_writes_the_answer_when_asked_and_not_otherwise():
    calls = []

    def answer(question, passages):
        calls.append((question, len(passages)))
        return "### Answer\n\nthe answer"

    local = engine(answer_fn=answer)
    assert "the answer" not in search(local, "a question", want_answer=False) and calls == []
    assert "the answer" in search(local, "a question", want_answer=True) and len(calls) == 1


def test_the_answer_function_labels_the_model_and_survives_no_reply():
    from navigator.generation import providers

    passages = [(ct.citation("c1a", FilteringIndex().fetch("n", ["c1a"], []).documents["c1a"]), "text")]
    good = SimpleNamespace(text="Some claim [1].", model="m1", fell_back=True)

    class Chain:
        def generate(self, messages):
            return good

    view = pl.build_answer_fn(Chain())("a question", passages)
    assert "m1 (fallback model)" in view and "Some claim" in view

    class Broken:
        def generate(self, messages):
            raise providers.ProvidersExhausted([])

    assert "No answer" in pl.build_answer_fn(Broken())("a question", passages)


def test_the_mode_comes_from_the_hosts_variable_or_an_explicit_flag():
    assert pl.is_hosted({"SPACE_ID": "someone/space"}) and pl.is_hosted({"NAVIGATOR_HOSTED": "1"})
    assert not pl.is_hosted({}) and not pl.is_hosted({"NAVIGATOR_HOSTED": "0"})


# --- the daily limit --------------------------------------------------------------------------------------------------


def test_the_limit_stops_the_hosted_page_and_resets_the_next_day():
    day = [1]

    class Clock:
        def __call__(self):
            import datetime

            return datetime.date(2026, 1, day[0])

    cap = pl.DailyCap(2, Clock())
    cap.take()
    cap.take()
    with pytest.raises(pl.CapReached):
        cap.take()
    day[0] = 2
    cap.take()  # a new day, a fresh count


def test_a_local_page_has_no_limit_and_the_hosted_one_counts_each_search():
    local = engine(limit=None)
    assert all("best passages" in search(local, "a question") for _ in range(5))
    hosted = engine(hosted=True, limit=2)
    results = [search(hosted, "a question") for _ in range(3)]
    assert ["best passages" in r for r in results] == [True, True, False] and "used up" in results[2]


def test_the_limit_holds_under_many_readers_at_once():
    cap = pl.DailyCap(20)
    taken, refused = [], []

    def reader():
        try:
            cap.take()
            taken.append(1)
        except pl.CapReached:
            refused.append(1)

    threads = [threading.Thread(target=reader) for _ in range(60)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(taken) == 20 and len(refused) == 40


def test_the_default_limit_is_the_sized_one():
    assert pl.HOSTED_DAILY_CAP == 100


# --- the controls become a filter --------------------------------------------------------------------------------------


def test_a_year_slider_left_at_its_end_means_no_limit_on_that_side():
    low, high = SMALL_VOCAB.years
    assert pl.make_filter(SMALL_VOCAB, None, None, low, high, None).empty
    flt = pl.make_filter(SMALL_VOCAB, ["t1"], [TRIAL], low + 1, high - 1, ["J2"])
    assert (flt.year_min, flt.year_max) == (low + 1, high - 1) and flt.topics == ("t1",) and flt.journals == ("J2",)


@pytest.mark.parametrize(
    "args, message",
    [
        ((["no topic"], None, None, None, None), "unknown topic"),
        ((None, None, 2020, 2012, None), "starts (2020) after it ends (2012)"),
        ((None, None, None, None, ["No such journal"]), "unknown journal"),
    ],
)
def test_a_value_the_corpus_does_not_hold_is_refused_with_the_reason(args, message):
    topics, study_types, year_from, year_to, journals = args
    with pytest.raises(pl.PageError, match=message.replace("(", r"\(").replace(")", r"\)")):
        pl.make_filter(SMALL_VOCAB, topics, study_types, year_from, year_to, journals)


def test_a_filter_chosen_on_the_page_reaches_the_search_and_narrows_the_passages():
    everything = search(engine(), "a question")
    assert "J1" in everything and "J2" in everything and "J3" in everything
    older = search(engine(), "a question", year_to=2012)
    assert "J1" in older and "J2" not in older and "J3" not in older


def test_the_filter_is_sent_to_both_searches_in_pinecones_syntax():
    class Recording(FilteringIndex):
        sent: ClassVar[list] = []

        def search(self, namespace, top_k, score_by, filter=None, **extra):
            Recording.sent.append((score_by[0]["type"], filter))
            return super().search(namespace, top_k, score_by, filter=filter, **extra)

    search(engine(ix=Recording()), "a question", study_types=[TRIAL])
    want = fl.to_pinecone(fl.build(SMALL_VOCAB, study_types=[TRIAL]))
    assert {t for t, _ in Recording.sent} == {"dense_vector", "sparse_vector"}
    assert all(f == want for _, f in Recording.sent)


# --- reading and showing article text -----------------------------------------------------------------------------------


class Hostile(FilteringIndex):
    """Stored values with markup in them, and a link that is not https."""

    def fetch(self, namespace, ids, include_fields):
        reply = super().fetch(namespace, ids, include_fields)
        for doc in reply.documents.values():
            doc["title"] = "<script>alert(1)</script> & title"
            doc[ct.cfg.TEXT_FIELD] = "<img src=x onerror=alert(1)> passage text"
            doc["pmc_url"] = "javascript:alert(1)"
        return reply


def test_stored_text_is_shown_as_plain_words_and_a_non_https_link_is_dropped():
    view = search(engine(ix=Hostile()), "a question")
    assert "<script>" not in view and "<img" not in view and "&lt;script&gt;" in view
    assert "javascript:" not in view and "[source](" not in view


def test_an_https_source_link_is_kept():
    class Linked(FilteringIndex):
        def fetch(self, namespace, ids, include_fields):
            reply = super().fetch(namespace, ids, include_fields)
            for doc in reply.documents.values():
                doc["pmc_url"] = "https://example.org/articles/1"
            return reply

    assert "[source](https://example.org/articles/1)" in search(engine(ix=Linked()), "a question")


def test_the_page_shows_only_the_start_of_a_long_passage():
    class Long(FilteringIndex):
        def fetch(self, namespace, ids, include_fields):
            reply = super().fetch(namespace, ids, include_fields)
            for doc in reply.documents.values():
                doc[ct.cfg.TEXT_FIELD] = "word " * 1000
            return reply

    view = search(engine(ix=Long()), "a question")
    assert "word " * 200 not in view and "word word" in view


def test_no_match_never_fetches_and_says_so():
    ix = FilteringIndex()
    view = search(engine(ix=ix), "a question", journals=["J1"], study_types=[TRIAL])
    assert fl.NO_MATCH in view and ix.fetched == 0


# --- the models stay loaded, and the mode decides the limit and the answer path ---------------------------------------------


def test_the_reranker_is_not_released_between_searches():
    class Counting(FakeReranker):
        closed = 0

        def close(self):
            Counting.closed += 1

    loaded = engine()
    loaded.reranker = Counting()
    for _ in range(3):
        assert "best passages" in search(loaded, "a question")
    assert Counting.closed == 0


def test_the_mode_decides_the_limit_and_whether_an_answer_path_exists():
    assert pl.make_cap(True).limit == pl.HOSTED_DAILY_CAP and pl.make_cap(False).limit is None
    built = []

    def make_chain():
        built.append(1)
        return SimpleNamespace(generate=lambda messages: None)

    assert pl.answer_fn_for(True, make_chain) is None and built == []  # hosted: no chain is even built
    assert callable(pl.answer_fn_for(False, make_chain)) and built == [1]
