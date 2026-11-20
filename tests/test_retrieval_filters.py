"""Tests for navigator/retrieval/filters.py and the optional filter on the search functions. All offline.

Truth for the counts comes from the real manifest, counted here independently of the module (so a filter that
silently matched the wrong field would disagree). The hosted index is a fake that records every search call, so
the tests can prove what was sent: the same filter to both searches, and no filter at all when none was chosen.
"""

# collections.Counter: independent counts over the real manifest
import collections

# SimpleNamespace: the fake index's replies
from types import SimpleNamespace

import numpy as np
import pytest

from navigator import retrieval as cfg
from navigator.retrieval import citations as ct
from navigator.retrieval import filters as fl
from navigator.retrieval import index, keywords

ARTICLES = fl.load_articles()
VOCAB = fl.vocabulary(ARTICLES)


class RecordingIndex:
    """Returns fixed ids and records every search call's arguments (to prove what was sent)."""

    def __init__(self, dense_ids=None, keyword_ids=None):
        self.calls: list[dict] = []
        self.dense_ids = [f"d{i:02d}" for i in range(30)] if dense_ids is None else dense_ids
        self.keyword_ids = [f"k{i:02d}" for i in range(25)] if keyword_ids is None else keyword_ids
        self.documents = SimpleNamespace(search=self.search, fetch=self.fetch)

    def search(self, namespace, top_k, score_by, **extra):
        self.calls.append({"type": score_by[0]["type"], "top_k": top_k, **extra})
        ids = self.dense_ids if score_by[0]["type"] == "dense_vector" else self.keyword_ids
        return SimpleNamespace(matches=[SimpleNamespace(id=i, score=1.0) for i in ids[:top_k]])

    def fetch(self, namespace, ids, include_fields):
        raise AssertionError("an empty result must not fetch anything")


# --- the vocabulary and the refusals --------------------------------------------------------------------------------


def test_the_vocabulary_is_read_from_the_manifest():
    assert VOCAB.topics == ("fatty-liver-disease", "type-2-diabetes")
    assert len(VOCAB.study_types) == 5 and "randomized-controlled-trial" in VOCAB.study_types
    assert VOCAB.years == (2007, 2026)
    assert len(VOCAB.journals) == len({a["journal"] for a in ARTICLES}) == 199


@pytest.mark.parametrize(
    "choice, message",
    [
        ({"topics": ["diabetes"]}, "unknown topic: diabetes"),
        ({"study_types": ["case report"]}, "unknown study type"),
        ({"journals": ["Nutrient"]}, "unknown journal: Nutrient"),
        ({"year_min": 1999}, "outside the corpus's years"),
        ({"year_min": 2020, "year_max": 2010}, "starts (2020) after it ends (2010)"),
    ],
)
def test_a_value_the_corpus_does_not_contain_is_refused(choice, message):
    with pytest.raises(fl.FilterError, match=message.replace("(", r"\(").replace(")", r"\)")):
        fl.build(VOCAB, **choice)


def test_a_filter_with_no_choice_is_empty_and_sends_no_pinecone_filter():
    flt = fl.build(VOCAB)
    assert flt.empty and fl.to_pinecone(flt) is None


# --- the Pinecone syntax and the local truth agree ------------------------------------------------------------------


def test_one_field_is_one_clause_and_several_join_under_and():
    one = fl.build(VOCAB, study_types=["review"])
    assert fl.to_pinecone(one) == {"bucket": {"$in": ["review"]}}
    many = fl.build(VOCAB, topics=["type-2-diabetes"], year_min=2015, year_max=2020, journals=["Nutrients"])
    assert fl.to_pinecone(many) == {
        "$and": [
            {"topics": {"$in": ["type-2-diabetes"]}},
            {"year": {"$gte": 2015, "$lte": 2020}},
            {"journal": {"$in": ["Nutrients"]}},
        ]
    }


@pytest.mark.parametrize(
    "choice, expected",
    [
        ({"study_types": ["randomized-controlled-trial"]}, lambda a: a["bucket"] == "randomized-controlled-trial"),
        ({"year_min": 2026}, lambda a: int(a["year"]) >= 2026),
        ({"year_max": 2014}, lambda a: int(a["year"]) <= 2014),
        ({"journals": ["Nutrients", "PloS one"]}, lambda a: a["journal"] in ("Nutrients", "PloS one")),
        ({"topics": ["fatty-liver-disease"]}, lambda a: "fatty-liver-disease" in a["topics"]),
    ],
)
def test_local_truth_matches_an_independent_count_over_the_real_manifest(choice, expected):
    flt = fl.build(VOCAB, **choice)
    assert sum(fl.matches(flt, a) for a in ARTICLES) == sum(1 for a in ARTICLES if expected(a)) > 0


def test_the_topic_filter_reads_the_topic_list_so_articles_about_both_topics_appear_under_each():
    both = [a for a in ARTICLES if len(a["topics"]) == 2]
    assert len(both) == 31  # matched to both topics when the corpus was built
    assert {a["topic"] for a in both} == {"fatty-liver-disease"}  # all sampled under fatty liver
    diabetes = fl.build(VOCAB, topics=["type-2-diabetes"])
    counted = collections.Counter(a["topic"] for a in ARTICLES if fl.matches(diabetes, a))
    # the 250 sampled under diabetes, plus the 31 fatty-liver articles that are also about diabetes
    assert counted == {"type-2-diabetes": 250, "fatty-liver-disease": 31}
    assert all(fl.matches(diabetes, a) for a in both)


def test_a_combination_no_article_satisfies_matches_nothing_locally():
    # Planted empty combination: the only article of a one-article journal, with a year it does not have.
    journal, year = next((a["journal"], int(a["year"])) for a in ARTICLES
                         if collections.Counter(b["journal"] for b in ARTICLES)[a["journal"]] == 1)  # fmt: skip
    other = 2007 if year != 2007 else 2026
    flt = fl.build(VOCAB, journals=[journal], year_min=other, year_max=other)
    assert sum(fl.matches(flt, a) for a in ARTICLES) == 0


# --- what is sent to the hosted index -------------------------------------------------------------------------------


def test_without_a_filter_the_search_functions_send_exactly_the_old_call():
    ix = RecordingIndex()
    index.dense_search(ix, np.zeros(cfg.DIMENSION), 30)
    keywords.sparse_search(ix, {"indices": [1], "values": [1.0]}, 25)
    assert all("filter" not in call for call in ix.calls)


def test_the_filtered_first_stage_sends_the_same_filter_to_both_searches():
    ix = RecordingIndex()
    flt = fl.build(VOCAB, study_types=["review"], year_min=2020)
    dense, keyword, steps = fl.filtered_first_stage(ix, "glp-1 weight", np.zeros(cfg.DIMENSION), {"glp": 0}, flt)
    assert [c["type"] for c in ix.calls] == ["dense_vector", "sparse_vector"]
    assert all(c["filter"] == fl.to_pinecone(flt) for c in ix.calls)
    assert [c["top_k"] for c in ix.calls] == [cfg.DENSE_DEPTH, cfg.KEYWORD_DEPTH]
    assert (len(dense), len(keyword), [s.name for s in steps]) == (30, 25, ["dense", "keyword"])


def test_an_empty_filter_through_the_filtered_first_stage_is_the_unfiltered_call():
    ix = RecordingIndex()
    fl.filtered_first_stage(ix, "glp-1 weight", np.zeros(cfg.DIMENSION), {"glp": 0}, fl.build(VOCAB))
    assert len(ix.calls) == 2 and all("filter" not in call for call in ix.calls)


def test_no_matching_passage_gives_no_passages_and_never_an_unfiltered_search():
    ix = RecordingIndex(dense_ids=[], keyword_ids=[])
    flt = fl.build(VOCAB, journals=["Nutrients"], year_min=2007, year_max=2007)
    loaded = []
    result = ct.cited_search(
        "glp-1 weight", "hybrid+medcpt-cross", ix, lambda q: np.zeros(cfg.DIMENSION), {"glp": 0},
        load_reranker=lambda key: loaded.append(key), first_stage=fl.first_stage_for(flt),
    )  # fmt: skip
    assert result.passages == [] and loaded == []  # no reranker loaded, nothing fetched (the fake would raise)
    assert len(ix.calls) == 2 and all(c["filter"] == fl.to_pinecone(flt) for c in ix.calls)


def test_fewer_matches_than_the_answer_depth_hand_on_what_exists():
    ix = RecordingIndex(dense_ids=["d00", "d01"], keyword_ids=["d01"])
    ix.documents.fetch = lambda namespace, ids, include_fields: SimpleNamespace(
        documents={i: {f: {"year": 2020.0, "start": 0.0, "end": 9.0}.get(f, "x") for f in include_fields} for i in ids}
    )
    flt = fl.build(VOCAB, study_types=["review"])
    result = ct.cited_search("glp-1", "hybrid", ix, lambda q: np.zeros(cfg.DIMENSION), {"glp": 0},
                             first_stage=fl.first_stage_for(flt))  # fmt: skip
    assert [c.chunk_id for c, _ in result.passages] == ["d01", "d00"]  # 2 found by the merge, not padded to 5
