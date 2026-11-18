"""Tests for navigator/retrieval/hybrid_pipeline.py: every setup hands on the same number of passages."""

from types import SimpleNamespace

import numpy as np
import pytest

from navigator import retrieval as cfg
from navigator.retrieval import hybrid_pipeline as hp
from navigator.retrieval.fusion_rrf import fuse

DENSE = [f"d{i:02d}" for i in range(30)]
KEYWORD = [f"d{i:02d}" for i in range(0, 50, 2)][:25]  # shares the even ids with the meaning list
PASSAGES = {i: f"text of {i}" for i in set(DENSE) | set(KEYWORD)}


class FakeReranker:
    """Reverses the order it is given (so a test can see the reranker ran) and reports one cut passage."""

    def __init__(self):
        self.seen: list[str] = []

    def rerank(self, question, chunk_ids, passages):
        self.seen = list(chunk_ids)
        assert passages == [PASSAGES[i] for i in chunk_ids]  # the text the index holds, in list order
        return list(reversed(chunk_ids)), 1


class DroppingReranker(FakeReranker):
    """A faulty reranker that loses one passage: the runner must refuse its order."""

    def rerank(self, question, chunk_ids, passages):
        ranked, cut = super().rerank(question, chunk_ids, passages)
        return ranked[:-1], cut


@pytest.mark.parametrize("setup", list(hp.SETUPS))
def test_every_setup_hands_on_exactly_the_answer_depth_from_the_head_of_its_whole_order(setup):
    rerankers = {"minilm-cross": FakeReranker(), "medcpt-cross": FakeReranker()}
    result = hp.run(setup, DENSE, KEYWORD, "q", PASSAGES, rerankers)
    assert len(result.chunk_ids) == cfg.ANSWER_K == 5
    assert result.chunk_ids == result.ranked[:5]
    assert len(result.ranked) == {"dense": 30, "keyword": 25}.get(setup, min(cfg.FUSED_DEPTH, len(PASSAGES)))


def test_single_lists_and_the_merge_return_what_they_should():
    assert hp.run("dense", DENSE, KEYWORD, "q", PASSAGES).ranked == DENSE
    assert hp.run("keyword", DENSE, KEYWORD, "q", PASSAGES).ranked == KEYWORD
    merged = [f.chunk_id for f in fuse({"dense": DENSE, "keyword": KEYWORD}, cfg.FUSED_DEPTH)]
    result = hp.run("hybrid", DENSE, KEYWORD, "q", PASSAGES)
    assert result.ranked == merged and result.chunk_ids == merged[:5] and [s.name for s in result.steps] == ["fuse"]


def test_a_reranker_sees_the_whole_merged_list_and_its_whole_order_and_cuts_are_kept():
    fake = FakeReranker()
    result = hp.run("hybrid+medcpt-cross", DENSE, KEYWORD, "q", PASSAGES, {"medcpt-cross": fake})
    merged = [f.chunk_id for f in fuse({"dense": DENSE, "keyword": KEYWORD}, cfg.FUSED_DEPTH)]
    assert fake.seen == merged and len(merged) == min(cfg.FUSED_DEPTH, len(PASSAGES))
    assert result.ranked == list(reversed(merged))
    assert result.chunk_ids == list(reversed(merged))[:5]
    assert result.passages_cut == 1
    assert [s.name for s in result.steps] == ["fuse", "rerank:medcpt-cross"] and result.seconds >= 0


def test_a_reranker_that_loses_or_invents_a_passage_is_refused():
    with pytest.raises(ValueError, match="different set of passages"):
        hp.run("hybrid+minilm-cross", DENSE, KEYWORD, "q", PASSAGES, {"minilm-cross": DroppingReranker()})


def test_unknown_setups_and_missing_rerankers_are_refused():
    with pytest.raises(ValueError, match="unknown setup"):
        hp.run("hybrid+other", DENSE, KEYWORD, "q", PASSAGES)
    with pytest.raises(ValueError, match="needs the minilm-cross reranker"):
        hp.run("hybrid+minilm-cross", DENSE, KEYWORD, "q", PASSAGES, {})


def test_live_first_stage_asks_the_index_for_both_lists_at_their_depths():
    calls = []

    def search(namespace, top_k, score_by):
        calls.append((score_by[0]["type"], top_k))
        return SimpleNamespace(matches=[SimpleNamespace(id=f"x{i}", score=1.0) for i in range(top_k)])

    ix = SimpleNamespace(documents=SimpleNamespace(search=search))
    dense, keyword, steps = hp.first_stage(ix, "glp-1 weight", np.zeros(cfg.DIMENSION), {"glp-1": 0, "weight": 1})
    assert calls == [("dense_vector", cfg.DENSE_DEPTH), ("sparse_vector", cfg.KEYWORD_DEPTH)]
    assert len(dense) == 30 and len(keyword) == 25 and [s.name for s in steps] == ["dense", "keyword"]
