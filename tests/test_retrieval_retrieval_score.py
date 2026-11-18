"""Tests for navigator/retrieval/retrieval_score.py: the sealed winner rule, the pair statistics, and the run.

The run is tested end to end on the small root of the seal tests with fake rerankers (no GPU, no weights):
it refuses without a seal, scores every setup, keeps one reranker loaded at a time, counts cuts and a
second-pass difference, and writes its record once.
"""

# json: read the written record
import json

# fractions.Fraction: exact reciprocal ranks in made-up rows
from fractions import Fraction

# typing.ClassVar: the fake reranker's shared load log
from typing import ClassVar

# pytest: fixtures, raises
import pytest
from test_retrieval_retrieval_seal import build_root

from navigator import retrieval as cfg
from navigator.embeddings.build import framing_words
from navigator.retrieval import retrieval_score as score
from navigator.retrieval import retrieval_seal as rs

RULES = rs.rules()


def rows_with(found: list[bool], rank: int = 1) -> dict:
    """Made-up rows: question i found at 5 when found[i], with reciprocal rank 1/rank when found."""
    return {
        f"q{i}": {"hit": {"5": f}, "reciprocal_rank": Fraction(1, rank) if f else Fraction(0)}
        for i, f in enumerate(found)
    }


def setups(hybrid, minilm, medcpt, dense=None, keyword=None):
    everything = {"hybrid": hybrid, "hybrid+minilm-cross": minilm, "hybrid+medcpt-cross": medcpt}
    filler = rows_with([True] * len(next(iter(everything.values()))))
    return {**everything, "dense": dense or filler, "keyword": keyword or filler}


SECONDS = {"hybrid": 0.001, "hybrid+minilm-cross": 0.2, "hybrid+medcpt-cross": 0.5, "dense": 0.0, "keyword": 0.0}


def test_the_highest_hit_count_wins_even_by_one():
    rows = setups(rows_with([True, False, False]), rows_with([True, True, False]), rows_with([True, True, True]))
    assert score.pick_winner(rows, SECONDS, RULES)["winner"] == "hybrid+medcpt-cross"
    rows = setups(rows_with([True, True, True]), rows_with([True, True, False]), rows_with([True, True, False]))
    assert score.pick_winner(rows, SECONDS, RULES)["winner"] == "hybrid"  # no reranker can win outright


def test_a_tie_on_hits_goes_to_the_higher_mrr_then_the_faster_then_the_contestant_order():
    tie = [True, True, False]
    rows = setups(rows_with(tie, rank=3), rows_with(tie, rank=1), rows_with(tie, rank=2))
    assert score.pick_winner(rows, SECONDS, RULES)["winner"] == "hybrid+minilm-cross"
    rows = setups(rows_with(tie, rank=2), rows_with(tie, rank=1), rows_with(tie, rank=1))
    slower_minilm = {**SECONDS, "hybrid+minilm-cross": 0.9}
    assert score.pick_winner(rows, slower_minilm, RULES)["winner"] == "hybrid+medcpt-cross"
    same = {**SECONDS, "hybrid+minilm-cross": 0.5}
    result = score.pick_winner(rows, same, RULES)
    assert result["winner"] == "hybrid+minilm-cross" and "still tied" in result["steps"][-1]


def test_a_reference_setup_is_never_chosen_however_well_it_scores():
    rows = setups(
        rows_with([False, False, False]),
        rows_with([False, False, False]),
        rows_with([True, False, False]),
        dense=rows_with([True, True, True]),
        keyword=rows_with([True, True, True]),
    )
    assert score.pick_winner(rows, SECONDS, RULES)["winner"] == "hybrid+medcpt-cross"


def test_every_sealed_pair_reports_its_discordance_and_difference_in_the_sealed_order():
    rows = setups(rows_with([True, True, False, False]), rows_with([True, False, True, True]), rows_with([True] * 4))
    pairs = score.pair_statistics(rows, RULES)
    assert list(pairs) == [f"{a} vs {b}" for a, b in rs.PAIRS]
    first = pairs["hybrid vs hybrid+minilm-cross"]
    assert (first["only_first"], first["only_second"]) == (1, 2)
    assert first["delta"] == 0.25 and first["order"] == "hybrid+minilm-cross minus hybrid"
    assert pairs["hybrid vs hybrid+medcpt-cross"]["delta"] == 0.5


class FakeReranker:
    """Puts the last passage first; the 'flaky' one changes its order on its second pass; tracks loading."""

    loaded: ClassVar[list[str]] = []  # shared across instances on purpose: what is on the "GPU" right now
    log: ClassVar[list[str]] = []

    def __init__(self, key, flaky=False):
        assert not FakeReranker.loaded, "a reranker was loaded while another was still on the GPU"
        FakeReranker.loaded.append(key)
        FakeReranker.log.append(f"load {key}")
        self.key, self.flaky, self.calls = key, flaky, 0

    def warm(self):
        FakeReranker.log.append(f"warm {self.key}")

    def rerank(self, question, chunk_ids, passages):
        self.calls += 1
        ranked = [chunk_ids[-1], *chunk_ids[:-1]]
        if self.flaky and self.calls > 3:  # the second pass over 3 questions
            ranked = list(chunk_ids)
        return ranked, 1

    def close(self):
        FakeReranker.loaded.remove(self.key)
        FakeReranker.log.append(f"close {self.key}")


@pytest.fixture
def sealed(tmp_path):
    root, questions, chunks = build_root(tmp_path)
    rs.write_seal(root)
    FakeReranker.loaded, FakeReranker.log = [], []
    return root, questions, chunks


def load(key):
    return FakeReranker(key, flaky=key == "minilm-cross")


def test_the_run_scores_every_setup_and_writes_its_record_once(sealed):
    root, questions, chunks = sealed
    record = score.run_score(questions, chunks, load, root)
    written = json.loads((root / score.SCORES_FILE).read_text(encoding="utf-8"))
    assert written["seal_body_sha256"] == json.loads((root / rs.SEAL_FILE).read_text())["body_sha256"]
    assert set(record["summaries"]) == set(rs.CONTESTANTS) | set(rs.REFERENCES)
    assert record["winner"]["winner"] in rs.CONTESTANTS
    assert record["reranker_cut_pairs"] == {"hybrid+minilm-cross": 3, "hybrid+medcpt-cross": 3}
    assert record["repeatability_questions_with_a_different_second_order"] == {
        "hybrid+minilm-cross": 3,
        "hybrid+medcpt-cross": 0,
    }
    frozen = json.loads((root / rs.RANKINGS_FILE).read_text(encoding="utf-8"))["questions"]["q1"]
    merged_size = min(cfg.FUSED_DEPTH, len(set(frozen["dense"]) | set(frozen["keyword"])))
    for setup in rs.CONTESTANTS:  # the whole merged (or re-scored) order is scored, not only the 5 handed on
        assert len(record["per_question"][setup]["q1"]["top_ids"]) == merged_size > cfg.ANSWER_K
    assert len(record["per_question"]["dense"]["q1"]["top_ids"]) == cfg.DENSE_DEPTH
    assert framing_words(json.dumps(record)) == []
    with pytest.raises(rs.SealError, match="written once"):
        score.run_score(questions, chunks, load, root)


def test_each_reranker_is_loaded_alone_warmed_then_released(sealed):
    root, questions, chunks = sealed
    score.run_score(questions, chunks, load, root)
    assert FakeReranker.log == [
        "load minilm-cross", "warm minilm-cross", "close minilm-cross",
        "load medcpt-cross", "warm medcpt-cross", "close medcpt-cross",
    ]  # fmt: skip
    assert FakeReranker.loaded == []


def test_scores_read_the_whole_order_so_a_gold_chunk_below_the_answer_depth_still_counts_for_mrr(sealed):
    root, questions, chunks = sealed
    record = score.run_score(questions, chunks, load, root)
    row = record["per_question"]["dense"]["q2"]  # q2's gold c020 sits at rank 20 of its frozen meaning list
    assert row["first_gold_rank"] == 20 and row["hit"]["5"] is False and row["hit"]["25"] is True


def test_no_seal_no_score_and_only_the_sealed_questions(tmp_path):
    root, questions, chunks = build_root(tmp_path)
    with pytest.raises(rs.SealError, match="no seal"):
        score.run_score(questions, chunks, load, root)
    rs.write_seal(root)
    with pytest.raises(rs.SealError, match="not the sealed main questions"):
        score.run_score(questions[:2], chunks, load, root)
