"""Scoring under the seal: per-question rows, exact ties, the trigger, the winner rule, and the refusals.

The pure rules run on hand-made rows; the end-to-end run uses the synthetic root from the seal tests and a
fake question encoder (no GPU, no real question).
"""

# fractions.Fraction: the exact MRR values the rows carry
from fractions import Fraction

# numpy: the fake encoder's question vectors
import numpy as np

# pytest: approx, raises
import pytest
from test_embeddings_seal import build_root

from navigator.embeddings.build import framing_words
from navigator.embeddings.score import (
    comparisons,
    pick_winner,
    question_row,
    run_score,
    summarise,
    trigger_half_width,
)
from navigator.embeddings.seal import SealError, rules, write_seal


def rows_with(hits: list[bool], first_rank: int = 1) -> dict:
    """Rows for one search: question i found at `first_rank` when hits[i], else missed."""
    k = str(rules()["k"]["value"])
    return {
        f"q{i:02d}": {
            "hit": {"5": h, "10": h, k: h, "50": h},
            "reciprocal_rank": Fraction(1, first_rank) if h else Fraction(0),
            "unjudged_share": Fraction(0),
            "article_hit": h,
        }
        for i, h in enumerate(hits)
    }


SECONDS = {"medcpt-article": 866.0, "bge-small": 288.6, "bge-m3": 3631.4}


def test_a_question_row_measures_ranks_depths_and_shares():
    ranked = [f"x{i}" for i in range(12)] + ["gold"] + [f"y{i}" for i in range(37)]  # gold at rank 13
    pmcid = {c: ("P1" if c == "y0" else "P9") for c in ranked}
    pmcid["gold"] = "P1"
    row = question_row(ranked, {"gold"}, judged={"gold", "x0"}, gold_articles={"P1"}, pmcid_of=pmcid, rules=rules())
    assert row["first_gold_rank"] == 13
    assert row["hit"] == {"5": False, "10": False, "30": True, "50": True}
    assert row["reciprocal_rank"] == 0  # rank 13 is past MRR's depth of 10
    assert row["unjudged_share"] == Fraction(28, 30)  # x0 and gold judged, 28 of the top 30 not
    assert row["article_hit"] is True


def test_mrr_is_an_exact_fraction():
    summary = summarise({**rows_with([True], 3), "q99": rows_with([True], 6)["q00"]}, rules())
    assert summary["mrr"] == "1/4"  # (1/3 + 1/6) / 2 exactly


def test_the_reported_difference_is_bge_m3_minus_medcpt_with_the_trigger_from_the_same_pair():
    """MedCPT finds 50, BGE-M3 60 (10 more, none fewer): the sealed order gives +10/85, never -10/85."""
    searches = {
        "medcpt-article": rows_with([True] * 50 + [False] * 35),
        "bge-m3": rows_with([True] * 60 + [False] * 25),
        "bge-small": rows_with([True] * 50 + [False] * 35),
    }
    result = comparisons(searches, rules())
    assert result["primary_difference"]["delta"] == pytest.approx(10 / 85, abs=0.0001)
    assert result["primary_discordant"] == {"only_first": 0, "only_second": 10}
    assert result["trigger"]["half_width"] == pytest.approx(trigger_half_width(0, 10, 85), abs=0.0001)


def test_the_trigger_half_width_matches_the_hand_computed_values():
    """15 discordant (8 / 7) gives 0.0893, 16 (8 / 8) gives 0.0922 at n = 85: 16 is where it starts to fire."""
    assert trigger_half_width(8, 7, 85) == pytest.approx(0.0893, abs=0.0001)
    assert trigger_half_width(8, 8, 85) == pytest.approx(0.0922, abs=0.0001)


def test_the_higher_hit_count_wins_even_when_not_significant():
    searches = {
        "medcpt-article": rows_with([True] * 50 + [False] * 35),
        "bge-m3": rows_with([True] * 51 + [False] * 34),
        "bge-small": rows_with([True] * 40 + [False] * 45),
    }
    assert pick_winner(searches, SECONDS, rules())["winner"] == "bge-m3"


def test_an_exact_tie_goes_to_mrr_then_to_the_faster_model():
    tied = [True] * 60 + [False] * 25
    by_mrr = {"medcpt-article": rows_with(tied, 2), "bge-m3": rows_with(tied, 1), "bge-small": rows_with(tied, 1)}
    assert pick_winner(by_mrr, SECONDS, rules())["winner"] == "bge-m3"
    by_time = {"medcpt-article": rows_with(tied), "bge-m3": rows_with(tied), "bge-small": rows_with(tied)}
    assert pick_winner(by_time, SECONDS, rules())["winner"] == "medcpt-article"  # 866.0 s vs 3,631.4 s


def test_the_challenger_replaces_only_with_a_higher_and_significant_score():
    base = [True] * 50 + [False] * 35
    better = [True] * 50 + [True] * 10 + [False] * 25  # 10 more found, none lost: p = 2 x (1/2)^10
    searches = {
        "medcpt-article": rows_with(base),
        "bge-m3": rows_with([True] * 49 + [False] * 36),
        "bge-small": rows_with(better),
    }
    assert pick_winner(searches, SECONDS, rules())["winner"] == "bge-small"
    slightly = [True] * 52 + [False] * 33  # 2 more: not significant
    searches["bge-small"] = rows_with(slightly)
    assert pick_winner(searches, SECONDS, rules())["winner"] == "medcpt-article"


def test_a_significant_loss_never_replaces_the_winner():
    """McNemar is two-sided: 10 lost and none gained gives the same small p as 10 gained."""
    base = [True] * 60 + [False] * 25
    worse = [False] * 10 + [True] * 50 + [False] * 25
    searches = {
        "medcpt-article": rows_with(base),
        "bge-m3": rows_with([True] * 55 + [False] * 30),
        "bge-small": rows_with(worse),
    }
    result = pick_winner(searches, SECONDS, rules())
    assert result["winner"] == "medcpt-article"
    assert "does not replace" in result["steps"][-1]


def fake_encode_from(root):
    """A question encoder that returns each question's gold chunk row: every search finds every gold at rank 1."""

    def encode(name, questions):
        vectors = np.load(root / "data" / "embeddings" / f"{name}.npy")
        rows = [int(q["gold_main"][1:]) for q in questions]
        return vectors[rows], {"query_encoder": name, "question_vectors_sha256": "0" * 64}

    return encode


def test_score_refuses_without_a_seal_before_encoding_anything(tmp_path):
    root, questions, chunks = build_root(tmp_path)

    def must_not_run(name, questions):
        raise AssertionError("a question was encoded without a seal")

    with pytest.raises(SealError, match="no seal"):
        run_score(questions, chunks, root, encode=must_not_run)


def test_score_end_to_end_under_the_seal_writes_once(tmp_path):
    root, questions, chunks = build_root(tmp_path)
    write_seal(questions, {c["id"] for c in chunks}, root)
    record = run_score(questions, chunks, root, encode=fake_encode_from(root))
    assert (root / "results" / "embedding_scores_main.json").exists()
    assert set(record["summaries"]) == {"medcpt-article", "bge-small", "bge-m3", "bm25"}
    assert record["summaries"]["bge-m3"]["primary_hit_count"] == 3
    # all three tie on hits and MRR, so the faster of the primary pair wins; bge-small cannot be significant on 3
    assert record["winner"]["winner"] == "medcpt-article"
    assert record["winner"]["cost_line"]["write_units_per_ingest"] == 40_000 + 768 * 30
    assert framing_words(str(record)) == []
    with pytest.raises(SealError, match="written once"):
        run_score(questions, chunks, root, encode=fake_encode_from(root))


def test_score_refuses_questions_that_are_not_the_sealed_ones(tmp_path):
    root, questions, chunks = build_root(tmp_path)
    write_seal(questions, {c["id"] for c in chunks}, root)
    with pytest.raises(SealError, match="not the sealed main questions"):
        run_score(questions[:2], chunks, root, encode=fake_encode_from(root))


def test_score_refuses_chunks_in_another_order(tmp_path):
    root, questions, chunks = build_root(tmp_path)
    write_seal(questions, {c["id"] for c in chunks}, root)
    with pytest.raises(SealError, match="chunk order"):
        run_score(questions, list(reversed(chunks)), root, encode=fake_encode_from(root))
