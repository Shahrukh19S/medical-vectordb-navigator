"""Tests for navigator/retrieval/fusion_rrf.py: the reciprocal rank fusion merge."""

from fractions import Fraction

import pytest

from navigator.retrieval.fusion_rrf import fuse


def test_scores_are_the_exact_sum_of_one_over_k_plus_rank():
    merged = {f.chunk_id: f for f in fuse({"dense": ["a", "b"], "keyword": ["b", "c"]}, 10)}
    assert merged["a"].score == Fraction(1, 61)
    assert merged["b"].score == Fraction(1, 62) + Fraction(1, 61)
    assert merged["c"].score == Fraction(1, 62)
    assert merged["b"].found_by == ("dense", "keyword")


def test_a_passage_both_lists_rank_well_beats_one_a_single_list_loved():
    merged = fuse({"dense": ["solo", "both"], "keyword": ["x", "both"]}, 3)
    assert merged[0].chunk_id == "both"  # 2 / 62 beats 1 / 61


def test_equal_scores_are_ordered_by_chunk_id_and_k_cuts_the_list():
    merged = fuse({"dense": ["z1"], "keyword": ["a1"]}, 1)  # both 1 / 61
    assert [f.chunk_id for f in merged] == ["a1"]


def test_a_list_that_repeats_an_id_is_refused():
    with pytest.raises(ValueError, match="repeats"):
        fuse({"dense": ["a", "a"]}, 5)


def test_k_below_one_is_refused():
    with pytest.raises(ValueError, match="at least 1"):
        fuse({"dense": ["a"]}, 0)
