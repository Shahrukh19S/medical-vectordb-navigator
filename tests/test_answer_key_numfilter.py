"""Tests for the lenient number filter: the forms a number may take, whole-number matching, and which items are
filtered at all. All offline.
"""

from navigator.answer_key.numfilter import filter_item, forms, holds


def test_forms_cover_rounding_percent_decimal_and_words():
    assert {"0.927", "0.93", "0.9", "1", "92.7"} <= forms("0.927")
    assert {"49", "0.49", ".49", "forty-nine"} - forms("49") == {"forty-nine"}  # words only up to twenty
    assert "eighteen" in forms("18") and "18" in forms("18")
    assert "0.40" in forms("40") and "40" in forms("0.4")


def test_a_number_matches_in_any_form_but_never_inside_a_longer_number():
    assert holds("the AUROC was 0.93 overall", {"0.927"})
    assert holds("Eighteen livers remained", {"18"})
    assert holds("a share of 0.49 of patients", {"49"})
    assert holds("in 1,000 adults", {"1000"})
    assert not holds("in 2018 and 118 cases", {"18"})
    assert not holds("a value of 18.5", {"18"})
    assert not holds("the dose was 25 mg", {"18"})


def test_any_number_of_a_two_number_answer_keeps_the_candidate():
    assert holds("between 20% and 25%", {"20", "30"})


REVIEW = {"id": "x", "candidates": [{"label": "C01", "text": "205 trials"}, {"label": "C02", "text": "many trials"}]}


def test_only_answer_class_numbered_items_are_filtered():
    kept, removed = filter_item(REVIEW, {"205"}, "ANSWER")
    assert [c["label"] for c in kept["candidates"]] == ["C01"] and removed == 1
    assert filter_item(REVIEW, {"205"}, "INCIDENTAL") == (REVIEW, 0)
    assert filter_item(REVIEW, set(), None) == (REVIEW, 0)


def test_an_item_with_no_candidate_left_is_still_returned_for_review():
    kept, removed = filter_item(REVIEW, {"999"}, "ANSWER")
    assert kept["candidates"] == [] and removed == 2 and kept["id"] == "x"
