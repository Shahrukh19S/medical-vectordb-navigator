"""Tests for navigator/evaluation/metrics.py: one score per answer from repeated grades (with the fixed blank rule),
intervals by the methods already in use, the cases code decides, and the judge-noise counts."""

from types import SimpleNamespace

import pytest

from navigator.embeddings.significance import wilson_interval
from navigator.evaluation import metrics as m


def grading(correctness="yes", recall="yes", relevance="yes", supported=(True,), status="graded"):
    claims = [{"claim": f"c{i}", "supported": s} for i, s in enumerate(supported)]
    faith = (sum(supported) / len(supported)) if (status == "graded" and supported) else None
    return SimpleNamespace(
        status=status,
        correctness=correctness,
        context_recall=recall,
        relevance=relevance,
        claims=claims,
        faithfulness=faith,
    )


def test_three_usable_grades_give_the_median_on_the_yes_partly_no_order():
    combined = m.combine(["yes", "no", "partly"], numeric=False)
    assert combined.value == "partly" and combined.status == m.SCORED and combined.disagreed


def test_two_usable_grades_are_used_only_when_they_agree():
    assert m.combine(["yes", None, "yes"], numeric=False).value == "yes"
    split = m.combine(["yes", None, "no"], numeric=False)
    assert split.status == m.UNSCORED and split.flagged and split.value is None


def test_fewer_than_two_usable_grades_leave_the_answer_unscored_never_zero():
    for grades in ([None, None, "yes"], [None, None, None]):
        combined = m.combine(grades, numeric=False)
        assert combined.status == m.UNSCORED and combined.value is None and not combined.flagged


def test_faithfulness_keeps_the_exact_fraction_and_compares_at_two_decimals():
    combined = m.combine([1 / 3, 0.334, 1.0], numeric=True)
    assert combined.value == 0.334 and combined.status == m.SCORED
    assert not m.combine([1 / 3, 0.3333], numeric=True).disagreed


def test_five_gradings_follow_the_same_rule():
    assert m.combine(["yes", "yes", "no", "partly", "yes"], numeric=False).value == "yes"
    assert m.combine(["yes", "yes", "no", "no", None], numeric=False).flagged


def test_a_blank_and_a_claim_free_answer_both_give_no_faithfulness_value():
    values = m.grade_values(
        [grading(status="blank"), grading(supported=()), grading(supported=(True, False))], "faithfulness"
    )
    assert values == [None, None, 0.5]


def test_score_answer_gives_all_four_metrics():
    scores = m.score_answer([grading(), grading(correctness="partly"), grading()])
    assert set(scores) == {"faithfulness", "correctness", "context_recall", "relevance"}
    assert scores["correctness"].value == "yes" and scores["correctness"].disagreed


def test_shares_use_the_wilson_interval_already_in_use():
    result = m.share(17, 20)
    assert (result["low"], result["high"]) == wilson_interval(17, 20) and result["share"] == 0.85
    assert m.share(0, 0)["share"] is None


def test_the_mean_interval_is_seeded_contains_the_mean_and_collapses_on_constant_data():
    values = {f"s{i:03d}": (i % 4) / 4 for i in range(40)}
    first = m.mean_with_interval(values, resamples=2000)
    assert first == m.mean_with_interval(values, resamples=2000)
    assert first["low"] <= first["mean"] <= first["high"] and first["seed"] == 20260914
    flat = m.mean_with_interval({"a": 1.0, "b": 1.0}, resamples=100)
    assert flat["low"] == flat["high"] == flat["mean"] == 1.0
    assert m.mean_with_interval({})["mean"] is None


def test_correctness_keeps_partly_apart():
    summary = m.correctness_summary(["yes", "partly", "no", "yes"])
    assert summary["counts"] == {"yes": 2, "partly": 1, "no": 1} and summary["yes"]["n"] == 4


def test_code_decides_recall_where_gold_was_handed_on_and_counts_a_judge_no_there_as_an_error():
    assert m.recall_path(True, "no") == ("code", True)
    assert m.recall_path(False, "yes") == ("judge", True) and m.recall_path(False, None) == ("judge", None)
    assert m.judge_recall_error(True, "no") and not m.judge_recall_error(False, "no")


def test_refusals_are_judged_by_code_and_a_judge_seeing_the_fact_without_gold_is_reviewed():
    assert m.refusal_verdict(False) == "right" and m.refusal_verdict(True) == "wrong"
    assert m.refusal_needs_review(False, "yes") and not m.refusal_needs_review(True, "yes")


def test_numbers_stated_checks_every_number_of_the_exact_answer():
    assert m.numbers_stated("50 mg/day", "They took 50 mg/day [1].") is True
    assert m.numbers_stated("50 mg/day", "They took 5 mg/day [1].") is False
    assert m.numbers_stated("ALT", "ALT rose.") is None


def test_noise_counts_answers_whose_usable_grades_were_not_all_equal():
    answers = [
        m.score_answer([grading(), grading(), grading()]),
        m.score_answer([grading(), grading(relevance="no"), grading()]),
    ]
    result = m.noise(answers)
    assert result["relevance"] == {"answers": 2, "not_all_equal": 1} and result["correctness"]["not_all_equal"] == 0


def test_the_faithfulness_spread_reports_median_and_largest():
    spread = m.faithfulness_spread([[1.0, 0.5, 1.0], [1.0, 1.0, None], [None, None, 0.2]])
    assert spread == {"answers": 2, "median": pytest.approx(0.25), "max": 0.5}
