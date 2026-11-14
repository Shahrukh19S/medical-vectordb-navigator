"""The uncertainty arithmetic, checked against values worked out by hand.

Lifted with the functions from the author's earlier project (the four functions kept, their tests kept), plus
two tests this comparison needs: the difference's ORDER (second minus first, the seal's stated order) and
the trigger-sized discordance counts. Each expected number was computed from the formula independently of
the code, so a test that merely repeated the implementation's output could not pass for the wrong reason.
"""

# pytest: approx for floating-point comparisons and raises for the refusals
import pytest

from navigator.embeddings.significance import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    bootstrap_delta,
    discordance,
    mcnemar_exact,
    wilson_interval,
)


def test_wilson_matches_the_hand_computed_interval_for_18_of_26():
    """18/26 = 0.6923. By hand: centre 0.66756, half-width 0.16744, so [0.5001, 0.8350]."""
    low, high = wilson_interval(18, 26)
    assert low == pytest.approx(0.5001, abs=0.0005)
    assert high == pytest.approx(0.8350, abs=0.0005)


def test_wilson_stays_inside_zero_and_one_at_the_edges():
    assert wilson_interval(0, 26)[0] == 0.0
    assert wilson_interval(26, 26)[1] == 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_three_wins_and_no_losses_can_never_be_significant():
    """2 x (1/2)^3 = 0.25: the smallest p-value three disagreements can ever produce."""
    assert mcnemar_exact(3, 0) == pytest.approx(0.25)
    assert mcnemar_exact(0, 3) == pytest.approx(0.25)


def test_an_even_split_is_no_evidence_at_all():
    assert mcnemar_exact(2, 2) == 1.0
    assert mcnemar_exact(0, 0) == 1.0


def test_six_to_nil_is_the_first_one_sided_split_under_five_percent():
    """2 x (1/2)^6 = 0.03125. Five to nil is 2 x (1/2)^5 = 0.0625, still above."""
    assert mcnemar_exact(6, 0) == pytest.approx(0.03125)
    assert mcnemar_exact(5, 0) == pytest.approx(0.0625)


def test_mcnemar_is_two_sided_so_it_cannot_say_who_won():
    """The same p for 6-0 and 0-6: a caller must check the direction itself (the challenger rule does)."""
    assert mcnemar_exact(6, 0) == mcnemar_exact(0, 6)


def test_discordance_counts_only_disagreements_and_refuses_mismatched_questions():
    first = {"q1": True, "q2": False, "q3": True, "q4": False}
    second = {"q1": True, "q2": True, "q3": False, "q4": False}
    assert discordance(first, second) == (1, 1)
    with pytest.raises(ValueError, match="different questions"):
        discordance(first, {"q1": True})


def test_a_paired_delta_with_no_variation_has_a_zero_width_interval():
    result = bootstrap_delta({"q1": 0.0, "q2": 0.0}, {"q1": 1.0, "q2": 1.0}, resamples=500)
    assert result["delta"] == 1.0
    assert result["low"] == result["high"] == 1.0
    assert result["share_at_or_below_zero"] == 0.0


def test_the_delta_is_second_minus_first():
    """The seal states 'bge-m3 minus medcpt-article', so the call passes MedCPT first: swapping flips the sign."""
    first = {f"q{i}": float(i < 3) for i in range(10)}
    second = {f"q{i}": float(i < 7) for i in range(10)}
    assert bootstrap_delta(first, second, resamples=200)["delta"] == pytest.approx(0.4)
    assert bootstrap_delta(second, first, resamples=200)["delta"] == pytest.approx(-0.4)


def test_the_delta_is_reproducible_and_uses_the_stated_defaults():
    first = {f"q{i}": float(i % 2) for i in range(20)}
    second = {f"q{i}": float(i % 3 == 0) for i in range(20)}
    assert bootstrap_delta(first, second, resamples=300) == bootstrap_delta(first, second, resamples=300)
    assert (BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED) == (20_000, 20260914)
    with pytest.raises(ValueError, match="different questions"):
        bootstrap_delta(first, {"q0": 1.0})
