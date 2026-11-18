"""Tests for navigator/generation/pricing.py: thinking tokens are priced once, an unlisted model is never zero."""

import pytest

from navigator.generation import pricing


def test_a_listed_model_is_priced_from_its_tokens():
    usage = {"input_tokens": 2_000_000, "output_tokens": 1_000_000}
    assert pricing.call_cost("gemini-3.8-flash", usage, thinking_in_output=True) == pytest.approx(0.75 * 2 + 3.75)


def test_thinking_tokens_are_added_once_and_only_when_output_does_not_already_hold_them():
    usage = {"input_tokens": 0, "output_tokens": 1_000_000, "thinking_tokens": 1_000_000}
    assert pricing.call_cost("gemini-3.8-flash", usage, thinking_in_output=True) == pytest.approx(3.75)
    assert pricing.call_cost("gemini-3.8-flash", usage, thinking_in_output=False) == pytest.approx(7.50)


def test_an_unlisted_model_is_unpriced_never_zero():
    assert pricing.call_cost("qwen2.5:7b", {"input_tokens": 10, "output_tokens": 10}, True) is None
    assert pricing.call_cost(None, {}, True) is None
