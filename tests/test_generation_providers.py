"""Tests for navigator/generation/providers.py: the chain's order and failure rules, the call cap, the record.

The real chain logic runs against scripted stand-in models; no network, no keys.
"""

from types import SimpleNamespace

import httpx
import pytest
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.messages import AIMessage, HumanMessage

from navigator.generation import providers as pv

TIERS = (
    pv.ProviderTier("vertex", "gemini-3.8-flash", "google_genai", retries=1),
    pv.ProviderTier("openrouter", "some/free-model", "openai", retries=1),
    pv.ProviderTier("ollama", "qwen2.5:7b", "ollama", retries=0),
)
MESSAGES = [HumanMessage("q")]


class Scripted:
    """A stand-in model: replays a script of replies or errors, one per call."""

    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def invoke(self, messages):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def reply(text="Yes [1]", usage=None):
    return AIMessage(
        content=[{"type": "text", "text": text}],
        usage_metadata=usage or {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        response_metadata={"model_name": "gemini-3.8-flash"},
    )


def chain(scripts, cap=None, skipped=()):
    models = {name: Scripted(script) for name, script in scripts.items()}
    return (
        pv.ProviderChain(
            TIERS,
            cap,
            build=lambda tier: models[tier.name],
            skip=lambda tier: "skipped in test" if tier.name in skipped else None,
            sleep=lambda s: None,
        ),
        models,
    )


def test_the_primary_serves_when_it_works_and_the_record_says_so():
    ch, models = chain({"vertex": [reply()]})
    g = ch.generate(MESSAGES)
    assert (g.provider, g.fell_back, g.text) == ("vertex", False, "Yes [1]")
    assert g.usage == {"input_tokens": 100, "output_tokens": 20, "thinking_tokens": 0}
    assert g.cost_usd == pytest.approx((100 * 0.75 + 20 * 3.75) / 1e6)
    assert g.to_dict()["reported_model"] == "gemini-3.8-flash" and models["vertex"].calls == 1


def test_a_transient_failure_is_retried_within_the_limit_then_the_chain_moves_on():
    ch, models = chain(
        {"vertex": [httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow")], "openrouter": [reply("From fallback [2]")]}
    )
    g = ch.generate(MESSAGES)
    assert models["vertex"].calls == 2 and g.provider == "openrouter" and g.fell_back
    assert [a.outcome for a in g.attempts] == ["failed", "failed", "served"]
    assert g.cost_usd is None  # the free model has no listed price: UNPRICED, not zero


def test_a_rate_limit_is_not_retried_and_a_reply_with_no_text_counts_as_a_failure():
    ch, models = chain(
        {"vertex": [ModelRateLimitError("busy")], "openrouter": [reply("")], "ollama": [reply("ok [1]")]}
    )
    g = ch.generate(MESSAGES)
    assert models["vertex"].calls == 1 and g.provider == "ollama"
    assert g.attempts[0].kind == pv.RATE_LIMITED
    # an empty reply is a failure (not a served answer) and, like any unknown failure, is not retried
    assert models["openrouter"].calls == 1 and g.attempts[1].reason == "EmptyReply"


def test_a_measured_run_never_falls_back():
    ch, models = chain({"vertex": [ModelRateLimitError("busy")], "openrouter": [reply()]})
    with pytest.raises(pv.ProvidersExhausted, match="vertex failed"):
        ch.generate(MESSAGES, allow_fallback=False)
    assert models["openrouter"].calls == 0


def test_the_cap_refuses_before_a_request_leaves_and_counts_across_a_resumed_run():
    cap = pv.CallCap(cap=2, sent=1)  # a resumed run that already sent one call
    ch, models = chain({"vertex": [reply(), reply()]}, cap)
    ch.generate(MESSAGES)
    with pytest.raises(pv.CallCapExceeded, match="allowance of 2"):
        ch.generate(MESSAGES)
    assert models["vertex"].calls == 1 and cap.sent == 2


def test_a_skipped_tier_costs_nothing_and_an_exhausted_chain_reports_every_attempt():
    scripts = {"openrouter": [ModelRateLimitError("busy")], "ollama": [httpx.ConnectError("down")]}
    ch, _ = chain(scripts, skipped=("vertex",))
    with pytest.raises(pv.ProvidersExhausted) as raised:
        ch.generate(MESSAGES)
    assert [(a.provider, a.outcome) for a in raised.value.attempts] == [
        ("vertex", "skipped"), ("openrouter", "failed"), ("ollama", "failed"),
    ]  # fmt: skip
    assert "server not reachable" in raised.value.attempts[-1].reason and "down" not in str(raised.value)


def test_a_tier_with_no_model_picked_or_a_missing_key_is_skipped_by_name_only():
    assert pv.skip_reason(pv.openrouter_tier(None), env={}) == "not configured: no model picked"
    reason = pv.skip_reason(pv.openrouter_tier("x/y:free"), env={"GOOGLE_CLOUD_PROJECT": "secret-id"})
    assert reason == "not configured: OPENROUTER_API_KEY" and "secret" not in reason


def test_construction_switches_hidden_retries_off_and_ollama_sets_its_context_window():
    env = {"GOOGLE_CLOUD_PROJECT": "p", "OPENROUTER_API_KEY": "k"}
    vertex = pv.model_kwargs(pv.VERTEX, env)
    assert vertex["max_retries"] == 1 and vertex["location"] == "global" and vertex["temperature"] == 1.0
    assert vertex["thinking_level"] == "low"
    assert pv.model_kwargs(pv.openrouter_tier("x/y:free"), env)["max_retries"] == 0
    ollama = pv.model_kwargs(pv.OLLAMA, {"OLLAMA_API_BASE": "http://localhost:11434/v1"})
    assert ollama["num_ctx"] == 8192 and ollama["base_url"] == "http://localhost:11434"


def test_recorded_settings_never_include_a_project_id_or_a_key():
    model = SimpleNamespace(temperature=1.0, project="secret-project", api_key="secret-key", location="global")
    assert pv.effective_settings(model) == {"temperature": 1.0, "location": "global"}


def test_the_chain_order_is_hosted_then_free_hosted_then_local():
    assert [t.name for t in pv.generation_chain()] == ["vertex", "openrouter", "ollama"]
