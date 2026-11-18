"""What a model call cost, from its recorded tokens and a price table. Imports no model client.

Kept apart from the provider code (as in the earlier retrieval project) so a report or dashboard can price
answers without being able to reach a provider.

Two rules:
- a model missing from the table is UNPRICED: its cost is None, never 0 (the free tiers really are free,
  but a missing price must never look like a measured zero);
- thinking tokens are priced as output tokens (Google bills a thinking model's reasoning at the output
  rate); whether a provider already counts them inside `output_tokens` is checked against the raw usage on
  the first real call, and `thinking_in_output` records the answer.
"""

from __future__ import annotations

# Price per 1,000,000 tokens, US dollars, standard tier, text. Source and status: GOOGLE-CLOUD-FACTS
# section 4 (the Gemini Developer API list, read 2026-11-18; for Vertex UNVERIFIED until the billing console
# agrees). gemini-3.8-flash rises to 1.50 / 7.50 on 2027-01-01.
PRICES_PER_MILLION: dict[str, dict[str, float]] = {
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75},
}

UNPRICED = "no listed price"  # why a cost is None: a free tier or an unknown model, never a zero


def call_cost(model: str | None, usage: dict, thinking_in_output: bool) -> float | None:
    """Dollars for one call's recorded tokens, or None when the model has no listed price.

    Args:
        usage: `input_tokens`, `output_tokens` and, where reported, `thinking_tokens`.
        thinking_in_output: True when the provider's `output_tokens` already includes the thinking tokens
            (then they are not added a second time).
    """
    prices = PRICES_PER_MILLION.get(str(model))
    if prices is None:
        return None
    output = usage.get("output_tokens") or 0
    if not thinking_in_output:
        output += usage.get("thinking_tokens") or 0
    return ((usage.get("input_tokens") or 0) * prices["input"] + output * prices["output"]) / 1_000_000
