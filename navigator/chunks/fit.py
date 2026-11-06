"""Check every chunk against every candidate model, on the exact input that model will really receive.

The chunker sizes bodies with one counting rule. This module is the independent check afterwards: for each model
it builds the input that model will be given at search time, counts it with that model's own tokenizer
INCLUDING the special tokens it adds, and compares it with that model's own limit. Three input forms:

- "single" (bi-encoders such as bge-small and BGE-M3): one text, "<header>", blank line, "<body>";
- "pair" (MedCPT's article encoder): two parts, [header, body], so 3 special tokens instead of 2;
- "query_pair" (the two rerankers): a question plus the passage; the question is not known yet (the evaluation
  key comes later), so its full reserve of 61 tokens is counted in its place.

Two kinds of failure, both a stop that writes nothing (`FitError`), never a count quietly left at zero:
- a chunk over a model's own limit (it would be truncated: that model would never read the chunk's end);
- a chunk whose single text counts over 448 under a binding model. By construction this cannot happen (body at
  most 384 plus header at most 62 plus 2 special tokens), so if it ever does, an assumption broke and a person
  looks at it; the body is never re-cut to make room, because then a changed title could move a boundary.
"""

# collections.Counter: tallies for the report (which tokenizer counted highest, how close chunks come to limits)
from collections import Counter

# dataclasses: one small record per model with everything the checks need
from dataclasses import dataclass

# tokenizers.Tokenizer: each model's own tokenizer (real, or built in memory by the tests)
from tokenizers import Tokenizer

from navigator.chunks import BLOCK_JOINER, JOINED_TOKENS, QUERY_TOKENS
from navigator.chunks.models import ModelSpec, binds
from navigator.chunks.tokens import count, special_tokens


class FitError(Exception):
    """A chunk does not fit a model (or breaks the 448 rule): a stop for a person, nothing is written."""


@dataclass(frozen=True)
class ModelCheck:
    """One model as the checks see it: its input form, its own limit, and the special tokens it adds."""

    key: str
    input_form: str  # "single", "pair" or "query_pair" (see the module docstring)
    limit: int
    binds: bool  # a 512-limit model: it sets the 448 budget; a larger limit is only reported
    specials: dict  # {"single": n, "pair": n}, measured from the tokenizer, never assumed


def model_checks(
    specs: tuple[ModelSpec, ...], tokenizers: dict[str, Tokenizer], limits: dict[str, int]
) -> list[ModelCheck]:
    """A ModelCheck per candidate, from its spec, its tokenizer and its read limit."""
    return [
        ModelCheck(
            spec.key, spec.input_form, limits[spec.key], binds(limits[spec.key]), special_tokens(tokenizers[spec.key])
        )
        for spec in specs
    ]


def joined(header: str, body: str) -> str:
    """The single text a bi-encoder embeds, and the passage a reranker reads: header, blank line, body."""
    return header + BLOCK_JOINER + body


def part_counts(tokenizer: Tokenizer, header: str, body: str) -> dict[str, int]:
    """The three counts every check is derived from (no special tokens): header, body, and the two joined."""
    return {
        "header": count(tokenizer, header),
        "body": count(tokenizer, body),
        "joined": count(tokenizer, joined(header, body)),
    }


def input_from_parts(check: ModelCheck, parts: dict[str, int]) -> int:
    """Tokens of the model's real input, special tokens included, from the three part counts."""
    if check.input_form == "single":
        return parts["joined"] + check.specials["single"]
    if check.input_form == "pair":
        return parts["header"] + parts["body"] + check.specials["pair"]
    if check.input_form == "query_pair":
        return QUERY_TOKENS + parts["joined"] + check.specials["pair"]
    raise ValueError(f"{check.key}: unknown input form {check.input_form!r}")


def input_tokens(check: ModelCheck, tokenizer: Tokenizer, header: str, body: str) -> int:
    """Tokens of the model's real input for one header and body, special tokens included."""
    return input_from_parts(check, part_counts(tokenizer, header, body))


def fit_chunk(
    header: str, body: str, checks: list[ModelCheck], tokenizers: dict[str, Tokenizer]
) -> tuple[dict, list[str], dict]:
    """One chunk's real-input token count per model, the reasons it fails (empty when it fits), and the part
    counts per model (for the report: which tokenizer counted the body highest, whether joining added tokens)."""
    tokens, failures, parts = {}, [], {}
    for check in checks:
        parts[check.key] = part_counts(tokenizers[check.key], header, body)
        tokens[check.key] = input_from_parts(check, parts[check.key])
        if tokens[check.key] > check.limit:
            failures.append(f"{check.key} {tokens[check.key]} over its limit {check.limit}")
        if check.binds:
            single = parts[check.key]["joined"] + check.specials["single"]
            if single > JOINED_TOKENS:
                failures.append(f"{check.key} header + body {single} over {JOINED_TOKENS}")
    return tokens, failures, parts


def fit_all(
    chunks: list, checks: list[ModelCheck], tokenizers: dict[str, Tokenizer]
) -> tuple[list[dict], Counter, dict[str, int]]:
    """Token counts for every chunk (in order), the report's tallies, and each model's smallest headroom.

    Headroom is how far the fullest chunk stays under that model's limit (0 would mean exactly at it). The
    tallies count, per binding tokenizer, the chunks whose body it counted highest (ties credit each), and, per
    tokenizer, the chunks where joining header and body added a token (the assumption behind the 448 stop).
    Raises FitError if any chunk fails; every chunk is checked first, so the message names all failures at once.
    """
    per_chunk, tally, failed = [], Counter(), []
    headroom = {check.key: check.limit for check in checks}
    binding = [c.key for c in checks if c.binds]
    for chunk in chunks:
        tokens, failures, parts = fit_chunk(chunk.header, chunk.body, checks, tokenizers)
        per_chunk.append(tokens)
        if failures:
            failed.append(f"{chunk.id} ({chunk.pmcid} #{chunk.order}): {'; '.join(failures)}")
        top = max(parts[key]["body"] for key in binding)
        for key in binding:
            tally[f"highest body count: {key}"] += parts[key]["body"] == top
        for key, part in parts.items():
            tally[f"join adds tokens: {key}"] += part["joined"] != part["header"] + part["body"]
        for check in checks:
            headroom[check.key] = min(headroom[check.key], check.limit - tokens[check.key])
    if failed:
        raise FitError(f"{len(failed)} chunk(s) do not fit: " + " | ".join(failed[:10]))
    return per_chunk, tally, headroom
