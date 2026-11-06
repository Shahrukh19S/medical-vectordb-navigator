"""Count tokens exactly as each candidate model will: its own tokenizer, loaded offline, with every cap removed.

Why "with every cap removed": a `tokenizer.json` can carry its own truncation setting. Both MedCPT tokenizers
ship with truncation at 512, so a plain `encode` of a 900-token text silently returns 512 tokens. A counter
that truncates can never report an overflow, so every check built on it would pass while blind. Truncation and
padding are therefore switched off when a tokenizer is loaded, and a test proves it.

Text counts here are WITHOUT special tokens (`add_special_tokens=False`); the special tokens each model adds
are measured separately (`special_tokens`), because they differ by family and input form: a BERT model adds 2
to one text and 3 to a pair (`[CLS] A [SEP] B [SEP]`), an XLM-RoBERTa model adds 2 and 4 (`<s> A </s></s> B
</s>`). Measuring them from the tokenizer, rather than assuming 2 and 3, keeps the budget exact per model.
"""

# hashlib: a fingerprint of each vocabulary, to tell tokenizers apart
import hashlib

# json: a stable serialisation of the vocabulary for hashing
import json

# collections.abc.Callable: the counting rule is handed to the chunker as a plain function text -> tokens
from collections.abc import Callable

# tokenizers.Tokenizer: the fast Rust tokenizer that reads `tokenizer.json` directly (no model weights needed)
from tokenizers import Tokenizer

from navigator.chunks.models import CANDIDATES, ModelSpec


def prepare(tokenizer: Tokenizer) -> Tokenizer:
    """Switch off any truncation and padding the file carries, so counts are true lengths. Returns it."""
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def load(spec: ModelSpec) -> Tokenizer:
    """The model's own tokenizer from its pinned local snapshot (no network), with caps removed."""
    # imported here, not at the top: only loading real tokenizers needs the Hub library, so the chunking logic
    # (split, header, audit, edges, which use this module's counting helpers) imports without it
    from navigator.chunks.fetch import snapshot_path

    return prepare(Tokenizer.from_file(str(snapshot_path(spec) / "tokenizer.json")))


def load_all(specs: tuple[ModelSpec, ...] = CANDIDATES) -> dict[str, Tokenizer]:
    """Every candidate's tokenizer, keyed by the model key."""
    return {spec.key: load(spec) for spec in specs}


def count(tokenizer: Tokenizer, text: str) -> int:
    """Tokens in `text`, special tokens NOT included."""
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def special_tokens(tokenizer: Tokenizer) -> dict[str, int]:
    """How many special tokens the model adds to one text and to a pair, measured (never assumed)."""

    def added(*parts: str) -> int:
        return len(tokenizer.encode(*parts).ids) - len(tokenizer.encode(*parts, add_special_tokens=False).ids)

    return {"single": added("a"), "pair": added("a", "b")}


def vocab_hash(tokenizer: Tokenizer) -> str:
    """First 16 hex of SHA-256 over the sorted (piece, id) vocabulary: equal hashes mean equal vocabularies.

    Vocabulary SIZE cannot tell tokenizers apart (MedCPT's and bge-small's both hold 30,522 pieces).
    """
    items = sorted(tokenizer.get_vocab(with_added_tokens=True).items())
    return hashlib.sha256(json.dumps(items, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def rule_counter(tokenizers: dict[str, Tokenizer], keys: list[str]) -> Callable[[str], int]:
    """The counting rule as one function: the HIGHEST count among the named tokenizers (no special tokens).

    Why the highest: every chunk is read by every candidate, so it must fit the model that measures it longest.
    Which model that is varies from text to text (the general-English vocabulary usually, a biomedical one now
    and then), so the maximum is taken on each text, never fixed to one tokenizer.
    """
    chosen = [tokenizers[key] for key in keys]

    def measure(text: str) -> int:
        return max(count(tokenizer, text) for tokenizer in chosen)

    return measure


def fit_words(text: str, budget: int, measure: Callable[[str], int]) -> int:
    """End offset of the longest whitespace-bounded prefix of `text` that `measure` counts within `budget`.

    Returns 0 when not even the first word fits. A prefix is cut only where whitespace begins, so a word is
    never broken. The search is a binary search over word ends, which assumes a longer prefix never counts fewer
    tokens (true for tokenizers that split on whitespace first, as all five do). Whatever it returns was itself
    counted within the budget, so even a violated assumption could only give a shorter prefix, never an overflow.
    """
    ends = [i for i in range(1, len(text) + 1) if i == len(text) or (text[i].isspace() and not text[i - 1].isspace())]
    low, high, best = 0, len(ends) - 1, 0
    while low <= high:
        middle = (low + high) // 2
        if measure(text[: ends[middle]]) <= budget:
            best, low = ends[middle], middle + 1
        else:
            high = middle - 1
    return best
