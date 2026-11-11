"""The five candidate models, and how each one's real input limit is read from its own settings files.

Why this matters: a transformer model can only read a fixed number of tokens. Text past that limit is cut off
silently by the libraries (no error), so it never reaches the vector and no search can find it. Chunks are frozen
before any model is chosen, so they must fit every candidate, and each limit must be READ, never assumed to be
512: a model can ship a lower working limit than its architecture allows.

Where a limit can be written (a model repository may carry any of these):
- `config.json` `max_position_embeddings`: how many learned position slots the network has. For BERT models this
  is the limit itself. RoBERTa-family models (XLM-RoBERTa, which BGE-M3 is built on) reserve the first slots for
  padding, so the usable length is `max_position_embeddings - (pad_token_id + 1)`: 8,194 slots read 8,192 tokens.
- `tokenizer_config.json` `model_max_length`: the tokenizer's cut-off. Many repositories store a huge
  placeholder (int(1e30)) meaning "not set", so a value that large is ignored.
- `sentence_bert_config.json` `max_seq_length`: the cut-off sentence-transformers applies; often LOWER than the
  architecture's (a 512-slot model can be configured to read 256).
- the model card, when the code the card shows passes a length (`max_length=512`) and no settings file does:
  recorded by hand, with its source, in `CANDIDATES` below.

The effective limit is the SMALLEST of the values found, because whichever cut-off is lowest is the one that cuts.
Every value considered is kept in the result, so the report shows where the limit came from.
"""

# json: the settings files are JSON
import json

# dataclasses: small immutable records for a model and for a read limit
from dataclasses import dataclass, field

# pathlib.Path: the folder of one downloaded model snapshot
from pathlib import Path

# A tokenizer `model_max_length` at or above this is a "not set" placeholder, never a real limit.
PLACEHOLDER_FLOOR = 1_000_000

# The limit every chunk budget was designed against (reranker reads question plus passage inside it).
DESIGN_LIMIT = 512

# Model architectures whose position slots start after the padding index (usable = slots - (pad_token_id + 1)).
ROBERTA_FAMILY = frozenset({"roberta", "xlm-roberta", "camembert"})


@dataclass(frozen=True)
class ModelSpec:
    """One candidate model.

    `input_form` is what the model will really receive, so each chunk is checked on that:
    - "single": one text, `[CLS] text [SEP]` (bi-encoders embedding a chunk);
    - "pair": two parts of one passage, `[CLS] header [SEP] body [SEP]` (MedCPT's article encoder);
    - "query_pair": a question plus the passage, `[CLS] query [SEP] passage [SEP]` (rerankers).
    `revision` is the repository commit the files are downloaded at (pinned 2026-11-06; see `fetch.py`).
    """

    key: str
    repo_id: str
    role: str  # "embedding" or "reranker"
    input_form: str
    revision: str | None = None
    card_limit: int | None = None
    card_source: str | None = None


# The frozen candidate set: three embedding models and two rerankers. A model added later is re-counted against
# the frozen chunks with its own tokenizer, never by re-chunking.
CANDIDATES: tuple[ModelSpec, ...] = (
    ModelSpec(
        "medcpt-article",
        "ncbi/MedCPT-Article-Encoder",
        "embedding",
        "pair",
        revision="d05a736da4bb84ee4057b7f7999485be6ed85465",
        card_limit=512,
        card_source="model card usage code passes max_length=512",
    ),
    ModelSpec(
        "bge-small",
        "BAAI/bge-small-en-v1.5",
        "embedding",
        "single",
        revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    ),
    ModelSpec("bge-m3", "BAAI/bge-m3", "embedding", "single", revision="5617a9f61b028005a4858fdac845db406aefb181"),
    ModelSpec(
        "medcpt-cross",
        "ncbi/MedCPT-Cross-Encoder",
        "reranker",
        "query_pair",
        revision="71caf65d4927987813984f54c284405a13fcca49",
        card_limit=512,
        card_source="model card usage code passes max_length=512",
    ),
    ModelSpec(
        "minilm-cross",
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        "reranker",
        "query_pair",
        revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
    ),
)


# The query side, kept apart from the frozen candidate set: these models read only the QUESTION, never a chunk,
# so they set the question-length limit and play no part in chunk sizing. MedCPT searches with two encoders: the
# article encoder above embeds chunks, this one embeds questions. Its settings files are byte-identical to the
# article encoder's (SHA-256 compared 2026-11-08) and say 512; the model card's usage code encodes queries with
# max_length=64, the lower cut-off, so 64 is the limit (its 2 special tokens included). Pinned 2026-11-08.
QUERY_SIDE: tuple[ModelSpec, ...] = (
    ModelSpec(
        "medcpt-query",
        "ncbi/MedCPT-Query-Encoder",
        "query_encoder",
        "single",
        revision="d83a36cc6b8e3a5c5e9d9d6ba156808c1643dcbc",
        card_limit=64,
        card_source="model card usage code passes max_length=64",
    ),
)


class LimitError(Exception):
    """A model's limit could not be read (no settings file gave a usable value)."""


@dataclass(frozen=True)
class ReadLimit:
    """A model's effective input limit and every value that was considered (name -> value, None = not present)."""

    limit: int
    considered: dict = field(default_factory=dict)

    @property
    def source(self) -> str:
        """Which setting gave the limit (several names when they tie)."""
        return ", ".join(name for name, value in self.considered.items() if value == self.limit)


def _load(path: Path) -> dict | None:
    """Read one JSON settings file, or None when the repository does not ship it."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def position_limit(config: dict) -> int | None:
    """Usable positions from `config.json`: the slot count, minus the padding offset for RoBERTa-family models."""
    slots = config.get("max_position_embeddings")
    if slots is None:
        return None
    if config.get("model_type") in ROBERTA_FAMILY:
        return slots - (config.get("pad_token_id", 1) + 1)
    return slots


def read_limit(snapshot: Path, spec: ModelSpec) -> ReadLimit:
    """Return the effective input limit of the model whose files sit in `snapshot` (the smallest real value).

    Raises LimitError when no source gives a value: a missing limit is never filled with a guess.
    """
    config = _load(snapshot / "config.json") or {}
    tokenizer = _load(snapshot / "tokenizer_config.json") or {}
    sbert = _load(snapshot / "sentence_bert_config.json") or {}

    max_length = tokenizer.get("model_max_length")
    considered = {
        "config.json max_position_embeddings": position_limit(config),
        # a placeholder means "not set"; it is shown in the report as absent, never as a limit
        "tokenizer_config.json model_max_length": max_length if max_length and max_length < PLACEHOLDER_FLOOR else None,
        "sentence_bert_config.json max_seq_length": sbert.get("max_seq_length"),
        f"model card ({spec.card_source})": spec.card_limit,
    }
    values = [v for v in considered.values() if v is not None]
    if not values:
        raise LimitError(f"{spec.repo_id}: no settings file states an input limit")
    return ReadLimit(limit=min(values), considered=considered)


def binds(limit: int) -> bool:
    """A model BINDS the chunk budget when its limit is at most the design limit (512); larger ones are reported."""
    return limit <= DESIGN_LIMIT


def below_design(limit: int) -> bool:
    """A limit under 512 means the 448-token budget no longer fits: a stop for a person to decide."""
    return limit < DESIGN_LIMIT
