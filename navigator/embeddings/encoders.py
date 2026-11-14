"""One wrapper per encoder: text in, one vector per text out, made exactly the way that model's own card makes it.

An embedding model is a transformer network plus a RULE for turning its output (one vector per token) into
one vector per text. Get the rule wrong and the model still runs and still returns numbers, just worse ones,
and nothing errors. So every part of the rule is taken from the model's own card and settings files, and the
tests check the result against the numbers the cards print.

The rule for each encoder (each card is followed as written):
- What text goes in. MedCPT's article encoder reads a chunk as TWO texts, header then body
  (`[CLS] header [SEP] body [SEP]`), the way its card feeds a title and an abstract; the BGE models read the
  one joined text (`fit.joined`: header, blank line, body). Questions go in as written, except bge-small,
  whose card puts a search instruction in front of each question (never in front of a passage). BGE-M3's
  card says it needs no instruction.
- Which vector comes out (pooling). All four take the vector of the first token, [CLS], which the model is
  trained to fill with a summary of the whole text. The BGE settings say so in `1_Pooling/config.json`
  (checked at load, never assumed); MedCPT's cards say so in their code (`last_hidden_state[:, 0, :]`).
- Whether it is rescaled to length 1 (L2 normalisation). The BGE models do it (a `Normalize` step in their
  `modules.json`); MedCPT does not: its cards print the raw vector, and it was trained for raw dot-product
  search. Search is a dot product for every model, which for a length-1 vector is the cosine.

Nothing is ever cut: truncation is OFF and each text's length is checked against the model's limit (read
by `navigator.chunks.models.read_limit`), so a text that does not fit raises an error instead of losing its
end silently. The frozen chunks were built to fit every model, so this never fires on them.

Precision: fp32 (32-bit floats) everywhere, chosen by measurement. The usual advice is fp16 on a GPU, half the memory
and faster, but that speed comes from tensor cores, which this card lacks: MEASURED here, a plain fp16 matrix
multiply ran at 0.28 TFLOPS against 0.86 for fp32, and BGE-M3 embedded 100 chunks in 105.8 s in fp16 against
36.3 s in fp32. Memory is not the constraint (BGE-M3 peaks at 2.3 GiB of 4 in fp32). fp16 stays available as
an option (`dtype=torch.float16`) for a GPU where it pays; on this one it agreed with fp32 at cosine 0.999 or
better on 100 chunks per model (checked once, 2026-11-13).
"""

# json: the BGE settings files are JSON
import json

# dataclasses: the per-encoder rule as a small immutable record
from dataclasses import dataclass

# pathlib.Path: the snapshot folder of one encoder
from pathlib import Path

# numpy: vectors leave this module as float32 arrays (what the runs save and search)
import numpy as np

# torch: runs the network on the GPU (or the CPU), with gradients off
import torch

# transformers: AutoTokenizer and AutoModel build the tokenizer and network from the snapshot folder's files
from transformers import AutoModel, AutoTokenizer

from navigator.chunks.fit import joined
from navigator.chunks.models import read_limit
from navigator.embeddings.weights import encoder_specs, snapshot_folder

# bge-small's card ("query instruction for retrieval", model list table): put in front of each question only.
BGE_SMALL_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True)
class Rule:
    """How one encoder turns its network output into a text vector, and where each part of the rule comes from."""

    pair_input: bool  # chunks go in as (header, body), not as one joined text
    normalise: bool  # rescale each vector to length 1
    query_instruction: str  # put in front of each question ("" = none)
    source: str


RULES: dict[str, Rule] = {
    "medcpt-article": Rule(True, False, "", "card: two texts per article, [CLS] last hidden state, raw"),
    "medcpt-query": Rule(False, False, "", "card: [CLS] last hidden state, raw, max_length=64"),
    "bge-small": Rule(False, True, BGE_SMALL_INSTRUCTION, "1_Pooling cls + modules.json Normalize; card instruction"),
    "bge-m3": Rule(False, True, "", "1_Pooling cls + modules.json Normalize; card: no instruction needed"),
}

# A text input: one string, or a (header, body) pair for an encoder whose rule has pair_input.
TextInput = str | tuple[str, str]


class EncoderError(Exception):
    """An encoder's settings contradict its rule, or a text is longer than the model can read."""


def check_settings(folder: Path, key: str) -> None:
    """Fail unless the settings files that exist agree with RULES (a model that ships no pooling file, MedCPT, is
    covered by its card instead). This is how the rule is READ: a changed repository would stop here."""
    pooling_file = folder / "1_Pooling" / "config.json"
    modules_file = folder / "modules.json"
    if not pooling_file.exists() and not modules_file.exists():
        return
    if not (pooling_file.exists() and modules_file.exists()):
        raise EncoderError(f"{key}: only one of 1_Pooling/config.json and modules.json is present")
    pooling = json.loads(pooling_file.read_text(encoding="utf-8"))
    modes = {name for name, on in pooling.items() if name.startswith("pooling_mode_") and on}
    if modes != {"pooling_mode_cls_token"}:
        raise EncoderError(f"{key}: pooling settings say {sorted(modes)}, the rule says [CLS] only")
    types = [module["type"] for module in json.loads(modules_file.read_text(encoding="utf-8"))]
    has_normalise = any(t.endswith(".Normalize") for t in types)
    if has_normalise != RULES[key].normalise:
        raise EncoderError(f"{key}: modules.json Normalize={has_normalise}, the rule says {RULES[key].normalise}")


def passage_input(key: str, chunk: dict) -> TextInput:
    """What a chunk looks like to this encoder: (header, body) for MedCPT's article encoder, else the joined text."""
    if RULES[key].pair_input:
        return chunk["header"], chunk["body"]
    return joined(chunk["header"], chunk["body"])


def query_input(key: str, question: str) -> str:
    """What a question looks like to this encoder: the card's instruction (if any) in front of the question."""
    return RULES[key].query_instruction + question


def load_tokenizer(key: str):
    """The encoder's own tokenizer, from its pinned snapshot (offline)."""
    return AutoTokenizer.from_pretrained(snapshot_folder(key))


def tokenize(tokenizer, inputs: list[TextInput], limit: int) -> dict:
    """Tokenize a batch WITHOUT truncation, padded to its longest text; raise if any text exceeds `limit`.

    Pairs and single texts cannot be mixed in one batch (the tokenizer takes two lists for pairs).
    """
    if all(isinstance(item, tuple) for item in inputs):
        firsts, seconds = zip(*inputs, strict=True)
        encoded = tokenizer(list(firsts), list(seconds), padding=True, truncation=False, return_tensors="pt")
    elif not any(isinstance(item, tuple) for item in inputs):
        encoded = tokenizer(list(inputs), padding=True, truncation=False, return_tensors="pt")
    else:
        raise EncoderError("a batch mixes pairs and single texts")
    lengths = encoded["attention_mask"].sum(dim=1)
    if int(lengths.max()) > limit:
        raise EncoderError(f"a text is {int(lengths.max())} tokens, over the limit of {limit}: nothing is cut")
    return encoded


def token_counts(tokenizer, inputs: list[TextInput]) -> list[int]:
    """Each text's token count WITH the model's special tokens, exactly as `tokenize` would feed it.

    One batched call (the fast tokenizer splits a list in parallel), never padded, so each count is that text's
    own length.
    """
    if not inputs:
        return []
    if all(isinstance(item, tuple) for item in inputs):
        firsts, seconds = zip(*inputs, strict=True)
        ids = tokenizer(list(firsts), list(seconds), truncation=False)["input_ids"]
    elif not any(isinstance(item, tuple) for item in inputs):
        ids = tokenizer(list(inputs), truncation=False)["input_ids"]
    else:
        raise EncoderError("a batch mixes pairs and single texts")
    return [len(one) for one in ids]


def default_device() -> str:
    """The GPU when torch can see one, else the CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


class Encoder:
    """One loaded encoder: `encode(inputs)` returns one float32 vector per text, made by the encoder's rule.

    Args:
        key: an encoder key (`medcpt-article`, `medcpt-query`, `bge-small`, `bge-m3`).
        device: "cuda" or "cpu"; default the GPU when available.
        dtype: torch.float32 (default: faster than fp16 on this card, measured) or torch.float16.
    """

    def __init__(self, key: str, device: str | None = None, dtype: torch.dtype = torch.float32) -> None:
        self.key = key
        self.rule = RULES[key]
        self.device = device or default_device()
        self.dtype = dtype
        folder = snapshot_folder(key)
        check_settings(folder, key)
        self.limit = read_limit(folder, encoder_specs()[key]).limit
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        # eval(): inference mode for layers that behave differently in training (dropout off)
        self.model = AutoModel.from_pretrained(folder, dtype=self.dtype).to(self.device).eval()

    @torch.inference_mode()
    def encode(self, inputs: list[TextInput], batch_size: int = 16) -> np.ndarray:
        """Vectors for `inputs`, in order, shape (len(inputs), dimension), float32."""
        out = []
        for start in range(0, len(inputs), batch_size):
            batch = tokenize(self.tokenizer, inputs[start : start + batch_size], self.limit).to(self.device)
            vectors = self.model(**batch).last_hidden_state[:, 0, :].float()  # [CLS], in fp32 from here
            if self.rule.normalise:
                vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)
            out.append(vectors.cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.model.config.hidden_size), dtype=np.float32)

    def close(self) -> None:
        """Free the network's GPU memory (4 GB holds one large model at a time)."""
        del self.model
        if self.device == "cuda":
            torch.cuda.empty_cache()
