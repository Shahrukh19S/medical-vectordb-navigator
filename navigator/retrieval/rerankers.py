"""The two rerankers: re-scoring a shortlist by reading each passage TOGETHER with the question.

The searches before this compare question and passage separately (each becomes its own numbers), which is fast
enough for every chunk but rewards shared vocabulary. A cross-encoder reads the pair at once and scores how well
this passage answers this question: a better judgement, far too slow for the whole corpus, so it runs only on
the merged shortlist.

Two contestants, both pinned to an exact commit and both run in plain transformers on the GPU in fp32 (fp16 was
measured slower on this card):
- MedCPT cross-encoder (biomedical, public domain): trained on PubMed search logs.
- MiniLM L6 v2 (general, Apache-2.0): trained on MS MARCO web questions; the earlier project's reranker.

Input policy, the same for both: the pair is [question, passage], the passage being exactly the text the index
holds; when a pair is longer than the model's 512-token limit only the PASSAGE is cut (truncation "only_second"),
never the question, and every cut is counted, because a model that sees less of a passage is at a disadvantage
that the comparison must disclose.

Run `python -m navigator.retrieval.rerankers` once to download the weights (network) and verify them.
"""

from __future__ import annotations

# hashlib: verify the weight files against their pins
import hashlib

# dataclass: one pinned weight file
from dataclasses import dataclass

# Path: snapshot folders in the project's Hugging Face cache
from pathlib import Path

from navigator.chunks import HF_CACHE_DIR
from navigator.chunks.models import CANDIDATES

MAX_LENGTH = 512  # both cards' usage code passes max_length=512
BATCH_SIZE = 16


@dataclass(frozen=True)
class Pin:
    """One reranker's weight file: name, size and SHA-256, read from the Hub's file listing at the revision."""

    file: str
    size: int
    sha256: str


PINNED = {
    "medcpt-cross": Pin(
        "pytorch_model.bin", 437_998_062, "61d5ccd48869e03500544525fc231641d7daa9ba267b202c82724750038dc1e0"
    ),
    "minilm-cross": Pin(
        "model.safetensors", 90_870_598, "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae"
    ),
}
DOWNLOAD_FILES = ("config.json", "README.md")  # the tokenizer files came earlier, with the chunk-sizing step

SPECS = {spec.key: spec for spec in CANDIDATES if spec.key in PINNED}


class RerankerError(Exception):
    """A weight file is missing or differs from its pin, or a question alone exceeds the model's limit."""


def snapshot_folder(key: str) -> Path:
    """The local folder of the pinned revision (no network)."""
    spec = SPECS[key]
    return HF_CACHE_DIR / f"models--{spec.repo_id.replace('/', '--')}" / "snapshots" / spec.revision


def verify(key: str) -> Pin:
    """Check the weight file's size and SHA-256 against its pin; return the pin."""
    pin = PINNED[key]
    path = snapshot_folder(key) / pin.file
    if not path.exists():
        raise RerankerError(f"{key}: {pin.file} is missing; run `python -m navigator.retrieval.rerankers`")
    if path.stat().st_size != pin.size:
        raise RerankerError(f"{key}: {pin.file} is {path.stat().st_size} bytes, pinned {pin.size}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != pin.sha256:
        raise RerankerError(f"{key}: {pin.file} differs from its pinned SHA-256")
    return pin


def download() -> None:
    """Fetch each reranker's weights, config and card at the pinned revision, then verify (network once)."""
    from huggingface_hub import snapshot_download

    for key, pin in PINNED.items():
        spec = SPECS[key]
        snapshot_download(
            spec.repo_id, revision=spec.revision, allow_patterns=[pin.file, *DOWNLOAD_FILES], cache_dir=HF_CACHE_DIR
        )
        verify(key)
        print(f"{key}: {pin.file} {pin.size / 2**20:.1f} MiB sha256 {pin.sha256[:12]} OK")


class Reranker:
    """One cross-encoder on the GPU (or CPU when no GPU), fp32, loaded from the pinned local files only."""

    def __init__(self, key: str, device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from navigator.embeddings.encoders import default_device

        verify(key)
        self.key = key
        self.device = device or default_device()
        folder = snapshot_folder(key)
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True)
        self.model.to(self.device, dtype=torch.float32).eval()
        self._torch = torch

    def pair_lengths(self, question: str, passages: list[str]) -> list[int]:
        """Each pair's full token count, special tokens included, with truncation switched off for the count.

        The tokenizer files themselves may carry a truncation setting, which would cap a count silently; passing
        truncation=False here is what makes the count honest.
        """
        encoded = self.tokenizer([question] * len(passages), passages, truncation=False, padding=False)
        return [len(ids) for ids in encoded["input_ids"]]

    def score(self, question: str, passages: list[str]) -> tuple[list[float], int]:
        """Relevance scores (higher = better), in the passages' order, and how many pairs had their passage cut."""
        if not passages:
            return [], 0
        question_alone = len(self.tokenizer(question, truncation=False)["input_ids"])
        if question_alone >= MAX_LENGTH - 2:
            raise RerankerError(f"{self.key}: the question alone is {question_alone} tokens, no room for a passage")
        cut = sum(n > MAX_LENGTH for n in self.pair_lengths(question, passages))
        scores: list[float] = []
        with self._torch.no_grad():
            for start in range(0, len(passages), BATCH_SIZE):
                encoded = self.encode_pairs(question, passages[start : start + BATCH_SIZE]).to(self.device)
                logits = self.model(**encoded).logits.squeeze(dim=1)
                scores.extend(float(x) for x in logits.float().cpu())
        return scores, cut

    def encode_pairs(self, question: str, passages: list[str]):
        """The model's input for [question, passage] pairs: only the passage is ever cut to fit MAX_LENGTH."""
        return self.tokenizer(
            [question] * len(passages),
            passages,
            truncation="only_second",  # cut the passage, never the question
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt",
        )

    def rerank(self, question: str, chunk_ids: list[str], passages: list[str]) -> tuple[list[str], int]:
        """Every chunk id re-ordered by this model, higher first, equal scores by chunk id; and the cut count.

        The whole order comes back (not only the passages handed on), so a score can read ranks below the
        answer depth: the reciprocal rank to depth 10 and the deeper hit counts need them.
        """
        scores, cut = self.score(question, passages)
        order = sorted(zip(chunk_ids, scores, strict=True), key=lambda pair: (-pair[1], pair[0]))
        return [chunk_id for chunk_id, _ in order], cut

    def warm(self) -> None:
        """Run one throwaway pair so no measured timing includes the first call's set-up cost."""
        self.score("warm up", ["a passage to score against"])

    def close(self) -> None:
        """Release the model and the GPU memory it held (the 4 GB card holds one large model at a time)."""
        del self.model
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


if __name__ == "__main__":
    download()
