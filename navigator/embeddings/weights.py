"""Download, check and later find offline the weight files of the four encoders the comparison uses.

The chunk stage fetched only tokenizer and settings files (`navigator.chunks.fetch`). This module adds what an
encoder needs to RUN: its one weight file, plus the small files that say how its output becomes a vector
(`modules.json`, `1_Pooling/config.json`), its model card and its licence. Every repository stays pinned to the
commit in `navigator.chunks.models`, and every weight file is checked against the size and SHA-256 written
below, so a file that changed or arrived damaged is refused before any vector is made from it.

Run once (network, about 3.3 GB):   uv run python -m navigator.embeddings.weights
Everything after that reads the local copy only (`snapshot_folder`, which never touches the network).

Which weight file: one per model, `model.safetensors` where the pinned commit has it, else `pytorch_model.bin`
(BGE-M3's pinned commit has no safetensors). Safetensors is a plain tensor format that cannot run code when
loaded; a `.bin` file is a Python pickle, which torch 2.6 and later load in a weights-only mode that refuses
code, and the transformers library refuses older torch for that reason.
"""

# hashlib: the SHA-256 of each weight file, compared with the pinned value
import hashlib

# os: switch Hub telemetry off before the library is imported
import os

# dataclasses: one small immutable record per pinned weight file
from dataclasses import dataclass

# pathlib.Path: the snapshot folder and the files in it
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# huggingface_hub.snapshot_download: fetch the listed files of one pinned repository commit
from huggingface_hub import snapshot_download  # imported after telemetry is switched off

from navigator.chunks import HF_CACHE_DIR
from navigator.chunks.fetch import FILES as TOKENIZER_FILES
from navigator.chunks.fetch import require_pin
from navigator.chunks.models import CANDIDATES, QUERY_SIDE, ModelSpec

# The small files an encoder reads besides the tokenizer files (absent ones are simply not fetched).
ENCODER_FILES = ("modules.json", "1_Pooling/config.json", "README.md", "LICENSE")


@dataclass(frozen=True)
class WeightFile:
    """The one weight file of a model at its pinned commit: name, exact size in bytes, SHA-256 (hex)."""

    name: str
    size: int
    sha256: str


# Read from the Hub's own file records for each pinned commit (`trees/<revision>.json`, 2026-11-13)
# and re-checked against the downloaded bytes the same day. Keyed by the model key in `navigator.chunks.models`.
PINNED: dict[str, WeightFile] = {
    "medcpt-article": WeightFile(
        "model.safetensors", 437_951_328, "a5d5ffe4d8666c1d0aa15f371b94fc3492ca8f927e5621abd4b3ee9fc845b0f3"
    ),
    "medcpt-query": WeightFile(
        "model.safetensors", 437_951_328, "19d78c0d5eaee2f81e6c47c5425bbadcc0c6af016cbb5da4a000d64e59d6e342"
    ),
    "bge-small": WeightFile(
        "model.safetensors", 133_466_304, "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"
    ),
    "bge-m3": WeightFile(
        "pytorch_model.bin", 2_271_145_830, "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"
    ),
}


class WeightError(Exception):
    """A weight file is missing, or its size or SHA-256 differs from the pinned value."""


def encoder_specs() -> dict[str, ModelSpec]:
    """The four encoders by key: the three embedding candidates plus MedCPT's query encoder (no rerankers)."""
    specs = [spec for spec in CANDIDATES if spec.role == "embedding"] + list(QUERY_SIDE)
    return {spec.key: spec for spec in specs}


def files_for(key: str) -> list[str]:
    """Every file fetched for one encoder: tokenizer and settings files, encoder files, its weight file."""
    return [*TOKENIZER_FILES, *ENCODER_FILES, PINNED[key].name]


def download(key: str) -> Path:
    """Fetch one encoder's files at its pinned commit into the project cache; return the snapshot folder."""
    spec = encoder_specs()[key]
    return Path(
        snapshot_download(
            spec.repo_id, revision=require_pin(spec), allow_patterns=files_for(key), cache_dir=HF_CACHE_DIR
        )
    )


def snapshot_folder(key: str) -> Path:
    """Find one encoder's downloaded snapshot WITHOUT any network call (fails if it was never fetched).

    The allow-list must be the same one `download` used: asked offline for a whole repository, the library
    reports the snapshot incomplete, because files it was never asked to fetch are missing.
    """
    spec = encoder_specs()[key]
    return Path(
        snapshot_download(
            spec.repo_id,
            revision=require_pin(spec),
            allow_patterns=files_for(key),
            cache_dir=HF_CACHE_DIR,
            local_files_only=True,
        )
    )


def sha256_of(path: Path, block: int = 1 << 20) -> str:
    """SHA-256 of a file, read in 1 MiB blocks so a 2 GB file never sits in memory whole."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def verify(folder: Path, key: str) -> WeightFile:
    """Check the weight file in `folder` against the pinned size and SHA-256; return the pin, or raise WeightError.

    Size is checked first: it is instant and catches a cut-off download without hashing gigabytes.
    """
    pin = PINNED[key]
    path = folder / pin.name
    if not path.is_file():
        raise WeightError(f"{key}: {pin.name} is missing from {folder.name}")
    size = path.stat().st_size
    if size != pin.size:
        raise WeightError(f"{key}: {pin.name} is {size:,} bytes, pinned {pin.size:,}")
    digest = sha256_of(path)
    if digest != pin.sha256:
        raise WeightError(f"{key}: {pin.name} SHA-256 {digest[:12]}... differs from the pinned {pin.sha256[:12]}...")
    return pin


def main() -> None:
    """Download every encoder's files, verify each weight file, and print what landed."""
    for key in encoder_specs():
        pin = verify(download(key), key)
        print(f"{key:15s} {pin.name:18s} {pin.size / 2**20:9.1f} MiB  sha256 {pin.sha256[:12]}...  OK")


if __name__ == "__main__":
    main()
