"""Download, and later find offline, the small tokenizer and settings files of the five candidate models.

Only the files needed to COUNT tokens and READ limits are fetched: no model weights (those are gigabytes and
only the later embedding stage needs them). Each repository is pinned to the exact commit recorded in
`models.CANDIDATES`, so a later change on the Hub can never silently change a token count.

Run once (network):   uv run python -m navigator.chunks.fetch
Everything after that reads the local copy only (`snapshot_path`, which never touches the network).

What a "snapshot" is: the Hugging Face library stores each repository commit as a folder of files under the
cache (here the git-ignored `.hf_cache/`); `snapshot_path` returns that folder for the pinned commit.
"""

# os: switch Hub telemetry off before the library is imported
import os

# pathlib.Path: the snapshot folder returned to callers
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# huggingface_hub.snapshot_download: fetch (or, with local_files_only, locate) one repository commit
from huggingface_hub import snapshot_download  # imported after telemetry is switched off

from navigator.chunks import HF_CACHE_DIR
from navigator.chunks.models import CANDIDATES, ModelSpec

# The only files fetched. `tokenizer.json` is the complete tokenizer (vocabulary plus splitting rules) that the
# fast `tokenizers` library reads directly, so no `vocab.txt` or `sentencepiece.bpe.model` is needed.
FILES = (
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "sentence_bert_config.json",
)


def _require_pin(spec: ModelSpec) -> str:
    """The pinned commit, or an error: an unpinned download would follow whatever the Hub holds today."""
    if not spec.revision:
        raise ValueError(f"{spec.repo_id}: no pinned revision in models.CANDIDATES")
    return spec.revision


def download(spec: ModelSpec) -> Path:
    """Fetch the listed files of `spec` at its pinned commit into the cache; return the snapshot folder."""
    return Path(
        snapshot_download(spec.repo_id, revision=_require_pin(spec), allow_patterns=list(FILES), cache_dir=HF_CACHE_DIR)
    )


def snapshot_path(spec: ModelSpec) -> Path:
    """Find the already-downloaded snapshot of `spec` WITHOUT any network call (fails if it was never fetched)."""
    return Path(
        snapshot_download(
            spec.repo_id,
            revision=_require_pin(spec),
            allow_patterns=list(FILES),
            cache_dir=HF_CACHE_DIR,
            local_files_only=True,
        )
    )


def main() -> None:
    """Download every candidate's files and print what landed, with sizes."""
    for spec in CANDIDATES:
        folder = download(spec)
        files = sorted(p for p in folder.iterdir() if p.is_file())
        total = sum(p.stat().st_size for p in files) / 1e6
        print(f"{spec.key:15s} {spec.revision[:10]}  {len(files)} files  {total:6.2f} MB  {[p.name for p in files]}")


if __name__ == "__main__":
    main()
