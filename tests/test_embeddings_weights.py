"""Weight files: the pins cover exactly the four encoders, and a missing, cut-off or altered file is refused.

The refusal tests use small stand-in files, so they run anywhere. The last test checks the REAL downloaded
weights (about 3.3 GB hashed, a few seconds) and is skipped, and counted as skipped, when they are absent.
"""

# pytest: raises for the refusals, skipif for the real-file check, tmp_path for stand-in files
import pytest

from navigator.chunks.fetch import FILES as TOKENIZER_FILES
from navigator.embeddings import CONTESTANTS
from navigator.embeddings.weights import (
    ENCODER_FILES,
    PINNED,
    WeightError,
    WeightFile,
    encoder_specs,
    files_for,
    sha256_of,
    snapshot_folder,
    verify,
)


def _have_weights() -> bool:
    """True when every encoder's snapshot is downloaded (offline lookup only)."""
    try:
        return all((snapshot_folder(key) / PINNED[key].name).is_file() for key in PINNED)
    except OSError:  # the Hub library's not-downloaded errors are FileNotFoundError subclasses
        return False


def test_pins_cover_exactly_the_four_encoders_and_every_contestant():
    # Rerankers come with the reranking stage: pinning their weights here would download files nobody uses yet.
    assert set(PINNED) == set(encoder_specs()) == {"medcpt-article", "medcpt-query", "bge-small", "bge-m3"}
    used = {encoder for pair in CONTESTANTS.values() for encoder in pair}
    assert used == set(PINNED)


def test_every_pin_has_a_revision_and_one_weight_file():
    for key, spec in encoder_specs().items():
        assert spec.revision and len(spec.revision) == 40
        assert PINNED[key].name in ("model.safetensors", "pytorch_model.bin")
        assert len(PINNED[key].sha256) == 64


def test_fetch_list_is_tokenizer_files_plus_encoder_files_plus_the_weight_file():
    files = files_for("bge-m3")
    assert files[: len(TOKENIZER_FILES)] == list(TOKENIZER_FILES)
    assert set(ENCODER_FILES) <= set(files)
    assert files[-1] == "pytorch_model.bin"
    assert files.count("model.safetensors") == 0  # one weight file only, never both formats


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """A tiny fake weight file pinned under the key 'bge-small' for the length of one test."""
    data = b"not really weights"
    (tmp_path / "model.safetensors").write_bytes(data)
    pin = WeightFile("model.safetensors", len(data), sha256_of(tmp_path / "model.safetensors"))
    monkeypatch.setitem(PINNED, "bge-small", pin)
    return tmp_path


def test_verify_accepts_the_pinned_file(stand_in):
    assert verify(stand_in, "bge-small").name == "model.safetensors"


def test_verify_refuses_a_missing_file(stand_in):
    (stand_in / "model.safetensors").unlink()
    with pytest.raises(WeightError, match="missing"):
        verify(stand_in, "bge-small")


def test_verify_refuses_a_cut_off_file(stand_in):
    (stand_in / "model.safetensors").write_bytes(b"not really")
    with pytest.raises(WeightError, match="bytes, pinned"):
        verify(stand_in, "bge-small")


def test_verify_refuses_same_size_altered_bytes(stand_in):
    # Same length, one byte changed: only the hash can catch this.
    (stand_in / "model.safetensors").write_bytes(b"not really weightz")
    with pytest.raises(WeightError, match="SHA-256"):
        verify(stand_in, "bge-small")


@pytest.mark.skipif(not _have_weights(), reason="model weights not downloaded (python -m navigator.embeddings.weights)")
def test_real_downloaded_weights_match_their_pins():
    for key in PINNED:
        assert verify(snapshot_folder(key), key) == PINNED[key]
