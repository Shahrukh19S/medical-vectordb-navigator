"""The timing sample's rules, proved without a GPU: seeded sample, longest-first order, warm-up dropped, the
projection's arithmetic by hand, and a record that never names the card."""

# hashlib: the vector file's hash, recomputed by hand
import hashlib

# json: serialise the machine facts and records as the writers do
import json

# random: shuffle stand-in chunks so file order is not length order
import random

# numpy: stand-in vectors
import numpy as np

# pytest: raises for refusals, skipif for the real-card test, monkeypatch and tmp_path for the fake run
import pytest

# torch: is a GPU visible (the card-name test needs one); the fake encoder's dtype
import torch

from navigator.embeddings import CONTESTANTS
from navigator.embeddings.build import (
    BATCH_SIZE,
    CHUNK_ENCODERS,
    RunError,
    batches,
    check_vectors,
    device_facts,
    embed_in_file_order,
    framing_words,
    ids_sha256,
    longest_first,
    spot_check,
    summarise,
    time_batches,
    timing_sample,
    write_vectors,
)
from navigator.embeddings.weights import PINNED


def _chunks(n: int) -> list[dict]:
    """Stand-in chunks: id c000.., token counts 1..n for every encoder."""
    return [{"id": f"c{i:03d}", "tokens": dict.fromkeys(CHUNK_ENCODERS, i + 1)} for i in range(n)]


def test_chunk_encoders_are_each_contestants_chunk_side():
    assert CHUNK_ENCODERS == ("medcpt-article", "bge-small", "bge-m3")
    assert CHUNK_ENCODERS == tuple(pair[0] for pair in CONTESTANTS.values())


def test_sample_is_seeded_fixed_size_and_without_repeats():
    chunks = _chunks(300)
    first, again = timing_sample(chunks, 50), timing_sample(chunks, 50)
    assert [c["id"] for c in first] == [c["id"] for c in again]
    assert len({c["id"] for c in first}) == 50
    assert [c["id"] for c in timing_sample(chunks, 50, seed=1)] != [c["id"] for c in first]


def test_longest_first_breaks_ties_by_id():
    chunks = [
        {"id": "b", "tokens": {"bge-m3": 5}},
        {"id": "a", "tokens": {"bge-m3": 5}},
        {"id": "c", "tokens": {"bge-m3": 9}},
    ]
    assert [c["id"] for c in longest_first(chunks, "bge-m3")] == ["c", "a", "b"]


def test_batches_cover_every_item_in_order():
    groups = batches(list(range(35)), 16)
    assert [len(g) for g in groups] == [16, 16, 3]
    assert [x for g in groups for x in g] == list(range(35))
    assert BATCH_SIZE == 16


def test_time_batches_synchronises_around_each_batch():
    events, ticks = [], iter([0.0, 1.5, 2.0, 2.5])

    def run(group):
        events.append("run")

    seconds = time_batches(run, [[1], [2]], clock=lambda: next(ticks), sync=lambda: events.append("sync"))
    assert seconds == [1.5, 0.5]
    assert events == ["sync", "run", "sync", "sync", "run", "sync"]


def test_summary_drops_warm_up_and_projects_by_tokens():
    # Hand-computed: 3 batches; the warm-up (10 s) is dropped. Timed: batch 2 = 2 chunks of 4 + 6 tokens in
    # 2 s, batch 3 = 1 chunk of 10 tokens in 3 s. 20 tokens in 5 s = 4 tokens/s; 3 chunks / 5 s = 0.6 chunks/s.
    # Corpus: 4 chunks of 30 + 30 + 60 + 120 = 240 tokens -> 240 / 4 = 60 s = 1.0 minute.
    key = "bge-m3"
    groups = [
        [{"tokens": {key: 99}}],
        [{"tokens": {key: 4}}, {"tokens": {key: 6}}],
        [{"tokens": {key: 10}}],
    ]
    corpus = [{"tokens": {key: n}} for n in (30, 30, 60, 120)]
    s = summarise([10.0, 2.0, 3.0], groups, key, corpus)
    assert s["warm_up_batches_dropped"] == 1 and s["batches_timed"] == 2
    assert s["chunks_timed"] == 3 and s["tokens_timed"] == 20 and s["seconds_timed"] == 5.0
    assert s["tokens_per_second"] == 4.0 and s["chunks_per_second"] == 0.6
    assert s["median_batch_seconds"] == 2.5
    assert s["corpus_tokens"] == 240 and s["projected_full_run_minutes"] == 1.0
    assert s["projection_status"].startswith("INFERRED")


def test_summary_refuses_a_run_with_only_the_warm_up():
    with pytest.raises(ValueError, match="warm-up"):
        summarise([1.0], [[{"tokens": {"bge-m3": 1}}]], "bge-m3", [])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU: the card name cannot be read")
def test_machine_facts_never_name_the_card():
    facts = device_facts()
    text = json.dumps(facts)
    assert torch.cuda.get_device_name(0) not in text
    assert "name" not in facts
    assert {"compute_capability", "gpu_memory_gib", "torch", "cuda_runtime"} <= set(facts)


# ---- the full run (a fake encoder: no GPU, no weights) ----


def _vector(chunk: dict) -> np.ndarray:
    """A stand-in vector that encodes which chunk it came from: [token count, id number, 1], then length 1."""
    raw = np.array([chunk["tokens"]["bge-m3"], int(chunk["id"][1:]), 1.0], dtype=np.float32)
    return raw / np.linalg.norm(raw)


def test_rows_come_back_in_chunk_file_order():
    chunks = _chunks(40)
    random.Random(3).shuffle(chunks)  # file order is not length order
    rows = embed_in_file_order(chunks, "bge-m3", lambda group: np.stack([_vector(c) for c in group]))
    assert np.allclose(rows, np.stack([_vector(c) for c in chunks]))


def test_vector_checks_refuse_bad_output():
    good = np.stack([_vector(c) for c in _chunks(4)])
    assert check_vectors(good, 4, normalised=True)["norm_max"] == 1.0
    with pytest.raises(RunError, match="rows"):
        check_vectors(good, 5, normalised=True)
    bad = good.copy()
    bad[1, 0] = np.nan
    with pytest.raises(RunError, match="NaN"):
        check_vectors(bad, 4, normalised=True)
    with pytest.raises(RunError, match="length"):
        check_vectors(good * 2, 4, normalised=True)
    assert check_vectors(good * 2, 4, normalised=False)["norm_min"] == 2.0  # raw vectors may have any length


def test_framing_check_flags_process_words_but_not_model_names():
    assert framing_words('{"note": "Creator approved at M3"}') == ["Creator", "M3"]
    assert framing_words('{"key": "bge-m3", "repo": "BAAI/bge-m3"}') == []


def test_ids_hash_depends_on_row_order():
    chunks = _chunks(3)
    assert ids_sha256(chunks) != ids_sha256(list(reversed(chunks)))


def test_vector_file_is_written_whole_and_hashed(tmp_path):
    vectors = np.stack([_vector(c) for c in _chunks(5)])
    path = tmp_path / "x.npy"
    digest = write_vectors(vectors, path)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert np.array_equal(np.load(path), vectors)
    assert [p.name for p in tmp_path.iterdir()] == ["x.npy"]  # no temporary file left behind


def test_spot_check_catches_a_saved_row_that_is_not_its_chunk():
    chunks = _chunks(20)
    vectors = np.stack([_vector(c) for c in chunks])

    def encode(group):
        return np.stack([_vector(c) for c in group])

    assert spot_check(chunks, vectors, encode) > 0.9999
    with pytest.raises(RunError, match="alone"):
        spot_check(chunks, vectors[::-1].copy(), encode)


class _FakeEncoder:
    """Stands in for Encoder: same interface, nothing loaded. Its inputs are chunk ids (the test's
    passage_input returns the id), and each id's vector comes from _vector."""

    dtype = torch.float32

    def __init__(self) -> None:
        self.by_id: dict[str, dict] = {}
        self.closed = False

    def encode(self, inputs, batch_size=16):
        return np.stack([_vector(self.by_id[chunk_id]) for chunk_id in inputs])

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    """full_run wired to the fake encoder and to temporary folders (nothing real is read or written)."""
    from navigator.embeddings import build

    fake = _FakeEncoder()
    monkeypatch.setattr(build, "EMBEDDINGS_DIR", tmp_path / "embeddings")
    monkeypatch.setattr(build, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(build, "snapshot_folder", lambda key: tmp_path)
    monkeypatch.setattr(build, "verify", lambda folder, key: PINNED[key])
    monkeypatch.setattr(build, "Encoder", lambda key: fake)

    def passage(key, chunk):
        fake.by_id[chunk["id"]] = chunk
        return chunk["id"]

    monkeypatch.setattr(build, "passage_input", passage)
    return build, tmp_path, fake


def test_full_run_writes_vectors_and_one_record(fake_run):
    build, tmp_path, fake = fake_run
    chunks = _chunks(33)
    record = build.full_run("bge-m3", chunks)
    saved = np.load(tmp_path / "embeddings" / "bge-m3.npy")
    assert np.allclose(saved, np.stack([_vector(c) for c in chunks]))
    assert record["vectors"]["shape"] == [33, 3] and record["chunks"]["count"] == 33
    assert record["vectors"]["file"] == "data/embeddings/bge-m3.npy"
    assert record["chunks"]["ids_sha256_in_row_order"] == ids_sha256(chunks)
    written = json.loads((tmp_path / "results" / "embedding_run_bge-m3.json").read_text(encoding="utf-8"))
    assert written == record and fake.closed
    assert framing_words(json.dumps(written)) == []
    with pytest.raises(RunError, match="done once"):
        build.full_run("bge-m3", chunks)  # a second run refuses before any work


def test_a_record_that_fails_its_check_leaves_no_vectors(fake_run, monkeypatch):
    build, tmp_path, _ = fake_run
    monkeypatch.setattr(build, "SPOT_SIZE", 2)
    monkeypatch.setattr(build, "framing_words", lambda text: ["Creator"])  # as if a framing word slipped in
    with pytest.raises(RunError, match="framing"):
        build.full_run("bge-m3", _chunks(10))
    assert not (tmp_path / "embeddings" / "bge-m3.npy").exists()
    assert not (tmp_path / "results" / "embedding_run_bge-m3.json").exists()
