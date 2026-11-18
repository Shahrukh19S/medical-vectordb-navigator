"""Tests for navigator/retrieval/index.py: documents, batching, input checks, the count poll, canary and parity.

Everything runs offline on synthetic data and a fake index that mimics the parts of Pinecone's document
interface the module calls (`documents.upsert`, `documents.search`, `describe_index_stats`).
"""

# hashlib / json: build matching records for the input checks
import hashlib
import json

# re: the held-out guard scans source text
import re

# SimpleNamespace: light stand-ins for SDK response objects
from types import SimpleNamespace

import numpy as np
import pytest

from navigator import retrieval as cfg
from navigator.answer_key.bm25 import passage
from navigator.embeddings.build import ids_sha256
from navigator.retrieval import index

ROOT = index.ROOT


def chunk(i: int, pmcid: str = "PMC1") -> dict:
    return {
        "id": f"{i:032x}",
        "pmcid": pmcid,
        "header": f"Title {i}\nSection",
        "body": f"Body text {i} about GLP-1 and HbA1c.",
        "path": "Results",
        "order": i,
        "start": 0,
        "end": 30,
    }


ARTICLE = {
    "pmcid": "PMC1",
    "pmid": "123",
    "doi": "10.1/x",
    "title": "A title",
    "journal": "A journal",
    "year": "2019",
    "topic": "type-2-diabetes",
    "topics": ["type-2-diabetes"],
    "bucket": "rct",
    "licence_family": "cc-by",
    "licence_version": "4.0",
    "licence_url": "https://creativecommons.org/licenses/by/4.0/",
    "pmc_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/",
}


# --- documents and batches -----------------------------------------------------------------------------------


def test_document_carries_the_indexed_text_vector_and_citation_fields():
    c = chunk(1)
    doc = index.document(c, np.full(cfg.DIMENSION, 0.5, dtype=np.float32), ARTICLE)
    assert doc["_id"] == c["id"]
    assert doc[cfg.TEXT_FIELD] == passage(c)  # the same text the local BM25 reads
    assert len(doc[cfg.DENSE_FIELD]) == cfg.DIMENSION
    assert doc["year"] == 2019 and isinstance(doc["year"], int)  # a number, so a range filter works
    for name in ("pmcid", "pmid", "title", "journal", "licence_url", "pmc_url", "start", "end", "path"):
        assert name in doc
    assert cfg.SPARSE_FIELD not in doc  # the keyword-weights field stays empty


def test_a_missing_value_is_left_out_never_sent_as_null():
    article = {**ARTICLE, "pmid": None, "doi": ""}
    doc = index.document(chunk(1), np.zeros(cfg.DIMENSION, dtype=np.float32), article)
    assert "pmid" not in doc and "doi" not in doc
    assert None not in doc.values()


def test_documents_refuse_a_chunk_whose_article_is_not_in_the_manifest():
    with pytest.raises(index.BuildError, match="missing from the manifest"):
        index.documents([chunk(1, "PMC9")], np.zeros((1, cfg.DIMENSION), dtype=np.float32), {"PMC1": ARTICLE})


def test_batches_respect_both_limits_and_keep_every_document_once():
    docs = [{"_id": str(i), "text": "x" * 100} for i in range(25)]
    one = len(json.dumps(docs[0]).encode())
    packed = list(index.batches(docs, max_docs=10, max_bytes=one * 4))
    assert all(len(b) <= 4 for b in packed)  # the byte limit binds before the count limit here
    assert [d["_id"] for b in packed for d in b] == [d["_id"] for d in docs]
    packed = list(index.batches(docs, max_docs=10, max_bytes=10**9))
    assert [len(b) for b in packed] == [10, 10, 5]


def test_a_document_over_the_request_limit_is_refused():
    with pytest.raises(index.BuildError, match="over the request limit"):
        list(index.batches([{"_id": "a", "text": "x" * 500}], max_bytes=100))


def test_a_real_sized_document_fits_many_to_a_request():
    doc = index.document(chunk(1), np.random.default_rng(0).standard_normal(cfg.DIMENSION).astype(np.float32), ARTICLE)
    size = len(json.dumps(doc).encode())
    assert cfg.MAX_BATCH_BYTES // size >= 50  # a full-precision 1,024-number vector plus text: about 21 KB
    assert cfg.MAX_BATCH_BYTES < 2_000_000 and cfg.MAX_BATCH_DOCUMENTS <= 1_000  # Pinecone's limits


# --- input checks ----------------------------------------------------------------------------------------------


def write_inputs(root, chunks, vectors, *, vector_hash=None, ids_hash=None):
    (root / "data/chunks").mkdir(parents=True)
    (root / "data/embeddings").mkdir(parents=True)
    (root / "results").mkdir()
    (root / index.CHUNKS_FILE).write_text("".join(json.dumps(c) + "\n" for c in chunks), encoding="utf-8")
    np.save(root / "data/embeddings/bge-m3.npy", vectors)
    real_hash = hashlib.sha256((root / "data/embeddings/bge-m3.npy").read_bytes()).hexdigest()
    run = {
        "vectors": {"file": "data/embeddings/bge-m3.npy", "sha256": vector_hash or real_hash},
        "chunks": {"ids_sha256_in_row_order": ids_hash or ids_sha256(chunks), "fingerprint": "f"},
    }
    (root / index.RUN_RECORD).write_text(json.dumps(run), encoding="utf-8")


def test_load_inputs_accepts_matching_files(tmp_path):
    chunks = [chunk(i) for i in range(3)]
    write_inputs(tmp_path, chunks, np.zeros((3, cfg.DIMENSION), dtype=np.float32))
    loaded, vectors, _ = index.load_inputs(tmp_path)
    assert len(loaded) == 3 and vectors.shape == (3, cfg.DIMENSION)


def test_load_inputs_refuses_a_vector_file_its_record_does_not_describe(tmp_path):
    write_inputs(tmp_path, [chunk(0)], np.zeros((1, cfg.DIMENSION), dtype=np.float32), vector_hash="0" * 64)
    with pytest.raises(index.BuildError, match="not the file its run record describes"):
        index.load_inputs(tmp_path)


def test_load_inputs_refuses_chunks_in_another_order(tmp_path):
    chunks = [chunk(i) for i in range(3)]
    write_inputs(tmp_path, chunks, np.zeros((3, cfg.DIMENSION), dtype=np.float32), ids_hash=ids_sha256(chunks[::-1]))
    with pytest.raises(index.BuildError, match="chunk order differs"):
        index.load_inputs(tmp_path)


# --- a fake index ----------------------------------------------------------------------------------------------


class FakeIndex:
    """Stores documents in memory; dense search is exact dot product, like the real index should approximate."""

    def __init__(self, lag_polls: int = 0, extra: int = 0):
        self.store: dict[str, dict] = {}
        self.lag_polls = lag_polls  # how many count polls see the old count (writes land asynchronously)
        self.extra = extra
        self.documents = SimpleNamespace(upsert=self._upsert, search=self._search)

    def _upsert(self, namespace, documents):
        for d in documents:
            self.store[d["_id"]] = d
        return SimpleNamespace(upserted_count=len(documents))

    def _search(self, namespace, top_k, score_by):
        values = np.array(score_by[0]["values"])
        scored = sorted(self.store.values(), key=lambda d: (-float(np.dot(d[cfg.DENSE_FIELD], values)), d["_id"]))
        return SimpleNamespace(matches=[SimpleNamespace(id=d["_id"]) for d in scored[:top_k]])

    def describe_index_stats(self):
        if self.lag_polls > 0:
            self.lag_polls -= 1
            return SimpleNamespace(namespaces={})
        return SimpleNamespace(namespaces={cfg.NAMESPACE: {"vector_count": len(self.store) + self.extra}})


def unit_vectors(n: int) -> np.ndarray:
    v = np.random.default_rng(1).standard_normal((n, cfg.DIMENSION)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_upload_and_count_poll_wait_for_late_writes():
    chunks = [chunk(i) for i in range(5)]
    vectors = unit_vectors(5)
    docs = index.documents(chunks, vectors, {"PMC1": ARTICLE})
    ix = FakeIndex(lag_polls=2)
    counts = index.upload(ix, docs)
    assert counts["sent"] == counts["upserted"] == 5
    assert index.wait_for_count(ix, 5, pause_s=0) >= 0


def test_count_poll_refuses_more_documents_than_expected():
    ix = FakeIndex(extra=1)
    with pytest.raises(index.BuildError, match="more than"):
        index.wait_for_count(ix, 0, pause_s=0)


def test_upload_refuses_a_short_upserted_count():
    ix = FakeIndex()
    ix.documents.upsert = lambda namespace, documents: SimpleNamespace(upserted_count=len(documents) - 1)
    with pytest.raises(index.BuildError, match="upserted"):
        index.upload(ix, [{"_id": "a"}, {"_id": "b"}])


def test_canary_passes_on_a_correct_index_and_catches_shuffled_vectors():
    chunks = [chunk(i) for i in range(6)]
    vectors = unit_vectors(6)
    ix = FakeIndex()
    index.upload(ix, index.documents(chunks, vectors, {"PMC1": ARTICLE}))
    assert all(r["got"] == r["expected"] for r in index.canary(ix, chunks, vectors, rows=(0, 3, 5)))
    # Sabotage: upload the vectors one row out of place, so every id carries another chunk's meaning.
    shuffled = FakeIndex()
    index.upload(shuffled, index.documents(chunks, np.roll(vectors, 1, axis=0), {"PMC1": ARTICLE}))
    with pytest.raises(index.BuildError, match="canary"):
        index.canary(shuffled, chunks, vectors, rows=(0, 3, 5))


# --- parity ----------------------------------------------------------------------------------------------------


def lists_with(hits: int, overlap_ids: int, n: int = 85, depth: int = 30):
    """Synthetic hosted and exact lists: `hits` questions with gold in the hosted top, `overlap_ids` shared ids."""
    hosted, exact, gold = [], [], []
    for q in range(n):
        shared = [f"s{q}-{i}" for i in range(overlap_ids)]
        hosted.append(shared + [f"h{q}-{i}" for i in range(depth - overlap_ids)])
        exact.append(shared + [f"e{q}-{i}" for i in range(depth - overlap_ids)])
        gold.append({hosted[-1][0]} if q < hits else {"missing"})
    return hosted, exact, gold


def test_parity_passes_at_the_rule_boundary():
    hosted, exact, gold = lists_with(hits=82, overlap_ids=29)  # 29 / 30 = 0.967
    result = index.parity(hosted, exact, gold, 30)
    assert result["passed"] and result["hosted_hits"] == 82


def test_parity_stops_one_hit_below_the_rule():
    hosted, exact, gold = lists_with(hits=81, overlap_ids=30)
    assert not index.parity(hosted, exact, gold, 30)["passed"]


def test_parity_stops_when_mean_overlap_falls_below_the_rule():
    hosted, exact, gold = lists_with(hits=85, overlap_ids=28)  # 28 / 30 = 0.933 < 0.95
    result = index.parity(hosted, exact, gold, 30)
    assert not result["passed"] and result["mean_overlap"] < cfg.PARITY_MIN_MEAN_OVERLAP


def test_question_vector_check_refuses_vectors_other_than_the_scored_ones(tmp_path):
    vectors = unit_vectors(3)
    digest = hashlib.sha256(np.ascontiguousarray(vectors).tobytes()).hexdigest()
    (tmp_path / "results").mkdir()
    record = {"question_encoding": {"bge-m3": {"question_vectors_sha256": digest}}}
    (tmp_path / index.SCORES_RECORD).write_text(json.dumps(record), encoding="utf-8")
    assert index.check_question_vectors(vectors, tmp_path) == digest
    with pytest.raises(index.BuildError, match="differ"):
        index.check_question_vectors(vectors * 0.5, tmp_path)


# --- settings held to what was measured and decided ------------------------------------------------------------


def test_parity_rule_and_depth_match_the_embedding_comparison_records():
    seal = json.loads((ROOT / "results/embedding_seal.json").read_text(encoding="utf-8"))
    scores = json.loads((ROOT / index.SCORES_RECORD).read_text(encoding="utf-8"))
    assert seal["body"]["rules"]["k"]["value"] == cfg.DENSE_DEPTH  # the dense depth the comparison judged at
    exact_hits = scores["summaries"]["bge-m3"]["primary_hit_count"]
    assert exact_hits == 83 and cfg.PARITY_MIN_HITS == exact_hits - 1  # at most one question lost


def test_schema_declares_the_planned_fields_and_text_settings():
    built = index.schema()
    fields = built.to_dict()["fields"] if hasattr(built, "to_dict") else built["fields"]
    assert fields[cfg.DENSE_FIELD]["dimension"] == 1024 and fields[cfg.DENSE_FIELD]["metric"] == "dotproduct"
    assert fields[cfg.SPARSE_FIELD]["type"] == "sparse_vector"
    assert fields[cfg.TEXT_FIELD]["full_text_search"] == {"language": "en", "stemming": False, "stop_words": False}


def test_record_writer_refuses_framing_words(tmp_path):
    # The planted word below is the guard's own test input, the one deliberate occurrence in shipped code.
    with pytest.raises(index.BuildError, match="framing"):
        index.write_record({"what": "built for the portfolio"}, tmp_path / "r.json")
    index.write_record({"what": "an index build"}, tmp_path / "ok.json")
    assert (tmp_path / "ok.json").exists()


def test_the_retrieval_package_never_opens_the_gated_key_groups():
    """No retrieval file opens the held-out or extension group (checked on source text, keyword form too).

    The held-out questions are opened by separate code written later; the scoring code takes questions as input.
    """
    gated = re.compile(r"load_key\s*\([^)]*['\"](heldout|extension)['\"]")
    for path in sorted((ROOT / "navigator/retrieval").glob("*.py")):
        assert gated.findall(path.read_text(encoding="utf-8")) == [], f"{path.name} opens a gated key group"
