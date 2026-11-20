"""Build the Pinecone index from the frozen chunks and the saved bge-m3 vectors, and prove it searches correctly.

The steps, in order:
1. Read the inputs and check them against the records that froze them: the vector file's SHA-256 and the chunk
   order its rows were built in. Nothing is sent if either differs.
2. Turn each chunk into one document: its vector, its searchable text, and the citation and filter fields joined
   from the article manifest.
3. Create the index (refused if it already exists) and upload in batches packed under Pinecone's size limit.
4. Wait until Pinecone counts every document, then run a canary search.
5. Parity: re-encode the main questions exactly as the embedding comparison did (the vectors' hash must match the
   one it recorded), search Pinecone, and compare with the exact local search. Approximate search may differ a
   little; the stop rule says how little.
6. Write the build record once.

Pinecone writes go through `documents.*`, the interface an index created with a schema accepts (the older
`upsert`/`query` calls are refused on such an index, measured on this account).
"""

from __future__ import annotations

# hashlib: SHA-256 of the vector file and of id lists
import hashlib

# json: read the frozen chunks, the manifest and the run records; measure request sizes
import json

# time: the count poll's clock and the upload timing
import time

# datetime: the build record's date
from datetime import UTC, datetime

# Path: every file location, derived from the project root
from pathlib import Path

# typing.Any: the Pinecone client and index objects (not imported here, so tests can pass fakes)
from typing import Any

# numpy: the saved vectors (rows in chunk order)
import numpy as np

import navigator
from navigator import retrieval as cfg
from navigator.answer_key.bm25 import passage
from navigator.embeddings.build import framing_words, ids_sha256
from navigator.records import write_once

ROOT = navigator.PROJECT_ROOT
CHUNKS_FILE = "data/chunks/chunks.jsonl"
MANIFEST_FILE = "manifest/manifest.json"
RUN_RECORD = "results/embedding_run_bge-m3.json"
SCORES_RECORD = "results/embedding_scores_main.json"
RECORD_FILE = "results/retrieval_index.json"
SCRATCH_DIR = "results/scratch"
PILOT_RECORD = "results/scratch/retrieval_index_pilot.json"


class BuildError(Exception):
    """An input, an upload or a check failed; nothing after the failing step ran."""


# --- 1. Inputs -------------------------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's bytes, read in blocks (the vector file is about 50 MB)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_inputs(root: Path = ROOT) -> tuple[list[dict], np.ndarray, dict]:
    """The frozen chunks, their bge-m3 vectors and the run record, after checking all three agree.

    Raises BuildError when the vector file is not the one the run record describes, or when the chunk order
    differs from the order the vector rows were written in (a silent mis-join otherwise: row i would carry
    another chunk's meaning).
    """
    run = json.loads((root / RUN_RECORD).read_text(encoding="utf-8"))
    chunks = [json.loads(line) for line in (root / CHUNKS_FILE).open(encoding="utf-8")]
    vector_file = root / run["vectors"]["file"]
    if sha256_file(vector_file) != run["vectors"]["sha256"]:
        raise BuildError(f"{vector_file.name} is not the file its run record describes")
    if ids_sha256(chunks) != run["chunks"]["ids_sha256_in_row_order"]:
        raise BuildError("the chunk order differs from the order the vector rows were built in")
    vectors = np.load(vector_file)
    if vectors.shape != (len(chunks), cfg.DIMENSION):
        raise BuildError(f"vectors are {vectors.shape}, expected ({len(chunks)}, {cfg.DIMENSION})")
    return chunks, vectors, run


def load_articles(root: Path = ROOT) -> dict[str, dict]:
    """The manifest's article records, by PMC id (the citation and filter fields come from here)."""
    manifest = json.loads((root / MANIFEST_FILE).read_text(encoding="utf-8"))
    return {article["pmcid"]: article for article in manifest["articles"]}


# --- 2. Documents ----------------------------------------------------------------------------------------------

# The manifest fields each document carries, in one place. They serve citations (title, journal, year, links,
# licence) and the navigator's filters (topic, publication bucket, year, licence).
ARTICLE_FIELDS = (
    "pmid",
    "doi",
    "title",
    "journal",
    "year",
    "topic",
    "topics",
    "bucket",
    "licence_family",
    "licence_version",
    "licence_url",
    "pmc_url",
)


def document(chunk: dict, vector: np.ndarray, article: dict) -> dict:
    """One Pinecone document for one chunk.

    The text field holds exactly what every other search reads (header, blank line, body), so keyword search
    and the local BM25 it is compared with see the same words. A missing value (one article has no PubMed id)
    is left out, never sent as null: Pinecone metadata has no null type.
    """
    doc: dict[str, Any] = {
        "_id": chunk["id"],
        cfg.DENSE_FIELD: [float(x) for x in vector],
        cfg.TEXT_FIELD: passage(chunk),
        "pmcid": chunk["pmcid"],
        "path": chunk["path"],
        "order": chunk["order"],
        "start": chunk["start"],
        "end": chunk["end"],
    }
    for name in ARTICLE_FIELDS:
        value = article.get(name)
        if value in (None, "", []):
            continue
        # Year is stored as a number so a filter can ask for a range ("2015 or later").
        doc[name] = int(value) if name == "year" else value
    return doc


def documents(chunks: list[dict], vectors: np.ndarray, articles: dict[str, dict]) -> list[dict]:
    """Every chunk's document, in chunk order; refuses a chunk whose article is not in the manifest."""
    missing = sorted({c["pmcid"] for c in chunks} - set(articles))
    if missing:
        raise BuildError(f"{len(missing)} chunk articles are missing from the manifest, e.g. {missing[0]}")
    return [document(chunk, vectors[i], articles[chunk["pmcid"]]) for i, chunk in enumerate(chunks)]


def batches(docs: list[dict], max_docs: int = cfg.MAX_BATCH_DOCUMENTS, max_bytes: int = cfg.MAX_BATCH_BYTES):
    """Pack documents into upload requests under both limits, measured on the serialised JSON.

    A document count alone cannot guarantee the 2 MB request limit: the size depends on the text and on how
    the vector's numbers print. So each document's JSON size is measured and batches are packed greedily.
    """
    batch: list[dict] = []
    size = 0
    for doc in docs:
        doc_bytes = len(json.dumps(doc).encode("utf-8"))
        if doc_bytes > max_bytes:
            raise BuildError(f"document {doc['_id']} alone is {doc_bytes} bytes, over the request limit")
        if batch and (len(batch) >= max_docs or size + doc_bytes > max_bytes):
            yield batch
            batch, size = [], 0
        batch.append(doc)
        size += doc_bytes
    if batch:
        yield batch


# --- 3. Index and upload ---------------------------------------------------------------------------------------


def schema() -> Any:
    """The index layout: dense vectors, a reserved (empty) keyword-weights field, and searchable text."""
    from pinecone import SchemaBuilder  # imported here so the offline tests need no network client

    return (
        SchemaBuilder()
        .add_dense_vector_field(cfg.DENSE_FIELD, dimension=cfg.DIMENSION, metric=cfg.METRIC)
        .add_sparse_vector_field(cfg.SPARSE_FIELD)
        .add_string_field(cfg.TEXT_FIELD, **cfg.TEXT_SETTINGS)
        .build()
    )


def create(pc: Any) -> float:
    """Create the index; refuse if it exists (a second build must never overwrite the first). Returns seconds."""
    if cfg.INDEX_NAME in [i.name for i in pc.indexes.list()]:
        raise BuildError(f"index {cfg.INDEX_NAME} already exists: refusing to create it again")
    start = time.monotonic()
    # Deletion protection on: deleting the real index then needs a deliberate settings change first.
    pc.indexes.create(name=cfg.INDEX_NAME, schema=schema(), deployment=cfg.DEPLOYMENT, deletion_protection="enabled")
    return round(time.monotonic() - start, 1)


def upload(ix: Any, docs: list[dict]) -> dict:
    """Upload documents in packed batches; return counts, request count and seconds."""
    start = time.monotonic()
    sent = upserted = requests = 0
    for batch in batches(docs):
        response = ix.documents.upsert(namespace=cfg.NAMESPACE, documents=batch)
        sent += len(batch)
        upserted += response.upserted_count
        requests += 1
    if upserted != sent:
        raise BuildError(f"sent {sent} documents but Pinecone reported {upserted} upserted")
    return {"sent": sent, "upserted": upserted, "requests": requests, "seconds": round(time.monotonic() - start, 1)}


def namespace_count(ix: Any) -> int | None:
    """How many documents Pinecone counts in our namespace (None before the first write lands)."""
    stats = ix.describe_index_stats()
    ns = (stats.namespaces or {}).get(cfg.NAMESPACE)
    if ns is None:
        return None
    return ns["vector_count"] if isinstance(ns, dict) else ns.vector_count


def wait_for_count(ix: Any, expected: int, limit_s: float = 180.0, pause_s: float = 2.0) -> float:
    """Poll until Pinecone counts exactly `expected` documents (writes land asynchronously); return seconds."""
    start = time.monotonic()
    while True:
        count = namespace_count(ix)
        if count == expected:
            return round(time.monotonic() - start, 1)
        if count is not None and count > expected:
            raise BuildError(f"the namespace holds {count} documents, more than the {expected} expected")
        if time.monotonic() - start > limit_s:
            raise BuildError(f"the namespace reached {count} of {expected} documents within {limit_s} s")
        time.sleep(pause_s)


def dense_search(ix: Any, vector: np.ndarray, top_k: int, filter: dict | None = None) -> list[str]:
    """The ids of the top_k chunks by meaning, best first. Requests no fields: ids cost no egress.

    `filter` (a metadata filter in Pinecone's syntax) restricts the documents searched. With no filter the call
    is exactly the one made before filters existed (no `filter` argument is sent at all), so every unfiltered
    result, including the sealed main scores' frozen lists, is produced the same way.
    """
    extra = {} if filter is None else {"filter": filter}
    response = ix.documents.search(
        namespace=cfg.NAMESPACE,
        top_k=top_k,
        score_by=[{"type": "dense_vector", "field": cfg.DENSE_FIELD, "values": [float(x) for x in vector]}],
        **extra,
    )
    return [match.id for match in response.matches]


def canary(ix: Any, chunks: list[dict], vectors: np.ndarray, rows: tuple[int, ...] = (0, 6181, 12363)) -> list[dict]:
    """Search with a few chunks' own vectors: each must come back first (proves the vectors joined the ids)."""
    results = []
    for row in rows:
        if row >= len(chunks):
            continue
        top = dense_search(ix, vectors[row], 1)
        results.append({"row": row, "expected": chunks[row]["id"], "got": top[0] if top else None})
    failed = [r for r in results if r["got"] != r["expected"]]
    if failed:
        raise BuildError(f"canary search failed: {failed}")
    return results


# --- 5. Parity -------------------------------------------------------------------------------------------------


def parity(pinecone_top: list[list[str]], exact_top: list[list[str]], gold: list[set[str]], depth: int) -> dict:
    """Compare hosted and exact top lists: hit@depth for each, the mean overlap, and the stop rule's verdict.

    Overlap per question = shared ids / depth. The rule (fixed before any hosted search ran): stop if the
    hosted search finds a correct passage for fewer than PARITY_MIN_HITS questions, or if the mean overlap is
    below PARITY_MIN_MEAN_OVERLAP.
    """
    if not len(pinecone_top) == len(exact_top) == len(gold):
        raise BuildError("parity inputs have different question counts")
    overlaps = [len(set(p[:depth]) & set(e[:depth])) / depth for p, e in zip(pinecone_top, exact_top, strict=True)]
    hits = sum(bool(set(p[:depth]) & g) for p, g in zip(pinecone_top, gold, strict=True))
    exact_hits = sum(bool(set(e[:depth]) & g) for e, g in zip(exact_top, gold, strict=True))
    mean_overlap = sum(overlaps) / len(overlaps)
    passed = hits >= cfg.PARITY_MIN_HITS and mean_overlap >= cfg.PARITY_MIN_MEAN_OVERLAP
    return {
        "depth": depth,
        "questions": len(gold),
        "hosted_hits": hits,
        "exact_hits": exact_hits,
        "mean_overlap": round(mean_overlap, 4),
        "min_overlap": round(min(overlaps), 4),
        "identical_lists": sum(p[:depth] == e[:depth] for p, e in zip(pinecone_top, exact_top, strict=True)),
        "rule": {"min_hits": cfg.PARITY_MIN_HITS, "min_mean_overlap": cfg.PARITY_MIN_MEAN_OVERLAP},
        "passed": passed,
    }


def check_question_vectors(vectors: np.ndarray, root: Path = ROOT) -> str:
    """The re-encoded main questions must hash to what the embedding comparison recorded; return the hash."""
    recorded = json.loads((root / SCORES_RECORD).read_text(encoding="utf-8"))["question_encoding"]["bge-m3"]
    digest = hashlib.sha256(np.ascontiguousarray(vectors).tobytes()).hexdigest()
    if digest != recorded["question_vectors_sha256"]:
        raise BuildError("the re-encoded question vectors differ from the ones the embedding comparison scored")
    return digest


# --- 6. Record -------------------------------------------------------------------------------------------------


def write_record(record: dict, path: Path) -> None:
    """Write a record once, after refusing any framing word (records describe the system, not the process)."""
    words = framing_words(json.dumps(record))
    if words:
        raise BuildError(f"the record holds framing words: {words}")
    write_once(record, path, BuildError)


def build_record(*, run: dict, counts: dict, timings: dict, canary_rows: list[dict], parity_result: dict) -> dict:
    """The build record: what was uploaded, from which inputs, how long it took, and the parity result."""
    import pinecone  # the SDK version is part of what was run

    return {
        "what": "the Pinecone index built from the frozen chunks and the saved bge-m3 vectors, and its parity check",
        "date": datetime.now(UTC).date().isoformat(),
        "sdk": f"pinecone {pinecone.__version__}",
        "index": {
            "name": cfg.INDEX_NAME,
            "namespace": cfg.NAMESPACE,
            "deployment": cfg.DEPLOYMENT,
            "fields": {
                cfg.DENSE_FIELD: {"type": "dense_vector", "dimension": cfg.DIMENSION, "metric": cfg.METRIC},
                cfg.SPARSE_FIELD: {"type": "sparse_vector", "filled": False},
                cfg.TEXT_FIELD: {"type": "string", "full_text_search": cfg.TEXT_SETTINGS},
            },
            "metadata_fields": ["pmcid", "path", "order", "start", "end", *ARTICLE_FIELDS],
        },
        "inputs": {
            "chunks_fingerprint": run["chunks"]["fingerprint"],
            "chunk_ids_sha256_in_row_order": run["chunks"]["ids_sha256_in_row_order"],
            "vector_file": run["vectors"]["file"],
            "vector_sha256": run["vectors"]["sha256"],
            "manifest": MANIFEST_FILE,
        },
        "upload": counts,
        "timings": timings,
        "canary": canary_rows,
        "parity": parity_result,
        "write_units": "not reported by the SDK for document upserts; read from the console (see the project notes)",
    }
