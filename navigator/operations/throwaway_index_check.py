"""The throwaway-index proof: build a small copy of the real index, then practise every maintenance job on the COPY.

Why a copy: the real index is the one the page and the evaluation read, and it is never written to again. Jobs that
change an index (ingest, ingest again, correct a field, remove a withdrawn paper, delete one chunk, drop a namespace)
should be practised where a mistake costs nothing. So this check creates its own index, `navigator-throwaway-check`,
fills it with about a dozen WHOLE articles through the same ingestion functions the real index was built with, runs
each job, checks each result by reading it back, and deletes the index at the end (a `finally`, so a failure still
cleans up). The real index is only READ: its record count is read before and after, and its records for the sampled
ids are fetched once to prove that the ingestion procedure reproduces the real records exactly.

Pinecone's updates and deletes are ASYNCHRONOUS (the call returns when the work is accepted), so every check here
polls, with a time limit, instead of reading once. The same is true of the sparse fill, which is a second stage:
the real index was built in two stages (upsert, then the keyword weights written by `documents.update`), so the copy is
built in the same two stages.

Modes (`python -m navigator.operations throwaway-check`):
- `--preview`: no Pinecone call at all. Prints the sample, the names, the steps and the write-unit estimate.
- no flag: the same plan, then a note that nothing was run.
- `--go`: the live run (it writes to Pinecone, so it runs only when asked for). Writes a replaceable result file.
- `--record`: promotes that result, unchanged, to the permanent write-once record (only if every step passed).
"""

from __future__ import annotations

# contextlib: a read that raises right after a change counts as 'not yet'; json: the records; math: round KB up; random: the fixed-seed sample; time: polling and step timings
import contextlib
import json
import math
import random
import time

# collections.abc / typing / pathlib: types for the callables and the paths the functions take
from collections.abc import Callable
from pathlib import Path
from typing import Any

import navigator
from navigator import retrieval as cfg
from navigator.embeddings.build import framing_words
from navigator.records import RecordError, write_once, write_record
from navigator.retrieval import index

ROOT = navigator.PROJECT_ROOT
THROWAWAY_NAME = "navigator-throwaway-check"  # the ONLY index this module may create or delete
RESULT_FILE = "results/scratch/operations_throwaway_result.json"  # replaceable: each live run rewrites it
RECORD_FILE = "results/operations_throwaway_check.json"  # write-once, promoted from the result
SCHEMA = 1

SEED = 20261122  # fixes which articles are sampled, so the preview and the live run pick the same ones
ARTICLES_PER_TOPIC = 6
MIN_CHUNKS, MAX_CHUNKS = 10, 26  # an article is sampled whole, and only if it is neither tiny nor huge
CHUNK_CAP = 320  # the sample never exceeds this many chunks (12 articles at most 26 each is 312)
STARTER_INDEX_LIMIT = 5  # indexes a Starter project may hold
CORRECTED_LICENCE = "cc-by-nc"  # the value the licence-correction step writes (a value no real record carries)
DENSE_TOLERANCE = 1e-4  # a stored float may lose precision: dense values may differ by up to this (absolute)
SPARSE_TOLERANCE = 1e-4  # sparse weights: relative difference allowed
POLL_LIMIT_S = 180.0
POLL_PAUSE_S = 2.0

# The official write-unit rules (VERIFIED 2026-11-21, see plan_limits): 1 write unit per KB of a request, at least 5 per
# request; an overwrite also pays 1 per KB of the record it replaces; an update pays for the new and the old record.
WRITE_UNIT_MIN = 5
FLOAT_BYTES = 4  # a stored vector value (the estimate assumes the stored size, not the JSON size)
SPARSE_ENTRY_BYTES = 8  # one sparse (word number, weight) pair


class ThrowawayError(RecordError):
    """The check cannot run or its result cannot be written or promoted."""


def require_throwaway_name(name: str) -> str:
    """The guard every create and delete passes through: only the throwaway's own name, never the real index."""
    if name == cfg.INDEX_NAME:
        raise ThrowawayError(f"refusing to touch the real index {name!r}")
    if name != THROWAWAY_NAME:
        raise ThrowawayError(f"refusing to touch index {name!r}: the only name allowed is {THROWAWAY_NAME!r}")
    return name


# --- 1. The sample (pure: no Pinecone call) ------------------------------------------------------------------------------


def chunks_by_article(chunks: list[dict]) -> dict[str, list[str]]:
    """Chunk ids per article, in chunk order."""
    grouped: dict[str, list[str]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk["pmcid"], []).append(chunk["id"])
    return grouped


def choose_sample(
    chunks: list[dict], articles: dict[str, dict], seed: int = SEED, per_topic: int = ARTICLES_PER_TOPIC
) -> dict:
    """Whole articles, `per_topic` from each topic, fixed seed; plus the roles three of them play in the jobs.

    Eligible = every chunk of the article is taken, so an article is neither tiny nor huge. Each topic's eligible
    articles are sorted (so the draw does not depend on file order) and then drawn with a seeded generator.
    Roles: the first drawn article of the first topic has its licence corrected; the first of the second topic is
    withdrawn (deleted by filter); the second of the first topic loses one chunk (deleted by id, its last chunk).
    """
    per_article = chunks_by_article(chunks)
    by_topic: dict[str, list[str]] = {}
    for pmcid in sorted(per_article):
        if MIN_CHUNKS <= len(per_article[pmcid]) <= MAX_CHUNKS:
            by_topic.setdefault(articles[pmcid]["topic"], []).append(pmcid)
    topics = sorted(by_topic)
    if len(topics) < 2 or any(len(by_topic[t]) < per_topic for t in topics):
        raise ThrowawayError("too few eligible articles to draw the sample")
    rng = random.Random(seed)
    drawn = {t: rng.sample(by_topic[t], per_topic) for t in topics}
    pmcids = [p for t in topics for p in drawn[t]]
    total = sum(len(per_article[p]) for p in pmcids)
    if total > CHUNK_CAP:
        raise ThrowawayError(f"the sample is {total} chunks, over the cap of {CHUNK_CAP}")
    first, second = topics[0], topics[1]
    roles = {
        "licence_correction": drawn[first][0],
        "withdrawn": drawn[second][0],
        "chunk_deleted_by_id": per_article[drawn[first][1]][-1],
        "chunk_deleted_article": drawn[first][1],
    }
    return {
        "seed": seed,
        "topics": {t: drawn[t] for t in topics},
        "pmcids": pmcids,
        "chunks": total,
        "chunks_per_article": {p: len(per_article[p]) for p in pmcids},
        "roles": roles,
    }


def expected_counts(sample: dict) -> dict:
    """The record counts the namespace must show after each job (a delete lowers the count by exactly what it removed)."""
    per = sample["chunks_per_article"]
    full = sample["chunks"]
    after_withdrawal = full - per[sample["roles"]["withdrawn"]]
    return {"after_ingest": full, "after_withdrawal": after_withdrawal, "after_chunk_delete": after_withdrawal - 1}


# --- 2. The write-unit estimate (pure, INFERRED from the official rules) -----------------------------------------------


def stored_bytes(doc: dict) -> int:
    """About how big Pinecone stores a document: 4 bytes a dense value, 8 a sparse pair, and the rest as compact JSON."""
    rest = {k: v for k, v in doc.items() if k not in (cfg.DENSE_FIELD, cfg.SPARSE_FIELD)}
    size = len(json.dumps(rest, ensure_ascii=False).encode("utf-8"))
    size += len(doc.get(cfg.DENSE_FIELD, [])) * FLOAT_BYTES
    size += len((doc.get(cfg.SPARSE_FIELD) or {}).get("indices", [])) * SPARSE_ENTRY_BYTES
    return size


def _units(kilobytes_total: float, requests: int) -> int:
    """Write units for `requests` requests that together carry that many KB (each request costs at least the minimum)."""
    return max(math.ceil(kilobytes_total), WRITE_UNIT_MIN * requests)


def estimate_write_units(docs: list[dict], sparse: dict[str, dict]) -> dict:
    """The write units the live run should use, step by step (INFERRED: the console confirms it later)."""
    full = {d["_id"]: {**d, cfg.SPARSE_FIELD: sparse[d["_id"]]} for d in docs}
    sizes = {i: stored_bytes(d) for i, d in full.items()}
    without_sparse = {i: stored_bytes(d) - len(sparse[i]["indices"]) * SPARSE_ENTRY_BYTES for i, d in full.items()}
    requests = sum(1 for _ in index.batches(docs))
    kb_dense = sum(without_sparse.values()) / 1024
    kb_all = sum(sizes.values()) / 1024
    kb_patch = sum(len(sparse[i]["indices"]) * SPARSE_ENTRY_BYTES for i in sizes) / 1024
    first_upsert = _units(kb_dense, requests)
    second_upsert = _units(kb_dense * 2, requests)  # an overwrite pays for the new and the old record
    first_fill = _units(kb_patch + kb_dense, requests)  # an update pays for the new patch and the existing record
    second_fill = _units(kb_patch * 2 + kb_dense, requests)
    update_licence = _units(kb_all * 0.1, 1)  # one article's chunks; counted as a tenth of the sample, an upper guess
    deletes = _units(kb_all * 0.2, 2) + WRITE_UNIT_MIN
    delete_namespace = WRITE_UNIT_MIN
    steps = {
        "upsert": first_upsert,
        "upsert_again": second_upsert,
        "sparse_fill": first_fill,
        "sparse_fill_again": second_fill,
        "licence_correction": update_licence,
        "deletes": deletes,
        "delete_namespace": delete_namespace,
    }
    total = sum(steps.values())
    return {
        "steps": steps,
        "total": total,
        "share_of_month_percent": round(100 * total / 2_000_000, 2),
        "basis": "official write-unit rules applied to the stored size of the sample (INFERRED, not measured)",
    }


# --- 3. Reading documents back and comparing them (pure given the documents) -----------------------------------------------


def as_plain(value: Any) -> Any:
    """A fetched document or field as plain dict/list data (the SDK returns model objects; plain data compares and prints)."""
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {k: as_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_plain(v) for v in value]
    if hasattr(value, "__dict__") and not isinstance(value, (str, bytes, int, float)):
        return {k: as_plain(v) for k, v in vars(value).items() if not k.startswith("_")}
    return value


def compare_documents(left: dict[str, dict], right: dict[str, dict]) -> dict:
    """Compare two id -> document maps field by field.

    Exact: the set of ids, every metadata field, the passage text and the sparse word numbers. Within a stated
    tolerance (a stored float may lose precision): the dense values and the sparse weights. Reports the largest
    differences seen, so the tolerance is not a hiding place.
    """
    problems: list[str] = []
    if set(left) != set(right):
        problems.append(
            f"ids differ: {len(set(left) - set(right))} only left, {len(set(right) - set(left))} only right"
        )
    max_dense = max_sparse = 0.0
    for doc_id in sorted(set(left) & set(right)):
        a, b = as_plain(left[doc_id]), as_plain(right[doc_id])
        for field in sorted(set(a) | set(b)):
            if field == cfg.DENSE_FIELD:
                x, y = a.get(field) or [], b.get(field) or []
                if len(x) != len(y):
                    problems.append(f"{doc_id}: dense length {len(x)} against {len(y)}")
                    continue
                diff = max((abs(p - q) for p, q in zip(x, y, strict=True)), default=0.0)
                max_dense = max(max_dense, diff)
                if diff > DENSE_TOLERANCE:
                    problems.append(f"{doc_id}: dense values differ by {diff:.2e}")
            elif field == cfg.SPARSE_FIELD:
                x, y = a.get(field) or {}, b.get(field) or {}
                if x.get("indices") != y.get("indices"):
                    problems.append(f"{doc_id}: sparse word numbers differ")
                    continue
                for p, q in zip(x.get("values", []), y.get("values", []), strict=True):
                    rel = abs(p - q) / max(abs(p), abs(q), 1e-12)
                    max_sparse = max(max_sparse, rel)
                    if rel > SPARSE_TOLERANCE:
                        problems.append(f"{doc_id}: a sparse weight differs by {rel:.2e}")
                        break
            elif a.get(field) != b.get(field):
                problems.append(f"{doc_id}: field {field!r} differs")
    return {
        "documents": len(set(left) & set(right)),
        "identical": not problems,
        "problems": problems[:10],
        "problem_count": len(problems),
        "max_dense_difference": max_dense,
        "max_sparse_relative_difference": max_sparse,
    }


def wait_until(check: Callable[[], bool], limit_s: float = POLL_LIMIT_S, pause_s: float = POLL_PAUSE_S) -> float | None:
    """Poll `check` until it is true; the seconds waited, or None if the limit passed first.

    A check that raises counts as "not yet": a just-created index, or a just-deleted namespace, can briefly refuse reads.
    """
    started = time.monotonic()
    while True:
        # suppress: a check that raises means "not ready yet", the normal state right after a change
        with contextlib.suppress(Exception):
            if check():
                return round(time.monotonic() - started, 2)
        if time.monotonic() - started >= limit_s:
            return None
        time.sleep(pause_s)


def fetch_by_ids(ix: Any, ids: list[str]) -> dict[str, dict]:
    """Every field of each id's document, in requests of 100 ids (a missing id is simply absent)."""
    out: dict[str, dict] = {}
    for start in range(0, len(ids), 100):
        found = ix.documents.fetch(namespace=cfg.NAMESPACE, ids=ids[start : start + 100])
        out.update({i: as_plain(d) for i, d in found.documents.items()})
    return out


def fetch_by_filter(ix: Any, filt: dict) -> dict[str, dict]:
    """Every document matching a metadata filter, page by page."""
    out: dict[str, dict] = {}
    token = None
    while True:
        page = ix.documents.fetch(namespace=cfg.NAMESPACE, filter=filt, pagination_token=token)
        out.update({i: as_plain(d) for i, d in page.documents.items()})
        pagination = getattr(page, "pagination", None)
        token = getattr(pagination, "next", None) if pagination else None
        if not token:
            return out


def article_filter(pmcid: str) -> dict:
    """The metadata filter for one article's chunks."""
    return {"pmcid": {"$eq": pmcid}}


# --- 4. The preview (no Pinecone call) -----------------------------------------------------------------------------------


STEPS = (
    "guards: the throwaway name, no leftover throwaway, the real index's record count read, an index slot free",
    "create the throwaway index (the real schema, deletion protection off) and wait until it is ready",
    "ingest the sample: upsert, then the keyword-weight fill, and wait for the counts and the weights",
    "ingest it a second time: the counts and every field must come out identical",
    "compare every throwaway record with the REAL index's record for the same id (a read-only fetch)",
    "licence correction: update one article's chunks by filter; text and vectors unchanged, other articles untouched",
    "withdrawn paper: delete one article by filter; a filtered fetch comes back empty and the count drops exactly",
    "delete one chunk by id; it stops being fetchable and the count drops by one",
    "describe the namespace, delete the namespace, and confirm it is gone",
    "delete the throwaway index and confirm it no longer exists; read the real index's count again",
)


def prepare(root: Path = ROOT) -> dict:
    """Everything the preview and the live run share, read from local files (no Pinecone call, no key)."""
    from navigator.answer_key.bm25 import passage
    from navigator.retrieval import keywords

    chunks, vectors, _ = index.load_inputs(root)
    articles = index.load_articles(root)
    sample = choose_sample(chunks, articles)
    rows = [i for i, c in enumerate(chunks) if c["pmcid"] in set(sample["pmcids"])]
    docs = index.documents([chunks[i] for i in rows], vectors[rows], articles)
    # The sparse weights are computed over the WHOLE corpus (a word's weight depends on every chunk), exactly as the
    # real index's fill did, and then cut down to the sample's ids.
    engine = keywords.FallbackBM25({c["id"]: passage(c) for c in chunks})
    all_sparse = keywords.chunk_sparse_vectors(engine, keywords.vocabulary(engine))
    sparse = {d["_id"]: all_sparse[d["_id"]] for d in docs}
    return {"sample": sample, "docs": docs, "sparse": sparse}


def preview(root: Path = ROOT) -> dict:
    """What the live run would do, with the numbers it would use. Makes no Pinecone call."""
    prepared = prepare(root)
    sample, docs, sparse = prepared["sample"], prepared["docs"], prepared["sparse"]
    stored_mb = sum(stored_bytes({**d, cfg.SPARSE_FIELD: sparse[d["_id"]]}) for d in docs) / 1e6
    return {
        "throwaway_index": THROWAWAY_NAME,
        "real_index_read_only": cfg.INDEX_NAME,
        "namespace": cfg.NAMESPACE,
        "sample": sample,
        "expected_counts": expected_counts(sample),
        "stored_megabytes_about": round(stored_mb, 2),
        "returned_data_megabytes_about": round(2 * stored_mb * 1.3, 1),  # snapshots, the real-index fetch, the checks
        "real_index_read_units_about": math.ceil(sample["chunks"] / 10) + 5,
        "write_units": estimate_write_units(docs, sparse),
        "steps": list(STEPS),
        "starter_index_limit": STARTER_INDEX_LIMIT,
    }


# --- 5. The live run -----------------------------------------------------------------------------------------------------


def index_ready(pc: Any, name: str) -> bool:
    """True when the index reports itself ready."""
    status = getattr(pc.indexes.describe(name), "status", None)
    ready = status.get("ready") if isinstance(status, dict) else getattr(status, "ready", False)
    return bool(ready)


def run_live(pc: Any, real_ix: Any, prepared: dict, wait_fn: Callable[..., float | None] | None = None) -> dict:
    """The whole check against a Pinecone client `pc` and the REAL index handle `real_ix` (read only).

    Returns the result dict. The throwaway index is deleted in a `finally`, so a failed step still cleans up; a step
    that fails is recorded and the run stops there (later steps depend on it). `wait_fn` lets a test replace the
    polling with an immediate check.
    """
    wait = wait_fn or wait_until
    require_throwaway_name(THROWAWAY_NAME)
    sample, docs, sparse = prepared["sample"], prepared["docs"], prepared["sparse"]
    roles = sample["roles"]
    per = sample["chunks_per_article"]
    expect = expected_counts(sample)
    ids = [d["_id"] for d in docs]
    result: dict[str, Any] = {"schema": SCHEMA, "steps": [], "passed": False, "index": THROWAWAY_NAME}
    started_all = time.monotonic()

    def step(name: str, ok: bool, **detail: Any) -> bool:
        result["steps"].append({"step": name, "ok": bool(ok), **detail})
        return bool(ok)

    def count(ix: Any) -> int | None:
        return index.namespace_count(ix)

    created = False
    try:
        # 1. guards
        names = [i.name for i in pc.indexes.list()]
        before = count(real_ix)
        result["real_index_count_before"] = before
        if not step(
            "guards",
            THROWAWAY_NAME not in names and len(names) < STARTER_INDEX_LIMIT and before is not None,
            indexes_now=len(names),
            leftover_throwaway=THROWAWAY_NAME in names,
        ):
            return result
        # 2. create
        started = time.monotonic()
        pc.indexes.create(
            name=require_throwaway_name(THROWAWAY_NAME),
            schema=index.schema(),
            deployment=cfg.DEPLOYMENT,
            deletion_protection="disabled",
        )
        created = True
        waited = wait(lambda: index_ready(pc, THROWAWAY_NAME))
        if not step("create", waited is not None, seconds=round(time.monotonic() - started, 1)):
            return result
        ix = pc.index(name=THROWAWAY_NAME)

        def ingest() -> dict:
            """Both stages, then wait for the counts and the keyword weights; returns the documents as stored."""
            up = index.upload(ix, docs)
            landed = wait(lambda: count(ix) == len(docs))
            patches = [{"_id": i, cfg.SPARSE_FIELD: sparse[i]} for i in ids]
            requests = 0
            for batch in index.batches(patches):
                ix.documents.update(namespace=cfg.NAMESPACE, documents=batch)
                requests += 1

            def weights_landed() -> bool:
                got = fetch_by_ids(ix, ids)
                return len(got) == len(ids) and all(
                    (got[i].get(cfg.SPARSE_FIELD) or {}).get("indices") == sparse[i]["indices"] for i in ids
                )

            filled = wait(weights_landed)
            return {
                "upload": up,
                "count_wait_s": landed,
                "fill_requests": requests,
                "fill_wait_s": filled,
                "stored": fetch_by_ids(ix, ids) if landed is not None and filled is not None else {},
            }

        # 3 and 4. ingest, then ingest again
        first = ingest()
        if not step(
            "ingest",
            bool(first["stored"]) and count(ix) == expect["after_ingest"],
            documents=len(docs),
            upsert_requests=first["upload"]["requests"],
            fill_requests=first["fill_requests"],
            count=count(ix),
        ):
            return result
        second = ingest()
        same = compare_documents(first["stored"], second["stored"])
        if not step(
            "ingest_again",
            bool(second["stored"]) and count(ix) == expect["after_ingest"] and same["identical"],
            count=count(ix),
            comparison=same,
        ):
            return result
        # 5. against the real index (read only)
        real_docs = fetch_by_ids(real_ix, ids)
        against_real = compare_documents(second["stored"], real_docs)
        if not step(
            "equals_real_index", against_real["identical"] and len(real_docs) == len(ids), comparison=against_real
        ):
            return result
        # 6. licence correction
        target = roles["licence_correction"]
        ix.documents.update(
            namespace=cfg.NAMESPACE, filter=article_filter(target), set_fields={"licence_family": CORRECTED_LICENCE}
        )

        def corrected() -> bool:
            got = fetch_by_filter(ix, article_filter(target))
            return len(got) == per[target] and all(d.get("licence_family") == CORRECTED_LICENCE for d in got.values())

        landed = wait(corrected)
        now = fetch_by_ids(ix, ids)
        target_ids = {d["_id"] for d in docs if d["pmcid"] == target}
        stored = second["stored"]

        def without_licence(doc: dict) -> dict:
            return {k: v for k, v in doc.items() if k != "licence_family"}

        # Only the one field of the one article changed: every other field of its chunks (text, vectors, ...) is
        # identical to before, and every OTHER article's documents are identical in full.
        only_that_field = all(without_licence(now[i]) == without_licence(stored[i]) for i in target_ids if i in now)
        others_equal = all(now.get(i) == stored[i] for i in ids if i not in target_ids)
        if not step(
            "licence_correction",
            landed is not None and only_that_field and others_equal,
            article=target,
            chunks=per[target],
            seconds_to_land=landed,
            other_fields_unchanged=only_that_field,
            other_articles_untouched=others_equal,
        ):
            return result
        # 7. withdrawn paper
        gone = roles["withdrawn"]
        ix.documents.delete(namespace=cfg.NAMESPACE, filter=article_filter(gone))
        landed = wait(lambda: not fetch_by_filter(ix, article_filter(gone)) and count(ix) == expect["after_withdrawal"])
        if not step(
            "withdrawn_paper",
            landed is not None,
            article=gone,
            chunks_removed=per[gone],
            count=count(ix),
            expected=expect["after_withdrawal"],
            seconds_to_land=landed,
        ):
            return result
        # 8. one chunk by id
        chunk_id = roles["chunk_deleted_by_id"]
        ix.documents.delete(namespace=cfg.NAMESPACE, ids=[chunk_id])
        landed = wait(
            lambda: chunk_id not in fetch_by_ids(ix, [chunk_id]) and count(ix) == expect["after_chunk_delete"]
        )
        if not step(
            "chunk_deleted_by_id",
            landed is not None,
            count=count(ix),
            expected=expect["after_chunk_delete"],
            seconds_to_land=landed,
        ):
            return result
        # 9. the namespace
        described = ix.describe_namespace(name=cfg.NAMESPACE)
        records = getattr(described, "record_count", None)
        ix.delete_namespace(name=cfg.NAMESPACE)
        landed = wait(lambda: count(ix) in (None, 0))
        if not step(
            "namespace",
            records == expect["after_chunk_delete"] and landed is not None,
            described_records=records,
            expected=expect["after_chunk_delete"],
            seconds_to_empty=landed,
        ):
            return result
        result["passed"] = True
        return result
    except Exception as error:  # noqa: BLE001 - any failure becomes a recorded failed step; the cleanup below still runs
        step("error", False, error=repr(error))
        return result
    finally:
        # 10. always: delete the throwaway, confirm it is gone, and read the real index again
        if created:
            try:
                pc.indexes.delete(require_throwaway_name(THROWAWAY_NAME))
                gone_after = wait(lambda: not pc.indexes.exists(THROWAWAY_NAME))
                step("index_deleted", gone_after is not None, seconds=gone_after)
            except Exception as error:  # noqa: BLE001 - report the failure; never hide a leftover index
                step("index_deleted", False, error=repr(error))
                result["passed"] = False
        after = count(real_ix)
        result["real_index_count_after"] = after
        untouched = after == result.get("real_index_count_before")
        step("real_index_untouched", untouched, before=result.get("real_index_count_before"), after=after)
        if not untouched:
            result["passed"] = False
        if any(not s["ok"] for s in result["steps"]):
            result["passed"] = False
        result["seconds"] = round(time.monotonic() - started_all, 1)


# --- 6. Result and record ------------------------------------------------------------------------------------------------


def build_result(run: dict, plan: dict, date: str) -> dict:
    """The run's result with the plan numbers it was checked against."""
    return {
        **run,
        "date": date,
        "sample": plan["sample"],
        "expected_counts": plan["expected_counts"],
        "write_units_estimated": plan["write_units"],
        "tolerances": {"dense_absolute": DENSE_TOLERANCE, "sparse_relative": SPARSE_TOLERANCE},
    }


def check_record(record: dict) -> None:
    """Refuse a record that holds a framing word anywhere (every writer of a record carries this check)."""
    found = framing_words(json.dumps(record, ensure_ascii=False))
    if found:
        raise ThrowawayError(f"the record contains framing words {found}: it describes the check, not the project")


def write_result(record: dict, root: Path = ROOT) -> Path:
    """Write the replaceable result of a live run."""
    check_record(record)
    path = root / RESULT_FILE
    write_record(record, path, True, ThrowawayError)
    return path


def promote(root: Path = ROOT) -> Path:
    """Write the permanent record from the result, unchanged; refuses a missing, foreign or failed result."""
    source = root / RESULT_FILE
    if not source.exists():
        raise ThrowawayError("no result to promote: run `throwaway-check` first and read it")
    record = json.loads(source.read_text(encoding="utf-8"))
    if record.get("schema") != SCHEMA or "steps" not in record:
        raise ThrowawayError("the result is not a record of this kind: run `throwaway-check` again")
    if not record.get("passed"):
        raise ThrowawayError("the result did not pass every step: it is not promoted")
    check_record(record)
    path = root / RECORD_FILE
    write_once(record, path, ThrowawayError)
    return path
