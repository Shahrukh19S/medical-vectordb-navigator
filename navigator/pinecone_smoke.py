"""Live-call smoke test for Pinecone: prove the basics on a real key, with throwaway indexes only.

Run it with `uv run python -m navigator.pinecone_smoke` once PINECONE_API_KEY is in `.env`.

Terms used in this file:
- "older SDK style (pre-10.x)": the way Pinecone was used before SDK 10: create an index with
  `create_index(name, dimension, metric, spec)`, then call `upsert`, `query`, `fetch` and `delete` on it.
  It is the style older Pinecone docs and tutorials teach. SDK 10.x still ships these calls for backwards
  compatibility.
- "current style": create with `pc.indexes.create(schema=..., deployment=...)` and read and write through
  `index.documents` (`upsert`, `search`, `fetch`, `update`, `delete`).

What it does, and why there are three indexes:
- Index A (`mvn-smoke-dense`) is created in the current style but driven with the older-style calls. It
  records which of those calls still work on a current (schema-based) index.
- Index A2 (`mvn-smoke-legacy`) is created AND driven in the older SDK style, so the older path is
  tested end to end on its own terms.
- Index B (`mvn-smoke-docs`) has the layout the real project index will use: a dense-vector field
  for meaning, a sparse-vector field, and a full-text (keyword) field, read and written through the
  newer `index.documents` interface. Every behaviour the project depends on is checked HERE: how long
  writes take to become searchable, filters, namespace isolation, overwrite and partial update,
  deletion, the three ways of scoring a search, and which fields a search returns.

Safety rules, each enforced in code and covered by an offline test:
- only indexes whose name starts with `mvn-smoke-` are ever created or deleted;
- every smoke index the run created is deleted on ANY error (try/finally), unless `--keep` is passed;
- an existing smoke index stops the run, unless `--fresh` (delete it first) is passed;
- the run record never holds the key, a host URL, an account or project id, or a local path;
- an existing run record is never overwritten without `--overwrite` (a re-run must not silently
  replace a measurement).

All data is synthetic: seeded random unit vectors and dummy fields. No article text is sent.
"""

# argparse: the command-line flags (--fresh, --keep, --overwrite)
import argparse

# json: write the run record
import json

# os: read the API key from the environment (loaded from .env by the `navigator` package)
import os

# random: seeded synthetic vectors, so every run sends the same test data
import random

# re: the sanitiser and the leak scan (patterns for keys, hosts, URLs, local paths)
import re

# sys: exit codes and stderr messages
import sys

# time: wall-clock timings for each call and the freshness poll
import time

# warnings: catch deprecation warnings so "works but warns" is recorded, not lost in the console
import warnings

# collections.abc: the Callable type hint for the injectable client factory and step functions
from collections.abc import Callable

# datetime: the run's UTC timestamp in the record
from datetime import UTC, datetime

# pathlib: the results path, derived from the project root (works from any working directory)
from pathlib import Path

# typing: the Any type hint (the SDK's client and response objects are not typed here)
from typing import Any

# navigator: PROJECT_ROOT (and importing it loads .env before anything reads the key)
import navigator

# navigator.sizing: the fit table, computed in code and stored with the run
from navigator.sizing import fit_table

# --- Constants (every name below is used on the path its comment describes) ---
SMOKE_PREFIX = "mvn-smoke-"  # the ONLY names this script may create or delete
INDEX_A = "mvn-smoke-dense"  # current-style create, older-SDK-style calls
INDEX_B = "mvn-smoke-docs"  # document interface: the real project's path
INDEX_A2 = "mvn-smoke-legacy"  # created and driven in the older SDK style (pre-10.x)
DIMENSION = 768  # one candidate size; the real size is chosen when embedding models are compared
METRIC = "cosine"
DEPLOYMENT = {"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"}  # Starter's only region
NAMESPACES = ("smoke-topic-a", "smoke-topic-b")  # stand-ins for the two topic namespaces
RECORDS_PER_NAMESPACE = 10
SEED = 20261103  # fixed seed: the same synthetic vectors on every run
FRESHNESS_CAP_S = 120.0  # stop waiting for a write to become searchable after this long
POLL_INTERVAL_S = 2.0
RESULTS_PATH = navigator.PROJECT_ROOT / "results" / "pinecone_live_calls.json"
TIMING_NOTE = "home connection to us-east-1, not a benchmark"

# Field names in index B. `body` is the full-text field; `pub_type` and `year` are metadata fields
# (Pinecone indexes metadata automatically on first write; they are not declared in the schema).
DENSE_FIELD = "embedding"
# Fields the filter checks ask a search to return: by default a search returns only _id and _score,
# so a check that reads pub_type or year from the matches must request them explicitly.
FILTER_FIELDS = ["pub_type", "year"]
# Index of the document step h probes; it must not be one step e changes (0 and 1).
H_PROBE = 2
SPARSE_FIELD = "sparse"
TEXT_FIELD = "body"

# Patterns the sanitiser replaces in any text that goes into the record (error messages above all).
_SANITISE_RULES = [
    (re.compile(r"pcsk_\w+"), "<key>"),
    (re.compile(r"https?://\S+"), "<url>"),
    (re.compile(r"\b[\w.-]+\.pinecone\.io\b"), "<pinecone-host>"),
    (re.compile(r"[A-Za-z]:[\\/][^\s'\"]*"), "<path>"),
    (re.compile(r"(?:/[a-z])?/(?:Users|home)/[^\s'\"]*"), "<path>"),
]

# Patterns that must NOT appear in the finished record. Checked before writing; any hit aborts the write.
_LEAK_PATTERNS = {
    "api key": re.compile(r"pcsk_"),
    "pinecone host": re.compile(r"pinecone\.io"),
    "service host": re.compile(r"\bsvc\."),
    "local path": re.compile(r"[A-Za-z]:[\\/]|/(?:Users|home)/"),
}

# Words that would appear in synthetic body text, so the keyword search has something to match.
_VOCAB = ("insulin", "glucose", "liver", "fibrosis", "metformin", "trial", "review", "cohort", "dose", "outcome")


class SmokeError(Exception):
    """A failure that stops the run (as opposed to one call failing, which is recorded and skipped)."""


def sanitise(text: str) -> str:
    """Strip keys, URLs, Pinecone hosts and local paths from `text`, and cap its length."""
    for pattern, replacement in _SANITISE_RULES:
        text = pattern.sub(replacement, text)
    return text[:300]


def scan_for_leaks(serialised: str) -> list[str]:
    """Return the names of every leak pattern found in a serialised record (empty list = clean)."""
    return [name for name, pattern in _LEAK_PATTERNS.items() if pattern.search(serialised)]


def require_smoke_name(name: str) -> str:
    """Refuse any index name outside the smoke prefix, so this script can never touch a real index."""
    if not name.startswith(SMOKE_PREFIX):
        raise SmokeError(f"refusing to touch index {name!r}: only names starting {SMOKE_PREFIX!r} are allowed")
    return name


def write_record(record: dict, path: Path, overwrite: bool) -> None:
    """Write the run record as JSON, refusing to replace an existing one unless `overwrite` is set."""
    if path.exists() and not overwrite:
        raise SmokeError(f"{path.name} already exists; pass --overwrite to replace this measurement")
    serialised = json.dumps(record, indent=2, sort_keys=True)
    leaks = scan_for_leaks(serialised)
    if leaks:
        raise SmokeError(f"run record not written: it contains {', '.join(leaks)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialised + "\n", encoding="utf-8")


class Recorder:
    """Run each live call, time it, and record its outcome: ok, warn (worked with a warning) or fail."""

    def __init__(self) -> None:
        self.steps: list[dict] = []

    def call(self, index: str, step: str, call: str, fn: Callable[[], Any]) -> Any:
        """Run `fn`; record outcome and timing; return its result, or None when it failed."""
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = fn()
                error = None
            except Exception as exc:  # noqa: BLE001 - any failing call is a finding to record, not a crash
                result, error = None, f"{type(exc).__name__}: {sanitise(str(exc))}"
        elapsed = round(time.perf_counter() - started, 3)
        if error:
            outcome, detail = "fail", error
        elif caught:
            outcome = "warn"
            detail = "; ".join(sorted({f"{w.category.__name__}: {sanitise(str(w.message))}" for w in caught}))
        else:
            outcome, detail = "ok", ""
        self.steps.append(
            {"index": index, "step": step, "call": call, "outcome": outcome, "detail": detail, "elapsed_s": elapsed}
        )
        return result

    def note(self, index: str, step: str, finding: str, value: Any) -> None:
        """Record an observation (a measured value or a yes/no behaviour), separate from call outcomes."""
        self.steps.append({"index": index, "step": step, "finding": finding, "value": value})


# --- Synthetic data -------------------------------------------------------------------------------------


def unit_vector(rng: random.Random, dim: int = DIMENSION) -> list[float]:
    """A random vector scaled to length 1 (cosine similarity then equals the dot product)."""
    values = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = sum(v * v for v in values) ** 0.5
    return [v / norm for v in values]


def synthetic_documents(namespace: str, rng: random.Random) -> list[dict]:
    """Ten dummy documents for index B: vector, small sparse vector, keyword text, and metadata."""
    docs = []
    for i in range(RECORDS_PER_NAMESPACE):
        words = [_VOCAB[(i + k) % len(_VOCAB)] for k in range(3)]
        docs.append(
            {
                "_id": f"{namespace}-doc-{i}",
                DENSE_FIELD: unit_vector(rng),
                SPARSE_FIELD: {"indices": [i, i + 100], "values": [0.5, 0.25]},
                TEXT_FIELD: f"synthetic smoke record about {' '.join(words)}",
                "pub_type": "trial" if i % 2 == 0 else "review",
                "year": 2015 + i,
                "label": "original",
            }
        )
    return docs


# --- Index admin ----------------------------------------------------------------------------------------


def smoke_index_names(pc: Any) -> list[str]:
    """Names of every existing index that starts with the smoke prefix."""
    return sorted(ix.name for ix in pc.indexes.list() if ix.name.startswith(SMOKE_PREFIX))


def delete_index(pc: Any, name: str) -> None:
    """Delete one smoke index (the name guard runs first, every time)."""
    pc.indexes.delete(require_smoke_name(name))


def create_index_a(pc: Any) -> None:
    """Index A: one dense-vector field, current create call (`pc.indexes.create` with a schema)."""
    schema = {"fields": {DENSE_FIELD: {"type": "dense_vector", "dimension": DIMENSION, "metric": METRIC}}}
    pc.indexes.create(name=require_smoke_name(INDEX_A), schema=schema, deployment=DEPLOYMENT)


def create_index_a2(pc: Any, rec: "Recorder") -> bool:
    """Index A2: created in the older SDK style (pre-10.x), with the `create_index(dimension=..., spec=...)` call.

    Recorded as a call (not a run-stopping step): whether this older path still works is itself a finding.
    Returns True when the index was created, so the cleanup knows to delete it.
    """
    from pinecone import ServerlessSpec

    spec = ServerlessSpec(cloud=DEPLOYMENT["cloud"], region=DEPLOYMENT["region"])
    name = require_smoke_name(INDEX_A2)
    result = rec.call(
        "A2",
        "a",
        "create_index(dimension, metric, spec) [older create]",
        lambda: pc.create_index(name=name, spec=spec, dimension=DIMENSION, metric=METRIC),
    )
    return result is not None


def create_index_b(pc: Any) -> None:
    """Index B: dense + sparse + full-text fields (a hybrid index must declare its sparse field at creation)."""
    schema = {
        "fields": {
            DENSE_FIELD: {"type": "dense_vector", "dimension": DIMENSION, "metric": METRIC},
            SPARSE_FIELD: {"type": "sparse_vector"},
            TEXT_FIELD: {"type": "string", "full_text_search": {"language": "en"}},
        }
    }
    pc.indexes.create(name=require_smoke_name(INDEX_B), schema=schema, deployment=DEPLOYMENT)


# --- Indexes A and A2: the older SDK style (pre-10.x) ----------------------------------------------------------------


def run_index_a(pc: Any, rec: Recorder, rng: random.Random, name: str = INDEX_A, label: str = "A") -> None:
    """Steps a and b: the older-SDK-style calls (pre-10.x), on index A (current create) or A2 (older create)."""
    ix = rec.call(label, "a", "pc.Index(name) [older handle]", lambda: pc.Index(name))
    if ix is None:
        ix = rec.call(label, "a", "pc.index(name=...) [current handle]", lambda: pc.index(name=name))
    if ix is None:
        return
    vectors = [
        {"id": f"vec-{i}", "values": unit_vector(rng), "metadata": {"pub_type": "trial", "year": 2020 + i}}
        for i in range(RECORDS_PER_NAMESPACE)
    ]
    ns = NAMESPACES[0]
    upserted = rec.call(
        label, "a", "upsert(vectors)", lambda: ix.upsert(vectors=vectors, namespace=ns, show_progress=False)
    )
    query = vectors[0]["values"]
    # Waiting is pointless when the write was refused (run 1 waited out the full cap on index A).
    found = (
        _wait_until(lambda: _query_hits(ix, query, ns, include_metadata=False), FRESHNESS_CAP_S)
        if upserted is not None
        else "skipped: upsert failed"
    )
    rec.note(label, "a", "seconds until a vector upsert was queryable", found)
    plain = rec.call(label, "b", "query(include_metadata=False)", lambda: ix.query(vector=query, top_k=3, namespace=ns))
    rich = rec.call(
        label,
        "b",
        "query(include_metadata=True)",
        lambda: ix.query(vector=query, top_k=3, namespace=ns, include_metadata=True),
    )
    rec.note(label, "b", "metadata present without include_metadata", _first_metadata(plain) is not None)
    rec.note(label, "b", "metadata present with include_metadata", _first_metadata(rich) is not None)
    rec.call(label, "a", "fetch(ids)", lambda: ix.fetch(ids=["vec-0", "vec-1"], namespace=ns))
    rec.call(label, "a", "delete(ids)", lambda: ix.delete(ids=["vec-9"], namespace=ns))
    rec.call(label, "a", "describe_index_stats()", lambda: ix.describe_index_stats())


def _query_hits(ix: Any, vector: list[float], namespace: str, include_metadata: bool) -> bool:
    """True once a query in `namespace` returns at least one match (used to measure freshness)."""
    response = ix.query(vector=vector, top_k=1, namespace=namespace, include_metadata=include_metadata)
    return bool(getattr(response, "matches", None))


def _first_metadata(response: Any) -> Any:
    """The metadata of the first match, or None (also None when the call itself failed)."""
    matches = getattr(response, "matches", None) or []
    return getattr(matches[0], "metadata", None) if matches else None


# --- Index B: the document interface (the real project's path) ------------------------------------------


def run_index_b(pc: Any, rec: Recorder, rng: random.Random) -> None:
    """Steps c to h on the document index."""
    ix = rec.call("B", "c", "pc.index(name=...)", lambda: pc.index(name=INDEX_B))
    if ix is None:
        return
    docs = {ns: synthetic_documents(ns, rng) for ns in NAMESPACES}
    for ns in NAMESPACES:
        rec.call(
            "B", "c", f"documents.upsert [{ns}]", lambda ns=ns: ix.documents.upsert(namespace=ns, documents=docs[ns])
        )
    ns_a, ns_b = NAMESPACES
    probe = docs[ns_a][0]

    # c. freshness: how long until a write is searchable (eventually consistent).
    wait = _wait_until(lambda: _top_id(_dense_search(ix, ns_a, probe[DENSE_FIELD], 1)) == probe["_id"], FRESHNESS_CAP_S)
    rec.note("B", "c", "seconds until a document upsert was searchable (None = not within cap)", wait)
    # The other namespace also has to be searchable before isolation is tested.
    _wait_until(lambda: bool(_ids(_dense_search(ix, ns_b, docs[ns_b][0][DENSE_FIELD], 1))), FRESHNESS_CAP_S)

    # d. filters and namespace isolation.
    eq = rec.call(
        "B",
        "d",
        "documents.search filter $eq",
        lambda: _dense_search(
            ix, ns_a, probe[DENSE_FIELD], 10, filter={"pub_type": {"$eq": "trial"}}, include_fields=FILTER_FIELDS
        ),
    )
    rec.note("B", "d", "$eq filter returned only matching records", _all_field(eq, "pub_type", {"trial"}))
    within = rec.call(
        "B",
        "d",
        "documents.search filter $in",
        lambda: _dense_search(ix, ns_a, probe[DENSE_FIELD], 10, filter={"pub_type": {"$in": ["trial", "review"]}}),
    )
    rec.note("B", "d", "$in filter result count", len(_ids(within)))
    year = rec.call(
        "B",
        "d",
        "documents.search filter numeric range",
        lambda: _dense_search(
            ix,
            ns_a,
            probe[DENSE_FIELD],
            10,
            filter={"year": {"$gte": 2018, "$lte": 2020}},
            include_fields=FILTER_FIELDS,
        ),
    )
    rec.note("B", "d", "range filter returned only years 2018 to 2020", _all_field(year, "year", {2018, 2019, 2020}))
    other = rec.call(
        "B", "d", "documents.search other namespace", lambda: _dense_search(ix, ns_b, probe[DENSE_FIELD], 10)
    )
    rec.note(
        "B",
        "d",
        "namespace isolation held (no ids from the other namespace)",
        bool(_ids(other)) and not any(i.startswith(ns_a) for i in _ids(other)),
    )

    # e. overwrite (whole record replaced) and partial update (does it merge?).
    replaced = {
        "_id": probe["_id"],
        DENSE_FIELD: probe[DENSE_FIELD],
        TEXT_FIELD: probe[TEXT_FIELD],
        "label": "replaced",
    }
    rec.call(
        "B",
        "e",
        "documents.upsert overwrite (fields dropped)",
        lambda: ix.documents.upsert(namespace=ns_a, documents=[replaced]),
    )
    target = docs[ns_a][1]
    rec.call(
        "B",
        "e",
        "documents.update one field",
        lambda: ix.documents.update(namespace=ns_a, documents=[{"_id": target["_id"], "label": "updated"}]),
    )
    over_doc = _wait_for_field(ix, ns_a, probe["_id"], "label", "replaced")
    upd_doc = _wait_for_field(ix, ns_a, target["_id"], "label", "updated")
    rec.note(
        "B",
        "e",
        "overwrite removed fields not re-sent (pub_type gone)",
        None if over_doc is None else over_doc.get("pub_type") is None,
    )
    rec.note(
        "B",
        "e",
        "update merged (untouched pub_type kept)",
        None if upd_doc is None else upd_doc.get("pub_type") == target["pub_type"],
    )

    # f. deletion protection default, delete by id, stats before and after.
    described = rec.call("B", "f", "indexes.describe", lambda: pc.indexes.describe(INDEX_B))
    rec.note("B", "f", "deletion_protection default", getattr(described, "deletion_protection", None))
    before = rec.call("B", "f", "describe_index_stats (before delete)", lambda: ix.describe_index_stats())
    rec.call(
        "B", "f", "documents.delete by id", lambda: ix.documents.delete(namespace=ns_b, ids=[docs[ns_b][9]["_id"]])
    )
    gone = _wait_until(
        lambda: docs[ns_b][9]["_id"] not in _ids(_fetch(ix, ns_b, [docs[ns_b][9]["_id"]])), FRESHNESS_CAP_S
    )
    rec.note("B", "f", "seconds until a deleted document stopped being fetchable", gone)
    after = rec.call("B", "f", "describe_index_stats (after delete)", lambda: ix.describe_index_stats())
    rec.note("B", "f", "record count before / after delete", [_total_count(before), _total_count(after)])

    # g. the three scoring methods, one search each; dense and text in ONE call is expected to be refused.
    rec.call("B", "g", "documents.search by dense vector", lambda: _dense_search(ix, ns_a, probe[DENSE_FIELD], 3))
    rec.call(
        "B",
        "g",
        "documents.search by sparse vector",
        lambda: ix.documents.search(
            namespace=ns_a,
            top_k=3,
            score_by=[
                {
                    "type": "sparse_vector",
                    "field": SPARSE_FIELD,
                    "sparse_values": {"indices": [2, 102], "values": [0.5, 0.25]},
                }
            ],
        ),
    )
    text = rec.call(
        "B",
        "g",
        "documents.search by text (BM25)",
        lambda: ix.documents.search(
            namespace=ns_a, top_k=3, score_by=[{"type": "text", "fields": [TEXT_FIELD], "query": "metformin"}]
        ),
    )
    rec.note("B", "g", "text search returned matches", bool(_ids(text)))
    fused = rec.call(
        "B",
        "g",
        "documents.search dense + text in one call (expected refusal)",
        lambda: ix.documents.search(
            namespace=ns_a,
            top_k=3,
            score_by=[
                {"type": "dense_vector", "field": DENSE_FIELD, "values": probe[DENSE_FIELD]},
                {"type": "text", "fields": [TEXT_FIELD], "query": "metformin"},
            ],
        ),
    )
    rec.note("B", "g", "dense + text fused in one call was refused", fused is None)

    # h. which fields a search returns (the egress lever). Probe with a document that step e did NOT
    # touch: e overwrote docs[0] (dropping pub_type) and updated docs[1], so either would mislead here.
    untouched = docs[ns_a][H_PROBE]
    bare = rec.call(
        "B", "h", "documents.search default include_fields", lambda: _dense_search(ix, ns_a, untouched[DENSE_FIELD], 1)
    )
    named = rec.call(
        "B",
        "h",
        "documents.search include_fields=['pub_type']",
        lambda: _dense_search(ix, ns_a, untouched[DENSE_FIELD], 1, include_fields=["pub_type"]),
    )
    rec.note("B", "h", "probe document was the top match", _top_id(bare) == untouched["_id"])
    rec.note("B", "h", "default returns only id and score (no pub_type)", _first_field(bare, "pub_type") is None)
    rec.note("B", "h", "named field returned when asked", _first_field(named, "pub_type") is not None)


def _dense_search(ix: Any, namespace: str, vector: list[float], top_k: int, **kwargs: Any) -> Any:
    """One dense-vector search through the document interface."""
    return ix.documents.search(
        namespace=namespace,
        top_k=top_k,
        score_by=[{"type": "dense_vector", "field": DENSE_FIELD, "values": vector}],
        **kwargs,
    )


def _fetch(ix: Any, namespace: str, ids: list[str]) -> Any:
    return ix.documents.fetch(namespace=namespace, ids=ids)


def _ids(response: Any) -> list[str]:
    """IDs from a search (matches) or fetch (documents dict) response; [] for a failed call."""
    if response is None:
        return []
    matches = getattr(response, "matches", None)
    if matches is not None:
        return [m.id for m in matches]
    return list((getattr(response, "documents", None) or {}).keys())


def _top_id(response: Any) -> str | None:
    ids = _ids(response)
    return ids[0] if ids else None


def _first_field(response: Any, field: str) -> Any:
    matches = getattr(response, "matches", None) or []
    return matches[0].get(field) if matches else None


def _all_field(response: Any, field: str, allowed: set) -> bool | None:
    """True when every match's `field` is in `allowed`; None when the search failed or returned nothing."""
    matches = getattr(response, "matches", None) or []
    if not matches:
        return None
    return all(m.get(field) in allowed for m in matches)


def _wait_for_field(ix: Any, namespace: str, doc_id: str, field: str, expected: Any) -> Any:
    """Poll a fetch until `field` equals `expected` (writes are asynchronous); return the document or None."""
    holder: dict = {}

    def check() -> bool:
        docs = getattr(_fetch(ix, namespace, [doc_id]), "documents", None) or {}
        doc = docs.get(doc_id)
        holder["doc"] = doc
        return doc is not None and doc.get(field) == expected

    return holder.get("doc") if _wait_until(check, FRESHNESS_CAP_S) is not None else None


def _total_count(stats: Any) -> Any:
    return getattr(stats, "total_vector_count", None) if stats is not None else None


def _wait_until(check: Callable[[], bool], cap_s: float) -> float | None:
    """Poll `check` until it is true; return seconds waited, or None if the cap passed first.

    A check that raises counts as "not yet" (a just-created index can briefly refuse reads).
    """
    started = time.monotonic()
    while True:
        try:
            if check():
                return round(time.monotonic() - started, 1)
        except Exception:  # noqa: BLE001, S110 - a check that raises means "not ready yet"; keep polling
            pass
        if time.monotonic() - started >= cap_s:
            return None
        time.sleep(POLL_INTERVAL_S)


# --- Entry point -----------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pinecone live-call smoke on throwaway mvn-smoke- indexes.")
    parser.add_argument("--fresh", action="store_true", help="delete leftover smoke indexes first")
    parser.add_argument("--keep", action="store_true", help="do not delete the smoke indexes at the end")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing run record")
    return parser.parse_args(argv)


def default_client_factory(api_key: str) -> Any:
    """Build the real Pinecone client (imported here so offline tests never need it)."""
    from pinecone import Pinecone

    return Pinecone(api_key=api_key)


def main(
    argv: list[str] | None = None,
    client_factory: Callable[[str], Any] = default_client_factory,
    results_path: Path = RESULTS_PATH,
) -> int:
    """Run the smoke; return a process exit code (0 = complete, 1 = aborted, 2 = could not start)."""
    args = parse_args(argv)

    # Checks that need no network come first, so a refused run costs nothing.
    if results_path.exists() and not args.overwrite:
        print(f"{results_path.name} already exists; pass --overwrite to replace this measurement.", file=sys.stderr)
        return 2
    api_key = os.environ.get("PINECONE_API_KEY", "").strip()
    if not api_key:
        print("PINECONE_API_KEY is not set. Copy .env.example to .env and add your key.", file=sys.stderr)
        return 2

    pc = client_factory(api_key)
    rec = Recorder()
    rng = random.Random(SEED)
    record: dict = {
        "schema_version": 1,
        "run_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sdk_version": _sdk_version(),
        "region": f"{DEPLOYMENT['cloud']} {DEPLOYMENT['region']}",
        "timing_note": TIMING_NOTE,
        "dimension": DIMENSION,
        "fit_table": fit_table(),
    }
    created: list[str] = []
    status, exit_code = "complete", 0
    try:
        leftovers = smoke_index_names(pc)
        if leftovers and not args.fresh:
            raise SmokeError(f"smoke indexes already exist ({', '.join(leftovers)}); pass --fresh to delete them first")
        for name in leftovers:
            delete_index(pc, name)
        create_index_a(pc)
        created.append(INDEX_A)
        run_index_a(pc, rec, rng)
        if create_index_a2(pc, rec):
            created.append(INDEX_A2)
            run_index_a(pc, rec, rng, name=INDEX_A2, label="A2")
        create_index_b(pc)
        created.append(INDEX_B)
        run_index_b(pc, rec, rng)
    except Exception as exc:  # noqa: BLE001 - any stop is recorded, then the cleanup below always runs
        status, exit_code = "aborted", 1
        record["abort_reason"] = f"{type(exc).__name__}: {sanitise(str(exc))}"
        print(f"Run stopped: {record['abort_reason']}", file=sys.stderr)
    finally:
        if not args.keep:
            for name in created:
                try:
                    delete_index(pc, name)
                except Exception as exc:  # noqa: BLE001 - keep deleting the rest; report what could not be deleted
                    print(f"Could not delete {name}: {type(exc).__name__}: {sanitise(str(exc))}", file=sys.stderr)
                    exit_code = 1
        try:
            record["indexes_left_after"] = smoke_index_names(pc)
        except Exception as exc:  # noqa: BLE001 - the final listing is evidence, never a reason to crash
            record["indexes_left_after"] = f"unknown ({type(exc).__name__})"

    record["status"] = status
    record["steps"] = rec.steps
    try:
        write_record(record, results_path, args.overwrite)
    except SmokeError as exc:
        print(f"Run record not written: {exc}", file=sys.stderr)
        return 1
    _print_report(record)
    return exit_code


def _sdk_version() -> str:
    try:
        from pinecone import __version__

        return __version__
    except Exception:  # noqa: BLE001 - a missing version string must not stop the run
        return "unknown"


def _print_report(record: dict) -> None:
    """A short human-readable report of the run (the JSON record holds the full detail)."""
    print(f"Pinecone smoke: {record['status']} (SDK {record['sdk_version']}, {record['region']})")
    for step in record["steps"]:
        if "call" in step:
            extra = f"  [{step['detail']}]" if step["detail"] else ""
            print(
                f"  {step['index']}.{step['step']} {step['outcome']:<4} {step['call']} ({step['elapsed_s']} s){extra}"
            )
        else:
            print(f"  {step['index']}.{step['step']} note {step['finding']}: {step['value']}")
    print(f"Smoke indexes left afterwards: {record['indexes_left_after']}")


if __name__ == "__main__":
    sys.exit(main())
