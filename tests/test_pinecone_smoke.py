"""Offline tests for the Pinecone smoke script: every safety rule is proved without a network or a key.

A stand-in client (`StubPinecone`) records what the script asks Pinecone to do. It can be told to fail
at a chosen point, which is how the "delete both indexes on any error" rule is proved.
"""

# json: read back the run record the script writes
import json

# types: SimpleNamespace builds tiny stand-in response objects (attribute access, like the SDK's)
from types import SimpleNamespace

# pytest: fixtures (tmp_path, monkeypatch, capsys) and assertions
import pytest

# the module under test
from navigator import pinecone_smoke as smoke


class StubIndexes:
    """Stand-in for `pc.indexes`: create / delete / list / describe, with an optional planted failure."""

    def __init__(self, existing=(), fail_create=None):
        self.names = list(existing)
        self.fail_create = fail_create
        self.deleted = []

    def list(self):
        return [SimpleNamespace(name=n) for n in self.names]

    def create(self, name, schema, deployment):
        if name == self.fail_create:
            raise RuntimeError("planted create failure at https://abc-123.svc.aped-1.pinecone.io")
        self.names.append(name)

    def delete(self, name):
        self.deleted.append(name)
        self.names.remove(name)

    def describe(self, name):
        return SimpleNamespace(deletion_protection="disabled")


class StubPinecone:
    """Stand-in client. Data-plane calls return empty results (enough to exercise the control flow)."""

    def __init__(self, **kwargs):
        self.indexes = StubIndexes(**kwargs)

    def create_index(self, name, spec=None, dimension=None, metric=None):
        """The older create call (index A2) lands in the same stub index list."""
        self.indexes.create(name=name, schema=None, deployment=None)
        return SimpleNamespace(name=name)

    def _handle(self, *args, **kwargs):
        empty = SimpleNamespace(matches=[], documents={}, total_vector_count=0)
        docs = SimpleNamespace(
            upsert=lambda **k: None,
            update=lambda **k: None,
            delete=lambda **k: None,
            search=lambda **k: empty,
            fetch=lambda **k: empty,
        )
        return SimpleNamespace(
            documents=docs,
            upsert=lambda **k: None,
            query=lambda **k: empty,
            fetch=lambda **k: empty,
            delete=lambda **k: None,
            describe_index_stats=lambda **k: empty,
        )

    Index = _handle  # older handle
    index = _handle  # current handle


@pytest.fixture
def fast(monkeypatch):
    """Make every poll give up at once, so offline runs take milliseconds, and set a dummy key."""
    monkeypatch.setattr(smoke, "FRESHNESS_CAP_S", 0.0)
    monkeypatch.setattr(smoke, "POLL_INTERVAL_S", 0.0)
    monkeypatch.setenv("PINECONE_API_KEY", "dummy-offline-key")


def run(tmp_path, stub, *flags):
    """Run main() against a stub client; return (exit code, results path)."""
    path = tmp_path / "results" / "run.json"
    code = smoke.main(list(flags), client_factory=lambda key: stub, results_path=path)
    return code, path


def test_missing_key_gives_one_clear_message(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    called = []
    code = smoke.main([], client_factory=lambda key: called.append(key), results_path=tmp_path / "r.json")
    err = capsys.readouterr().err
    assert code == 2
    assert "PINECONE_API_KEY is not set" in err
    assert "Traceback" not in err
    assert called == []  # no client was built, so nothing touched the network


def test_name_guard_refuses_non_smoke_index():
    with pytest.raises(smoke.SmokeError):
        smoke.require_smoke_name("medical-vectordb-navigator-prod")
    assert smoke.require_smoke_name("mvn-smoke-x") == "mvn-smoke-x"


def test_delete_goes_through_the_guard():
    stub = StubPinecone(existing=["real-index"])
    with pytest.raises(smoke.SmokeError):
        smoke.delete_index(stub, "real-index")
    assert stub.indexes.deleted == []


def test_teardown_deletes_both_indexes_when_a_run_fails_midway(tmp_path, fast):
    # Index B's creation fails after A exists: A must still be deleted, and the run reports "aborted".
    stub = StubPinecone(fail_create=smoke.INDEX_B)
    code, path = run(tmp_path, stub)
    assert code == 1
    assert stub.indexes.deleted == [smoke.INDEX_A, smoke.INDEX_A2]
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["status"] == "aborted"
    assert record["indexes_left_after"] == []
    assert "pinecone.io" not in record["abort_reason"]  # the planted host URL was sanitised away


def test_complete_run_deletes_both_and_writes_a_clean_record(tmp_path, fast):
    stub = StubPinecone()
    code, path = run(tmp_path, stub)
    assert code == 0
    assert sorted(stub.indexes.deleted) == sorted([smoke.INDEX_A, smoke.INDEX_A2, smoke.INDEX_B])
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["status"] == "complete"
    assert record["indexes_left_after"] == []
    assert {"schema_version", "run_utc", "sdk_version", "region", "timing_note", "fit_table", "steps"} <= set(record)
    assert all(("call" in s) or ("finding" in s) for s in record["steps"])


def test_keep_flag_leaves_indexes(tmp_path, fast):
    stub = StubPinecone()
    code, _ = run(tmp_path, stub, "--keep")
    assert code == 0
    assert stub.indexes.deleted == []
    assert sorted(stub.indexes.names) == sorted([smoke.INDEX_A, smoke.INDEX_A2, smoke.INDEX_B])


def test_existing_smoke_index_stops_the_run(tmp_path, fast):
    stub = StubPinecone(existing=[smoke.INDEX_A])
    code, path = run(tmp_path, stub)
    assert code == 1
    assert stub.indexes.deleted == []  # the leftover is NOT deleted without --fresh
    assert "already exist" in json.loads(path.read_text(encoding="utf-8"))["abort_reason"]


def test_fresh_flag_deletes_leftovers_first(tmp_path, fast):
    stub = StubPinecone(existing=[smoke.INDEX_A])
    code, _ = run(tmp_path, stub, "--fresh")
    assert code == 0
    assert stub.indexes.deleted[0] == smoke.INDEX_A


def test_existing_record_is_never_overwritten_without_flag(tmp_path, fast):
    path = tmp_path / "results" / "run.json"
    path.parent.mkdir(parents=True)
    path.write_text("measured", encoding="utf-8")
    built = []
    code = smoke.main([], client_factory=lambda key: built.append(key), results_path=path)
    assert code == 2
    assert path.read_text(encoding="utf-8") == "measured"
    assert built == []  # refused before any client was built
    with pytest.raises(smoke.SmokeError):
        smoke.write_record({"a": 1}, path, overwrite=False)


@pytest.mark.parametrize(
    "planted, leak",
    [
        ("pcsk_ABC123secret", "api key"),
        ("abc-123.svc.aped-1.pinecone.io", "pinecone host"),
        ("host svc.example", "service host"),
        ("C:\\Users\\someone\\project", "local path"),
        ("/c/Users/someone/project", "local path"),
    ],
)
def test_leak_scan_catches_each_planted_pattern(planted, leak):
    assert leak in smoke.scan_for_leaks(json.dumps({"detail": planted}))


def test_record_with_a_leak_is_not_written(tmp_path):
    path = tmp_path / "r.json"
    with pytest.raises(smoke.SmokeError):
        smoke.write_record({"detail": "pcsk_planted"}, path, overwrite=False)
    assert not path.exists()


def test_sanitiser_strips_hosts_urls_keys_and_paths():
    raw = (
        "403 at https://mvn-smoke-docs-abc123.svc.aped-1.pinecone.io/documents key pcsk_XYZ "
        "file C:\\Users\\someone\\x.py and /c/Users/someone/y.py"
    )
    clean = smoke.sanitise(raw)
    assert smoke.scan_for_leaks(clean) == []
    assert "403" in clean  # the useful part of the message survives


def test_recorder_marks_ok_warn_and_fail():
    import warnings

    rec = smoke.Recorder()

    def warns():
        warnings.warn("old call", DeprecationWarning)
        return 1

    def fails():
        raise ValueError("boom at https://x.pinecone.io")

    assert rec.call("A", "a", "ok", lambda: 1) == 1
    assert rec.call("A", "a", "warn", warns) == 1
    assert rec.call("A", "a", "fail", fails) is None
    assert [s["outcome"] for s in rec.steps] == ["ok", "warn", "fail"]
    assert "pinecone.io" not in rec.steps[2]["detail"]


def test_synthetic_vectors_are_unit_length_and_seeded():
    import random

    a = smoke.unit_vector(random.Random(1))
    b = smoke.unit_vector(random.Random(1))
    assert a == b  # same seed, same data on every run
    assert len(a) == smoke.DIMENSION
    assert abs(sum(v * v for v in a) - 1.0) < 1e-9


class RecordingPinecone(StubPinecone):
    """A stub that also records every documents.search call, to check what the script asks for."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.searches = []

    def _handle(self, *args, **kwargs):
        handle = super()._handle(*args, **kwargs)
        empty = SimpleNamespace(matches=[], documents={}, total_vector_count=0)

        def search(**k):
            self.searches.append(k)
            return empty

        handle.documents.search = search
        return handle

    Index = _handle
    index = _handle


def test_filter_checks_request_the_fields_they_read(tmp_path, fast):
    # Regression (live run 1): a search returns only _id and _score by default, so a filter check that
    # reads pub_type or year from the matches must ask for those fields, or it reports a false "failed".
    stub = RecordingPinecone()
    run(tmp_path, stub)
    filtered = [
        s for s in stub.searches if s.get("filter") and ("$eq" in str(s["filter"]) or "$gte" in str(s["filter"]))
    ]
    assert len(filtered) == 2
    assert all(set(smoke.FILTER_FIELDS) <= set(s.get("include_fields") or []) for s in filtered)


def test_field_return_check_probes_a_document_step_e_leaves_alone():
    # Regression (live run 1): step e overwrites document 0 (dropping pub_type) and updates document 1,
    # so the include_fields check must probe a different document.
    assert smoke.H_PROBE not in (0, 1)
    assert smoke.H_PROBE < smoke.RECORDS_PER_NAMESPACE


def test_text_clause_uses_fields_list(tmp_path, fast):
    # The SDK deprecates `field` on text clauses in favour of `fields=[...]` (warned in live run 1).
    stub = RecordingPinecone()
    run(tmp_path, stub)
    text_clauses = [c for s in stub.searches for c in s["score_by"] if c.get("type") == "text"]
    assert text_clauses
    assert all("fields" in c and "field" not in c for c in text_clauses)


def test_a2_create_failure_is_a_finding_not_a_stop(tmp_path, fast):
    # If the older create call is refused, the run records it and carries on to index B.
    stub = StubPinecone(fail_create=smoke.INDEX_A2)
    code, path = run(tmp_path, stub)
    assert code == 0
    record = json.loads(path.read_text(encoding="utf-8"))
    a2 = [s for s in record["steps"] if s.get("index") == "A2" and "call" in s]
    assert a2 and a2[0]["outcome"] == "fail"
    assert sorted(stub.indexes.deleted) == sorted([smoke.INDEX_A, smoke.INDEX_B])


def test_a2_name_passes_the_guard():
    assert smoke.require_smoke_name(smoke.INDEX_A2) == smoke.INDEX_A2
