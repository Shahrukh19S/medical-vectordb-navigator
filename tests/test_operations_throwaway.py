"""Tests for navigator/operations/throwaway_index_check.py. Offline: the live path runs against an in-memory fake.

The fake mimics the parts of Pinecone the check uses: an index handle with a documents API (upsert, update by ids or by
filter, delete by ids or filter, fetch by ids or filter), a record count, namespace calls, and a client that creates,
lists, describes, deletes and reports the existence of indexes. Writes land at once (the real service lands them a moment
later; the check's polling is replaced by an immediate check). What the tests prove: the guards, the sample, the estimate,
the comparison rules, every step of a good run, that a failing step still deletes the throwaway, and that the real index
handle is only ever read.
"""

# copy/json: build variations of a fake's data; types.SimpleNamespace: response objects
import copy
import json
from types import SimpleNamespace

import pytest

import navigator
from navigator import retrieval as cfg
from navigator.operations import throwaway_index_check as t

NS = cfg.NAMESPACE


def doc(doc_id, pmcid, text="body", licence="cc-by"):
    return {
        "_id": doc_id,
        cfg.DENSE_FIELD: [0.25, -0.5, 0.125],
        cfg.TEXT_FIELD: text,
        "pmcid": pmcid,
        "licence_family": licence,
        "year": 2020,
    }


def prepared():
    docs = [
        doc("a1", "A"),
        doc("a2", "A"),
        doc("a3", "A"),
        doc("b1", "B"),
        doc("b2", "B"),
        doc("c1", "C"),
        doc("c2", "C"),
    ]
    sparse = {d["_id"]: {"indices": [1, 5], "values": [0.5, 0.25]} for d in docs}
    sample = {
        "chunks": 7,
        "chunks_per_article": {"A": 3, "B": 2, "C": 2},
        "roles": {
            "licence_correction": "A",
            "withdrawn": "B",
            "chunk_deleted_by_id": "c1",
            "chunk_deleted_article": "C",
        },
    }
    return {"sample": sample, "docs": docs, "sparse": sparse}


def matches(document, filt):
    return all(document.get(field) == cond["$eq"] for field, cond in filt.items())


class FakeDocuments:
    def __init__(self, store, fail_on=None):
        self.store, self.fail_on, self.calls = store, fail_on, []

    def upsert(self, *, namespace, documents):
        self.calls.append("upsert")
        if self.fail_on == "upsert":
            raise RuntimeError("upsert refused")
        for d in documents:
            self.store[d["_id"]] = {**self.store.get(d["_id"], {}), **copy.deepcopy(d)}
        return SimpleNamespace(upserted_count=len(documents))

    def update(self, *, namespace, documents=None, filter=None, set_fields=None):
        self.calls.append("update")
        if documents is not None:
            for patch in documents:
                if patch["_id"] in self.store:
                    self.store[patch["_id"]].update({k: v for k, v in patch.items() if k != "_id"})
        else:
            for d in self.store.values():
                if matches(d, filter):
                    d.update(set_fields)

    def delete(self, *, namespace, ids=None, filter=None):
        self.calls.append("delete")
        for i in list(self.store):
            if (ids is not None and i in ids) or (filter is not None and matches(self.store[i], filter)):
                del self.store[i]

    def fetch(self, *, namespace, ids=None, filter=None, pagination_token=None):
        self.calls.append("fetch")
        if ids is not None:
            found = {i: copy.deepcopy(self.store[i]) for i in ids if i in self.store}
        else:
            found = {i: copy.deepcopy(d) for i, d in self.store.items() if matches(d, filter)}
        return SimpleNamespace(documents=found, pagination=None)


class FakeIndex:
    def __init__(self, store=None, fail_on=None):
        self.store = {} if store is None else store
        self.documents = FakeDocuments(self.store, fail_on)

    def describe_index_stats(self):
        namespaces = {NS: {"vector_count": len(self.store)}} if self.store else {}
        return SimpleNamespace(namespaces=namespaces)

    def describe_namespace(self, *, name):
        return SimpleNamespace(record_count=len(self.store))

    def delete_namespace(self, *, name):
        self.store.clear()


class FakeIndexes:
    def __init__(self, existing=()):
        self.names = list(existing)
        self.created, self.deleted = [], []

    def list(self):
        return [SimpleNamespace(name=n) for n in self.names]

    def create(self, **kwargs):
        self.created.append(kwargs)
        self.names.append(kwargs["name"])

    def describe(self, name):
        return SimpleNamespace(status={"ready": True})

    def exists(self, name):
        return name in self.names

    def delete(self, name):
        self.deleted.append(name)
        self.names.remove(name)


class FakeClient:
    def __init__(self, throwaway, existing=()):
        self.indexes = FakeIndexes(existing)
        self.throwaway = throwaway

    def index(self, name):
        return self.throwaway


def immediate(check, *args, **kwargs):
    """Replaces the polling: one look, no waiting."""
    return 0.0 if check() else None


def real_index_for(prep):
    full = {d["_id"]: {**copy.deepcopy(d), cfg.SPARSE_FIELD: prep["sparse"][d["_id"]]} for d in prep["docs"]}
    return FakeIndex(full)


def run(prep=None, throwaway=None, real=None, existing=()):
    prep = prep or prepared()
    throwaway = throwaway or FakeIndex()
    real = real or real_index_for(prep)
    pc = FakeClient(throwaway, existing)
    return t.run_live(pc, real, prep, wait_fn=immediate), pc, throwaway, real


# --- the guards -------------------------------------------------------------------------------------------------------


def test_the_name_guard_refuses_the_real_index_and_every_other_name():
    with pytest.raises(t.ThrowawayError, match="real index"):
        t.require_throwaway_name(cfg.INDEX_NAME)
    with pytest.raises(t.ThrowawayError, match="only name allowed"):
        t.require_throwaway_name("something-else")
    assert t.require_throwaway_name(t.THROWAWAY_NAME) == t.THROWAWAY_NAME
    assert t.THROWAWAY_NAME != cfg.INDEX_NAME


def test_a_leftover_throwaway_stops_the_run_before_anything_is_created():
    result, pc, _, _ = run(existing=[cfg.INDEX_NAME, t.THROWAWAY_NAME])
    assert not result["passed"] and result["steps"][0]["step"] == "guards" and not result["steps"][0]["ok"]
    assert (
        pc.indexes.created == [] and pc.indexes.deleted == []
    )  # nothing created, so nothing to delete (and the leftover stays)


def test_a_full_project_stops_the_run():
    result, pc, _, _ = run(existing=[f"idx{i}" for i in range(t.STARTER_INDEX_LIMIT)])
    assert not result["passed"] and pc.indexes.created == []


# --- the sample ---------------------------------------------------------------------------------------------------------


def synthetic_corpus():
    chunks, articles = [], {}
    for n in range(40):
        pmcid = f"P{n}"
        articles[pmcid] = {"topic": "alpha" if n % 2 else "beta"}
        count = 8 + (n % 25)  # 8..32 chunks: some too small, some too large
        chunks += [{"id": f"{pmcid}-{k}", "pmcid": pmcid} for k in range(count)]
    return chunks, articles


def test_the_sample_is_whole_articles_six_per_topic_under_the_cap_and_repeatable():
    chunks, articles = synthetic_corpus()
    one = t.choose_sample(chunks, articles)
    two = t.choose_sample(list(reversed(chunks)), articles)  # file order must not change the draw
    assert one["topics"] == two["topics"] and one["roles"]["withdrawn"] == two["roles"]["withdrawn"]
    assert [len(v) for v in one["topics"].values()] == [6, 6] and set(one["topics"]) == {"alpha", "beta"}
    per = t.chunks_by_article(chunks)
    assert all(t.MIN_CHUNKS <= len(per[p]) <= t.MAX_CHUNKS for p in one["pmcids"])
    assert one["chunks"] == sum(len(per[p]) for p in one["pmcids"]) <= t.CHUNK_CAP
    assert t.choose_sample(chunks, articles, seed=1)["topics"] != one["topics"]  # the seed matters


def test_the_roles_are_three_different_articles_and_the_deleted_chunk_belongs_to_the_third():
    chunks, articles = synthetic_corpus()
    sample = t.choose_sample(chunks, articles)
    roles = sample["roles"]
    assert len({roles["licence_correction"], roles["withdrawn"], roles["chunk_deleted_article"]}) == 3
    assert roles["chunk_deleted_by_id"] in t.chunks_by_article(chunks)[roles["chunk_deleted_article"]]


def test_too_few_eligible_articles_is_refused():
    chunks, articles = synthetic_corpus()
    with pytest.raises(t.ThrowawayError, match="too few"):
        t.choose_sample(chunks, articles, per_topic=50)


def test_the_expected_counts_drop_by_exactly_what_each_delete_removes():
    assert t.expected_counts(prepared()["sample"]) == {
        "after_ingest": 7,
        "after_withdrawal": 5,
        "after_chunk_delete": 4,
    }


# --- the estimate ---------------------------------------------------------------------------------------------------------


def test_the_write_unit_estimate_has_every_step_totals_and_pays_more_for_an_overwrite():
    prep = prepared()
    estimate = t.estimate_write_units(prep["docs"], prep["sparse"])
    steps = estimate["steps"]
    assert sum(steps.values()) == estimate["total"] and steps["delete_namespace"] == 5
    assert steps["upsert_again"] >= steps["upsert"] and steps["sparse_fill_again"] >= steps["sparse_fill"]
    assert all(v >= t.WRITE_UNIT_MIN for v in steps.values())  # the per-request minimum
    assert "INFERRED" in estimate["basis"]


# --- the comparison rules -----------------------------------------------------------------------------------------------


def stored(prep):
    return {d["_id"]: {**d, cfg.SPARSE_FIELD: prep["sparse"][d["_id"]]} for d in prep["docs"]}


def test_identical_documents_compare_identical_and_tiny_float_noise_is_inside_the_tolerance():
    left = stored(prepared())
    right = copy.deepcopy(left)
    right["a1"][cfg.DENSE_FIELD][0] += t.DENSE_TOLERANCE / 10
    result = t.compare_documents(left, right)
    assert result["identical"] and 0 < result["max_dense_difference"] < t.DENSE_TOLERANCE


def test_a_dense_difference_over_the_tolerance_is_reported():
    left = stored(prepared())
    right = copy.deepcopy(left)
    right["a1"][cfg.DENSE_FIELD][0] += 0.01
    assert not t.compare_documents(left, right)["identical"]


def test_text_metadata_sparse_words_and_ids_must_match_exactly():
    left = stored(prepared())
    for mutate in (
        lambda d: d["a1"].update({cfg.TEXT_FIELD: "other"}),
        lambda d: d["a1"].update({"year": 1999}),
        lambda d: d["a1"].update({cfg.SPARSE_FIELD: {"indices": [1, 6], "values": [0.5, 0.25]}}),
        lambda d: d["a1"].update({cfg.SPARSE_FIELD: {"indices": [1, 5], "values": [0.5, 0.3]}}),
        lambda d: d.pop("a2"),
        lambda d: d["a1"].pop("licence_family"),
    ):
        right = copy.deepcopy(left)
        mutate(right)
        result = t.compare_documents(left, right)
        assert not result["identical"] and result["problem_count"] >= 1, mutate


def test_sdk_objects_are_turned_into_plain_data():
    class Model:
        def to_dict(self):
            return {"a": 1}

    assert t.as_plain({"x": Model(), "y": [Model()]}) == {"x": {"a": 1}, "y": [{"a": 1}]}


def test_wait_until_returns_seconds_none_at_the_limit_and_treats_a_raising_check_as_not_yet():
    assert t.wait_until(lambda: True, limit_s=1, pause_s=0) is not None
    assert t.wait_until(lambda: False, limit_s=0, pause_s=0) is None
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("not yet")
        return True

    assert t.wait_until(flaky, limit_s=5, pause_s=0) is not None and len(calls) == 3


# --- the live run -------------------------------------------------------------------------------------------------------


def test_a_good_run_passes_every_step_and_leaves_no_index_behind():
    result, pc, _throwaway, _real = run()
    names = [s["step"] for s in result["steps"]]
    assert result["passed"], result["steps"]
    assert names == [
        "guards",
        "create",
        "ingest",
        "ingest_again",
        "equals_real_index",
        "licence_correction",
        "withdrawn_paper",
        "chunk_deleted_by_id",
        "namespace",
        "index_deleted",
        "real_index_untouched",
    ]
    assert (
        pc.indexes.created[0]["name"] == t.THROWAWAY_NAME and pc.indexes.created[0]["deletion_protection"] == "disabled"
    )
    assert pc.indexes.deleted == [t.THROWAWAY_NAME] and t.THROWAWAY_NAME not in pc.indexes.names
    assert result["real_index_count_before"] == result["real_index_count_after"] == 7


def test_the_real_index_handle_is_only_read():
    *_, real = run()
    assert set(real.documents.calls) <= {"fetch"}


def test_the_licence_correction_changes_one_field_of_one_article_only():
    prep = prepared()
    throwaway = FakeIndex()
    original_delete = throwaway.documents.delete
    snapshot = {}

    def spy_delete(**kwargs):  # the first delete happens after the correction: take the store as it stands
        snapshot.update(copy.deepcopy(throwaway.store))
        original_delete(**kwargs)

    throwaway.documents.delete = spy_delete
    result, *_ = run(prep, throwaway)
    assert result["passed"]
    assert {i for i, d in snapshot.items() if d["licence_family"] == t.CORRECTED_LICENCE} == {"a1", "a2", "a3"}
    assert all(d["licence_family"] == "cc-by" for i, d in snapshot.items() if d["pmcid"] != "A")


def test_a_failing_step_still_deletes_the_throwaway_index():
    result, pc, *_ = run(throwaway=FakeIndex(fail_on="upsert"))
    assert not result["passed"]
    assert pc.indexes.deleted == [t.THROWAWAY_NAME] and t.THROWAWAY_NAME not in pc.indexes.names
    assert result["steps"][-2]["step"] == "index_deleted" and result["steps"][-2]["ok"]


def test_a_throwaway_that_differs_from_the_real_index_fails_the_comparison_but_is_still_cleaned_up():
    prep = prepared()
    real = real_index_for(prep)
    real.store["a1"][cfg.TEXT_FIELD] = "a different passage"
    result, pc, *_ = run(prep, real=real)
    assert not result["passed"]
    failed = [s["step"] for s in result["steps"] if not s["ok"]]
    assert failed == ["equals_real_index"] and pc.indexes.deleted == [t.THROWAWAY_NAME]


def test_a_changed_real_index_count_is_reported_and_fails_the_run():
    prep = prepared()
    real = real_index_for(prep)
    original = real.documents.fetch

    def fetch_and_add(**kwargs):  # something writes to the real index during the run
        real.store["extra"] = doc("extra", "Z")
        return original(**kwargs)

    real.documents.fetch = fetch_and_add
    result, *_ = run(prep, real=real)
    assert (
        not result["passed"] and not result["steps"][-1]["ok"] and result["steps"][-1]["step"] == "real_index_untouched"
    )


def test_a_delete_that_removes_the_wrong_number_fails_the_count_check():
    throwaway = FakeIndex()
    original = throwaway.documents.delete

    def delete_too_much(**kwargs):
        original(**kwargs)
        throwaway.store.pop("c2", None)  # one more record than the delete should have removed

    throwaway.documents.delete = delete_too_much
    result, *_ = run(throwaway=throwaway)
    assert not result["passed"] and "withdrawn_paper" in [s["step"] for s in result["steps"] if not s["ok"]]


# --- the record --------------------------------------------------------------------------------------------------------


def make_result(passed=True):
    return {"schema": t.SCHEMA, "steps": [{"step": "guards", "ok": True}], "passed": passed, "date": "2026-11-22"}


def test_a_result_is_promoted_once_unchanged_and_only_if_it_passed(tmp_path):
    with pytest.raises(t.ThrowawayError, match="no result to promote"):
        t.promote(tmp_path)
    t.write_result(make_result(passed=False), tmp_path)
    with pytest.raises(t.ThrowawayError, match="did not pass"):
        t.promote(tmp_path)
    result = make_result()
    t.write_result(result, tmp_path)
    path = t.promote(tmp_path)
    assert json.loads(path.read_text(encoding="utf-8")) == result
    with pytest.raises(t.ThrowawayError):
        t.promote(tmp_path)  # write-once: a second promotion is refused


def test_a_foreign_result_is_not_promoted(tmp_path):
    path = tmp_path / t.RESULT_FILE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"schema": 99}), encoding="utf-8")
    with pytest.raises(t.ThrowawayError, match="not a record of this kind"):
        t.promote(tmp_path)


def test_a_record_with_a_framing_word_is_refused(tmp_path):
    bad = make_result()
    bad["note"] = "this is the " + "portfolio" + " flagship"
    with pytest.raises(t.ThrowawayError, match="framing words"):
        t.write_result(bad, tmp_path)


def test_the_build_result_carries_the_plan_and_the_tolerances():
    plan = {"sample": {"chunks": 7}, "expected_counts": {"after_ingest": 7}, "write_units": {"total": 1}}
    built = t.build_result({"steps": [], "passed": True}, plan, "2026-11-22")
    assert built["write_units_estimated"] == {"total": 1} and built["tolerances"]["dense_absolute"] == t.DENSE_TOLERANCE


# --- the command ---------------------------------------------------------------------------------------------------------


def test_the_command_without_go_runs_nothing_and_never_connects(monkeypatch, capsys):
    from navigator.operations import __main__ as cli

    monkeypatch.setattr(
        t, "preview", lambda: {"throwaway_index": t.THROWAWAY_NAME, "sample": {"topics": {}, "chunks": 0, "roles": {}}}
    )
    monkeypatch.setattr(t, "run_live", lambda *a, **k: pytest.fail("the live run must not start without --go"))
    assert cli.main(["throwaway-check"]) == 0
    assert "nothing was run" in capsys.readouterr().out
    assert cli.main(["throwaway-check", "--preview"]) == 0


def test_the_real_files_give_a_preview_of_twelve_whole_articles_under_the_cap():
    if not (navigator.PROJECT_ROOT / index_file()).exists():
        pytest.skip("the frozen chunk files are not in this clone")
    plan = t.preview()
    assert len(plan["sample"]["pmcids"]) == 12 and plan["sample"]["chunks"] <= t.CHUNK_CAP
    assert plan["write_units"]["total"] < 20_000 and plan["throwaway_index"] != cfg.INDEX_NAME


def index_file():
    from navigator.retrieval import index

    return index.CHUNKS_FILE


def test_a_second_ingest_that_changes_a_stored_field_fails_the_identical_check():
    throwaway = FakeIndex()
    original = throwaway.documents.upsert
    seen = []

    def upsert_that_corrupts_the_second_time(**kwargs):
        seen.append(1)
        response = original(**kwargs)
        # the second ingest (the upserts after the first full set) leaves a changed passage behind
        if len(seen) > 1:
            throwaway.store["a1"][cfg.TEXT_FIELD] = "changed on the second ingest"
        return response

    throwaway.documents.upsert = upsert_that_corrupts_the_second_time
    result, pc, *_ = run(throwaway=throwaway)
    failed = [s["step"] for s in result["steps"] if not s["ok"]]
    assert "ingest_again" in failed and not result["passed"] and pc.indexes.deleted == [t.THROWAWAY_NAME]


def test_a_sample_over_the_chunk_cap_is_refused(monkeypatch):
    chunks, articles = synthetic_corpus()
    monkeypatch.setattr(t, "CHUNK_CAP", 10)
    with pytest.raises(t.ThrowawayError, match="over the cap"):
        t.choose_sample(chunks, articles)


# --- the runbook says what the record says -----------------------------------------------------------------------------------


def test_the_runbook_quotes_the_recorded_numbers_and_stays_clean():
    record_path = navigator.PROJECT_ROOT / t.RECORD_FILE
    runbook_path = navigator.PROJECT_ROOT / "docs" / "RUNBOOK.md"
    if not record_path.exists() or not runbook_path.exists():
        pytest.skip("the record or the runbook is not in this clone")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    text = runbook_path.read_text(encoding="utf-8")
    steps = {s["step"]: s for s in record["steps"]}
    assert record["passed"] and f"{record['sample']['chunks']} chunks" in text
    for name, key in (
        ("create", "seconds"),
        ("licence_correction", "seconds_to_land"),
        ("withdrawn_paper", "seconds_to_land"),
    ):
        assert f"{steps[name][key]:.1f} s" in text, name
    assert f"{steps['chunk_deleted_by_id']['seconds_to_land']:.1f} s" in text
    assert f"{record['write_units_estimated']['total']:,}" in text
    assert (
        chr(0x2014) not in text and chr(0x2013) not in text and chr(0xA7) not in text
    )  # no em or en dash, no section sign
    from navigator.embeddings.build import framing_words

    assert not framing_words(text)
