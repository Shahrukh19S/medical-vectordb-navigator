"""Tests for the key loader: main by default with no record; held-out and extension only by name with a reason,
each opening recorded, numbered and never overwritten; a changed or stale key refused. Opening records go to
a temporary folder, never to results/. All offline.
"""

import json
import shutil

import pytest

from navigator.answer_key import RESULTS_DIR
from navigator.answer_key.freeze import FILE_NAMES, fingerprint
from navigator.answer_key.key_loader import KeyLoadError, load_key, openings

REASON = "final held-out run after every choice was fixed"


@pytest.fixture
def results(tmp_path):
    """A temporary results folder holding copies of the real frozen key files."""
    for name in FILE_NAMES.values():
        shutil.copy(RESULTS_DIR / name, tmp_path / name)
    return tmp_path


def test_main_is_the_default_and_leaves_no_record(results):
    questions = load_key(results_dir=results)
    assert len(questions) == 85 and {q["group"] for q in questions} == {"main"}
    assert not list(results.glob("key_opened_*"))
    with pytest.raises(KeyLoadError, match="needs no reason"):
        load_key("main", reason=REASON, results_dir=results)


def test_held_out_and_extension_need_a_reason(results):
    for group in ("heldout", "extension"):
        for reason in (None, "", "test"):
            with pytest.raises(KeyLoadError, match="reason"):
                load_key(group, reason=reason, results_dir=results)
    assert not list(results.glob("key_opened_*"))
    with pytest.raises(KeyLoadError, match="no key group"):
        load_key("all", results_dir=results)


def test_every_opening_is_recorded_and_numbered(results):
    assert len(load_key("heldout", reason=REASON, results_dir=results)) == 20
    assert len(load_key("heldout", reason="a second look, recorded as such", results_dir=results)) == 20
    records = [json.loads(p.read_text(encoding="utf-8")) for p in openings("heldout", results)]
    assert [r["number"] for r in records] == [1, 2] and records[0]["reason"] == REASON
    assert records[1]["earlier_openings"] == 1 and records[0]["key_fingerprint"] == records[1]["key_fingerprint"]
    assert len(load_key("extension", reason=REASON, results_dir=results)) == 45
    assert len(openings("extension", results)) == 1


def test_a_changed_key_is_refused(results):
    path = results / FILE_NAMES["main"]
    record = json.loads(path.read_text(encoding="utf-8"))
    record["questions"][0]["gold_main"] = "0" * 32
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(KeyLoadError, match="changed after the freeze"):
        load_key(results_dir=results)


def test_a_key_frozen_against_other_chunks_is_refused(results):
    path = results / FILE_NAMES["heldout"]
    record = json.loads(path.read_text(encoding="utf-8"))
    record["chunks_fingerprint"] = "0" * 64
    record["fingerprint"] = fingerprint(record["questions"])
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(KeyLoadError, match="other chunks"):
        load_key("heldout", reason=REASON, results_dir=results)
    assert not openings("heldout", results)  # a refused file leaves no opening record


def test_the_key_files_have_one_schema():
    """The record schema of the frozen key: every question holds exactly these fields (plus optional ones)."""
    required = {
        "id", "pmcid", "group", "stratum", "status", "gold_main", "gold_also", "gold_size", "question",
        "kept_terms", "span", "core", "measures", "flags", "verdict",
    }  # fmt: skip
    optional = {"replaces", "gold_exception"}
    for name in FILE_NAMES.values():
        record = json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))
        for question in record["questions"]:
            assert required <= set(question) <= required | optional
            assert set(question["span"]) == set(question["core"]) == {"start", "end", "sha256"}
            assert question["gold_size"] == 1 + len(question["gold_also"])
            assert not question["id"].startswith("p")
