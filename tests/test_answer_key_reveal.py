"""Tests for the reveal record (navigator/answer_key/reveal.py), on synthetic data.

What they prove: a salt that does not reproduce a sealed hash stops the reveal; catches are counted per
checker and combined (FAIL from either); re-check agreement and the whole-corpus flags are counted; the record
holds no question text.
"""

# json: the record searched as text
import json

import pytest

from navigator.answer_key import reveal
from navigator.records import serialise

SALT = "s"


def setup():
    private = {
        "items": {
            "aaaaaa": {"item": "s000", "kind": "real", "of": None, "batch": 1},
            "bbbbbb": {"item": "p0", "kind": "plant", "of": None, "batch": 1},
            "cccccc": {"item": "p1", "kind": "plant", "of": None, "batch": 2},
            "dddddd": {"item": "s000", "kind": "recheck", "of": "aaaaaa", "batch": 2},
        }
    }
    plants = [{"id": "p0", "chunk_id": "c0", "question": "Secret question zero?"}, {"id": "p1", "chunk_id": "c1"}]
    drafts_seal = {"plants": {"salted_sha256": reveal.sha256_text(SALT + " " + serialise(plants))}}
    batches_seal = {"private_map_salted_sha256": reveal.sha256_text(SALT + " " + serialise(private))}
    checkers = {
        "one": {
            "verdicts": {"aaaaaa": "PASS", "bbbbbb": "FAIL", "cccccc": "PASS", "dddddd": "PASS"},
            "route": "r",
            "replies": {},
        },
        "two": {
            "verdicts": {"aaaaaa": "FAIL", "bbbbbb": "PASS", "cccccc": "FAIL", "dddddd": "PASS"},
            "route": "r",
            "replies": {},
        },
    }
    codes = {"p0": {"code": "R1"}, "p1": {"code": "R7"}}
    return private, plants, drafts_seal, batches_seal, checkers, codes


def run(private, plants, drafts_seal, batches_seal, checkers, codes, salt=SALT):
    return reveal.build(
        private,
        checkers,
        {"p1"},
        {"p0": "x1", "p1": "x2", "s000": "x3"},
        codes,
        plants,
        salt,
        drafts_seal,
        batches_seal,
        "prev",
        ["d"],
    )


def test_counts_per_checker_and_combined():
    record = run(*setup())
    rates = record["catch_rates"]
    assert rates["one"]["caught"] == ["p0"] and rates["one"]["missed"] == ["p1"]
    assert rates["two"]["caught"] == ["p1"]
    assert rates["combined_either_fails"]["plants_caught"] == 2
    assert rates["whole_corpus_reviewer_flag"] == {"plants_caught": 1, "caught": ["p1"]}
    assert rates["one"]["recheck_agreement"] == {"pairs": 1, "same_verdict": 1}
    assert rates["two"]["recheck_agreement"] == {"pairs": 1, "same_verdict": 0}
    assert rates["two"]["real_entries_failed"] == 1
    assert [p["written_flaw"] for p in record["plants"]] == ["R1", "R7"]


def test_wrong_salt_stops():
    with pytest.raises(ValueError, match="plants' hash"):
        run(*setup(), salt="other")


def test_changed_private_map_stops():
    private, plants, drafts_seal, batches_seal, checkers, codes = setup()
    private["items"]["aaaaaa"]["kind"] = "plant"
    with pytest.raises(ValueError, match="private map"):
        run(private, plants, drafts_seal, batches_seal, checkers, codes)


def test_no_question_text():
    assert "Secret question" not in json.dumps(run(*setup()))
