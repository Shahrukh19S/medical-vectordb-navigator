"""Tests for the freeze: every rule checked in code before a key file exists. A small synthetic key (two main,
one held-out, one extension question, one replacement) stands in for the 150. All offline.
"""

import copy

import pytest

from navigator.answer_key.freeze import FreezeError, build, fingerprint

BODY = "The trial enrolled 205 adults. Weight fell by 5 kg in the treated group."
EXPECTED = {"main": 2, "heldout": 1, "extension": 1}
RESULT = {"rejects": [], "flags": [], "measures": {"longest_copied_run": 2}}


def draft(item_id, chunk_id):
    return {
        "id": item_id,
        "chunk_id": chunk_id,
        "question": f"How many adults did trial {item_id} enrol?",
        "kept_terms": [],
        "span": {"start": 0, "end": 30, "text": BODY[0:30]},
        "core": {"start": 19, "end": 22, "text": "205"},
    }


def chunk(chunk_id, pmcid):
    return {"id": chunk_id, "pmcid": pmcid, "header": "Title", "body": BODY}


def inputs():
    """Keyword arguments for build(): s001 failed at step 6 and is replaced by s001r1."""
    chunks = {c["id"]: c for c in [chunk(f"k{n}", f"PMC{n}") for n in range(6)] + [chunk("x1", "PMC0")]}
    chunks |= {f"x{n}": chunk(f"x{n}", "PMC2") for n in range(2, 7)}
    real = {i: draft(i, f"k{n}") for n, i in enumerate(["s000", "s001", "s002", "s003", "s004"])}
    sample_items = {i: {"item": i, "pmcid": f"PMC{n}", "stratum": "t|a"} for n, i in enumerate(real)}
    round_items = {"s001r1": {"item": "s001r1", "pmcid": "PMC5", "stratum": "t|a", "group": "main", "replaces": "s001"}}
    seal = {
        "gold": {
            "s000": {"confirmed": [{"chunk_id": "x1", "routes": ["article"], "decided": "step5_sheet"}], "rejected": []}
        },
        "gold_limit": 4,
        "gold_exception": {"item": "s002", "gold_size": 5, "covers": "gold-set size only"},
        "verdicts": {
            "step6_joint_reading": {
                "s000": {"final": "PASS", "code": "", "first_reading": "UNSURE", "second_reading": "PASS"},
                "s001": {"final": "FAIL", "code": "R3"},
            },
            "round1_reading": {"s001r1": {"final": "PASS", "code": ""}},
        },
        "flag_readings": {},
    }
    return {
        "groups": {"main": ["s000", "s001"], "heldout": ["s002"], "extension": ["s003"]},
        "real_drafts": real,
        "round_drafts": {"s001r1": draft("s001r1", "k5")},
        "sample_items": sample_items,
        "round_items": round_items,
        "chunks": chunks,
        "seal": seal,
        "confirm_seal_sha256": "c" * 64,
        "plant_ids": {"p0"},
        "plant_pmcids": {"PMC9"},
        "recheck": lambda d: copy.deepcopy(RESULT),
        "logged": {i: copy.deepcopy(RESULT) for i in ["s000", "s001r1", "s002", "s003"]},
        "expected": EXPECTED,
    }


def frozen(**changes):
    return build(**(inputs() | changes))


def test_the_key_holds_the_replacement_in_place_of_the_failed_question():
    files = frozen()
    main = {q["id"]: q for q in files["main"]["questions"]}
    assert sorted(main) == ["s000", "s001r1"] and main["s001r1"]["replaces"] == "s001"
    assert main["s001r1"]["verdict"] == {"source": "read_directly", "final": "PASS"}
    assert main["s000"]["verdict"]["first_reading"] == "UNSURE" and main["s000"]["gold_size"] == 2
    assert files["heldout"]["questions"][0]["verdict"] == {"source": "checkers_pass"}
    extension = files["extension"]
    assert extension["status"] == "UNCHECKED" and extension["questions"][0]["verdict"] == {"source": "unchecked"}


def test_a_record_holds_offsets_and_hashes_never_the_span_text():
    question = frozen()["main"]["questions"][0]
    assert set(question["span"]) == {"start", "end", "sha256"} and BODY[0:30] not in str(question)


def test_each_file_is_fingerprinted_and_an_edit_shows():
    main = frozen()["main"]
    assert main["fingerprint"] == fingerprint(main["questions"])
    edited = copy.deepcopy(main["questions"])
    edited[0]["gold_main"] = "k9"
    assert fingerprint(edited) != main["fingerprint"]


def test_the_gold_limit_and_its_one_override():
    def gold(item, extra):
        args = inputs()
        args["seal"]["gold"][item] = {
            "confirmed": [
                {"chunk_id": f"x{n}", "routes": ["span"], "decided": "step5_sheet"} for n in range(2, 2 + extra)
            ],
            "rejected": [],
        }
        return build(**args)

    assert (
        gold("s002", 4)["heldout"]["questions"][0]["gold_exception"] == "gold-set size only"
    )  # the exception item at exactly 5
    with pytest.raises(FreezeError, match="over the limit"):
        gold("s002", 5)  # the exception item at 6
    with pytest.raises(FreezeError, match="over the limit"):
        gold("s000", 4)  # any other item over 4


def test_a_moved_span_or_a_changed_check_result_stops_the_freeze():
    args = inputs()
    args["real_drafts"]["s000"]["span"]["start"] = 1
    with pytest.raises(FreezeError, match="offsets"):
        build(**args)
    with pytest.raises(FreezeError, match="drafting log"):
        frozen(recheck=lambda d: RESULT | {"measures": {"longest_copied_run": 3}})
    with pytest.raises(FreezeError, match="reject"):
        frozen(recheck=lambda d: RESULT | {"rejects": ["copied_run"]})


def test_a_code_flag_needs_a_fine_reading():
    flagged = RESULT | {"flags": [{"code": "repeats_span_number", "detail": "5"}]}
    args = inputs()
    args["recheck"] = lambda d: flagged
    args["logged"] = {i: flagged for i in args["logged"]}
    with pytest.raises(FreezeError, match="no reading"):
        build(**args)
    readings = {i: {"flag": "repeats_span_number", "final": "fine"} for i in ["s000", "s001r1", "s002", "s003"]}
    args["seal"]["flag_readings"] = readings
    assert build(**args)["extension"]["questions"][0]["flags"][0]["reading"] == "fine"
    readings["s003"] = {"flag": "repeats_span_number", "final": "FAIL R5"}
    with pytest.raises(FreezeError, match="read as"):
        build(**args)


def test_a_failed_question_without_a_replacement_stops_the_freeze():
    args = inputs()
    args["seal"]["verdicts"]["step6_joint_reading"]["s002"] = {"final": "FAIL", "code": "R1"}
    with pytest.raises(FreezeError, match="no replacement"):
        build(**args)


def test_plants_and_wrong_counts_never_reach_a_key_file():
    args = inputs()
    args["sample_items"]["s002"]["pmcid"] = "PMC9"
    args["chunks"]["k2"]["pmcid"] = "PMC9"
    args["plant_pmcids"] = {"PMC9"}
    with pytest.raises(FreezeError, match="plant"):
        build(**args)
    with pytest.raises(FreezeError, match="not 3"):
        frozen(expected=EXPECTED | {"main": 3})
