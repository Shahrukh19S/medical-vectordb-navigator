"""Tests for the confirm seal: every decision sealed as ids and codes, each one checked for completeness and
consistency first, plants refused, an addition at the reading tied to its real candidate. All offline.
"""

import pytest

from navigator.answer_key.confirm_seal import (
    GOLD_EXCEPTION,
    GOLD_LIMIT,
    READING_COLUMNS,
    ConfirmSealError,
    added_at_reading,
    build,
    verdict_rows,
    verdict_word,
)

MAP = {
    "aaaaaa": {
        "item": "s001",
        "chunk_id": "g1",
        "candidates": {
            "C01": {"chunk_id": "x1", "routes": ["article"]},
            "C02": {"chunk_id": "x2", "routes": ["span"]},
            "C03": {"chunk_id": "x3", "routes": ["question", "span"]},
            "C04": {"chunk_id": "x4", "routes": ["article"]},
            "C05": {"chunk_id": "x5", "routes": ["article"]},
        },
    },
    "pppppp": {"item": "p3", "chunk_id": "g9", "candidates": {"C01": {"chunk_id": "y1", "routes": ["span"]}}},
}
ROUND_MAP = {
    "rrrrrr": {"item": "s002r1", "chunk_id": "g2", "candidates": {"C05": {"chunk_id": "z5", "routes": ["article"]}}}
}


def row(item, first="PASS", second="PASS", final="PASS", code="", **extra):
    """One row of a private reading file, under the column names that file really uses."""
    columns = {READING_COLUMNS["first_reading"]: first, READING_COLUMNS["second_reading"]: second}
    return {"item": item, "final": final, "code": code} | columns | extra


def decision(label, verdict, opaque="aaaaaa"):
    return {"id": opaque, "label": label, "decision": verdict, "note": "quoted words never reach the seal"}


def sealed(sheet, round_rows=None, flag_rows=()):
    round_rows = round_rows if round_rows is not None else [row("s002r1")]
    return build(
        "prev",
        {"step5_confirm_sheet": "h1"},
        [("step5_sheet", sheet, MAP)],
        [row("s001"), row("s107", second="FAIL R7")],
        ["s001", "s107"],
        round_rows,
        ["s002r1"],
        ROUND_MAP,
        list(flag_rows),
    )


def test_a_verdict_is_its_first_word():
    assert [verdict_word(t) for t in ("FAIL R3", "PASS (leaning)", "PASS + add Methods 2.4", "")] == [
        "FAIL",
        "PASS",
        "PASS",
        "",
    ]


def test_readings_are_kept_only_where_they_differ_from_the_final():
    rows = verdict_rows(
        [row("s001"), row("s106", first="UNSURE"), row("s107", second="FAIL R7")], ["s001", "s106", "s107"], "t"
    )
    assert rows["s001"] == {"final": "PASS", "code": ""}
    assert rows["s106"]["first_reading"] == "UNSURE" and rows["s107"]["second_reading"] == "FAIL"


def test_incomplete_or_inconsistent_verdicts_are_refused():
    with pytest.raises(ConfirmSealError, match="exactly once"):
        verdict_rows([row("s001")], ["s001", "s002"], "t")
    with pytest.raises(ConfirmSealError, match="exactly once"):
        verdict_rows([row("s001"), row("s001")], ["s001", "s001"], "t")
    with pytest.raises(ConfirmSealError, match="code"):
        verdict_rows([row("s001", final="FAIL")], ["s001"], "t")
    with pytest.raises(ConfirmSealError, match="final"):
        verdict_rows([row("s001", final="UNSURE")], ["s001"], "t")


def test_the_seal_holds_ids_and_codes_never_the_notes():
    record = sealed([decision("C01", "CONFIRM"), decision("C02", "REJECT")])
    assert record["counts"]["step5_sheet"] == {"CONFIRM": 1, "REJECT": 1}
    gold = record["gold"]["s001"]
    assert [m["chunk_id"] for m in gold["confirmed"]] == ["x1"] and gold["confirmed"][0]["routes"] == ["article"]
    assert [m["chunk_id"] for m in gold["rejected"]] == ["x2"]
    assert "quoted words" not in str(record)
    assert record["gold_exception"] == GOLD_EXCEPTION and record["gold_limit"] == GOLD_LIMIT


def test_a_gold_set_over_the_limit_is_listed_for_the_freeze():
    record = sealed([decision(f"C0{n}", "CONFIRM") for n in range(1, 6)])
    assert record["gold_sizes_over_limit"] == {"s001": 6}


def test_a_plant_with_a_decided_mark_is_refused():
    with pytest.raises(ConfirmSealError, match="plant"):
        sealed([decision("C01", "CONFIRM", opaque="pppppp")])


def test_an_addition_at_the_reading_is_tied_to_its_real_candidate():
    good = {"opaque": "rrrrrr", "label": "C05", "chunk_id": "z5"}
    record = sealed([], [row("s002r1", gold_add=[good])])
    added = record["gold"]["s002r1"]["confirmed"][0]
    assert added["decided"] == "added_at_reading" and record["counts"]["added_at_reading"] == 1
    with pytest.raises(ConfirmSealError, match="not candidate"):
        added_at_reading([row("s002r1", gold_add=[good | {"chunk_id": "wrong"}])], ROUND_MAP, {})
    with pytest.raises(ConfirmSealError, match="another item"):
        added_at_reading([row("s003r1", gold_add=[good])], ROUND_MAP, {})
    already = {"s002r1": {"confirmed": [], "rejected": [{"chunk_id": "z5"}]}}
    with pytest.raises(ConfirmSealError, match="already decided"):
        added_at_reading([row("s002r1", gold_add=[good])], ROUND_MAP, already)


def test_a_flag_reading_must_be_fine_or_a_fail():
    reading = {"item": "s011", "flag": "repeats_span_number", "detail": "2", "final": "fine"}
    assert sealed([], flag_rows=[reading])["flag_readings"]["s011"]["final"] == "fine"
    with pytest.raises(ConfirmSealError, match="neither fine nor FAIL"):
        sealed([], flag_rows=[reading | {"final": "unsure"}])


def test_the_reading_columns_map_the_real_reading_file():
    """On the real step 6 reading file (private, so skipped where it is absent): s106's first reading was
    UNSURE and s107's second reading a FAIL, both with a final PASS. A swapped mapping would show them crossed."""
    import json

    from navigator.answer_key.replacements import DECISIONS_FILE

    if not DECISIONS_FILE.exists():
        pytest.skip("the private reading file is not on this machine")
    rows = [json.loads(line) for line in DECISIONS_FILE.read_text(encoding="utf-8").splitlines() if line]
    readings = verdict_rows(rows, [r["item"] for r in rows], "step 6")
    assert readings["s106"]["first_reading"] == "UNSURE" and readings["s106"]["second_reading"] == "PASS"
    assert readings["s107"]["first_reading"] == "PASS" and readings["s107"]["second_reading"] == "FAIL"
