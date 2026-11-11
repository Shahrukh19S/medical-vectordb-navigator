"""Tests for the reviewer runs: the fixed prompt and its hash, packing items under the token budget, and the
output check that every reviewer file must pass before its marks are used. All offline.
"""

from navigator.answer_key.reviewer import PROMPT, pack, prompt_sha256, render, validate

ITEMS = {
    "kq7abc": {
        "candidates": [
            {"label": "C01", "text": "HbA1c fell by 0.8% with semaglutide."},
            {"label": "C02", "text": "Weight also fell."},
        ]
    },
    "zz9xyz": {"candidates": [{"label": "C01", "text": "Liver fat was lower."}]},
}


def good():
    return {
        "items": [
            {"id": "kq7abc", "also_answers": [{"label": "C01", "quote": "HbA1c fell by 0.8%"}], "flag": None},
            {"id": "zz9xyz", "also_answers": [], "flag": {"code": "R3", "note": "two readings"}},
        ]
    }


def problems_of(output):
    return validate(output, ITEMS)["problems"]


def test_the_prompt_has_both_placeholders_and_a_stable_hash():
    assert PROMPT.count("{input_files}") == 1 and PROMPT.count("{output_file}") == 1
    assert prompt_sha256() == prompt_sha256(PROMPT) and prompt_sha256(PROMPT + " ") != prompt_sha256()
    text = render(["a.json", "b.json"], "out.json")
    assert "a.json, b.json" in text and "out.json" in text and "{input_files}" not in text
    assert '{"items": [{"id": "..."' in text  # the JSON example survives (no str.format)


def test_pack_keeps_order_respects_the_budget_and_runs_an_oversized_item_alone():
    sizes = [("a", 20), ("b", 30), ("c", 15), ("d", 70), ("e", 10)]
    assert pack(sizes, budget=60) == [["a", "b"], ["c"], ["d"], ["e"]]
    flat = [i for run in pack(sizes, budget=60) for i in run]
    assert flat == ["a", "b", "c", "d", "e"]


def test_a_well_formed_output_is_valid_and_counted():
    result = validate(good(), ITEMS)
    assert result == {"problems": [], "also_answers": 1, "flagged": 1}


def test_missing_duplicate_and_unknown_items_are_problems():
    out = good()
    out["items"] = [out["items"][0], out["items"][0], {"id": "nope", "also_answers": [], "flag": None}]
    found = problems_of(out)
    assert "missing item zz9xyz" in found and "item kq7abc given more than once" in found
    assert "unknown item nope" in found
    assert problems_of(None) == ["output has no 'items' list"]


def test_a_quote_must_be_exact_text_of_the_candidate_it_names():
    out = good()
    out["items"][0]["also_answers"] = [{"label": "C02", "quote": "HbA1c fell by 0.8%"}]
    assert problems_of(out) == ["kq7abc: quote for C02 is not exact text of that candidate"]
    out["items"][0]["also_answers"] = [{"label": "C09", "quote": "x"}]
    assert problems_of(out) == ["kq7abc: unknown label C09"]
    out["items"][0]["also_answers"] = [{"label": "C01", "quote": "HbA1c fell"}, {"label": "C01", "quote": "fell"}]
    assert problems_of(out) == ["kq7abc: label C01 marked twice"]


def test_long_quotes_bad_codes_long_notes_and_bare_r9_are_problems():
    out = good()
    long_text = " ".join(["word"] * 41)
    items = {**ITEMS, "kq7abc": {"candidates": [{"label": "C01", "text": long_text}]}}
    out["items"][0]["also_answers"] = [{"label": "C01", "quote": long_text}]
    assert validate(out, items)["problems"] == ["kq7abc: quote for C01 over 40 words"]
    out = good()
    out["items"][1]["flag"] = {"code": "R10", "note": " ".join(["n"] * 26)}
    assert problems_of(out) == ["zz9xyz: flag has no valid code", "zz9xyz: flag note over 25 words"]
    out["items"][1]["flag"] = {"code": "R9", "note": ""}
    assert problems_of(out) == ["zz9xyz: R9 without a note"]
