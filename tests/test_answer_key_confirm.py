"""Tests for the confirm sheet: built from the marks with the quote in bold, read back after editing, and every
missing, duplicated or undecided mark reported before anything is recorded. All offline.
"""

from navigator.answer_key.confirm import build_sheet, check, highlight, parse

REVIEWS = {
    "k7q2mz": {
        "question": "What share had fatty liver?",
        "answer_span": "Fatty liver was found in 42%.",
        "source_passage": "Title" + chr(10) * 2 + "Fatty liver was found in 42%.",
        "candidates": [
            {"label": "C14", "text": "Ultrasound showed steatosis in 42% of the cohort."},
            {"label": "C20", "text": "Other text."},
        ],
    }
}
MARKS = [
    {"id": "k7q2mz", "label": "C14", "quote": "steatosis in 42%"},
    {"id": "k7q2mz", "label": "C20", "quote": "Other"},
]
EXPECTED = [("k7q2mz", "C14"), ("k7q2mz", "C20")]


def test_the_quote_is_bolded_once_and_a_missing_quote_leaves_the_text():
    assert highlight("a b a", "a") == "**a** b a"
    assert highlight("text", "absent") == "text"


def test_the_sheet_has_one_block_per_mark_with_empty_decision_lines():
    sheet = build_sheet(MARKS, REVIEWS)
    assert sheet.count("### MARK k7q2mz") == 2 and sheet.count("Decision:") == 2
    assert "**steatosis in 42%**" in sheet and "Question 1 of 1" in sheet
    assert [(p["id"], p["label"], p["decision"]) for p in parse(sheet)] == [
        ("k7q2mz", "C14", ""),
        ("k7q2mz", "C20", ""),
    ]


def test_an_unfilled_sheet_lists_every_undecided_mark():
    result = check(build_sheet(MARKS, REVIEWS), EXPECTED)
    assert len(result["problems"]) == 2 and result["decisions"] == []


def test_a_filled_sheet_passes_and_decisions_are_read_case_insensitively():
    sheet = (
        build_sheet(MARKS, REVIEWS)
        .replace("Decision:", "Decision: confirm", 1)
        .replace("Decision:" + chr(10), "Decision: REJECT" + chr(10), 1)
    )
    sheet = sheet.replace("Note:", "Note: same figure", 1)
    result = check(sheet, EXPECTED)
    assert result["problems"] == [] and result["counts"] == {"CONFIRM": 1, "REJECT": 1}
    assert result["decisions"][0]["note"] == "same figure"


def test_wrong_words_missing_and_duplicated_marks_are_problems():
    sheet = build_sheet(MARKS, REVIEWS).replace("Decision:", "Decision: maybe")
    assert any("not CONFIRM or REJECT" in p for p in check(sheet, EXPECTED)["problems"])
    one_block = build_sheet(MARKS[:1], REVIEWS).replace("Decision:", "Decision: CONFIRM")
    assert check(one_block, EXPECTED)["problems"] == ["missing mark k7q2mz C20"]
    doubled = one_block + one_block
    assert "mark k7q2mz C14 appears more than once" in check(doubled, EXPECTED[:1])["problems"]
