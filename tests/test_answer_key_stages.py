"""Tests for the stages of the whole-corpus check: step 5 keeps its exact paths, each replacement round gets its
own, and no two stages share a file or a run id (so a round can never read or overwrite step 5). Also the
round's confirm sheet: every question listed with the reviewer's flag beside its marks. All offline.
"""

import pytest

from navigator.answer_key import KEY_DIR, RESULTS_DIR
from navigator.answer_key.confirm import build_sheet, check
from navigator.answer_key.stages import STEP5, replacement_round, stage_for


def test_step5_keeps_the_paths_its_records_were_written_to():
    assert STEP5.review_dir == KEY_DIR / "candidates" / "review"
    assert STEP5.map_file == KEY_DIR / "candidates" / "map.json"
    assert STEP5.classes_in == KEY_DIR / "candidates" / "number_class_in.json"
    assert STEP5.filtered_dir == KEY_DIR / "candidates" / "review_filtered"
    assert STEP5.candidates_record == RESULTS_DIR / "key_candidates.json"
    assert STEP5.classes_record == RESULTS_DIR / "key_number_classes.json"
    assert STEP5.filtered_record == RESULTS_DIR / "key_candidates_filtered.json"
    assert STEP5.runs_record == RESULTS_DIR / "key_review_runs_v2.json"
    assert STEP5.runs_dir == KEY_DIR / "review_runs_v2"
    assert STEP5.confirm_sheet == KEY_DIR / "confirm" / "confirm_sheet.md"
    assert STEP5.run_prefix == "r"


def test_rounds_share_no_file_and_no_run_id_with_step5_or_each_other():
    stages = [STEP5, replacement_round(1), replacement_round(2)]
    for a in stages:
        for b in stages:
            if a is b:
                continue
            assert not set(a.files()) & set(b.files())
            for path in a.files():
                # no stage folder sits inside another stage's folder
                assert not any(other in path.parents for other in b.files())
    prefixes = [s.run_prefix + "01" for s in stages]
    assert len(set(prefixes)) == 3


def test_a_round_writes_beside_its_seal_with_its_number_in_every_record_name():
    one = replacement_round(1)
    assert one.candidates_record.name == "key_candidates_replacements_1.json"
    assert one.runs_record.name == "key_review_runs_replacements_1.json"
    assert one.review_dir == KEY_DIR / "replacements" / "round_1_check" / "candidates" / "review"
    assert stage_for(0) is STEP5 and stage_for(1) == one
    with pytest.raises(ValueError):
        replacement_round(0)


REVIEWS = {
    "aaaaaa": {
        "question": "Which app?",
        "answer_span": "WhatsApp was used.",
        "source_passage": "Title" + chr(10) * 2 + "WhatsApp was used.",
        "candidates": [{"label": "C01", "text": "Videos were sent by WhatsApp."}],
    },
    "bbbbbb": {
        "question": "How many SNPs?",
        "answer_span": "five SNPs",
        "source_passage": "Title" + chr(10) * 2 + "The score used five SNPs.",
        "candidates": [{"label": "C01", "text": "Other text."}],
    },
}
MARKS = [{"id": "aaaaaa", "label": "C01", "quote": "WhatsApp"}]
FLAGS = {"aaaaaa": None, "bbbbbb": {"code": "R3", "note": "another chunk gives the same count"}}


def test_a_round_sheet_lists_every_question_with_its_flag_beside_its_marks():
    sheet = build_sheet(MARKS, REVIEWS, FLAGS)
    assert "Question 1 of 2 (id aaaaaa)" in sheet and "Question 2 of 2 (id bbbbbb)" in sheet
    assert "**Reviewer's flag:** none" in sheet
    assert "**Reviewer's flag:** R3: another chunk gives the same count" in sheet
    assert sheet.count("No passage marked for this question") == 1
    # the flag is not a decision line: only the one mark is decided
    assert sheet.count("Decision:") == 1
    assert check(sheet, [("aaaaaa", "C01")])["problems"] == [
        "mark aaaaaa C01: decision is 'empty', not CONFIRM or REJECT"
    ]


def test_without_flags_the_sheet_is_the_step5_sheet():
    sheet = build_sheet(MARKS, REVIEWS)
    # no flag line, no flag rules, no unmarked question: nothing about flags at all
    assert "flag" not in sheet.lower() and "bbbbbb" not in sheet
    assert "Question 1 of 1 (id aaaaaa)" in sheet
