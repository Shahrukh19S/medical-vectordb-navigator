"""Tests for the drafting log: item order, offsets from quoted text, which chunk an item is on after skips and
rejected attempts, and which attempt counts as the final draft. All offline, on hand-made records and logs.
"""

# pytest: raises, tmp_path
import pytest

from navigator.answer_key import MAX_ATTEMPTS
from navigator.answer_key.drafts import (
    DraftError,
    append_log,
    current_chunk,
    final_drafts,
    locate,
    make_draft,
    plant_items,
    read_log,
    sample_items,
    status,
)

RECORD = {
    "strata": {
        "b|review": {"drawn": [{"pmcid": "PMC3", "chunks": ["c31", "c32"]}], "reserve": ["PMC9"]},
        "a|trial": {
            "drawn": [{"pmcid": "PMC2", "chunks": ["c21"]}, {"pmcid": "PMC1", "chunks": ["c11", "c12", "c13"]}],
            "reserve": [],
        },
    }
}
PRIVATE = {"salt": "x", "plants": {"a|trial": [{"pmcid": "PMC8", "chunks": ["c81"]}]}}
BODY = "Weight fell. HbA1c fell by 0.8% with semaglutide. Weight also fell."


def attempt(item, position, passed):
    result = {"rejects": [] if passed else [{"code": "copied_run", "detail": "x"}], "flags": [], "measures": {}}
    return {"event": "attempt", "item": item, "chunk_id_position": position, "draft": {"id": item}, "result": result}


def skip(item, position):
    return {"event": "skip", "item": item, "chunk_id_position": position, "reason": "methods list", "evidence": "x"}


def test_sample_order_is_sorted_strata_then_the_seeded_drawn_order():
    items = sample_items(RECORD)
    assert [(i["item"], i["pmcid"]) for i in items] == [("s000", "PMC2"), ("s001", "PMC1"), ("s002", "PMC3")]
    assert items[1]["chunks"] == ["c11", "c12", "c13"]


def test_plants_have_their_own_ids_and_never_appear_among_the_real_items():
    plants = plant_items(PRIVATE)
    assert [(p["item"], p["pmcid"]) for p in plants] == [("p0", "PMC8")]
    assert "PMC8" not in {i["pmcid"] for i in sample_items(RECORD)}


def test_locate_needs_text_that_occurs_exactly_once():
    assert locate(BODY, "HbA1c fell") == {"start": 13, "end": 23, "text": "HbA1c fell"}
    with pytest.raises(DraftError, match="more than once"):
        locate(BODY, "Weight")
    with pytest.raises(DraftError, match="not found"):
        locate(BODY, "insulin")


def test_make_draft_finds_the_core_inside_the_span_only():
    raw = {"question": "q?", "kept_terms": ["HbA1c"], "span": "HbA1c fell by 0.8% with semaglutide.", "core": "0.8%"}
    draft = make_draft("s000", "c21", raw, BODY)
    assert BODY[draft["span"]["start"] : draft["span"]["end"]] == raw["span"]
    assert BODY[draft["core"]["start"] : draft["core"]["end"]] == "0.8%"
    # "fell" occurs three times in the body but once inside the span, so the core is found inside the span
    assert make_draft("s000", "c21", {**raw, "core": "fell"}, BODY)["core"]["start"] == 19


def test_rejected_attempts_move_to_the_next_chunk_only_at_the_limit():
    item = sample_items(RECORD)[1]
    log = [attempt("s001", 0, False) for _ in range(MAX_ATTEMPTS - 1)]
    assert current_chunk(item, log) == (0, "c11")
    log.append(attempt("s001", 0, False))
    assert current_chunk(item, log) == (1, "c12")


def test_a_content_skip_moves_on_and_an_article_out_of_chunks_stops():
    item = sample_items(RECORD)[0]  # one chunk only
    with pytest.raises(DraftError, match="no usable chunk left"):
        current_chunk(item, [skip("s000", 0)])


def test_the_final_draft_is_the_last_pass_on_the_current_chunk():
    items = sample_items(RECORD)
    log = [attempt("s001", 0, True), skip("s001", 0), attempt("s001", 1, False), attempt("s001", 1, True)]
    log[3]["draft"] = {"id": "s001", "question": "second chunk"}
    finals = final_drafts(items, log)
    assert finals == {"s001": {"id": "s001", "question": "second chunk"}}


def test_a_rewrite_after_a_pass_replaces_it():
    # a passing draft rewritten later (a near-duplicate found, or a wording fix) counts by its LAST pass
    log = [attempt("s002", 0, True), attempt("s002", 0, True)]
    log[0]["draft"] = {"id": "s002", "question": "first"}
    log[1]["draft"] = {"id": "s002", "question": "rewritten"}
    assert final_drafts(sample_items(RECORD), log)["s002"]["question"] == "rewritten"


def test_status_counts_content_and_code_check_skips_apart():
    items = sample_items(RECORD)
    log = [attempt("s001", 0, False) for _ in range(MAX_ATTEMPTS)]
    log += [skip("s001", 1), attempt("s001", 2, False), attempt("s001", 2, True), attempt("s002", 0, True)]
    result = status(items, log)
    assert result["passed"] == 2 and result["open"] == ["s000"]
    assert result["content_skips"] == 1 and result["code_check_skips"] == 1
    assert result["first_try"] == 1 and result["attempts_histogram"] == {"1": 1, "2": 1}


def test_the_log_is_append_only(tmp_path):
    path = tmp_path / "log.jsonl"
    append_log({"event": "show", "item": "s000"}, path)
    append_log({"event": "skip", "item": "s000"}, path)
    assert [e["event"] for e in read_log(path)] == ["show", "skip"]
