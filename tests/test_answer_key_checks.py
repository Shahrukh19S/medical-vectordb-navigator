"""Tests for the keyword search and the code checks on drafted questions.

Hand-made passages and questions cover each check's reject or flag and the planned examples (the semaglutide
question passes the number check; a question holding the answer's number is rejected; a 5-word kept term is
rejected; a question that is two-thirds kept terms is flagged, never rejected). The last tests use the real
tokenizers and chunks and skip on a fresh clone.
"""

# itertools.pairwise: neighbouring results when checking the ranking order
import itertools

# math.log: the hand-computed BM25 scores
import math

# pytest: approx, skipif
import pytest

from navigator.answer_key.bm25 import BM25, tokenize
from navigator.answer_key.checks import (
    STOP_WORDS,
    check_draft,
    check_duplicates,
    jaccard,
    longest_copied_run,
    sentence_ends,
    standalone_numbers,
    without_terms,
)

BODY = (
    "Participants were adults with type 2 diabetes. HbA1c fell by 0.8% with semaglutide 1 mg over 26 weeks in "
    "adults with type 2 diabetes, compared with placebo (Smith et al. 2020). Weight also fell."
)
SPAN_TEXT = "HbA1c fell by 0.8% with semaglutide 1 mg over 26 weeks in adults with type 2 diabetes, compared with placebo (Smith et al. 2020)."
CORE_TEXT = "0.8%"
# Most tests are about the body alone; the header tests below pass a real-looking one.
NO_HEADER = ""
HEADER = (
    "Semaglutide versus placebo in adults with type 2 diabetes: a randomized controlled trial" + chr(10) + "Results"
)


def part(text: str) -> dict:
    start = BODY.index(text)
    return {"start": start, "end": start + len(text), "text": text}


def draft(question: str, terms: list[str], span: str = SPAN_TEXT, core: str = CORE_TEXT, did: str = "q1") -> dict:
    return {
        "id": did,
        "chunk_id": "c1",
        "question": question,
        "kept_terms": terms,
        "span": part(span),
        "core": part(core),
    }


def word_counter(text: str) -> int:
    return len(text.split())


COUNTERS = {key: word_counter for key in ("medcpt-cross", "minilm-cross", "medcpt-query")}


def codes(result: dict, kind: str = "rejects") -> set[str]:
    return {item["code"] for item in result[kind]}


# ---- keyword search ----------------------------------------------------------------------------------------
def test_tokenize_splits_on_everything_but_letters_and_digits():
    assert tokenize("GLP-1 HbA1c, T2D (0.8%)") == ["glp", "1", "hba1c", "t2d", "0", "8"]


def test_bm25_matches_hand_computed_scores_and_drops_zero_scores():
    index = BM25({"a": "apple banana", "b": "apple apple cherry", "c": "cherry"})
    # N = 3, average length 2. banana: df 1, idf ln(1 + 2.5 / 1.5); in "a" (length 2) tf 1, so the length
    # factor is 1.2 and the tf part is 2.2 / 2.2 = 1
    assert index.scores("banana") == {"a": pytest.approx(math.log(1 + 2.5 / 1.5))}
    apple = math.log(1 + 1.5 / 2.5)
    expected_b = apple * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 3 / 2))
    assert index.search("apple", 5) == [("b", pytest.approx(expected_b)), ("a", pytest.approx(apple))]
    assert index.search("durian", 5) == []


def test_bm25_orders_equal_scores_by_id():
    index = BM25({"d2": "same words", "d1": "same words", "d3": "other"})
    assert [doc for doc, _ in index.search("same", 5)] == ["d1", "d2"]


# ---- helpers ----------------------------------------------------------------------------------------------
def test_sentence_ends_ignore_abbreviations_and_decimals():
    assert sentence_ends("Levels fell (Smith et al. 2020) and rose vs. baseline by 0.8 units, e.g. in Fig. 2.") == []
    assert sentence_ends("Weight fell. HbA1c rose.") == [11]


def test_standalone_numbers_skip_digits_inside_words_and_kept_terms():
    assert standalone_numbers("GLP-1 HbA1c SGLT2 0.8% 1,000 (26) -1.5") == {"0.8", "1000", "26", "1.5"}
    assert standalone_numbers(without_terms("type 2 patients", ["type 2"])) == set()


def test_a_kept_term_ends_a_copied_run():
    body = "alpha beta gamma delta epsilon zeta"
    assert longest_copied_run(body, body, []) == (6, body)
    assert longest_copied_run(body, body, ["gamma"]) == (3, "delta epsilon zeta")


def test_stop_list_keeps_the_words_the_share_rule_counts():
    assert len(STOP_WORDS) == 115
    assert not {"versus", "show", "change", "effect", "reduction", "risk"} & STOP_WORDS


# ---- the planned examples ------------------------------------------------------------------------------------
SEMAGLUTIDE = "What HbA1c reduction did semaglutide 1 mg achieve over 26 weeks in adults with type 2 diabetes?"


def test_semaglutide_example_passes_the_number_check_and_flags_the_repeated_dose_and_duration():
    result = check_draft(
        draft(SEMAGLUTIDE, ["HbA1c", "semaglutide", "type 2 diabetes"]), BODY, COUNTERS, header=NO_HEADER
    )
    assert "gives_away_number" not in codes(result)
    assert {"code": "repeats_span_number", "detail": "1, 26"} in result["flags"]
    # the same question copies "over 26 weeks in adults with" word for word: the copy rule rejects it
    assert "copied_run" in codes(result)


def test_a_question_holding_the_answer_number_is_rejected():
    question = "Which drug gave the 0.8 point HbA1c drop in adults with type 2 diabetes?"
    result = check_draft(draft(question, ["HbA1c", "type 2 diabetes"]), BODY, COUNTERS, header=NO_HEADER)
    assert {"code": "gives_away_number", "detail": "0.8"} in result["rejects"]


def test_a_five_word_kept_term_is_rejected():
    question = "Which agent changed HbA1c fell by 0.8% with semaglutide here?"
    result = check_draft(draft(question, ["HbA1c fell by 0.8% with"]), BODY, COUNTERS, header=NO_HEADER)
    assert "term_too_long" in codes(result)


def test_a_mostly_kept_term_question_is_flagged_not_rejected():
    body = "HbA1c change with semaglutide versus sitagliptin in type 2 diabetes was larger for semaglutide."
    question = "What HbA1c change did semaglutide versus sitagliptin show in type 2 diabetes?"
    span = {"start": 0, "end": len(body), "text": body}
    core = {"start": body.index("larger"), "end": body.index("larger") + 6, "text": "larger"}
    terms = ["HbA1c", "semaglutide", "sitagliptin", "type 2 diabetes"]
    item = {"id": "q", "chunk_id": "c", "question": question, "kept_terms": terms, "span": span, "core": core}
    result = check_draft(item, body, COUNTERS, header=NO_HEADER)
    assert result["measures"]["kept_share"] == pytest.approx(6 / 9, abs=1e-4)
    assert "kept_terms_share" in codes(result, "flags")
    assert "kept_terms_share" not in codes(result)


# ---- each remaining reject ----------------------------------------------------------------------------------
GOOD = "How large was the fall in HbA1c when semaglutide was given at the higher dose?"
GOOD_TERMS = ["HbA1c", "semaglutide"]


def test_a_well_formed_question_passes_every_check():
    result = check_draft(draft(GOOD, GOOD_TERMS), BODY, COUNTERS, header=NO_HEADER)
    assert result["rejects"] == [] and result["flags"] == []


def test_wording_copied_from_the_header_is_a_copied_run():
    # the models and the keyword search read the header too, so a title phrase counts as copied wording
    question = "In a randomized controlled trial of semaglutide versus placebo, how large was the fall in HbA1c?"
    item = draft(question, GOOD_TERMS)
    assert "copied_run" not in codes(check_draft(item, BODY, COUNTERS, header=NO_HEADER))
    result = check_draft(item, BODY, COUNTERS, header=HEADER)
    assert {"code": "copied_run", "detail": "4 words copied: a randomized controlled trial"} in result["rejects"]


def test_a_kept_term_may_come_from_the_header_and_overlap_counts_header_words():
    question = "How large was the fall in HbA1c with semaglutide in a randomized controlled trial?"
    item = draft(question, [*GOOD_TERMS, "randomized controlled trial"])
    assert "term_not_in_passage" in codes(check_draft(item, BODY, COUNTERS, header=NO_HEADER))
    with_header = check_draft(item, BODY, COUNTERS, header=HEADER)
    assert "term_not_in_passage" not in codes(with_header)
    without = check_draft(item, BODY, COUNTERS, header=NO_HEADER)
    assert with_header["measures"]["overlap_with_terms"] > without["measures"]["overlap_with_terms"]


def test_a_run_never_spans_the_join_between_header_and_body():
    # the header ends "... Results" and the body starts "Participants were": the joined words are no run
    question = "Which results participants were followed up for HbA1c and semaglutide?"
    result = check_draft(draft(question, GOOD_TERMS), BODY, COUNTERS, header=HEADER)
    assert result["measures"]["longest_copied_run"] == 2  # "participants were" from the body alone


def test_length_limit_uses_every_query_side_tokenizer():
    counters = {**COUNTERS, "medcpt-query": lambda text: 62}
    assert "too_long" in codes(check_draft(draft(GOOD, GOOD_TERMS), BODY, counters, header=NO_HEADER))


def test_span_and_core_offsets_must_hold_their_text():
    item = draft(GOOD, GOOD_TERMS)
    item["span"] = {**item["span"], "text": "HbA1c rose"}
    assert "span_mismatch" in codes(check_draft(item, BODY, COUNTERS, header=NO_HEADER))
    item = draft(GOOD, GOOD_TERMS, core="Weight")
    assert "core_outside_span" in codes(check_draft(item, BODY, COUNTERS, header=NO_HEADER))


def test_a_span_of_two_sentences_is_rejected():
    item = draft(GOOD, GOOD_TERMS, span="Participants were adults with type 2 diabetes. HbA1c fell by 0.8%")
    assert "span_two_sentences" in codes(check_draft(item, BODY, COUNTERS, header=NO_HEADER))


def test_kept_terms_must_be_in_the_passage_and_the_question():
    result = check_draft(draft(GOOD, ["HbA1c", "liraglutide"]), BODY, COUNTERS, header=NO_HEADER)
    assert {"code": "term_not_in_passage", "detail": "liraglutide"} in result["rejects"]
    result = check_draft(draft(GOOD, ["HbA1c", "placebo"]), BODY, COUNTERS, header=NO_HEADER)
    assert {"code": "term_not_in_question", "detail": "placebo"} in result["rejects"]


def test_banned_phrases_and_yes_no_openers_are_rejected():
    assert "banned_phrase" in codes(
        check_draft(draft(GOOD + " in this study", GOOD_TERMS), BODY, COUNTERS, header=NO_HEADER)
    )
    yes_no = "Did HbA1c fall when semaglutide was given at the higher dose?"
    assert "yes_no" in codes(check_draft(draft(yes_no, GOOD_TERMS), BODY, COUNTERS, header=NO_HEADER))


# ---- duplicates -----------------------------------------------------------------------------------------
def test_duplicates_reject_the_later_question_list_the_middle_band_and_report_the_spread():
    drafts = [
        {"id": "q1", "question": "What HbA1c change followed semaglutide treatment in adults?"},
        {"id": "q2", "question": "What HbA1c change followed semaglutide treatment in older adults?"},
        {"id": "q3", "question": "Which liver enzyme rose after weight loss surgery?"},
        {"id": "q4", "question": "What HbA1c change followed liraglutide in adults with obesity?"},
    ]
    result = check_duplicates(drafts)
    assert jaccard(drafts[0]["question"], drafts[1]["question"]) >= 0.6
    assert result["rejected"] == {
        "q2": {"like": "q1", "jaccard": jaccard(drafts[0]["question"], drafts[1]["question"])}
    }
    assert any(pair["ids"] == ["q1", "q4"] for pair in result["to_read"])
    assert result["spread"]["pairs"] == 6 and result["spread"]["min"] == 0.0


# ---- on the real tokenizers and chunks (skipped on a fresh clone) -----------------------------------------
def _real_counters():
    try:
        from navigator.answer_key.checks import query_counters

        return query_counters()
    except Exception:  # noqa: BLE001 - any failure to find the files means "not downloaded here": skip
        return None


REAL = _real_counters()


@pytest.mark.skipif(REAL is None, reason="tokenizer files not downloaded (.hf_cache/)")
def test_real_query_side_counts_and_the_identical_medcpt_tokenizers_agree():
    counts = {key: count(SEMAGLUTIDE) for key, count in REAL.items()}
    assert set(counts) == {"medcpt-cross", "minilm-cross", "medcpt-query"}
    assert counts["medcpt-query"] == counts["medcpt-cross"]  # byte-identical tokenizer files
    assert max(counts.values()) <= 61


def _real_chunks():
    try:
        from navigator.answer_key.sample import load_chunks

        return load_chunks()
    except Exception:  # noqa: BLE001 - no frozen chunk file here: skip
        return None


CHUNKS = _real_chunks()


@pytest.mark.skipif(CHUNKS is None, reason="frozen chunks not present")
def test_real_index_covers_every_chunk_and_returns_a_ranked_top_20():
    from navigator.answer_key.bm25 import chunk_index

    index = chunk_index(CHUNKS)
    assert index.n == 12364
    hits = index.search("semaglutide HbA1c reduction type 2 diabetes", 20)
    assert len(hits) == 20 and all(a[1] >= b[1] for a, b in itertools.pairwise(hits))
