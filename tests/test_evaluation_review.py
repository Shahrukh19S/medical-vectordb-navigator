"""Tests for navigator/evaluation/review.py: marks saved one by one with timestamps, a screen that shows nothing of
the judge, the seeded review and display orders, the agreement counts and the pre-registered thresholds."""

import json

from navigator.evaluation import controls, review
from navigator.evaluation.judge import JudgeItem
from navigator.retrieval.citations import Citation


def cite(n: int) -> Citation:
    return Citation(
        f"c{n}",
        f"PMC{n}",
        None,
        f"Title {n}",
        "J",
        2020,
        "Results",
        0,
        10,
        "CC BY 4.0",
        "https://example.org/l",
        "https://example.org/a",
    )


def item(qid: str, reply_class: str = "answer") -> controls.RealItem:
    passages = tuple((cite(n), f"full passage text {n}") for n in range(1, 6))
    return controls.RealItem(
        JudgeItem(qid, f"Question {qid}?", passages, f"Answer {qid} [1].", "span", "34"),
        tuple(f"c{n}" for n in range(1, 6)),
        tuple(f"PMC{n}" for n in range(1, 6)),
        frozenset({"c1"}),
        reply_class,
    )


class Script:
    """Replies to prompts in order, recording each prompt."""

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def test_each_mark_is_saved_with_its_timestamp_and_a_refusal_is_asked_the_refusal_question(tmp_path):
    path = tmp_path / "marks.json"
    ask = Script(["maybe", "p", "y", "looked up HbA1c", "n", ""])
    rows = review.collect_marks([item("s001"), item("s002", "not_supported")], path, ask=ask, show=lambda text: None)
    assert rows[0] | {"at": None} == {
        "question": "s001",
        "refusal_row": False,
        "correct_fact": "partly",
        "unsupported": "yes",
        "notes": "looked up HbA1c",
        "at": None,
    }
    assert rows[1]["refusal_row"] and rows[1]["refusal_right"] == "no" and "correct_fact" not in rows[1]
    assert all(r["at"].endswith("+00:00") for r in rows)
    assert json.loads(path.read_text(encoding="utf-8"))["rows"] == rows
    assert sum("right fact" in p for p in ask.prompts) == 2  # the invalid "maybe" was asked again


def test_a_resumed_sitting_skips_what_is_already_marked(tmp_path):
    path = tmp_path / "marks.json"
    review.collect_marks([item("s001")], path, ask=Script(["y", "n", ""]), show=lambda text: None)
    ask = Script(["n", "n", ""])
    rows = review.collect_marks([item("s001"), item("s002")], path, ask=ask, show=lambda text: None)
    assert [r["question"] for r in rows] == ["s001", "s002"] and len(ask.prompts) == 3


def test_the_screen_shows_the_answer_its_passages_and_the_exact_answer_and_nothing_of_the_judge():
    text = review.screen(item("s001"))
    assert "Question s001?" in text and "EXACT ANSWER (from the key): 34" in text and "Answer s001 [1]." in text
    assert text.count("full passage text") == 5
    for word in ("judge", "grade", "flag", "random", "faithful"):
        assert word not in text.lower()


def kinds(order: list[str]) -> tuple[int, int]:
    """(flagged, fine) counts in a review order (flagged ids start with f, fine ones with r)."""
    return sum(q.startswith("f") for q in order), sum(q.startswith("r") for q in order)


def test_the_flagged_count_alone_sets_how_many_flagged_answers_are_reviewed():
    assert [review.flagged_size(n) for n in (0, 2, 10, 11, 15, 40)] == [0, 2, 10, 11, 15, 15]
    assert (review.FLAGGED_CAP, review.FLAGGED_CAP_RAISED, review.FINE_COUNT) == (10, 15, 5)


def test_the_review_order_holds_the_written_numbers_of_each_kind_and_alternates():
    fine = [f"r{i}" for i in range(60)]
    # 10 flagged or fewer: all of them; more than 10: up to 15; always exactly 5 fine; at most 20 in all.
    assert kinds(review.review_order([f"f{i}" for i in range(2)], fine)) == (2, 5)
    assert kinds(review.review_order([f"f{i}" for i in range(10)], fine)) == (10, 5)
    assert kinds(review.review_order([f"f{i}" for i in range(12)], fine)) == (12, 5)
    order = review.review_order([f"f{i}" for i in range(40)], fine)
    assert kinds(order) == (15, 5) and len(order) == 20
    assert order == review.review_order([f"f{i}" for i in range(40)], fine)  # seeded: the same every time
    assert [q[0] for q in order[:10]] == ["f", "r"] * 5 and all(q.startswith("f") for q in order[10:])
    # Fewer fine answers than 5 exist: all of them, never an error.
    assert kinds(review.review_order(["f0"], ["r0", "r1"])) == (1, 2)


def test_the_display_order_is_a_separate_shuffle_of_the_same_answers():
    selected = review.review_order([f"f{i}" for i in range(15)], [f"r{i}" for i in range(15)])
    shown = review.display_order(selected)
    assert sorted(shown) == sorted(selected) and shown != selected and review.DISPLAY_SEED != review.REVIEW_SEED


def test_the_thresholds_are_the_pre_registered_ones():
    assert review.review_outcome(24, 30) == "pass" and review.review_outcome(23, 30) == "limited_trust"
    assert review.review_outcome(15, 30) == "limited_trust" and review.review_outcome(14, 30) == "stop"
    assert review.review_outcome(0, 0) == "no_items"


def test_agreement_is_counted_per_metric_overall_and_on_the_random_items():
    marks = [
        {"question": "a", "refusal_row": False, "correct_fact": "yes", "unsupported": "no"},
        {"question": "b", "refusal_row": False, "correct_fact": "partly", "unsupported": "yes"},
        {"question": "c", "refusal_row": True, "refusal_right": "yes"},
    ]
    judged = {
        "a": {"correctness": "yes", "unsupported": False, "refusal_verdict": "right"},
        "b": {"correctness": "yes", "unsupported": True, "refusal_verdict": "right"},
        "c": {"correctness": None, "unsupported": None, "refusal_verdict": "right"},
    }
    result = review.agreement(marks, judged, random_ids={"a"})
    assert result["correctness"] == {
        "agree": 1,
        "reviewed": 2,
        "random_agree": 1,
        "random_reviewed": 1,
        "outcome": "limited_trust",
    }
    assert result["faithfulness"]["agree"] == 2 and result["refusals"] == {"reviewed": 1, "agree_with_code": 1}


def test_the_labels_fingerprint_is_the_file_bytes(tmp_path):
    path = tmp_path / "marks.json"
    review.save_marks([{"question": "s001"}], path)
    import hashlib

    assert review.file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()
