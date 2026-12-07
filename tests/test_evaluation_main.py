"""Tests for navigator/evaluation/__main__.py: no paid command sends without --spend, blind labels refused once a
judge run started, the prompt check and the audition run end to end on stand-ins (resumable, written once), a
grading survives its round trip through a record, and the report and flags follow the written rules."""

import json

import pytest

from navigator.evaluation import __main__ as m
from navigator.evaluation import controls, judge
from navigator.evaluation.judge import Grading, JudgeItem
from navigator.retrieval.citations import Citation


@pytest.fixture(autouse=True)
def working_folder(tmp_path, monkeypatch):
    """Every progress file and ledger goes to a temporary folder; a real client can never be built."""
    monkeypatch.setattr(m, "DATA_DIR", tmp_path / "data")

    def no_client(*args, **kwargs):
        raise AssertionError("a real client was built")

    monkeypatch.setattr(judge, "make_client", no_client)
    return tmp_path


def cite(n: int, pmcid: str) -> Citation:
    return Citation(
        f"{pmcid}-{n}",
        pmcid,
        None,
        "T",
        "J",
        2020,
        "S",
        0,
        10,
        "CC BY 4.0",
        "https://example.org/l",
        "https://example.org/a",
    )


def real(n: int, reply_class: str = "answer") -> controls.RealItem:
    core = f"{30 + n} participants"
    span = f"In total, {core} were enrolled."
    ids = tuple(f"q{n}p{k}" for k in range(5))
    pmcids = (f"PMC{n}",) * 5
    passages = tuple((cite(k, pmcids[k]), span if k == 0 else f"Unrelated finding {k} in study {n}.") for k in range(5))
    answer = (
        f"The study enrolled {core} [1]."
        if reply_class == "answer"
        else "The provided research passages do not answer this question."
    )
    return controls.RealItem(
        JudgeItem(f"s{n:03d}", f"How many in study {n}?", passages, answer, span, core),
        ids,
        pmcids,
        frozenset({ids[0]}),
        reply_class,
    )


ITEMS = [real(n) for n in range(1, 20)] + [real(20, "not_supported")]
POOL = [
    controls.PoolPassage(
        f"pool{k}",
        f"PMCX{k}",
        cite(k, f"PMCX{k}"),
        f"Insulin resistance was associated with reduced glucose uptake in cohort {k}.",
    )
    for k in range(40)
]


@pytest.mark.parametrize(
    "argv",
    [["select-judge", "--prompt-check"], ["select-judge"], ["select-judge", "--effort-high"], ["answer"], ["grade"]],
)
def test_no_paid_command_sends_anything_without_spend(argv, capsys):
    assert m.main(argv) == 0
    assert "Nothing sent: add --spend" in capsys.readouterr().out


def test_the_answer_preview_never_calls_its_estimate_a_dollar_stop(capsys):
    # The answer run is bounded by its call cap alone (no dollar check exists on its path), so its preview must not
    # print a "dollar stop"; the grading run's stop IS checked before every send, so its preview keeps the word.
    assert m.main(["answer"]) == 0
    answer_text = capsys.readouterr().out
    assert "dollar stop" not in answer_text and "the only bound" in answer_text and "not a stop" in answer_text
    assert m.main(["grade"]) == 0
    assert "dollar stop $16.00" in capsys.readouterr().out


def test_blind_labels_are_refused_once_a_judge_run_has_started(capsys, monkeypatch):
    collected = []
    monkeypatch.setattr(m, "saved_items", lambda root=None: [])
    monkeypatch.setattr(m.review, "collect_marks", lambda *args, **kwargs: collected.append(args))
    monkeypatch.setattr(m.review, "file_sha256", lambda path: "not read")
    progress, _ = m.files("prompt_check")
    progress.parent.mkdir(parents=True)
    progress.write_text("", encoding="utf-8")
    assert m.main(["review", "--labels"]) == 2
    assert collected == [] and "before any judge output" in capsys.readouterr().out


def grade_by_id(item: JudgeItem) -> Grading:
    """A stand-in judge that catches every plant and grades real answers as fine (by the item's id)."""
    kind = item.item_id.split("-")[1] if item.item_id.startswith("plant-") else "real"
    claims = [{"claim": "a", "supported": True}] + (
        [{"claim": "b", "supported": False}] if kind == "faithfulness" else []
    )
    return Grading(
        item_id=item.item_id,
        model="stand-in",
        status=judge.GRADED,
        claims=claims,
        correctness="no" if kind == "correctness" else "yes",
        context_recall="no" if kind == "context_recall" else "yes",
        relevance="no" if kind == "relevance" else "yes",
        sends=[{"seconds": 1.0, "cost_usd": 0.01, "usage": {"output_tokens": 900}}],
    )


@pytest.fixture
def stand_in_judge(monkeypatch):
    calls = []

    def grade(self, item):
        calls.append((self.model, item.item_id, self.effort))
        return grade_by_id(item)

    monkeypatch.setattr(judge.Judge, "grade", grade)
    return calls


def test_the_prompt_check_grades_five_answers_once_per_candidate_and_resumes_without_resending(
    tmp_path, stand_in_judge
):
    assert m.run_prompt_check(client=object(), root=tmp_path, items=ITEMS) == 0
    assert len(stand_in_judge) == 10 and len({i for _, i, _ in stand_in_judge}) == 5
    assert "s020" not in {i for _, i, _ in stand_in_judge}  # a refusal is never chosen
    m.run_prompt_check(client=object(), root=tmp_path, items=ITEMS)
    assert len(stand_in_judge) == 10
    (tmp_path / "results").mkdir()
    assert m.run_prompt_check(record=True, root=tmp_path) == 0
    record = json.loads((tmp_path / m.PROMPT_CHECK_RECORD).read_text(encoding="utf-8"))
    assert record["largest_output_tokens"] == 900 and len(record["gradings"]) == 10
    assert m.run_prompt_check(record=True, root=tmp_path) == 2  # written once


def test_the_audition_refuses_until_the_output_bound_is_set(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "JUDGE_MAX_TOKENS", None)
    assert m.run_audition(client=object(), root=tmp_path, prepared=(ITEMS, [])) == 2


def test_the_output_bound_is_the_pre_registered_one():
    assert m.JUDGE_MAX_TOKENS == 4_000


def test_the_audition_interleaves_candidates_grades_twice_and_locks_a_judge(tmp_path, monkeypatch, stand_in_judge):
    monkeypatch.setattr(m, "JUDGE_MAX_TOKENS", 4000)
    plants = controls.build_plants(ITEMS, POOL)
    labels = tmp_path / "labels.json"
    labels.write_text(
        json.dumps({"rows": [{"question": r.item.item_id, "correct_fact": "yes", "unsupported": "no"} for r in ITEMS]}),
        encoding="utf-8",
    )
    (tmp_path / "results").mkdir()
    assert m.run_audition(client=object(), root=tmp_path, prepared=(ITEMS, plants), labels_path=labels) == 0
    assert len(stand_in_judge) == 160
    assert [c for c, _, _ in stand_in_judge[:2]] == list(judge.CANDIDATES)  # item by item, both candidates
    assert {e for _, _, e in stand_in_judge} == {"medium"}
    record = json.loads((tmp_path / m.SELECTION_RECORD).read_text(encoding="utf-8"))
    assert record["outcome"] == "locked" and record["winner"] in judge.CANDIDATES and len(record["plants"]) == 20
    assert record["plant_set_fingerprint"] == controls.plant_set_fingerprint(plants)


def test_a_grading_survives_its_round_trip_through_a_record():
    original = grade_by_id(JudgeItem("plant-faithfulness-s001", "q", (), "a", "s", "c"))
    rebuilt = m.grading_from(original.to_record())
    assert rebuilt.to_record() == original.to_record() and rebuilt.unsupported == 1


def records(gold_in=True, reply_class="answer", correctness=("yes", "yes", "yes"), reply="They enrolled 34 [1]."):
    answers_record = {"rows": [{"question": "s001", "class": reply_class, "gold_in_passages": gold_in, "reply": reply}]}
    gradings = []
    for repeat, label in enumerate(correctness, start=1):
        g = grade_by_id(JudgeItem("s001", "q", (), "a", "s", "c"))
        g.correctness = label
        gradings.append({"repeat": repeat, **g.to_record()})
    return answers_record, {"gradings": gradings}


KEY = {"s001": {"gold_main": "c1", "core": {"start": 0, "end": 2}, "span": {"start": 0, "end": 5}}}
CHUNKS = {"c1": {"body": "34 participants"}}


def test_flags_follow_the_written_union_of_kinds():
    assert m.flags(*records(), KEY, CHUNKS) == {}
    assert m.flags(*records(correctness=("yes", "partly", "partly")), KEY, CHUNKS)["s001"] == [
        "grades_disagree",
        "correctness_partly",
        "number_check_disagrees",
    ]
    assert m.flags(*records(reply="They enrolled 35 [1]."), KEY, CHUNKS)["s001"] == ["number_check_disagrees"]
    assert "refusal" in m.flags(*records(reply_class="not_supported"), KEY, CHUNKS)["s001"]


def test_the_summary_reports_code_decided_recall_and_keeps_refusals_apart():
    summary = m.summary(*records())
    assert summary["context_recall"]["decided_by_code"] == 1 and summary["correctness"]["counts"]["yes"] == 1
    refused = m.summary(*records(reply_class="not_supported", gold_in=False))
    assert refused["refusals"] == {"count": 1, "right": 1, "needs_review": ["s001"]}
    # A refusal is scored on none of the four metrics, context recall included: the judge's "yes" on it decides only
    # that the refusal needs review, never a recall count.
    recall = refused["context_recall"]
    assert recall["n"] == 0 and recall["decided_by_code"] == 0 and recall["decided_by_judge"] == 0


def test_the_summary_reports_the_number_check_beside_the_judge():
    assert m.summary(*records())["number_check"] is None  # no key and chunks: not computed
    agrees = m.summary(*records(), key=KEY, chunks=CHUNKS)["number_check"]
    assert agrees == {"answers_with_a_number": 1, "number_stated": 1, "differs_from_judge": []}
    wrong_number = m.summary(*records(reply="They enrolled 35 [1]."), key=KEY, chunks=CHUNKS)["number_check"]
    assert wrong_number == {"answers_with_a_number": 1, "number_stated": 0, "differs_from_judge": ["s001"]}
    refused = m.summary(*records(reply_class="not_supported", gold_in=False), key=KEY, chunks=CHUNKS)
    assert refused["number_check"]["answers_with_a_number"] == 0  # refusals are left out here too


def blank(item_id: str) -> Grading:
    return Grading(item_id=item_id, model="stand-in", status=judge.BLANK, blank_reason="not_json")


class ScriptedGrader:
    """Grades by a script: `blanks[item]` is how many times that item comes back blank before a real grade."""

    def __init__(self, blanks: dict[str, int]):
        self.blanks, self.calls = dict(blanks), []

    def grade(self, item):
        self.calls.append(item.item_id)
        if self.blanks.get(item.item_id, 0) > 0:
            self.blanks[item.item_id] -= 1
            return blank(item.item_id)
        return grade_by_id(item)


def test_a_blank_grading_is_regraded_once_and_only_the_final_attempt_counts(tmp_path):
    progress = tmp_path / "progress.jsonl"
    items = [real(1), real(2), real(3)]
    # s001: blank once (the regrade succeeds); s002: blank every time (the regrade is the final, blank, grade).
    grader = ScriptedGrader({"s001": 1, "s002": 99})
    m.grade_with_one_regrade(grader, items, 3, progress)
    assert grader.calls.count("s001") == 4 and grader.calls.count("s002") == 6 and grader.calls.count("s003") == 3
    final, replaced = m.final_and_replaced(m.read_jsonl(progress))
    assert len(final) == 9  # exactly one grade per (answer, repeat): never a fourth grade
    assert sorted((g["item"], g["repeat"]) for g in replaced) == [("s001", 1), ("s002", 1), ("s002", 2), ("s002", 3)]
    statuses = {(g["item"], g["repeat"]): g["status"] for g in final}
    assert statuses[("s001", 1)] == judge.GRADED and statuses[("s002", 2)] == judge.BLANK
    assert len(m.per_answer({"gradings": final})["s001"]) == 3


def test_a_resume_after_a_blank_sends_only_the_missing_regrade(tmp_path):
    progress = tmp_path / "progress.jsonl"
    m.append_jsonl(progress, {"repeat": 1, "attempt": 1, "grading": blank("s001").to_record()})
    grader = ScriptedGrader({})
    m.grade_with_one_regrade(grader, [real(1)], 1, progress)
    assert grader.calls == ["s001"]
    final, replaced = m.final_and_replaced(m.read_jsonl(progress))
    assert [g["status"] for g in final] == [judge.GRADED] and len(replaced) == 1
    m.grade_with_one_regrade(grader, [real(1)], 1, progress)
    assert grader.calls == ["s001"]  # nothing left to send


def test_the_grading_record_holds_one_grade_per_pair_and_counts_the_regrades(tmp_path, monkeypatch):
    calls = {"n": 0}

    def grade(self, item):
        calls["n"] += 1
        return blank(item.item_id) if calls["n"] == 1 else grade_by_id(item)

    monkeypatch.setattr(judge.Judge, "grade", grade)
    (tmp_path / "results").mkdir()
    (tmp_path / m.SELECTION_RECORD).write_text(
        json.dumps({"outcome": "locked", "winner": "claude-sonnet-5-5", "effort": "medium"}), encoding="utf-8"
    )
    assert m.run_grade(client=object(), root=tmp_path, items=[real(1), real(2)]) == 0
    record = json.loads((tmp_path / m.GRADES_RECORD).read_text(encoding="utf-8"))
    assert len(record["gradings"]) == 2 * m.GRADINGS_PER_ANSWER and record["blank_regrades"]["count"] == 1
    assert calls["n"] == 2 * m.GRADINGS_PER_ANSWER + 1


REVIEW_KEY = {
    f"s00{n}": {"gold_main": "c1", "core": {"start": 0, "end": 2}, "span": {"start": 0, "end": 15}} for n in (1, 2, 3)
}


@pytest.fixture
def review_world(tmp_path, monkeypatch):
    """Three graded answers (s001 flagged: correctness grades yes, partly, partly), on disk where the review reads."""
    monkeypatch.setattr(m, "REVIEW_MARKS", tmp_path / "data" / "review_marks.json")
    monkeypatch.setattr(m.answers, "load_chunks", lambda root=None: CHUNKS)
    monkeypatch.setattr(m.answers, "real_items", lambda rows, key, chunks: [real(int(r["question"][1:])) for r in rows])
    rows, gradings = [], []
    for n, labels in ((1, ("yes", "partly", "partly")), (2, ("yes",) * 3), (3, ("yes",) * 3)):
        qid = f"s00{n}"
        rows.append({"question": qid, "class": "answer", "gold_in_passages": True, "reply": "They enrolled 34 [1]."})
        for repeat, label in enumerate(labels, start=1):
            g = grade_by_id(JudgeItem(qid, "q", (), "a", "s", "c"))
            g.correctness = label
            gradings.append({"repeat": repeat, **g.to_record()})
    (tmp_path / "results").mkdir()
    (tmp_path / m.answers.MAIN_ANSWERS_RECORD).write_text(json.dumps({"rows": rows}), encoding="utf-8")
    (tmp_path / m.GRADES_RECORD).write_text(json.dumps({"gradings": gradings}), encoding="utf-8")
    return tmp_path


class Replies:
    def __init__(self, replies):
        self.replies = list(replies)

    def __call__(self, prompt):
        return self.replies.pop(0)


def quiet(text: str) -> None:
    """A stand-in for the screen: shows nothing."""


def test_the_review_writes_no_record_until_the_second_sitting_and_counts_the_final_marks(review_world):
    # First sitting: every answer marked "right fact yes, nothing unsupported", no note. No record yet.
    assert m.run_review_sample(review_world, ask=Replies(["y", "n", ""] * 3), show=quiet, key=REVIEW_KEY) == 0
    assert not (review_world / m.REVIEW_RECORD).exists()
    first = {r["question"]: r["correct_fact"] for r in json.loads(m.REVIEW_MARKS.read_text(encoding="utf-8"))["rows"]}
    assert first == {"s001": "yes", "s002": "yes", "s003": "yes"}
    # Second sitting: s001's fact mark changed to "partly" after the second read, with a reason; then the record.
    changes = Replies(["s001", "c", "p", "after the second read", ""])
    assert m.run_review_record(review_world, ask=changes, show=quiet, key=REVIEW_KEY) == 0
    record = json.loads((review_world / m.REVIEW_RECORD).read_text(encoding="utf-8"))
    # One flagged answer (all of it reviewed) and the two fine ones (fewer than 5 exist, so both).
    assert record["sizes"] == {"flagged": 1, "flagged_reviewed": 1, "fine_reviewed": 2}
    s001 = next(r for r in record["marks"] if r["question"] == "s001")
    assert s001["correct_fact"] == "partly" and s001["changes"][0] | {"at": None} == {
        "field": "correct_fact",
        "from": "yes",
        "to": "partly",
        "reason": "after the second read",
        "at": None,
    }
    # The judge's median for s001 is "partly": agreement counts the FINAL mark (3 of 3; the first marks gave 2 of 3).
    assert record["agreement"]["correctness"]["agree"] == 3


def test_the_review_record_refuses_a_first_sitting_that_stopped_partway(review_world, capsys):
    # The sitting stops after one answer (the scripted replies run out); that one mark is already saved.
    with pytest.raises(IndexError):
        m.run_review_sample(review_world, ask=Replies(["y", "n", ""]), show=quiet, key=REVIEW_KEY)
    assert len(json.loads(m.REVIEW_MARKS.read_text(encoding="utf-8"))["rows"]) == 1
    assert m.run_review_record(review_world, ask=Replies([""]), show=quiet, key=REVIEW_KEY) == 2
    assert "cover 1 answers, not the 3 drawn" in capsys.readouterr().out
    assert not (review_world / m.REVIEW_RECORD).exists()


def test_the_review_record_refuses_marks_for_an_answer_outside_the_drawn_sample(review_world, capsys):
    m.run_review_sample(review_world, ask=Replies(["y", "n", ""] * 3), show=quiet, key=REVIEW_KEY)
    rows = json.loads(m.REVIEW_MARKS.read_text(encoding="utf-8"))["rows"]
    m.REVIEW_MARKS.write_text(json.dumps({"rows": [*rows, {**rows[0], "question": "s099"}]}), encoding="utf-8")
    assert m.run_review_record(review_world, ask=Replies([""]), show=quiet, key=REVIEW_KEY) == 2
    assert "cover 4 answers, not the 3 drawn" in capsys.readouterr().out
    assert not (review_world / m.REVIEW_RECORD).exists()


def test_the_report_waits_for_both_records(tmp_path, capsys):
    assert m.run_report(root=tmp_path) == 2
    assert "not recorded yet" in capsys.readouterr().out
