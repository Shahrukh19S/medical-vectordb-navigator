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


def test_the_report_waits_for_both_records(tmp_path, capsys):
    assert m.run_report(root=tmp_path) == 2
    assert "not recorded yet" in capsys.readouterr().out
