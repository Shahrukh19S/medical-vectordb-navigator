"""Tests for navigator/evaluation/answers.py: the reference cut by the key's offsets, answer rows turned into judge
items, and the main answer run (hosted model only, resumable, written once) on a stand-in chain."""

import json
from types import SimpleNamespace

import pytest

from navigator.evaluation import answers as a
from navigator.generation import prompt
from navigator.retrieval.citations import Citation

BODY = "Intro sentence. In total, 34 participants were enrolled. More text."
SPAN = BODY.index("In total")
CHUNKS = {
    f"c{n}": {"id": f"c{n}", "pmcid": f"PMC{n}", "body": BODY if n == 1 else f"other body {n}", "header": "H"}
    for n in range(1, 7)
}
QUESTION = {
    "id": "s001",
    "question": "How many participants were enrolled?",
    "gold_main": "c1",
    "gold_also": [],
    "span": {"start": SPAN, "end": SPAN + len("In total, 34 participants were enrolled.")},
    "core": {"start": BODY.index("34"), "end": BODY.index("34") + 2},
}


def cite(n: str) -> Citation:
    return Citation(
        n, "PMC1", None, "T", "J", 2020, "S", 0, 10, "CC BY 4.0", "https://example.org/l", "https://example.org/a"
    )


@pytest.fixture(autouse=True)
def stub_passages(monkeypatch):
    monkeypatch.setattr(a, "load_passages", lambda ids: [(cite(i), f"text of {i}") for i in ids])


def test_the_reference_is_cut_from_the_gold_body_by_the_key_offsets():
    assert a.reference(QUESTION, CHUNKS) == ("In total, 34 participants were enrolled.", "34")


def test_answer_rows_become_judge_items_with_gold_class_and_articles():
    rows = [
        {"kind_of_row": "warm_up"},
        {
            "kind_of_row": "answer",
            "question": "s001",
            "passages": ["c1", "c2", "c3", "c4", "c5"],
            "reply": "34 [1].",
            "class": "answer",
        },
    ]
    (real,) = a.real_items(rows, {"s001": QUESTION}, CHUNKS)
    assert real.item.span.startswith("In total") and real.item.core == "34" and real.item.answer == "34 [1]."
    assert real.gold == frozenset({"c1"}) and real.passage_pmcids[0] == "PMC1" and len(real.item.passages) == 5


class StandIn:
    """A chain that answers every question with a cited sentence, and records whether a fallback was allowed."""

    def __init__(self, fail_on=None):
        self.cap, self.fallback_flags, self.fail_on = None, [], fail_on

    def generate(self, messages, *, allow_fallback=True):
        self.fallback_flags.append(allow_fallback)
        self.cap.take()
        if self.fail_on and self.fail_on in messages[-1].content:
            from navigator.generation.providers import ProvidersExhausted

            raise ProvidersExhausted([])
        return SimpleNamespace(
            text="34 participants [1].",
            to_dict=lambda: {"model": "stand-in", "usage": {}, "cost_usd": 0.001, "seconds": 1.0},
        )


def project(tmp_path, winner="hybrid+medcpt-cross"):
    (tmp_path / "results").mkdir()
    per_question = {f"s00{i}": {"top_ids": ["c1", "c2", "c3", "c4", "c5", "c6"]} for i in (1, 2)}
    scores = {"winner": {"winner": winner}, "per_question": {"hybrid+medcpt-cross": per_question}}
    (tmp_path / a.SCORES_RECORD).write_text(json.dumps(scores), encoding="utf-8")
    return tmp_path


QUESTIONS = {"s001": QUESTION, "s002": {**QUESTION, "id": "s002", "question": "Second question about enrolment?"}}


def test_the_main_run_uses_the_hosted_model_only_and_writes_the_record_once(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "summarise_main", lambda rows: {"answered": len(rows)})
    root, chain = project(tmp_path), StandIn()
    record = a.answer_main(QUESTIONS, chain=chain, root=root, progress=tmp_path / "progress.jsonl")
    assert chain.fallback_flags == [False, False]
    assert record["prompt"] == {"version": prompt.PROMPT_VERSION, "fingerprint": prompt.PROMPT_FINGERPRINT}
    assert [r["question"] for r in record["rows"]] == ["s001", "s002"] and record["rows"][0]["passages"] == [
        "c1",
        "c2",
        "c3",
        "c4",
        "c5",
    ]
    assert record["rows"][0]["gold_in_passages"] is True and record["call_cap"]["sent"] == 2
    with pytest.raises(a.AnswerStop, match="written once"):
        a.answer_main(QUESTIONS, chain=StandIn(), root=root, progress=tmp_path / "progress.jsonl")


def test_a_failed_call_keeps_earlier_answers_and_a_resume_never_pays_twice(tmp_path, monkeypatch):
    monkeypatch.setattr(a, "summarise_main", lambda rows: {})
    root, progress = project(tmp_path), tmp_path / "progress.jsonl"
    with pytest.raises(a.AnswerStop, match="kept"):
        a.answer_main(QUESTIONS, chain=StandIn(fail_on="Second question"), root=root, progress=progress)
    resumed = StandIn()
    record = a.answer_main(QUESTIONS, chain=resumed, root=root, progress=progress)
    assert len(resumed.fallback_flags) == 1 and len(record["rows"]) == 2


def test_a_changed_search_setup_stops_the_run(tmp_path):
    with pytest.raises(a.AnswerStop, match="chosen setup"):
        a.answer_main(QUESTIONS, chain=StandIn(), root=project(tmp_path, winner="dense"), progress=tmp_path / "p.jsonl")
