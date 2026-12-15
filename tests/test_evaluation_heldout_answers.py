"""Tests for the held-out opening (navigator/evaluation/heldout_answers.py and the `heldout-open` command path).

Everything runs on small synthetic worlds: no key file of the project is read, no service is called, nothing is paid.
What is proven:
- the opening's and the rehearsal's files never overlap, and a rehearsal starts from nothing;
- the key opens exactly once: the questions are saved at once, a resume reads them back (checked against the
  opening's fingerprint), and an earlier opening with nothing saved is refused rather than repeated;
- retrieval is scored by the sealed held-out functions and hands each question the chosen setup's top five, saved
  once so a resume answers from the same passages;
- answers run under their own cap of 24 with no fallback; replies from another model are caught;
- the rehearsal replays the saved main answers (a prompt with other passages stops it) and the recorded gradings,
  opens no gated key and writes no results record, and passes only when it reproduces main;
- the pin refuses failed rehearsals and changed files, and the opening refuses without a pin, with a changed pinned
  file, or with a reason that does not name the pin;
- the opening writes its record once in the shape the results tab reads.
"""

# json: the synthetic records
import json

# Path: the synthetic project roots
from pathlib import Path

# SimpleNamespace: a stand-in live generation
from types import SimpleNamespace

# numpy: the stand-in stored vectors of the retrieval world
import numpy as np

# pytest: fixtures and raises
import pytest

# The small sealed retrieval world of the retrieval rehearsal's tests, reused so the held-out scoring is checked on
# the very fixture its functions were proven on (the `world` fixture is used by name below).
from test_retrieval_heldout import CHUNKS as RCHUNKS
from test_retrieval_heldout import FROZEN, FakeReranker, expected_pipeline_lists, fake_encode, qid_of, world  # noqa: F401
from test_retrieval_heldout import QUESTIONS as RQUESTIONS

from navigator.answer_key import CHUNKS_FINGERPRINT
from navigator.answer_key.freeze import FILE_NAMES, fingerprint
from navigator.evaluation import __main__ as m
from navigator.evaluation import answers, judge, results_tab
from navigator.evaluation import heldout_answers as ha
from navigator.evaluation.judge import Grading
from navigator.generation import prompt, providers
from navigator.generation.__main__ import summarise_main
from navigator.retrieval import index
from navigator.retrieval.citations import Citation

ANSWER_MODEL = providers.VERTEX.model
JUDGE_MODEL = "claude-sonnet-5-5"
BODY = "Intro. In total, 34 participants were enrolled. More."


def cite(chunk_id: str) -> Citation:
    return Citation(
        chunk_id,
        "PMC1",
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


@pytest.fixture(autouse=True)
def stand_ins(tmp_path, monkeypatch):
    """Passages from a stand-in, the working folder in a temporary place, and no real client or key."""
    monkeypatch.setattr(answers, "load_passages", lambda ids: [(cite(i), f"text of {i}") for i in ids])
    monkeypatch.setattr(m, "DATA_DIR", tmp_path / "data")

    def no_client(*args, **kwargs):
        raise AssertionError("a real client was built")

    monkeypatch.setattr(judge, "make_client", no_client)


def question(qid: str, text: str) -> dict:
    start = BODY.index("In total")
    return {
        "id": qid,
        "question": text,
        "gold_main": "c1",
        "gold_also": [],
        "span": {"start": start, "end": start + len("In total, 34 participants were enrolled.")},
        "core": {"start": BODY.index("34"), "end": BODY.index("34") + 2},
    }


QUESTIONS = [question("s001", "How many participants were enrolled?"), question("s002", "Second question here?")]
KEY = {q["id"]: q for q in QUESTIONS}
HANDED_ON = {"s001": ["c1", "c2", "c3", "c4", "c5"], "s002": ["c2", "c3", "c4", "c5", "c6"]}
SUMMARY = {"primary_hit_count": 1, "mrr": 0.5, "hit_counts": {"5": 1}, "questions": 2}


class StandIn:
    """A live-shaped chain: answers every prompt with a cited number, reporting the given model."""

    def __init__(self, reported=ANSWER_MODEL):
        self.cap, self.fallback_flags, self.reported = None, [], reported

    def generate(self, messages, *, allow_fallback=True):
        self.fallback_flags.append(allow_fallback)
        self.cap.take()
        record = {
            "provider": "vertex",
            "model": ANSWER_MODEL,
            "reported_model": self.reported,
            "fell_back": False,
            "usage": {"input_tokens": 10, "output_tokens": 5, "thinking_tokens": 0},
            "cost_usd": 0.001,
            "seconds": 1.0,
        }
        return SimpleNamespace(text="34 participants [1].", to_dict=lambda: dict(record))


def grading(item_id: str, model: str = JUDGE_MODEL) -> Grading:
    return Grading(
        item_id=item_id,
        model=model,
        status=judge.GRADED,
        claims=[{"claim": "a", "supported": True}],
        correctness="yes",
        context_recall="yes",
        relevance="yes",
        reported_model=model,
        sends=[{"seconds": 1.0, "cost_usd": 0.01, "usage": {"output_tokens": 100}}],
    )


class Grader:
    """A live-shaped grader: grades every answer fine, as the given model."""

    def __init__(self, model=JUDGE_MODEL):
        self.model, self.calls = model, []

    def grade(self, item):
        self.calls.append(item.item_id)
        return grading(item.item_id, self.model)


def write(root: Path, relative: str, data) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def retrieval_of(handed_on: dict) -> dict:
    return {
        "setup": "hybrid+medcpt-cross",
        "questions": len(handed_on),
        "hit_count": 1,
        "embedding_comparison": {"bge-m3": SUMMARY},
        "pipeline": {"hybrid+medcpt-cross": SUMMARY},
        "handed_on": handed_on,
    }


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project root holding every main record the opening path reads, made by the real code on stand-ins."""
    root = tmp_path / "project"
    chunks = [{"id": f"c{n}", "pmcid": f"PMC{n}", "header": "H", "body": BODY} for n in range(1, 7)]
    (root / index.CHUNKS_FILE).parent.mkdir(parents=True, exist_ok=True)
    (root / index.CHUNKS_FILE).write_text("".join(json.dumps(c) + "\n" for c in chunks), encoding="utf-8")
    rows, _ = answers.answer_all(KEY, HANDED_ON, StandIn(), 10, tmp_path / "main_progress.jsonl")
    write(root, answers.MAIN_ANSWERS_RECORD, {"rows": rows, "summary": summarise_main(rows)})
    gradings = [{"repeat": r, **grading(q).to_record()} for q in KEY for r in (1, 2, 3)]
    write(root, m.GRADES_RECORD, {"gradings": gradings})
    write(root, m.REVIEW_RECORD, {"flag_counts": {"reviewable": 0, "recall_only": 0}})
    write(root, m.SELECTION_RECORD, {"winner": JUDGE_MODEL, "effort": "medium", "outcome": "locked"})
    write(root, ha.heldout.EMBEDDING_SCORES_FILE, {"summaries": {"bge-m3": SUMMARY}})
    write(root, ha.heldout.RETRIEVAL_SCORES_FILE, {"summaries": {"hybrid+medcpt-cross": SUMMARY}})
    monkeypatch.setattr(m, "_key", lambda: KEY)  # the main report reads the main key through this
    return root


def fixed_retrieval(monkeypatch, handed_on=HANDED_ON) -> list:
    """Retrieval replaced by a fixed result (its scoring is tested on its own below); returns the call log."""
    calls = []

    def scored(questions, chunks, services, root):
        calls.append([q["id"] for q in questions])
        return retrieval_of(dict(handed_on))

    monkeypatch.setattr(ha, "score_retrieval", scored)
    return calls


def main_loader(calls: list):
    def load(group, reason=None, results_dir=None):
        calls.append(group)
        assert group == "main", "the rehearsal opened a gated key"
        return QUESTIONS

    return load


# --- 1. Files ---------------------------------------------------------------------------------------------------


def test_the_opening_and_the_rehearsal_never_share_a_file_and_a_rehearsal_starts_from_nothing(tmp_path):
    opening, first = ha.opening_files(tmp_path / "data"), ha.rehearsal_files(tmp_path)
    assert not set(opening.all()) & set(first.all())
    assert len(set(opening.all())) == len(opening.all()) == 5
    first.answers.write_text("left over", encoding="utf-8")
    again = ha.rehearsal_files(tmp_path)
    assert not again.answers.exists()


# --- 2. The one opening ------------------------------------------------------------------------------------------


@pytest.fixture
def heldout_key(tmp_path):
    """A held-out key file the real key loader accepts, in a temporary results folder."""
    results = tmp_path / "results"
    write(
        tmp_path,
        f"results/{FILE_NAMES['heldout']}",
        {
            "chunks_fingerprint": CHUNKS_FINGERPRINT,
            "fingerprint": fingerprint(QUESTIONS),
            "count": len(QUESTIONS),
            "questions": QUESTIONS,
        },
    )
    return results


def test_the_key_opens_once_and_a_resume_reads_the_saved_questions(tmp_path, heldout_key):
    files = ha.opening_files(tmp_path / "data")
    first = ha.open_questions("the one opening under pin abc", files, heldout_key)
    assert first == QUESTIONS and files.questions.exists()
    assert len(ha.openings("heldout", heldout_key)) == 1
    resumed = ha.open_questions("the one opening under pin abc", files, heldout_key)
    assert resumed == QUESTIONS and len(ha.openings("heldout", heldout_key)) == 1


def test_an_earlier_opening_with_nothing_saved_is_refused_not_repeated(tmp_path, heldout_key):
    files = ha.opening_files(tmp_path / "data")
    ha.open_questions("the one opening under pin abc", files, heldout_key)
    files.questions.unlink()
    with pytest.raises(ha.HeldOutOpenError, match="second opening"):
        ha.open_questions("the one opening under pin abc", files, heldout_key)
    assert len(ha.openings("heldout", heldout_key)) == 1


def test_saved_questions_that_differ_from_the_opening_fingerprint_are_refused(tmp_path, heldout_key):
    files = ha.opening_files(tmp_path / "data")
    ha.open_questions("the one opening under pin abc", files, heldout_key)
    files.questions.write_text(json.dumps(QUESTIONS[:1]), encoding="utf-8")
    with pytest.raises(ha.HeldOutOpenError, match="fingerprint"):
        ha.open_questions("the one opening under pin abc", files, heldout_key)


# --- 3. Retrieval -----------------------------------------------------------------------------------------------


def services(first_stage=None):
    return {
        "encode": fake_encode,
        "count_tokens": lambda texts: [5 for _ in texts],
        "load_vectors": None,  # set per world
        "first_stage": first_stage
        or (lambda text, vector: (FROZEN[qid_of(text)]["dense"], FROZEN[qid_of(text)]["keyword"], [])),
        "load_reranker": FakeReranker,
    }


def test_retrieval_is_scored_by_the_sealed_functions_and_hands_on_the_chosen_top_five(world):  # noqa: F811
    used = {**services(), "load_vectors": lambda name: np.load(world / name)}
    retrieval = ha.score_retrieval(RQUESTIONS, RCHUNKS, used, world)
    sealed = json.loads((world / ha.heldout.RETRIEVAL_SCORES_FILE).read_text(encoding="utf-8"))["summaries"]
    assert retrieval["pipeline"] == {s: sealed[s] for s in retrieval["pipeline"]}
    chosen = expected_pipeline_lists()["hybrid+medcpt-cross"]
    assert retrieval["handed_on"] == {q: ids[:5] for q, ids in chosen.items()}
    assert retrieval["hit_count"] == sealed["hybrid+medcpt-cross"]["primary_hit_count"]
    assert set(retrieval["embedding_comparison"]) == {"bge-m3", "bm25"}


def test_saved_retrieval_is_read_back_and_never_searched_again(world, tmp_path):  # noqa: F811
    files = ha.rehearsal_files(tmp_path)
    used = {**services(), "load_vectors": lambda name: np.load(world / name)}
    first = ha.saved_or_scored(RQUESTIONS, RCHUNKS, used, files, world)

    def no_search(text, vector):
        raise AssertionError("searched again")

    unsearched = {**services(first_stage=no_search), "load_vectors": lambda name: np.load(world / name)}
    again = ha.saved_or_scored(RQUESTIONS, RCHUNKS, unsearched, files, world)
    assert again["handed_on"] == first["handed_on"]


# --- 4. Answers and model ids ------------------------------------------------------------------------------------


def test_answers_use_the_hosted_model_only_under_their_own_cap(tmp_path):
    chain = StandIn()
    rows, cap = ha.answer_rows(KEY, retrieval_of(HANDED_ON), chain, ha.rehearsal_files(tmp_path))
    assert chain.fallback_flags == [False, False] and cap.cap == ha.HELDOUT_CALL_CAP == 24 and cap.sent == 2
    assert [r["passages"] for r in rows] == [HANDED_ON["s001"], HANDED_ON["s002"]]


def test_a_reply_from_another_model_is_named():
    rows = [{"question": "s001", "generation": {"reported_model": "other", "fell_back": False}}]
    gradings = [
        {"item": "s001", "repeat": 1, "reported_model": "other-judge"},
        {"item": "s002", "repeat": 1, "reported_model": None},  # a blank with no reply reports nothing
    ]
    problems = ha.model_problems(rows, gradings, ANSWER_MODEL, JUDGE_MODEL)
    assert len(problems) == 2 and "s001" in problems[0] and "other-judge" in problems[1]
    fell_back = [{"question": "s001", "generation": {"reported_model": ANSWER_MODEL, "fell_back": True}}]
    assert ha.model_problems(fell_back, [], ANSWER_MODEL, JUDGE_MODEL)


# --- 5. The rehearsal --------------------------------------------------------------------------------------------


def test_the_replay_chain_returns_the_saved_answer_and_stops_on_other_passages(project):
    rows = json.loads((project / answers.MAIN_ANSWERS_RECORD).read_text(encoding="utf-8"))["rows"]
    chain = ha.ReplayChain(rows, KEY)
    chain.cap = providers.CallCap(cap=5)
    same = prompt.build_messages(KEY["s001"]["question"], answers.load_passages(HANDED_ON["s001"]))
    assert chain.generate(same).text == rows[0]["reply"] and chain.cap.sent == 1
    other = prompt.build_messages(KEY["s001"]["question"], answers.load_passages(HANDED_ON["s002"]))
    with pytest.raises(ha.ReplayMismatch):
        chain.generate(other)


def test_the_rehearsal_reproduces_main_opens_no_gated_key_and_writes_only_scratch(project, monkeypatch):
    loads, searched = [], fixed_retrieval(monkeypatch)
    before = sorted(p.relative_to(project).as_posix() for p in (project / "results").rglob("*") if p.is_file())
    assert m.run_heldout_open(rehearse=True, root=project, load=main_loader(loads), services={}) == 0
    record = json.loads((project / ha.OPENING_REHEARSAL).read_text(encoding="utf-8"))
    assert record["passed"] and loads == ["main"] and searched == [["s001", "s002"]]
    after = sorted(p.relative_to(project).as_posix() for p in (project / "results").rglob("*") if p.is_file())
    new = set(after) - set(before)
    assert new and all(p.startswith("results/scratch/") for p in new)
    assert not list((project / "results").glob("key_opened_*")) and not (project / ha.HELDOUT_RECORD).exists()
    assert not (m.DATA_DIR).exists()  # the opening's working folder is never touched
    assert "navigator/evaluation/heldout_answers.py" in record["modules"]


def test_the_rehearsal_fails_when_a_replayed_answer_reports_another_model(project, monkeypatch):
    fixed_retrieval(monkeypatch)
    main_answers = json.loads((project / answers.MAIN_ANSWERS_RECORD).read_text(encoding="utf-8"))
    main_answers["rows"][0]["generation"]["reported_model"] = "another-model"
    write(project, answers.MAIN_ANSWERS_RECORD, main_answers)
    assert m.run_heldout_open(rehearse=True, root=project, load=main_loader([]), services={}) == 2
    record = json.loads((project / ha.OPENING_REHEARSAL).read_text(encoding="utf-8"))
    assert record["model_problems"] and not record["passed"]


def test_the_rehearsal_answers_under_the_main_cap_and_the_opening_under_its_own(project, monkeypatch, heldout_key):
    # More rehearsed questions than the held-out cap: the rehearsal must still pass (it answers main under main's cap)...
    monkeypatch.setattr(ha, "HELDOUT_CALL_CAP", 1)
    fixed_retrieval(monkeypatch)
    assert m.run_heldout_open(rehearse=True, root=project, load=main_loader([]), services={}) == 0
    # ...while the opening stops at its own cap and keeps what it answered.
    reason = opening_world(project, monkeypatch, heldout_key)
    with pytest.raises(answers.AnswerStop, match="allowance of 1 calls"):
        m.run_heldout_open(reason, root=project, services={}, chain=StandIn(), grader=Grader())
    assert not (project / ha.HELDOUT_RECORD).exists()


def test_the_rehearsal_stops_when_other_passages_are_handed_on(project, monkeypatch):
    fixed_retrieval(monkeypatch, {**HANDED_ON, "s002": HANDED_ON["s001"]})
    with pytest.raises(ha.ReplayMismatch):
        m.run_heldout_open(rehearse=True, root=project, load=main_loader([]), services={})


def test_the_rehearsal_fails_when_a_number_differs_from_main(project, monkeypatch):
    fixed_retrieval(monkeypatch)
    write(project, m.REVIEW_RECORD, {"flag_counts": {"reviewable": 1, "recall_only": 0}})
    assert m.run_heldout_open(rehearse=True, root=project, load=main_loader([]), services={}) == 2
    write(project, m.REVIEW_RECORD, {"flag_counts": {"reviewable": 0, "recall_only": 0}})
    retrieval = {**SUMMARY, "primary_hit_count": 2}
    write(project, ha.heldout.RETRIEVAL_SCORES_FILE, {"summaries": {"hybrid+medcpt-cross": retrieval}})
    assert m.run_heldout_open(rehearse=True, root=project, load=main_loader([]), services={}) == 2
    record = json.loads((project / ha.OPENING_REHEARSAL).read_text(encoding="utf-8"))
    assert record["checks"]["pipeline"] and not record["passed"]


def produced(project) -> tuple[list, dict]:
    """The rows and numbers main itself recorded: what a faithful rehearsal reproduces."""
    main_answers = json.loads((project / answers.MAIN_ANSWERS_RECORD).read_text(encoding="utf-8"))
    grades = json.loads((project / m.GRADES_RECORD).read_text(encoding="utf-8"))
    return main_answers["rows"], m.report_numbers(main_answers, grades, project)


def test_each_comparison_with_main_fails_on_its_own(project, monkeypatch):
    rows, numbers = produced(project)
    assert ha.compare_with_main(retrieval_of(HANDED_ON), rows, numbers, 0, project)["passed"]
    other = ha.compare_with_main(retrieval_of({**HANDED_ON, "s002": HANDED_ON["s001"]}), rows, numbers, 0, project)
    assert other["checks"]["passages_differ"] == ["s002"] and not other["passed"]
    changed = ha.compare_with_main(retrieval_of(HANDED_ON), rows, {**numbers, "answers": 3}, 0, project)
    assert changed["checks"]["numbers_differ"] == ["answers"] and not changed["passed"]
    fewer = ha.compare_with_main(retrieval_of(HANDED_ON), rows[:1], numbers, 0, project)
    assert fewer["checks"]["answer_summary_equal"] is False and not fewer["passed"]
    flagged = ha.compare_with_main(retrieval_of(HANDED_ON), rows, numbers, 1, project)
    assert not flagged["passed"]


# --- 6. The pin and the opening -----------------------------------------------------------------------------------


def rehearsal_records(passed=True, modules=None) -> tuple[dict, dict]:
    retrieval = {
        "passed": passed,
        "modules": modules or {},
        "check_frozen_lists": {
            "produced_embedding_summaries": {},
            "produced_pipeline_summaries": {},
            "judged_ids_equal": True,
            "dense_question_vectors_equal": True,
        },
        "check_live_lists": {
            "questions_with_differing_lists": 0,
            "unexplained": [],
            "untraced_hit_changes": [],
            "live_summaries": {},
        },
    }
    opening = {"passed": True, "modules": modules or {}, "checks": {}, "produced": {}}
    return retrieval, opening


def test_the_pin_refuses_a_failed_rehearsal_and_a_file_changed_since(tmp_path):
    with pytest.raises(ha.HeldOutOpenError, match="both rehearsals"):
        ha.build_pin(*rehearsal_records(passed=False), {})
    (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
    digest = ha.current_hashes(["code.py"], tmp_path)["code.py"]
    pin = ha.build_pin(*rehearsal_records(modules={"code.py": digest}), {"judge": {}}, tmp_path)
    assert pin["files"] == {"code.py": digest} and pin["retrieval_rehearsal"]["passed"]
    (tmp_path / "code.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(ha.HeldOutOpenError, match="changed since"):
        ha.build_pin(*rehearsal_records(modules={"code.py": digest}), {}, tmp_path)


def test_the_pin_refuses_a_file_the_two_rehearsals_ran_in_different_versions(tmp_path):
    retrieval, opening = rehearsal_records(modules={"code.py": "1" * 64})
    opening["modules"] = {"code.py": "2" * 64}
    with pytest.raises(ha.HeldOutOpenError, match="differs between the two rehearsals"):
        ha.build_pin(retrieval, opening, {}, tmp_path)


def test_the_pin_check_refuses_when_there_is_no_pin(tmp_path):
    with pytest.raises(ha.HeldOutOpenError, match="no pin"):
        ha.check_pin(tmp_path, tmp_path)


def test_the_pin_check_refuses_a_changed_file_and_code_that_ran_outside_the_pin(tmp_path):
    (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
    digest = ha.current_hashes(["code.py"], tmp_path)["code.py"]
    write(tmp_path, ha.PIN_RECORD, {"files": {"code.py": digest}})
    assert ha.check_pin(tmp_path, tmp_path, loaded={"code.py": digest})
    with pytest.raises(ha.HeldOutOpenError, match="does not hold"):
        ha.check_pin(tmp_path, tmp_path, loaded={"code.py": digest, "other.py": "0"})
    (tmp_path / "code.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(ha.HeldOutOpenError, match="pinned files changed"):
        ha.check_pin(tmp_path, tmp_path)


def test_the_real_repository_still_matches_the_held_out_pin():
    """Every file the one held-out run used is still exactly as it was pinned.

    The held-out numbers are published with the pin, so anyone can check that they came from this code. Any later change
    to a pinned file (a fix, a reliability change, a comment) would make that check fail on the current code, so such
    work goes into files outside the pin, and this test fails the moment a pinned file is edited. The pin record and
    every pinned file are tracked, so this runs in a fresh clone too.
    """
    if not (ha.heldout.ROOT / ha.PIN_RECORD).exists():
        pytest.skip("no pin record in this copy")
    pin = ha.check_pin()  # raises, naming the changed files, if any pinned file differs
    assert len(pin["files"]) == 46


def opening_world(project, monkeypatch, heldout_key) -> str:
    """The project with a held-out key and a pin; returns a reason naming the pin."""
    (project / "results" / FILE_NAMES["heldout"]).write_text(
        (heldout_key / FILE_NAMES["heldout"]).read_text(encoding="utf-8"), encoding="utf-8"
    )
    pin = {
        "files": {},
        "judge": {"model": JUDGE_MODEL, "effort": "medium", "prompt_fingerprint": judge.JUDGE_FINGERPRINT},
        "answers": {"model": ANSWER_MODEL},
    }
    write(project, ha.PIN_RECORD, pin)
    monkeypatch.setattr(ha.heldout, "module_hashes", lambda *args, **kwargs: {})
    fixed_retrieval(monkeypatch)
    return f"the one held-out opening under pin {ha.pin_id(project)}"


def test_the_opening_writes_its_record_once_in_the_shape_the_tab_reads(project, monkeypatch, heldout_key):
    reason = opening_world(project, monkeypatch, heldout_key)
    grader = Grader()
    assert m.run_heldout_open(reason, root=project, services={}, chain=StandIn(), grader=grader) == 0
    record = json.loads((project / ha.HELDOUT_RECORD).read_text(encoding="utf-8"))
    assert results_tab.check_heldout(record) and record["schema"] == results_tab.HELDOUT_SCHEMA == ha.SCHEMA
    assert record["retrieval"]["hit_count"] == 1 and record["flagged_count"] == 0
    assert record["summary"]["answers"] == 2 and len(record["grading"]["gradings"]) == 6
    assert record["opening"]["number"] == 1 and record["pin"] == ha.pin_id(project)
    assert len(grader.calls) == 6
    assert m.main(["heldout-open"]) == 0  # the preview still sends nothing
    with pytest.raises(judge.JudgeStop):
        m.run_heldout_open(reason, root=project, services={}, chain=StandIn(), grader=Grader())
    assert len(ha.openings("heldout", project / "results")) == 1


def test_the_opening_refuses_a_reason_without_the_pin_before_opening(project, monkeypatch, heldout_key):
    opening_world(project, monkeypatch, heldout_key)
    with pytest.raises(ha.HeldOutOpenError, match="name the pin"):
        m.run_heldout_open("a reason that names nothing", root=project, services={}, chain=StandIn(), grader=Grader())
    assert not ha.openings("heldout", project / "results")


def test_the_opening_refuses_a_changed_pinned_file_before_opening(project, monkeypatch, heldout_key):
    reason = opening_world(project, monkeypatch, heldout_key)
    pin = json.loads((project / ha.PIN_RECORD).read_text(encoding="utf-8"))
    pin["files"] = {"navigator/evaluation/heldout_answers.py": "0" * 64}
    write(project, ha.PIN_RECORD, pin)
    reason = f"the one held-out opening under pin {ha.pin_id(project)}"
    with pytest.raises(ha.HeldOutOpenError, match="pinned files changed"):
        m.run_heldout_open(reason, root=project, services={}, chain=StandIn(), grader=Grader())
    assert not ha.openings("heldout", project / "results")


def test_the_opening_writes_nothing_when_a_reply_comes_from_another_model(project, monkeypatch, heldout_key):
    reason = opening_world(project, monkeypatch, heldout_key)
    with pytest.raises(ha.HeldOutOpenError, match="another model"):
        m.run_heldout_open(reason, root=project, services={}, chain=StandIn(), grader=Grader(model="other"))
    assert not (project / ha.HELDOUT_RECORD).exists()


def test_the_opening_refuses_a_judge_other_than_the_pinned_one_before_opening(project, monkeypatch, heldout_key):
    opening_world(project, monkeypatch, heldout_key)
    pin = json.loads((project / ha.PIN_RECORD).read_text(encoding="utf-8"))
    pin["judge"]["prompt_fingerprint"] = "another prompt"
    write(project, ha.PIN_RECORD, pin)
    reason = f"the one held-out opening under pin {ha.pin_id(project)}"
    with pytest.raises(ha.HeldOutOpenError, match="differs from the pin"):
        m.run_heldout_open(reason, root=project, services={}, chain=StandIn(), grader=Grader())
    assert not ha.openings("heldout", project / "results")


def test_the_opening_checks_the_pin_again_against_the_code_it_ran_before_writing(project, monkeypatch, heldout_key):
    reason = opening_world(project, monkeypatch, heldout_key)
    monkeypatch.setattr(ha.heldout, "module_hashes", lambda *args, **kwargs: {"navigator/unpinned.py": "0" * 64})
    with pytest.raises(ha.HeldOutOpenError, match="does not hold"):
        m.run_heldout_open(reason, root=project, services={}, chain=StandIn(), grader=Grader())
    assert not (project / ha.HELDOUT_RECORD).exists()


def test_the_opening_command_without_spend_opens_nothing(capsys):
    assert m.main(["heldout-open"]) == 0
    out = capsys.readouterr().out
    assert "Call cap 24 (the only bound)" in out and "Call cap 66, dollar stop $6.00" in out
