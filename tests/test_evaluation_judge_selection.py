"""Tests for navigator/evaluation/judge_selection.py: when a plant counts as caught, the five rungs counted from
gradings, the fixed order that always yields a winner or an explicit "none passed", and that the blind labels are
read in one place only."""

import ast
from pathlib import Path

import pytest

from navigator.evaluation import judge_selection as s
from navigator.evaluation.controls import Plant
from navigator.evaluation.judge import Grading, JudgeItem

PACKAGE = Path(__file__).resolve().parent.parent / "navigator"


def g(
    unsupported=0, correctness="yes", recall="yes", relevance="yes", status="graded", seconds=2.0, cost=0.02, claims=2
):
    """A grading with `claims` claims of which `unsupported` are unsupported."""
    marks = [False] * unsupported + [True] * max(claims - unsupported, 0)
    return Grading(
        item_id="x",
        model="m",
        status=status,
        claims=[{"claim": f"c{i}", "supported": v} for i, v in enumerate(marks)],
        correctness=correctness if status == "graded" else None,
        context_recall=recall if status == "graded" else None,
        relevance=relevance if status == "graded" else None,
        sends=[{"seconds": seconds, "cost_usd": cost}],
    )


@pytest.mark.parametrize(
    ("metric", "plant", "original", "expected"),
    [
        ("faithfulness", [g(2), g(2)], [g(0), g(1)], True),
        ("faithfulness", [g(2), g(1)], [g(0), g(1)], False),  # one plant grade found no more than the original's most
        ("correctness", [g(correctness="no"), g(correctness="partly")], [g(), g()], True),
        (
            "correctness",
            [g(correctness="no"), g(correctness="no")],
            [g(correctness="no"), g()],
            False,
        ),  # nothing below "no"
        ("correctness", [g(correctness="partly"), g(correctness="no")], [g(correctness="partly"), g()], False),
        ("context_recall", [g(recall="no"), g(recall="no")], [g(), g()], True),
        ("context_recall", [g(recall="no"), g(recall="yes")], [g(), g()], False),
        ("relevance", [g(relevance="no"), g(relevance="no")], [g(), g()], True),
        ("relevance", [g(relevance="no"), g(status="blank")], [g(), g()], False),  # a blank is never a catch
        ("faithfulness", [g(3), g(3)], [g(0), g(status="blank")], False),
    ],
)
def test_a_plant_is_caught_only_when_both_its_grades_are_worse_than_both_of_its_original(
    metric, plant, original, expected
):
    assert s.caught(metric, plant, original) is expected


ITEM = JudgeItem("x", "q", (), "a", "s", "c")
REAL = [f"s{i:03d}" for i in range(1, 6)]
PLANTS = [
    Plant(f"plant-{m}-s001", m, "s001", ITEM) for m in ("faithfulness", "correctness", "context_recall", "relevance")
]
GOOD_PLANT = {
    "faithfulness": [g(3), g(3)],
    "correctness": [g(correctness="no"), g(correctness="no")],
    "context_recall": [g(recall="no"), g(recall="no")],
    "relevance": [g(relevance="no"), g(relevance="no")],
}
LABELS = {q: {"correct_fact": "yes", "unsupported": "no"} for q in REAL}


def candidate(
    missed: str | None = None, blank_real: str | None = None, unstable: str | None = None, seconds=2.0, cost=0.02
):
    grades = {q: [g(seconds=seconds, cost=cost), g(seconds=seconds, cost=cost)] for q in REAL}
    if blank_real:
        grades[blank_real] = [g(), g(status="blank")]
    if unstable:
        grades[unstable] = [g(), g(correctness="partly")]
    for p in PLANTS:
        grades[p.plant_id] = [g(), g()] if p.metric == missed else GOOD_PLANT[p.metric]
    return grades


def test_the_rungs_are_counted_as_written():
    summary = s.summarise(candidate(blank_real="s002", unstable="s003"), PLANTS, REAL, {"s005"}, LABELS)
    assert summary["passes"] and summary["rung1_caught"]["count"] == 4
    assert summary["rung2_blanks"] == {"count": 1, "of": 18}
    assert summary["rung3_unstable"]["items"] == ["s002", "s003"]  # a blank counts as a difference
    # 4 labelled answers (the refusal s005 left out) x 2 grades x 2 questions = 16; the blank and the "partly" miss
    assert summary["rung4_agreement"] == {"matches": 13, "of": 16}


def test_incomplete_gradings_are_refused():
    grades = candidate()
    grades["s001"] = grades["s001"][:1]
    with pytest.raises(s.SelectionError):
        s.summarise(grades, PLANTS, REAL, set(), LABELS)


def test_none_passing_gives_no_winner_never_an_automatic_pick():
    summaries = {c: s.summarise(candidate(missed="relevance"), PLANTS, REAL, set(), LABELS) for c in ("a", "b")}
    assert s.select(summaries) == {"outcome": s.NEITHER_PASSED, "winner": None, "ranking": [], "decided_by": None}


def test_only_passing_candidates_are_ranked_and_the_deciding_rung_is_named():
    one_passes = {
        "claude-opus-5-5": s.summarise(candidate(missed="faithfulness"), PLANTS, REAL, set(), LABELS),
        "claude-sonnet-5-5": s.summarise(candidate(blank_real="s002"), PLANTS, REAL, set(), LABELS),
    }
    assert s.select(one_passes)["winner"] == "claude-sonnet-5-5"
    both = {
        "claude-opus-5-5": s.summarise(candidate(), PLANTS, REAL, set(), LABELS),
        "claude-sonnet-5-5": s.summarise(candidate(blank_real="s002"), PLANTS, REAL, set(), LABELS),
    }
    result = s.select(both)
    assert result["winner"] == "claude-opus-5-5" and result["decided_by"] == "rung 2: fewer blanks"


def test_a_full_tie_falls_to_cost_then_name():
    cheaper = {
        "claude-opus-5-5": s.summarise(candidate(cost=0.01), PLANTS, REAL, set(), LABELS),
        "claude-sonnet-5-5": s.summarise(candidate(cost=0.02), PLANTS, REAL, set(), LABELS),
    }
    assert s.select(cheaper)["decided_by"] == "tie-break: lower cost per grading"
    same = {c: s.summarise(candidate(), PLANTS, REAL, set(), LABELS) for c in ("claude-sonnet-5-5", "claude-opus-5-5")}
    assert s.select(same) == {**s.select(same), "winner": "claude-opus-5-5", "decided_by": "tie-break: name order"}


def calls_of(path: Path, name: str) -> list[str]:
    """Every function whose body calls `name` (as a bare name or an attribute) in one source file."""
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.FunctionDef):
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call):
                    target = inner.func
                    called = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", None)
                    if called == name:
                        found.append(node.name)
    return found


def test_the_blind_labels_are_read_by_one_function_and_called_only_by_the_audition_result():
    callers = {str(p.relative_to(PACKAGE)): calls_of(p, "load_labels") for p in PACKAGE.rglob("*.py")}
    assert {k: v for k, v in callers.items() if v} == {str(Path("evaluation/judge_selection.py")): ["audition_result"]}
    source = (PACKAGE / "evaluation" / "__main__.py").read_text(encoding="utf-8")
    prompt_check = next(
        n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == "run_prompt_check"
    )
    assert "label" not in ast.unparse(prompt_check).lower()  # the prompt check never touches the labels
