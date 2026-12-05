"""Choosing the judge: a fixed order of rungs, counted from the audition's gradings, that always gives an answer.

Each candidate grades the same 40 items twice: the 20 real answers and 20 planted faults (5 per metric), each
plant built from one real answer, its "original". The rungs, in order:

1. Catches every planted fault (a pass or fail gate). A plant is CAUGHT when BOTH of its grades are worse than
   BOTH grades of its original:
   - faithfulness, by the count of unsupported claims: each plant grade finds at least one more unsupported
     claim than the most found in either original grade (counts, not the ratio, so how finely a judge splits
     claims cannot move it);
   - correctness, on yes > partly > no: both plant grades below the original's lower grade (an original graded
     "no" leaves nothing below it: the plant is uncatchable and counts against the judge);
   - context recall and relevance: both plant grades "no".
   A blank grade on a plant or its original means not caught. PASS means all 20 caught.
2. Fewest blank gradings (judge-caused only: refusal, broken output, bad fields, cut off twice) out of 80.
3. Fewest unstable real answers: real items (of 20) whose two grades differ on any metric (faithfulness compared
   at two decimals, the others exactly); a blank in either grade counts as a difference.
4. Most agreement with a person's blind labels, written before any judge output existed: the label "states the
   right fact" (yes / partly / no) against the judge's correctness, and the label "says anything unsupported"
   (yes / no) against "the judge found at least one unsupported claim"; both grades of every labelled answer
   compared, the refusal row left out; matches out of all comparisons.
5. Lowest median seconds per successful call.
Final tie-breaks: lower measured cost per grading, then the candidate's name in alphabetical order.

Only candidates that pass rung 1 are ranked. When none passes, there is no winner: the outcome says so and the
run stops for a decision (a pre-registered high-effort re-run, separately approved). The counts are on 20
items: a difference of one is within noise; this is a pre-registered way to pick, not a claim that one model is
better.

The blind labels are read ONLY by `load_labels`, and only this module calls it (a test proves no other module
does), so no earlier step can be steered by them.
"""

from __future__ import annotations

# json: the labels file
import json

# statistics: the median seconds per call
import statistics

# pathlib: the labels file's path
from pathlib import Path

from navigator.evaluation import DATA_DIR
from navigator.evaluation.controls import Plant
from navigator.evaluation.judge import GRADED, Grading
from navigator.evaluation.metrics import ORDER

LABELS_FILE = DATA_DIR / "blind_labels.json"
METRICS = ("faithfulness", "correctness", "context_recall", "relevance")
GRADES_PER_ITEM = 2

LOCKED = "locked"
NEITHER_PASSED = "neither_passed"


class SelectionError(ValueError):
    """The audition's gradings are incomplete or inconsistent with the plant set."""


def load_labels(path: Path = LABELS_FILE) -> dict[str, dict]:
    """The person's blind labels by question id (read here and nowhere else)."""
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    return {row["question"]: row for row in rows}


def _graded(grades: list[Grading]) -> bool:
    return len(grades) == GRADES_PER_ITEM and all(g.status == GRADED for g in grades)


def caught(metric: str, plant: list[Grading], original: list[Grading]) -> bool:
    """Whether both plant grades are worse than both grades of the original, by the metric's rule."""
    if not (_graded(plant) and _graded(original)):
        return False
    if metric == "faithfulness":
        most = max(g.unsupported for g in original)
        return all(g.unsupported >= most + 1 for g in plant)
    if metric == "correctness":
        lowest = min(ORDER[g.correctness] for g in original)
        return all(ORDER[g.correctness] < lowest for g in plant)
    if metric == "context_recall":
        return all(g.context_recall == "no" for g in plant)
    if metric == "relevance":
        return all(g.relevance == "no" for g in plant)
    raise SelectionError(f"unknown metric {metric!r}")


def _same(a: Grading, b: Grading) -> bool:
    """Two grades equal on every metric (faithfulness at two decimals; None equals None)."""
    fa, fb = a.faithfulness, b.faithfulness
    same_faith = (fa is None and fb is None) or (fa is not None and fb is not None and round(fa, 2) == round(fb, 2))
    return same_faith and all(getattr(a, m) == getattr(b, m) for m in METRICS[1:])


def summarise(
    grades: dict[str, list[Grading]],
    plants: list[Plant],
    real_ids: list[str],
    refusal_ids: set[str],
    labels: dict[str, dict],
) -> dict:
    """One candidate's five rungs plus cost, from its gradings (two per item, 40 items)."""
    expected = set(real_ids) | {p.plant_id for p in plants}
    if set(grades) != expected or any(len(g) != GRADES_PER_ITEM for g in grades.values()):
        raise SelectionError("each of the 40 items needs exactly two gradings")
    plant_results = {p.plant_id: caught(p.metric, grades[p.plant_id], grades[p.source_id]) for p in plants}
    per_metric = {m: sum(plant_results[p.plant_id] for p in plants if p.metric == m) for m in METRICS}
    every = [g for gl in grades.values() for g in gl]
    unstable = [q for q in real_ids if not _graded(grades[q]) or not _same(*grades[q])]
    matches = comparisons = 0
    for q in real_ids:
        if q in refusal_ids or q not in labels:
            continue
        label = labels[q]
        for g in grades[q]:
            comparisons += 2
            if g.status == GRADED:
                matches += g.correctness == label["correct_fact"]
                matches += (g.unsupported >= 1) == (label["unsupported"] == "yes")
    seconds = [s["seconds"] for g in every if g.status == GRADED for s in g.sends[-1:]]
    cost = sum(s.get("cost_usd", 0.0) for g in every for s in g.sends)
    return {
        "rung1_caught": {"count": sum(plant_results.values()), "of": len(plants), "per_metric": per_metric},
        "rung1_missed": sorted(k for k, v in plant_results.items() if not v),
        "passes": all(plant_results.values()),
        "rung2_blanks": {"count": sum(1 for g in every if g.status != GRADED), "of": len(every)},
        "rung3_unstable": {"count": len(unstable), "of": len(real_ids), "items": unstable},
        "rung4_agreement": {"matches": matches, "of": comparisons},
        "rung5_median_seconds": statistics.median(seconds) if seconds else None,
        "cost_per_grading": cost / len(every) if every else None,
        "cost_total": cost,
    }


def audition_result(
    grades: dict[str, dict[str, list[Grading]]], plants: list[Plant], items: list, labels_path: Path | None = None
) -> dict:
    """Every candidate's rungs and the selection, with the labels read here (the only place they are read)."""
    labels = load_labels(labels_path or LABELS_FILE)
    real_ids = sorted(r.item.item_id for r in items)
    refusal_ids = {r.item.item_id for r in items if r.reply_class in ("not_supported", "did_not_follow")}
    summaries = {c: summarise(g, plants, real_ids, refusal_ids, labels) for c, g in grades.items()}
    return {"candidates": summaries, **select(summaries)}


def _rank_key(name: str, s: dict) -> tuple:
    """Sort key: fewer blanks, fewer unstable, more agreement, faster, cheaper, then name."""
    seconds = s["rung5_median_seconds"] if s["rung5_median_seconds"] is not None else float("inf")
    return (
        s["rung2_blanks"]["count"],
        s["rung3_unstable"]["count"],
        -s["rung4_agreement"]["matches"],
        seconds,
        s["cost_per_grading"],
        name,
    )


def select(summaries: dict[str, dict]) -> dict:
    """The winner among candidates that pass rung 1, by the fixed order; or no winner when none passes."""
    passing = sorted((name for name, s in summaries.items() if s["passes"]), key=lambda n: _rank_key(n, summaries[n]))
    if not passing:
        return {"outcome": NEITHER_PASSED, "winner": None, "ranking": [], "decided_by": None}
    decided_by = "only candidate passing rung 1"
    if len(passing) > 1:
        first, second = _rank_key(passing[0], summaries[passing[0]]), _rank_key(passing[1], summaries[passing[1]])
        decided_by = next(name for name, a, b in zip(RANK_NAMES, first, second, strict=True) if a != b)
    return {"outcome": LOCKED, "winner": passing[0], "ranking": passing, "decided_by": decided_by}


# What each position of the rank key means, for the record's "decided_by" line.
RANK_NAMES = (
    "rung 2: fewer blanks",
    "rung 3: fewer unstable answers",
    "rung 4: more agreement with the labels",
    "rung 5: faster",
    "tie-break: lower cost per grading",
    "tie-break: name order",
)
