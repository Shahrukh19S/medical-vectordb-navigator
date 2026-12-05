"""From repeated judge grades to reported numbers, with the rules fixed before any grade exists.

Per answer and metric, one score from its repeated grades (`combine`):
- fewer than 2 usable grades: unscored, never counted as 0;
- an odd number of usable grades: the median (for yes/partly/no the order is yes > partly > no);
- an even number: used only when the two middle grades agree, otherwise unscored and flagged for review.
With three gradings per answer this is: 3 usable, the median; 2 usable, used if they agree; fewer, unscored.

Across answers:
- faithfulness (supported claims / all claims) is a mean with a seeded percentile bootstrap interval, the question
  being the unit that is redrawn (20,000 redraws, the same seed and percentile convention as the retrieval
  comparison's `bootstrap_delta`, so the method is the one already in use);
- correctness, context recall and relevance are shares with Wilson 95 percent intervals; correctness reports
  "partly" apart, never folded into yes or no.

Cases code decides without the judge:
- context recall is "yes" by code wherever a gold passage was among the five handed on; the judge decides only
  where none was (crediting another passage that restates the fact). On gold-present answers the judge's own
  recall grade is a free known-answer check: a judge "no" there is counted as a judge error;
- a refusal is right when no gold passage was handed on and wrong otherwise; a refusal the judge thinks had the
  fact available, with no gold passage handed on, is flagged for review;
- for an exact answer that is a number, whether the answer states that number is checked by code and reported
  beside the judge's correctness (the judge's grade stays the headline).

Noise: the share of answers whose usable grades are not all equal, per metric (faithfulness compared at two
decimals), plus the spread of each answer's faithfulness grades.
"""

from __future__ import annotations

# random: the seeded bootstrap
import random

# statistics.median: the middle grade
import statistics

# dataclasses: one combined score
from dataclasses import dataclass

from navigator.embeddings.significance import BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED, wilson_interval
from navigator.evaluation.controls import values_in

ORDER = {"no": 0, "partly": 1, "yes": 2}

SCORED = "scored"
UNSCORED = "unscored"


@dataclass(frozen=True)
class Combined:
    """One answer's score on one metric from its repeated grades.

    Attributes:
        value: The score (a float for faithfulness, a label otherwise), or None when unscored.
        status: SCORED or UNSCORED.
        usable: How many of the grades were usable.
        disagreed: True when the usable grades were not all equal (judge noise on this answer).
        flagged: True when an even number of usable grades split in the middle (sent to review).
    """

    value: float | str | None
    status: str
    usable: int
    disagreed: bool
    flagged: bool


def _key(value: float | str, numeric: bool) -> float:
    """The sortable form of a grade: the number itself (to two decimals), or the label's rank."""
    return round(float(value), 2) if numeric else ORDER[value]


def combine(grades: list[float | str | None], numeric: bool) -> Combined:
    """One score from repeated grades; None in `grades` marks an unusable grade (a blank)."""
    # Sorted by the comparison key; the score returned is the grade itself (an exact fraction for faithfulness),
    # while equality between grades is judged at two decimals.
    usable = sorted((g for g in grades if g is not None), key=lambda g: _key(g, numeric))
    keys = [_key(g, numeric) for g in usable]
    disagreed = len(set(keys)) > 1
    if len(keys) < 2:
        return Combined(None, UNSCORED, len(keys), disagreed, False)
    middle = len(keys) // 2
    if len(keys) % 2 == 1:
        return Combined(usable[middle], SCORED, len(keys), disagreed, False)
    if keys[middle - 1] != keys[middle]:
        return Combined(None, UNSCORED, len(keys), disagreed, True)
    return Combined(usable[middle - 1], SCORED, len(keys), disagreed, False)


def grade_values(gradings: list, metric: str) -> list[float | str | None]:
    """One metric's value from each grading (None for a blank, or for faithfulness when there are no claims)."""
    values = []
    for g in gradings:
        if g.status != "graded":
            values.append(None)
        elif metric == "faithfulness":
            values.append(g.faithfulness)
        else:
            values.append(getattr(g, metric))
    return values


def score_answer(gradings: list) -> dict[str, Combined]:
    """All four metrics for one answer from its gradings."""
    return {
        "faithfulness": combine(grade_values(gradings, "faithfulness"), numeric=True),
        "correctness": combine(grade_values(gradings, "correctness"), numeric=False),
        "context_recall": combine(grade_values(gradings, "context_recall"), numeric=False),
        "relevance": combine(grade_values(gradings, "relevance"), numeric=False),
    }


def share(successes: int, n: int) -> dict:
    """A share with its Wilson 95 percent interval (n = 0 gives the uninformative 0 to 1)."""
    low, high = wilson_interval(successes, n)
    return {"count": successes, "n": n, "share": successes / n if n else None, "low": low, "high": high}


def mean_with_interval(
    values: dict[str, float], *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> dict:
    """The mean over questions with a seeded percentile bootstrap 95 percent interval (questions redrawn).

    Same convention as the retrieval comparison: ids sorted, one seeded generator, the 2.5th and 97.5th
    percentile of the sorted redrawn means.
    """
    if not values:
        return {"mean": None, "n": 0, "low": None, "high": None}
    ids = sorted(values)
    data = [values[q] for q in ids]
    generator = random.Random(seed)
    means = sorted(sum(generator.choice(data) for _ in ids) / len(ids) for _ in range(resamples))
    return {
        "mean": sum(data) / len(data),
        "n": len(data),
        "low": means[int(0.025 * resamples)],
        "high": means[int(0.975 * resamples) - 1],
        "resamples": resamples,
        "seed": seed,
    }


def correctness_summary(labels: list[str]) -> dict:
    """yes, partly and no counted apart; the interval is on the share stated fully (yes)."""
    counts = {name: labels.count(name) for name in ("yes", "partly", "no")}
    return {"counts": counts, "yes": share(counts["yes"], len(labels))}


def recall_path(gold_handed_on: bool, judge_value: str | None) -> tuple[str, bool | None]:
    """(who decided, recall). Code decides yes when a gold passage was handed on; the judge decides otherwise."""
    if gold_handed_on:
        return "code", True
    return "judge", None if judge_value is None else judge_value == "yes"


def judge_recall_error(gold_handed_on: bool, judge_value: str | None) -> bool:
    """A known-answer error: a gold passage was handed on and the judge still said no passage holds the fact."""
    return gold_handed_on and judge_value == "no"


def refusal_verdict(gold_handed_on: bool) -> str:
    """A refusal is right when no gold passage was handed on, wrong when one was (decided by code)."""
    return "wrong" if gold_handed_on else "right"


def refusal_needs_review(gold_handed_on: bool, judge_value: str | None) -> bool:
    """The judge says a passage held the fact although no gold passage was handed on: a person checks it."""
    return not gold_handed_on and judge_value == "yes"


def numbers_stated(core: str, answer: str) -> bool | None:
    """Whether every number in the exact answer appears in the answer text (None when the exact answer has none)."""
    wanted = values_in(core)
    if not wanted:
        return None
    present = set(values_in(answer))
    return all(v in present for v in wanted)


def noise(per_answer: list[dict[str, Combined]]) -> dict:
    """Per metric: among answers with at least 2 usable grades, how many had grades that were not all equal."""
    result = {}
    for metric in ("faithfulness", "correctness", "context_recall", "relevance"):
        rated = [a[metric] for a in per_answer if a[metric].usable >= 2]
        result[metric] = {"answers": len(rated), "not_all_equal": sum(1 for c in rated if c.disagreed)}
    return result


def faithfulness_spread(grade_lists: list[list[float | None]]) -> dict:
    """The spread (highest minus lowest) of each answer's usable faithfulness grades: median and largest."""
    spreads = [max(u) - min(u) for u in ([g for g in gl if g is not None] for gl in grade_lists) if len(u) >= 2]
    if not spreads:
        return {"answers": 0, "median": None, "max": None}
    return {"answers": len(spreads), "median": statistics.median(spreads), "max": max(spreads)}
