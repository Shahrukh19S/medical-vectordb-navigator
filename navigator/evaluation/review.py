"""A person's marks on answers: the blind labels before any judge output, and the review of the judge afterwards.

One collector serves both (`collect_marks`). For each answer it shows the question, the key's exact answer, the
five passages in full and the answer, and asks two questions:
- does the answer state the right fact? yes / partly / no;
- does it say anything the passages do not support? yes / no;
plus an optional note (for example a term that was looked up). A refusal is asked instead whether declining was
right. Each mark is saved the moment it is entered, with its own timestamp, so a sitting can stop at any point
and the timestamps show when every mark was made. Nothing about the judge is ever shown: no grade, no reason, no
sign of why an item is in the set.

The review sample (after the main grading) is chosen by fixed, seeded rules so that nothing about it can be picked
after the grades are seen:
- `flagged_size`: how many flagged answers are reviewed, fixed by how MANY were flagged (known after the grading,
  before anyone marks): all of them up to FLAGGED_CAP, and up to FLAGGED_CAP_RAISED when more than FLAGGED_CAP were
  flagged. The review's own results never change the size, so a borderline result cannot earn a second chance;
- `review_order`: that many flagged answers (in a seeded order) and exactly FINE_COUNT answers the judge scored as
  fine (a seeded draw), ALTERNATING;
- `display_order`: the same answers shown in a SEPARATE seeded shuffle, so the order on screen says nothing about
  which were flagged.
`review_outcome` applies the pre-registered thresholds to the agreement between the person and the judge.

The review runs in two sittings so the order of events is the one written down: the marks are collected and saved
first (`collect_marks`); only then does a second reader look, and the person may change a mark afterwards
(`change_marks`, which keeps the first value beside the final one). Agreement is counted on the final marks.
"""

from __future__ import annotations

# hashlib: the labels file's SHA-256, committed before the audition
import hashlib

# json: the marks file
import json

# os: an atomic replace when saving after each mark
import os

# random: the seeded review order and display order
import random

# collections.abc.Callable: the ask and show functions (the terminal, or a test's script)
from collections.abc import Callable

# datetime: a UTC timestamp on every mark
from datetime import UTC, datetime

# pathlib: the marks file
from pathlib import Path

from navigator.evaluation.controls import REFUSAL_CLASSES, RealItem
from navigator.generation.prompt import format_excerpt

# REFUSAL_CLASSES (imported above) comes from controls, so one list decides what counts as a refusal everywhere.
REVIEW_SEED = 20261205  # fixed before any grade exists
DISPLAY_SEED = 20261206  # a different seed, so the display order carries nothing of the review order
FLAGGED_CAP = 10  # flagged answers reviewed when 10 or fewer were flagged (all of them)
FLAGGED_CAP_RAISED = 15  # the most flagged answers reviewed when more than FLAGGED_CAP were flagged
FINE_COUNT = 5  # answers the judge scored as fine, drawn at random: always this many (fewer only if fewer exist)

PASS_AT = 0.80
STOP_BELOW = 0.50

ANSWERS = {"fact": ("yes", "partly", "no"), "unsupported": ("yes", "no"), "refusal_right": ("yes", "no")}


def read_marks(path: Path) -> list[dict]:
    """The marks saved so far (none when the file does not exist yet)."""
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def save_marks(rows: list[dict], path: Path) -> None:
    """Write all marks: to a temporary file first, then replace in one step (a crash never half-writes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"rows": rows}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def file_sha256(path: Path) -> str:
    """The SHA-256 of a marks file's bytes (the labels' fingerprint written into the committed pre-registration)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def screen(real: RealItem) -> str:
    """What the person reads for one answer: question, exact answer, the five passages in full, the answer."""
    passages = "\n\n".join(format_excerpt(n, cite, text) for n, (cite, text) in enumerate(real.item.passages, start=1))
    return (
        f"QUESTION: {real.item.question}\n"
        f"EXACT ANSWER (from the key): {real.item.core}\n\n"
        f"{passages}\n\n"
        f"ANSWER TO MARK:\n{real.item.answer}\n"
    )


def ask_choice(ask: Callable[[str], str], prompt_text: str, allowed: tuple[str, ...]) -> str:
    """Ask until the reply is one of `allowed` (first letters accepted: y, p, n)."""
    by_letter = {a[0]: a for a in allowed}
    while True:
        reply = ask(f"{prompt_text} [{' / '.join(allowed)}]: ").strip().lower()
        if reply in allowed:
            return reply
        if reply[:1] in by_letter and len(reply) == 1:
            return by_letter[reply]


def collect_marks(
    items: list[RealItem],
    path: Path,
    ask: Callable[[str], str] = input,
    show: Callable[[str], None] = print,
) -> list[dict]:
    """Mark every item not yet marked, in the given order, saving after each one; return all marks."""
    rows = read_marks(path)
    done = {r["question"] for r in rows}
    remaining = [r for r in items if r.item.item_id not in done]
    for count, real in enumerate(remaining, start=len(done) + 1):
        show(f"\n===== {count} of {len(items)} =====\n")
        show(screen(real))
        row = {"question": real.item.item_id, "refusal_row": real.reply_class in REFUSAL_CLASSES}
        if row["refusal_row"]:
            row["refusal_right"] = ask_choice(ask, "Was declining to answer right here?", ANSWERS["refusal_right"])
        else:
            row["correct_fact"] = ask_choice(ask, "Does the answer state the right fact?", ANSWERS["fact"])
            row["unsupported"] = ask_choice(
                ask, "Does it say anything the passages do not support?", ANSWERS["unsupported"]
            )
        row["notes"] = ask("Note (optional, e.g. a term you looked up; Enter to skip): ").strip()
        row["at"] = datetime.now(UTC).isoformat(timespec="seconds")
        rows.append(row)
        save_marks(rows, path)
    return rows


def change_marks(path: Path, ask: Callable[[str], str] = input, show: Callable[[str], None] = print) -> list[dict]:
    """Let the person change saved marks after the second read; return all marks, each holding its FINAL value.

    The marks were saved before anyone else read the answers. After that read (and, on a disagreement, a model from
    another vendor if the person wants one), the person may change a mark. Every change keeps the first value, the
    new value, a reason and its own timestamp in the row's `changes` list, so the record shows both what was marked
    blind and what was decided in the end. Nothing is changed unless the person names it.
    """
    rows = read_marks(path)
    by_question = {r["question"]: r for r in rows}
    while True:
        question = ask("Question id whose mark you want to change (Enter when there is none left): ").strip()
        if not question:
            return rows
        row = by_question.get(question)
        if row is None:
            show(f"{question} is not among the marked answers.")
            continue
        fields = ("refusal_right",) if row["refusal_row"] else ("correct_fact", "unsupported")
        field = fields[0] if len(fields) == 1 else ask_choice(ask, "Which mark?", fields)
        allowed = ANSWERS["fact"] if field == "correct_fact" else ANSWERS[field]
        value = ask_choice(ask, f"New value (now {row[field]})", allowed)
        if value == row[field]:
            show("Unchanged: that is already the mark.")
            continue
        reason = ""
        while not reason:
            reason = ask("Why (required, e.g. after the second read, or the other model's quoted evidence): ").strip()
        row.setdefault("changes", []).append(
            {
                "field": field,
                "from": row[field],
                "to": value,
                "reason": reason,
                "at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        )
        row[field] = value
        save_marks(rows, path)


def flagged_size(flagged_count: int) -> int:
    """How many flagged answers are reviewed: all up to FLAGGED_CAP; up to FLAGGED_CAP_RAISED when more were flagged.

    Depends only on how many answers the grading flagged, so it is fixed before anyone marks an answer.
    """
    return min(flagged_count, FLAGGED_CAP if flagged_count <= FLAGGED_CAP else FLAGGED_CAP_RAISED)


def review_order(flagged: list[str], fine: list[str], seed: int = REVIEW_SEED) -> list[str]:
    """The answers to review: flagged ones (seeded order, `flagged_size` of them) and FINE_COUNT fine ones, alternating.

    Flagged first; when one kind runs out, the rest of the other kind follows.
    """
    rng = random.Random(seed)
    first = sorted(flagged)
    rng.shuffle(first)
    first = first[: flagged_size(len(first))]
    second = rng.sample(sorted(fine), min(FINE_COUNT, len(fine)))
    order = []
    for index in range(max(len(first), len(second))):
        order += first[index : index + 1] + second[index : index + 1]
    return order


def display_order(selected: list[str], seed: int = DISPLAY_SEED) -> list[str]:
    """The selected answers in a separate seeded shuffle, so the screen order hides which were flagged."""
    shown = sorted(selected)
    random.Random(seed).shuffle(shown)
    return shown


def agreement(marks: list[dict], judged: dict[str, dict], random_ids: set[str]) -> dict:
    """The person's final marks against the judge's per-answer scores, per reviewed metric, overall and random-only.

    Args:
        marks: The review marks (one per answer).
        judged: Per answer: "correctness" (the judge's median label), "unsupported" (True when the median grading
            found at least one unsupported claim), "refusal_verdict" ("right" or "wrong", decided by code).
        random_ids: The answers drawn as "scored fine" (agreement is also reported on these alone).
    """
    result = {}
    for metric, mark_field, judged_key in (
        ("correctness", "correct_fact", "correctness"),
        ("faithfulness", "unsupported", "unsupported"),
    ):
        # Answers the judge left unscored on this metric cannot be compared; they are counted apart by the caller.
        rows = [m for m in marks if not m["refusal_row"] and judged[m["question"]].get(judged_key) is not None]

        def judge_label(question: str, key: str = judged_key) -> str:
            value = judged[question][key]
            return value if isinstance(value, str) else ("yes" if value else "no")

        agree = [m for m in rows if m[mark_field] == judge_label(m["question"])]
        random_rows = [m for m in rows if m["question"] in random_ids]
        random_agree = [m for m in random_rows if m in agree]
        result[metric] = {
            "agree": len(agree),
            "reviewed": len(rows),
            "random_agree": len(random_agree),
            "random_reviewed": len(random_rows),
            "outcome": review_outcome(len(agree), len(rows)),
        }
    refusals = [m for m in marks if m["refusal_row"]]
    result["refusals"] = {
        "reviewed": len(refusals),
        "agree_with_code": sum(
            (m["refusal_right"] == "yes") == (judged[m["question"]]["refusal_verdict"] == "right") for m in refusals
        ),
    }
    return result


def review_outcome(matches: int, reviewed: int) -> str:
    """PASS at 80 percent agreement or more; LIMITED TRUST from 50 to under 80; STOP below 50 (before the opening)."""
    if reviewed == 0:
        return "no_items"
    rate = matches / reviewed
    if rate >= PASS_AT:
        return "pass"
    if rate >= STOP_BELOW:
        return "limited_trust"
    return "stop"
