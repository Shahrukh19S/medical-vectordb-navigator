"""Command line for the evaluation: `python -m navigator.evaluation <command>`.

Every command that spends money refuses to send anything unless `--spend` is given: without it, it prints its cap,
its dollar stop (or, for the answer run, which is bounded by its call cap only, its estimate) and what it would do,
then exits. Every paid run keeps its progress and a ledger of every send in
the git-ignored `data/evaluation/` folder, so a restart continues where it stopped and never resets a cap; each
committed record is written once, at the end, and refused if it holds framing words.

- `review --labels`: a person's blind labels on the 20 saved answers, BEFORE any judge output exists (refused once
  a judge run has started).
- `select-judge --prompt-check`: the small check of the judge prompt: 5 seeded saved answers, graded once by each
  candidate, at most two rounds (one prompt version each); `--record` writes its record once.
- `select-judge`: the audition: 20 real answers and 20 planted faults, each graded twice by each candidate, the
  candidates interleaved item by item; then the fixed selection rule; the record is written once.
  `--effort-high` runs the pre-registered re-run of the same protocol at high effort (its own files and limits).
- `answer`: the 85 main answers on the hosted model (no fallback), written once.
- `grade`: every main answer graded by the locked judge, the planned number of times, written once.
- `review --sample`: the review sample of the main grading, chosen and shown by fixed seeded rules.
- `report`: the four metrics with intervals, judge noise and the cases code decides, from the committed records.
- `heldout-open`: the one opening of the 20 held-out questions (retrieval, answers, three gradings each), refused
  unless every pinned file is unchanged and `--reason` names the pin; `--rehearse` runs the same path on the main
  questions with recorded answers and gradings replayed (free, scratch output only); `--pin` writes the pin once
  after both rehearsals pass.
"""

from __future__ import annotations

# argparse: the command line
import argparse

# json: progress files and records
import json

# random: the seeded draw of the prompt-check answers
import random

# sys: the exit status
import sys

# pathlib: project-relative paths
from pathlib import Path

from navigator.embeddings.build import framing_words
from navigator.evaluation import DATA_DIR, answers, controls, judge, judge_selection, metrics, review
from navigator.evaluation import heldout_answers as ha
from navigator.records import write_once
from navigator.retrieval import index

ROOT = index.ROOT

# The prompt check (before the judge prompt is frozen).
PROMPT_CHECK_RECORD = "results/evaluation_judge_prompt_checks.json"
PROMPT_CHECK_ITEMS = 5
PROMPT_CHECK_SEED = 20261207
PROMPT_CHECK_ROUNDS = 2
PROMPT_CHECK_CAP = 22  # 2 rounds x 5 answers x 2 candidates, plus 2 spares
PROMPT_CHECK_STOP = 1.50
PROMPT_CHECK_MAX_TOKENS = 16_000  # generous on purpose: the check measures real reply sizes, so it must not cut them

# The audition and its pre-registered high-effort re-run (same protocol, own files and limits).
SELECTION_RECORD = "results/evaluation_judge_selection.json"
AUDITION_CAP = 176  # 160 gradings plus 10 percent for regrades of cut-off replies
AUDITION_STOP = 10.00
EFFORT_HIGH_STOP = 20.00

# The judge's output bound (thinking plus reply), fixed before the audition from the prompt check: its largest reply
# was 235 tokens with no thinking at all, but thinking may switch on for harder items and counts against the bound.
# A bound costs nothing unless a reply uses it, while every cut-off reply spends one of the audition's few spare
# calls on a regrade, so the bound is set well above the measured replies (a cut-off reply is still graded once more
# at double the bound).
JUDGE_MAX_TOKENS: int | None = 4_000

# The main grading. The number of gradings per answer was settled from the audition's evidence before any main
# answer existed: the locked judge's two grades agreed on all 20 real answers, so three (a tie-break per answer
# and a noise figure) is kept rather than raised. The held-out answers are graded the same number of times.
GRADES_RECORD = "results/evaluation_grades_main.json"
GRADINGS_PER_ANSWER = 3
GRADING_CAP = 280  # 255 gradings plus 25 for regrades
# Sized from the audition's measured tokens: the worst case for the whole cap (every grading at the full output
# bound, every spare send a regrade at double the bound) is about 15.03 dollars, so a run inside its cap never
# pauses at this stop, and a runaway is still caught well before anything larger.
GRADING_STOP = 16.00

# The held-out grading (built with the opening command later): 20 answers, graded GRADINGS_PER_ANSWER times each.
HELDOUT_GRADING_CAP = 66  # 60 gradings plus 6 for regrades
HELDOUT_GRADING_STOP = 6.00  # the same worst-case arithmetic gives about 3.55 dollars

REVIEW_RECORD = "results/evaluation_review.json"
REVIEW_MARKS = DATA_DIR / "review_marks.json"


def files(name: str) -> tuple[Path, Path]:
    """(progress file, ledger file) of one paid run, both in the git-ignored working folder."""
    return DATA_DIR / f"{name}_progress.jsonl", DATA_DIR / f"{name}_ledger.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    """Every row of a progress file (none when it does not exist)."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    """Append one row and flush, so a crash right after a paid grading still keeps it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()


def grading_from(record: dict) -> judge.Grading:
    """A grading rebuilt from its saved record (the properties are recomputed, never trusted from the file)."""
    return judge.Grading(
        item_id=record["item"],
        model=record["model"],
        status=record["status"],
        claims=record["claims"],
        correctness=record["correctness"],
        context_recall=record["context_recall"],
        relevance=record["relevance"],
        explanation=record["explanation"],
        blank_reason=record["blank_reason"],
        reported_model=record["reported_model"],
        stop_reason=record["stop_reason"],
        max_tokens=record["max_tokens"],
        regraded_after_cut=record["regraded_after_cut"],
        sends=record["sends"],
        prompt_version=record["prompt"]["version"],
        prompt_fingerprint=record["prompt"]["fingerprint"],
        effort=record["effort"],
    )


def write_record(record: dict, relative: str, root: Path) -> None:
    """Refuse framing words, then write once (an existing record, or a leak, stops the command cleanly)."""
    words = framing_words(json.dumps(record))
    if words:
        raise judge.JudgeStop(f"{relative} holds framing words {words}: not written")
    write_once(record, root / relative, error_cls=judge.JudgeStop)


def saved_items(root: Path = ROOT) -> list[controls.RealItem]:
    """The 20 saved answers as judge items (the audition's real items)."""
    from navigator.answer_key.key_loader import load_key

    key = {q["id"]: q for q in load_key("main")}
    return answers.real_items(answers.saved_rows(root), key, answers.load_chunks(root))


def judge_run_started() -> bool:
    """Whether any judge output exists yet (blind labels must come first)."""
    return any(files(name)[0].exists() for name in ("prompt_check", "audition", "audition_effort_high"))


def preview(what: str, cap: int, stop: float, stop_enforced: bool = True) -> int:
    """What a paid command would do, printed instead of running it (no `--spend`).

    `stop_enforced` is False for a run whose only bound is its call cap (the answer run): the dollar figure is then
    an estimate's top, and the preview says so rather than calling it a stop the code does not check.
    """
    if stop_enforced:
        limits = f"Call cap {cap}, dollar stop ${stop:.2f}."
    else:
        limits = f"Call cap {cap} (the only bound); estimate up to ${stop:.2f}, not a stop."
    print(f"{what}\n{limits} Nothing sent: add --spend to run it.")
    return 0


def run_prompt_check(client=None, record: bool = False, root: Path = ROOT, items: list | None = None) -> int:
    """Grade 5 seeded saved answers once with each candidate under the current judge prompt (one round)."""
    progress, ledger_path = files("prompt_check")
    rows = read_jsonl(progress)
    if record:
        if not rows or (root / PROMPT_CHECK_RECORD).exists():
            print(f"STOP: no prompt-check gradings to record, or {PROMPT_CHECK_RECORD} is already written")
            return 2
        versions = sorted({r["grading"]["prompt"]["version"] for r in rows})
        write_record(
            {
                "what": "a small check of the judge prompt before it is frozen: replies, sizes and grades per round",
                "items": sorted({r["grading"]["item"] for r in rows}),
                "rounds": versions,
                "max_tokens": PROMPT_CHECK_MAX_TOKENS,
                "largest_output_tokens": max(
                    s["usage"]["output_tokens"] for r in rows for s in r["grading"]["sends"] if "usage" in s
                ),
                "gradings": [r["grading"] for r in rows],
            },
            PROMPT_CHECK_RECORD,
            root,
        )
        print(f"{PROMPT_CHECK_RECORD} written.")
        return 0
    versions = {r["grading"]["prompt"]["version"] for r in rows}
    if judge.JUDGE_PROMPT_VERSION not in versions and len(versions) >= PROMPT_CHECK_ROUNDS:
        print(f"STOP: {PROMPT_CHECK_ROUNDS} rounds already ran; the prompt is frozen as it stands")
        return 2
    items = items if items is not None else saved_items(root)
    eligible = sorted(r.item.item_id for r in items if r.reply_class not in controls.REFUSAL_CLASSES)
    chosen = set(random.Random(PROMPT_CHECK_SEED).sample(eligible, PROMPT_CHECK_ITEMS))
    done = {
        (r["candidate"], r["grading"]["item"])
        for r in rows
        if r["grading"]["prompt"]["version"] == judge.JUDGE_PROMPT_VERSION
    }
    ledger = judge.Ledger(ledger_path, PROMPT_CHECK_CAP, PROMPT_CHECK_STOP)
    client = client or judge.make_client()
    for real in (r for r in items if r.item.item_id in chosen):
        for candidate in judge.CANDIDATES:
            if (candidate, real.item.item_id) in done:
                continue
            grader = judge.Judge(
                client, candidate, PROMPT_CHECK_MAX_TOKENS, ledger, f"prompt check {judge.JUDGE_PROMPT_VERSION}"
            )
            grading = grader.grade(real.item)
            append_jsonl(progress, {"candidate": candidate, "grading": grading.to_record()})
            print(f"{real.item.item_id} {candidate}: {grading.status} {grading.blank_reason or ''}")
    sends, dollars = ledger.totals()
    print(f"Round {judge.JUDGE_PROMPT_VERSION} complete: {sends} sends, ${dollars:.4f} so far.")
    return 0


def audition_items(root: Path = ROOT) -> tuple[list[controls.RealItem], list[controls.Plant]]:
    """The 20 real answers and the 20 plants built from them."""
    items = saved_items(root)
    return items, controls.build_plants(items, answers.passage_pool(answers.load_chunks(root)))


def run_audition(
    client=None,
    effort_high: bool = False,
    root: Path = ROOT,
    prepared: tuple | None = None,
    labels_path: Path | None = None,
) -> int:
    """Grade the 40 items twice with each candidate, interleaved, then apply the selection rule and write the record."""
    if JUDGE_MAX_TOKENS is None:
        print("STOP: the judge's output bound is not set yet (it is set from the prompt check before the audition)")
        return 2
    name = "audition_effort_high" if effort_high else "audition"
    effort = judge.EFFORT_HIGH if effort_high else judge.EFFORT
    progress, ledger_path = files(name)
    ledger = judge.Ledger(ledger_path, AUDITION_CAP, EFFORT_HIGH_STOP if effort_high else AUDITION_STOP)
    items, plants = prepared if prepared is not None else audition_items(root)
    order = [r.item for r in items] + [p.item for p in plants]
    done = {(r["candidate"], r["grading"]["item"], r["repeat"]) for r in read_jsonl(progress)}
    client = client or judge.make_client()
    graders = {c: judge.Judge(client, c, JUDGE_MAX_TOKENS, ledger, name, effort=effort) for c in judge.CANDIDATES}
    for repeat in (1, 2):
        for item in order:
            for candidate in judge.CANDIDATES:
                if (candidate, item.item_id, repeat) in done:
                    continue
                grading = graders[candidate].grade(item)
                append_jsonl(progress, {"candidate": candidate, "repeat": repeat, "grading": grading.to_record()})
    grades: dict[str, dict[str, list[judge.Grading]]] = {c: {} for c in judge.CANDIDATES}
    for row in sorted(read_jsonl(progress), key=lambda r: r["repeat"]):
        grades[row["candidate"]].setdefault(row["grading"]["item"], []).append(grading_from(row["grading"]))
    result = judge_selection.audition_result(grades, plants, items, labels_path)
    sends, dollars = ledger.totals()
    write_record(
        {
            "what": "the judge audition: planted faults, blanks, stability, agreement with blind labels, speed, cost",
            "effort": effort,
            "max_tokens": JUDGE_MAX_TOKENS,
            "judge_prompt": {"version": judge.JUDGE_PROMPT_VERSION, "fingerprint": judge.JUDGE_FINGERPRINT},
            "plant_set_fingerprint": controls.plant_set_fingerprint(plants),
            "plants": [{"id": p.plant_id, "metric": p.metric, "source": p.source_id} for p in plants],
            "spend": {"sends": sends, "dollars": round(dollars, 4)},
            "refusal_handling_note": "refusals are barely auditioned: the 20 real answers hold one refusal",
            **result,
        },
        SELECTION_RECORD if not effort_high else SELECTION_RECORD.replace(".json", "_effort_high.json"),
        root,
    )
    print(json.dumps({k: result[k] for k in ("outcome", "winner", "decided_by")}, indent=1))
    return 0 if result["outcome"] == judge_selection.LOCKED else 2


def attempts_by_grading(rows: list[dict]) -> dict[tuple[str, int], list[dict]]:
    """Progress rows grouped by (answer, repeat), each group in attempt order (a row without `attempt` is attempt 1)."""
    groups: dict[tuple[str, int], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["grading"]["item"], row["repeat"]), []).append(row)
    return {k: sorted(v, key=lambda r: r.get("attempt", 1)) for k, v in groups.items()}


def grade_with_one_regrade(grader: judge.Judge, items: list, repeats: int, progress: Path) -> None:
    """Grade every (answer, repeat) once; a blank one is graded once more (the pre-registered regrade).

    Each attempt is appended to the progress file the moment it returns, so a crash never loses a paid grading and a
    resume continues exactly where it stopped: a pair with no attempt is graded, a pair whose only attempt is blank
    gets its second attempt, and anything else is left alone. The second attempt is final whatever it holds (a second
    blank is reported unscored, never retried again); both attempts' sends count toward the same call cap and dollar
    stop, because they go through the same ledger.
    """
    for repeat in range(1, repeats + 1):
        for real in items:
            pair = (real.item.item_id, repeat)
            attempts = attempts_by_grading(read_jsonl(progress)).get(pair, [])
            if not attempts:
                grading = grader.grade(real.item)
                append_jsonl(progress, {"repeat": repeat, "attempt": 1, "grading": grading.to_record()})
                attempts = [{"grading": grading.to_record()}]
            if len(attempts) == 1 and attempts[0]["grading"]["status"] == judge.BLANK:
                append_jsonl(progress, {"repeat": repeat, "attempt": 2, "grading": grader.grade(real.item).to_record()})


def final_and_replaced(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """(the final grading of every pair, the blank first attempts it replaced), each as a record row with `repeat`.

    Only the final attempt of a pair is a grade; a replaced blank is kept in the record for the count of regrades,
    never scored, so no answer can gain a fourth grade.
    """
    final, replaced = [], []
    for (_, repeat), attempts in sorted(attempts_by_grading(rows).items()):
        final.append({"repeat": repeat, **attempts[-1]["grading"]})
        replaced += [{"repeat": repeat, **a["grading"]} for a in attempts[:-1]]
    return final, replaced


def run_grade(client=None, root: Path = ROOT, items: list | None = None) -> int:
    """Grade every main answer GRADINGS_PER_ANSWER times with the locked judge; write the record once.

    `items` lets a test pass stand-in answers; a real run builds them from the answer record and the main key.
    """
    if JUDGE_MAX_TOKENS is None:
        print("STOP: the judge's output bound is not set yet")
        return 2
    selection = json.loads((root / SELECTION_RECORD).read_text(encoding="utf-8"))
    if selection["outcome"] != judge_selection.LOCKED:
        print("STOP: no judge is locked")
        return 2
    if items is None:
        from navigator.answer_key.key_loader import load_key

        rows = json.loads((root / answers.MAIN_ANSWERS_RECORD).read_text(encoding="utf-8"))["rows"]
        key = {q["id"]: q for q in load_key("main")}
        items = answers.real_items(rows, key, answers.load_chunks(root))
    progress, ledger_path = files("grades_main")
    ledger = judge.Ledger(ledger_path, GRADING_CAP, GRADING_STOP)
    grader = judge.Judge(
        client or judge.make_client(), selection["winner"], JUDGE_MAX_TOKENS, ledger, "main", effort=selection["effort"]
    )
    grade_with_one_regrade(grader, items, GRADINGS_PER_ANSWER, progress)
    sends, dollars = ledger.totals()
    final, replaced = final_and_replaced(read_jsonl(progress))
    write_record(
        {
            "what": "every main answer graded by the locked judge, several times each",
            "judge": {"model": selection["winner"], "effort": selection["effort"], "max_tokens": JUDGE_MAX_TOKENS},
            "judge_prompt": {"version": judge.JUDGE_PROMPT_VERSION, "fingerprint": judge.JUDGE_FINGERPRINT},
            "gradings_per_answer": GRADINGS_PER_ANSWER,
            "spend": {"sends": sends, "dollars": round(dollars, 4)},
            "gradings": final,
            "blank_regrades": {"count": len(replaced), "replaced": replaced},
        },
        GRADES_RECORD,
        root,
    )
    print(f"{GRADES_RECORD} written.")
    return 0


def per_answer(grades_record: dict) -> dict[str, list[judge.Grading]]:
    """Each answer's gradings, rebuilt, in repeat order."""
    result: dict[str, list[judge.Grading]] = {}
    for g in sorted(grades_record["gradings"], key=lambda g: g["repeat"]):
        result.setdefault(g["item"], []).append(grading_from(g))
    return result


def summary(
    answers_record: dict,
    grades_record: dict,
    key: dict[str, dict] | None = None,
    chunks: dict[str, dict] | None = None,
) -> dict:
    """The reported numbers: four metrics with intervals, refusals apart, code-decided recall, noise.

    Refusals are counted in their own class and scored on none of the four metrics, context recall included (the
    judge's recall grade on a refusal is still read, but only to decide whether that refusal needs a person's check).
    With the key and the frozen chunks, the code's number check is reported beside the judge's correctness.
    """
    rows = {r["question"]: r for r in answers_record["rows"]}
    graded = per_answer(grades_record)
    scores = {q: metrics.score_answer(g) for q, g in graded.items()}
    refusals = [q for q in rows if rows[q]["class"] in controls.REFUSAL_CLASSES]
    answered = [q for q in sorted(rows) if q not in refusals]
    faith = {q: scores[q]["faithfulness"].value for q in answered if scores[q]["faithfulness"].value is not None}
    correct = [scores[q]["correctness"].value for q in answered if scores[q]["correctness"].value is not None]
    relevant = [scores[q]["relevance"].value for q in answered if scores[q]["relevance"].value is not None]
    paths = {q: metrics.recall_path(rows[q]["gold_in_passages"], scores[q]["context_recall"].value) for q in answered}
    recall = [v for _, v in paths.values() if v is not None]
    return {
        "answers": len(rows),
        "refusals": {
            "count": len(refusals),
            "right": sum(metrics.refusal_verdict(rows[q]["gold_in_passages"]) == "right" for q in refusals),
            "needs_review": sorted(
                q
                for q in refusals
                if metrics.refusal_needs_review(rows[q]["gold_in_passages"], scores[q]["context_recall"].value)
            ),
        },
        "faithfulness": metrics.mean_with_interval(faith),
        "correctness": metrics.correctness_summary(correct),
        "context_recall": {
            **metrics.share(sum(recall), len(recall)),
            "decided_by_code": sum(1 for p, _ in paths.values() if p == "code"),
            "decided_by_judge": sum(1 for p, _ in paths.values() if p == "judge"),
            "judge_errors_where_gold_was_handed_on": sum(
                metrics.judge_recall_error(rows[q]["gold_in_passages"], g.context_recall)
                for q in graded
                for g in graded[q]
            ),
        },
        "relevance": metrics.share(sum(v == "yes" for v in relevant), len(relevant)),
        "unscored": {m: sorted(q for q in scores if scores[q][m].status == metrics.UNSCORED) for m in metrics_names()},
        "noise": metrics.noise(list(scores.values())),
        "faithfulness_spread": metrics.faithfulness_spread(
            [metrics.grade_values(g, "faithfulness") for g in graded.values()]
        ),
        "number_check": number_check(rows, scores, answered, key, chunks),
    }


def number_check(
    rows: dict[str, dict],
    scores: dict[str, dict],
    answered: list[str],
    key: dict[str, dict] | None,
    chunks: dict[str, dict] | None,
) -> dict | None:
    """Where the exact answer is a number: does the answer state it (code), and where does that differ from the judge.

    The judge's correctness stays the headline; this count sits beside it. None without the key and chunks (the
    exact answer is cut from the frozen chunks, which a fresh clone does not hold).
    """
    if key is None or chunks is None:
        return None
    checked = {}
    for q in answered:
        stated = metrics.numbers_stated(answers.reference(key[q], chunks)[1], rows[q]["reply"])
        if stated is not None:
            checked[q] = stated
    return {
        "answers_with_a_number": len(checked),
        "number_stated": sum(checked.values()),
        "differs_from_judge": sorted(
            q for q, stated in checked.items() if stated != (scores[q]["correctness"].value == "yes")
        ),
    }


def metrics_names() -> tuple[str, ...]:
    return ("faithfulness", "correctness", "context_recall", "relevance")


RECALL_ONLY = "judge_recall_error_with_gold"  # counted in the report, never a reason to review


def flags(
    answers_record: dict, grades_record: dict, key: dict[str, dict], chunks: dict[str, dict]
) -> dict[str, list[str]]:
    """Why each answer is flagged (an explicit union of the pre-registered kinds); answers with no flag are absent."""
    rows = {r["question"]: r for r in answers_record["rows"]}
    graded = per_answer(grades_record)
    result: dict[str, list[str]] = {}
    for q, gradings in graded.items():
        scores, row, reasons = metrics.score_answer(gradings), rows[q], []
        if any(s.disagreed for s in scores.values()):
            reasons.append("grades_disagree")
        if any(s.flagged for s in scores.values()):
            reasons.append("grades_split_evenly")
        if row["class"] in controls.REFUSAL_CLASSES:
            reasons.append("refusal")
            if metrics.refusal_needs_review(row["gold_in_passages"], scores["context_recall"].value):
                reasons.append("refusal_fact_seen_without_gold")
        else:
            faith, correct = scores["faithfulness"].value, scores["correctness"].value
            if faith is not None and faith < 1:
                reasons.append("faithfulness_below_1")
            if correct in ("partly", "no"):
                reasons.append(f"correctness_{correct}")
            core = answers.reference(key[q], chunks)[1]
            stated = metrics.numbers_stated(core, row["reply"]) if correct is not None else None
            if stated is not None and stated != (correct == "yes"):
                reasons.append("number_check_disagrees")
        if any(metrics.judge_recall_error(row["gold_in_passages"], g.context_recall) for g in gradings):
            reasons.append(RECALL_ONLY)
        if reasons:
            result[q] = reasons
    return result


_KEY_CACHE: dict[str, dict] = {}


def _key() -> dict[str, dict]:
    """The main key by id, loaded once per process."""
    if not _KEY_CACHE:
        from navigator.answer_key.key_loader import load_key

        _KEY_CACHE.update({q["id"]: q for q in load_key("main")})
    return _KEY_CACHE


def review_sample(root: Path, key: dict[str, dict] | None = None) -> dict:
    """The review sample by the fixed seeded rules, recomputed the same way at both sittings.

    Returns the two records, the chunks, the flags, the reviewable (flagged) answers, the selected answers in review
    order and the same answers in display order.
    """
    key = key if key is not None else _key()
    answers_record = json.loads((root / answers.MAIN_ANSWERS_RECORD).read_text(encoding="utf-8"))
    grades_record = json.loads((root / GRADES_RECORD).read_text(encoding="utf-8"))
    chunks = answers.load_chunks(root)
    flagged_by = flags(answers_record, grades_record, key, chunks)
    reviewable = sorted(q for q, reasons in flagged_by.items() if set(reasons) != {RECALL_ONLY})
    fine = sorted(q for q in (r["question"] for r in answers_record["rows"]) if q not in reviewable)
    selected = review.review_order(reviewable, fine)
    return {
        "answers_record": answers_record,
        "grades_record": grades_record,
        "chunks": chunks,
        "flagged_by": flagged_by,
        "reviewable": reviewable,
        "selected": selected,
        "shown": review.display_order(selected),
        "key": key,
    }


def run_review_sample(root: Path = ROOT, ask=input, show=print, key: dict[str, dict] | None = None) -> int:
    """First sitting: choose the sample by the fixed rules and collect the person's marks. No record is written yet.

    The marks are saved (each with its timestamp) before anyone else reads the answers; the record, with agreement,
    is written only by `run_review_record`, after the second read and any changed marks.
    """
    sample = review_sample(root, key)
    items = {
        r.item.item_id: r for r in answers.real_items(sample["answers_record"]["rows"], sample["key"], sample["chunks"])
    }
    review.collect_marks([items[q] for q in sample["shown"]], REVIEW_MARKS, ask=ask, show=show)
    print(f"Marks saved in {REVIEW_MARKS.name}. Next: the second read, then `review --record`.")
    return 0


def run_review_record(root: Path = ROOT, ask=input, show=print, key: dict[str, dict] | None = None) -> int:
    """Second sitting: any changed marks (each kept beside its first value), then agreement and the record, once."""
    sample = review_sample(root, key)
    selected, reviewable = sample["selected"], sample["reviewable"]
    answers_record, grades_record = sample["answers_record"], sample["grades_record"]
    marked = {r["question"] for r in review.read_marks(REVIEW_MARKS)}
    if marked != set(selected):
        print(
            f"STOP: the saved marks cover {len(marked)} answers, not the {len(selected)} drawn: "
            "finish the first sitting (`review --sample` continues where it stopped)"
        )
        return 2
    marks = review.change_marks(REVIEW_MARKS, ask=ask, show=show)
    flagged_by = sample["flagged_by"]
    graded = per_answer(grades_record)
    judged = {}
    for q in selected:
        scores = metrics.score_answer(graded[q])
        faith = scores["faithfulness"].value
        row = next(r for r in answers_record["rows"] if r["question"] == q)
        judged[q] = {
            "correctness": scores["correctness"].value,
            "unsupported": None if faith is None else faith < 1,
            "refusal_verdict": metrics.refusal_verdict(row["gold_in_passages"]),
        }
    random_ids = set(selected) - set(reviewable)
    write_record(
        {
            "what": "a person's review of the locked judge on the main grading, chosen and shown by fixed seeded rules",
            "sizes": {
                "flagged": len(reviewable),
                "flagged_reviewed": len([q for q in selected if q in set(reviewable)]),
                "fine_reviewed": len([q for q in selected if q not in set(reviewable)]),
            },
            "flag_counts": {
                "reviewable": len(reviewable),
                "recall_only": sum(1 for r in flagged_by.values() if set(r) == {RECALL_ONLY}),
            },
            "selected": selected,
            "random_items": sorted(random_ids),
            "marks": marks,
            "agreement": review.agreement(marks, judged, random_ids),
        },
        REVIEW_RECORD,
        root,
    )
    print(f"{REVIEW_RECORD} written.")
    return 0


def run_report(root: Path = ROOT) -> int:
    """Print the reported numbers from the committed answer and grade records."""
    answers_path, grades_path = root / answers.MAIN_ANSWERS_RECORD, root / GRADES_RECORD
    if not (answers_path.exists() and grades_path.exists()):
        print("STOP: the main answers and grades are not recorded yet")
        return 2
    report = report_numbers(
        json.loads(answers_path.read_text(encoding="utf-8")),
        json.loads(grades_path.read_text(encoding="utf-8")),
        root,
    )
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


def report_numbers(answers_record: dict, grades_record: dict, root: Path = ROOT) -> dict:
    """The reported numbers for the main records; the one place both this command and the results tab get them from.

    The number check needs the main key and the frozen chunks; without the chunks (a fresh clone) it reports None.
    """
    chunks_there = (root / index.CHUNKS_FILE).exists()
    return summary(
        answers_record,
        grades_record,
        key=_key() if chunks_there else None,
        chunks=answers.load_chunks(root) if chunks_there else None,
    )


def reviewable_count(flagged_by: dict[str, list[str]]) -> int:
    """How many answers carry a flag that asks for a person's check (a recall-only flag is counted, never reviewed)."""
    return sum(1 for reasons in flagged_by.values() if set(reasons) != {RECALL_ONLY})


def run_heldout_open(
    reason: str | None = None,
    rehearse: bool = False,
    root: Path = ROOT,
    load=None,
    services: dict | None = None,
    chain=None,
    grader=None,
) -> int:
    """The held-out opening, or (`rehearse`) the same command path on the main questions with nothing sent.

    The opening: the pin checked (every pinned file unchanged, the reason naming the pin), the key opened once
    (a resume reads the saved questions instead), retrieval scored and saved, 20 answers on the hosted model, three
    gradings each by the locked judge, every reply's model id checked against the pin, the pin checked again, and
    the record written once.

    The rehearsal: the main questions through the very same steps, live retrieval included; the answer model and
    the judge are replaced by replays of the recorded main answers and gradings, so it costs nothing, opens no gated
    key and writes only to the scratch folder. It passes only if it reproduces main exactly (see
    `heldout_answers.compare_with_main`).

    `load`, `services`, `chain` and `grader` are injectable so tests run the whole path on stand-ins.
    """
    if JUDGE_MAX_TOKENS is None:
        print("STOP: the judge's output bound is not set yet")
        return 2
    from navigator.answer_key.key_loader import load_key
    from navigator.generation import prompt, providers
    from navigator.generation.__main__ import summarise_main

    load = load or load_key
    selection = json.loads((root / SELECTION_RECORD).read_text(encoding="utf-8"))
    if rehearse:
        files = ha.rehearsal_files(root)
        questions = load("main")
        key = {q["id"]: q for q in questions}
        main_answers = json.loads((root / answers.MAIN_ANSWERS_RECORD).read_text(encoding="utf-8"))
        chain = ha.ReplayChain(main_answers["rows"], key)
        expected = {"answer_model": providers.VERTEX.model, "judge_model": selection["winner"]}
    else:
        pin = ha.check_pin(root)
        reason = ha.check_reason(reason, ha.pin_id(root))
        if (
            selection["winner"] != pin["judge"]["model"]
            or judge.JUDGE_FINGERPRINT != pin["judge"]["prompt_fingerprint"]
        ):
            raise ha.HeldOutOpenError("the locked judge or its prompt differs from the pin")
        files = ha.opening_files(DATA_DIR)
        questions = ha.open_questions(reason, files, root / "results", load=load)
        key = {q["id"]: q for q in questions}
        expected = {"answer_model": pin["answers"]["model"], "judge_model": pin["judge"]["model"]}

    chunks = answers.load_chunks(root)
    retrieval = ha.saved_or_scored(questions, list(chunks.values()), services, files, root)
    # The rehearsal answers the 85 main questions, so it runs under the main answers' own carried cap; the opening
    # answers 20 and keeps its cap of 24.
    call_cap = answers.MAIN_CALL_CAP if rehearse else ha.HELDOUT_CALL_CAP
    rows, cap = ha.answer_rows(key, retrieval, chain, files, call_cap)
    items = answers.real_items(rows, key, chunks)
    if rehearse:
        grader = ha.ReplayGrader(per_answer(json.loads((root / GRADES_RECORD).read_text(encoding="utf-8"))))
        ledger = None
    else:
        ledger = judge.Ledger(files.ledger, HELDOUT_GRADING_CAP, HELDOUT_GRADING_STOP)
        grader = grader or judge.Judge(
            judge.make_client(),
            pin["judge"]["model"],
            JUDGE_MAX_TOKENS,
            ledger,
            "heldout",
            effort=pin["judge"]["effort"],
        )
    grade_with_one_regrade(grader, items, GRADINGS_PER_ANSWER, files.grades)
    final, replaced = final_and_replaced(read_jsonl(files.grades))
    answers_record, grades_record = {"rows": rows}, {"gradings": final}
    numbers = summary(answers_record, grades_record, key=key, chunks=chunks)
    flagged_by = flags(answers_record, grades_record, key, chunks)
    problems = ha.model_problems(rows, final, expected["answer_model"], expected["judge_model"])

    if rehearse:
        from navigator.retrieval import heldout

        record = {
            "what": "rehearsal of the held-out opening path on the main questions, with recorded answers and gradings",
            **ha.compare_with_main(retrieval, rows, numbers, reviewable_count(flagged_by), root),
            "model_problems": problems,
            "modules": heldout.module_hashes(),
        }
        record["passed"] = record["passed"] and not problems
        words = framing_words(json.dumps(record))
        if words:
            raise ha.HeldOutOpenError(f"the rehearsal record holds framing words {words}: not written")
        path = root / ha.OPENING_REHEARSAL
        path.parent.mkdir(parents=True, exist_ok=True)
        ha.write_record(record, path, True, ha.HeldOutOpenError)
        checks = record["checks"]
        print(
            f"retrieval: embedding {checks['embedding_comparison'] or 'equal'}, pipeline {checks['pipeline'] or 'equal'}"
        )
        print(f"passages differing from main: {checks['passages_differ'] or 'none'}")
        print(
            f"answer summary equal: {checks['answer_summary_equal']}; numbers differing: {checks['numbers_differ'] or 'none'}"
        )
        print(f"flagged: {checks['flagged_count']}; model id problems: {problems or 'none'}")
        print("REHEARSAL", "PASSED" if record["passed"] else "FAILED", f"- written: {ha.OPENING_REHEARSAL}")
        return 0 if record["passed"] else 2

    if problems:
        raise ha.HeldOutOpenError(f"replies from another model than the pin's: {problems}; nothing written")
    from navigator.retrieval import heldout

    ha.check_pin(root, loaded=heldout.module_hashes())
    opening = json.loads(ha.openings("heldout", root / "results")[0].read_text(encoding="utf-8"))
    sends, dollars = ledger.totals()
    write_record(
        {
            "schema": ha.SCHEMA,
            "what": "the one held-out run: retrieval, answers and gradings on the 20 held-out questions, under the pin",
            "pin": ha.pin_id(root),
            "opening": {k: opening[k] for k in ("number", "date", "key_fingerprint")},
            "retrieval": retrieval,
            "answers": {
                "model": expected["answer_model"],
                "prompt": {"version": prompt.PROMPT_VERSION, "fingerprint": prompt.PROMPT_FINGERPRINT},
                "call_cap": {"cap": ha.HELDOUT_CALL_CAP, "sent": cap.sent},
                "summary": summarise_main(rows),
                "rows": rows,
            },
            "grading": {
                "judge": {
                    "model": expected["judge_model"],
                    "effort": pin["judge"]["effort"],
                    "max_tokens": JUDGE_MAX_TOKENS,
                },
                "judge_prompt": {"version": judge.JUDGE_PROMPT_VERSION, "fingerprint": judge.JUDGE_FINGERPRINT},
                "gradings_per_answer": GRADINGS_PER_ANSWER,
                "spend": {"sends": sends, "dollars": round(dollars, 4)},
                "gradings": final,
                "blank_regrades": {"count": len(replaced), "replaced": replaced},
            },
            "summary": numbers,
            "flagged_count": reviewable_count(flagged_by),
            "flags": flagged_by,
        },
        ha.HELDOUT_RECORD,
        root,
    )
    print(f"{ha.HELDOUT_RECORD} written.")
    return 0


def run_heldout_pin(root: Path = ROOT) -> int:
    """Write the pin once: both rehearsals passed, both seals verify, every file they ran is unchanged."""
    from navigator.generation import prompt, providers
    from navigator.retrieval import heldout
    from navigator.retrieval import retrieval_seal as seal

    paths = (root / heldout.REHEARSAL_FILE, root / ha.OPENING_REHEARSAL)
    if not all(p.exists() for p in paths):
        print("STOP: run both rehearsals first (`retrieval heldout --rehearse`, `evaluation heldout-open --rehearse`)")
        return 2
    sealed = heldout.sealed_inputs(root)  # verifies both seals
    selection = json.loads((root / SELECTION_RECORD).read_text(encoding="utf-8"))
    settings = {
        "judge": {
            "model": selection["winner"],
            "effort": selection["effort"],
            "max_tokens": JUDGE_MAX_TOKENS,
            "prompt_version": judge.JUDGE_PROMPT_VERSION,
            "prompt_fingerprint": judge.JUDGE_FINGERPRINT,
            "call_cap": HELDOUT_GRADING_CAP,
            "dollar_stop": HELDOUT_GRADING_STOP,
            "gradings_per_answer": GRADINGS_PER_ANSWER,
        },
        "answers": {
            "model": providers.VERTEX.model,
            "prompt_version": prompt.PROMPT_VERSION,
            "prompt_fingerprint": prompt.PROMPT_FINGERPRINT,
            "call_cap": ha.HELDOUT_CALL_CAP,
        },
        "setup": sealed["chosen"],
        "retrieval_seal_sha256": json.loads((root / seal.SEAL_FILE).read_text(encoding="utf-8"))["body_sha256"],
    }
    rehearsals = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    write_record(ha.build_pin(*rehearsals, settings), ha.PIN_RECORD, root)
    print(f"{ha.PIN_RECORD} written; pin id {ha.pin_id(root)} (the opening reason must contain it).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m navigator.evaluation")
    sub = parser.add_subparsers(dest="command", required=True)
    select_parser = sub.add_parser("select-judge", help="the judge-prompt check, or the audition and selection")
    select_parser.add_argument(
        "--prompt-check", action="store_true", help="the small check before the prompt is frozen"
    )
    select_parser.add_argument("--record", action="store_true", help="with --prompt-check: write its record once")
    select_parser.add_argument("--effort-high", action="store_true", help="the pre-registered re-run at high effort")
    select_parser.add_argument("--spend", action="store_true", help="actually send paid calls")
    answer_parser = sub.add_parser("answer", help="answer the 85 main questions on the hosted model (written once)")
    answer_parser.add_argument("--spend", action="store_true")
    grade_parser = sub.add_parser("grade", help="grade every main answer with the locked judge (written once)")
    grade_parser.add_argument("--spend", action="store_true")
    review_parser = sub.add_parser("review", help="a person's marks: blind labels, or the review sample")
    mode = review_parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--labels", action="store_true", help="blind labels on the 20 saved answers (before any judge run)"
    )
    mode.add_argument("--sample", action="store_true", help="first sitting: draw the review sample and mark it")
    mode.add_argument(
        "--record", action="store_true", help="second sitting: change any mark, then write the review record once"
    )
    sub.add_parser("report", help="the reported numbers from the committed records")
    open_parser = sub.add_parser("heldout-open", help="the one held-out opening, its rehearsal on main, or its pin")
    stage = open_parser.add_mutually_exclusive_group()
    stage.add_argument(
        "--rehearse", action="store_true", help="the same path on the main questions, replaying recorded answers"
    )
    stage.add_argument("--pin", action="store_true", help="after both rehearsals pass: write the pin record once")
    open_parser.add_argument("--reason", help="why the key is opened; must contain the pin id")
    open_parser.add_argument("--spend", action="store_true", help="actually open the key and send paid calls")
    args = parser.parse_args(argv)
    try:
        if args.command == "select-judge" and args.prompt_check:
            if args.record:
                return run_prompt_check(record=True)
            if not args.spend:
                return preview(
                    "Prompt check: 5 saved answers, once by each candidate, one round.",
                    PROMPT_CHECK_CAP,
                    PROMPT_CHECK_STOP,
                )
            return run_prompt_check()
        if args.command == "select-judge":
            stop = EFFORT_HIGH_STOP if args.effort_high else AUDITION_STOP
            if not args.spend:
                return preview("Audition: 40 items, twice, by each candidate.", AUDITION_CAP, stop)
            return run_audition(effort_high=args.effort_high)
        if args.command == "answer":
            if not args.spend:
                return preview(
                    "Answer the 85 main questions on the hosted model.",
                    answers.MAIN_CALL_CAP,
                    0.30,
                    stop_enforced=False,  # the answer run checks only its call cap
                )
            from navigator.answer_key.key_loader import load_key

            answers.answer_main({q["id"]: q for q in load_key("main")})
            print(f"{answers.MAIN_ANSWERS_RECORD} written.")
            return 0
        if args.command == "grade":
            if not args.spend:
                return preview(f"Grade every main answer {GRADINGS_PER_ANSWER} times.", GRADING_CAP, GRADING_STOP)
            return run_grade()
        if args.command == "review" and args.labels:
            if judge_run_started():
                print("STOP: a judge run has started; blind labels must be written before any judge output")
                return 2
            review.collect_marks(saved_items(), judge_selection.LABELS_FILE)
            print(f"Labels saved. SHA-256: {review.file_sha256(judge_selection.LABELS_FILE)}")
            return 0
        if args.command == "review":
            # The sample's size is fixed by the written rule (review.flagged_size, review.FINE_COUNT): no size option.
            if args.record:
                return run_review_record()
            return run_review_sample()
        if args.command == "report":
            return run_report()
        if args.command == "heldout-open":
            if args.rehearse:
                return run_heldout_open(rehearse=True)
            if args.pin:
                return run_heldout_pin()
            if not args.spend:
                preview(
                    "Held-out opening, answers: 20 held-out questions on the hosted model.",
                    ha.HELDOUT_CALL_CAP,
                    ha.HELDOUT_ANSWER_ESTIMATE,
                    stop_enforced=False,  # the answer step checks only its call cap
                )
                return preview(
                    f"Held-out opening, grading: every held-out answer {GRADINGS_PER_ANSWER} times.",
                    HELDOUT_GRADING_CAP,
                    HELDOUT_GRADING_STOP,
                )
            return run_heldout_open(reason=args.reason)
    except (judge.JudgeStop, answers.AnswerStop, ha.HeldOutOpenError, ha.heldout.HeldOutError) as error:
        print(f"STOP: {error}")
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
