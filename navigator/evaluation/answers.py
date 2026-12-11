"""Answers to grade: loading them as judge items, and writing the main questions' answers once.

Two jobs:
- `real_items`: turn answer rows (the 20 saved answers of the earlier answer run, or this package's own main
  answers) into what the judge sees and what the plant rules need: the question, the five passages the answer
  model was given (rebuilt from the frozen chunks with the same helper that built the prompt), the answer, and
  the key's reference sentence and exact answer (cut from the gold passage by the key's checked offsets).
- `answer_main`: answer every main question from the five passages the chosen search setup handed on, on the
  hosted model only (no fallback model in a measured run), under a call cap that counts across resumes. Each
  answer is appended to a git-ignored progress file the moment it arrives, so an interruption never loses a paid
  answer and a resume never pays twice; the committed record is written once at the end, with the prompt's
  version and fingerprint on it.

The answering itself reuses the earlier answer run's tested pieces (passage loading, progress file, summary);
nothing about how an answer is produced is changed here.
"""

from __future__ import annotations

# json: key, chunks and run records are JSON
import json

# pathlib: project-relative record paths
from pathlib import Path

from navigator.answer_key.bm25 import passage
from navigator.embeddings.build import framing_words
from navigator.embeddings.seal import gold_of
from navigator.evaluation import DATA_DIR
from navigator.evaluation.controls import PoolPassage, RealItem
from navigator.evaluation.judge import JudgeItem
from navigator.generation import prompt, providers
from navigator.generation.__main__ import (
    CHOSEN_SETUP,
    SCORES_RECORD,
    append_progress,
    load_passages,
    read_progress,
    summarise_main,
)
from navigator.records import write_once
from navigator.retrieval import index
from navigator.retrieval.citations import citation

SAVED_ANSWERS_RECORD = (
    "results/generation_main.json"  # the earlier run's 20 answers (prompt v2), graded at the audition
)
MAIN_ANSWERS_RECORD = "results/evaluation_answers_main.json"
MAIN_PROGRESS = DATA_DIR / "answers_main_progress.jsonl"
MAIN_CALL_CAP = 102  # 85 answers plus spares for retried calls (the carried cap); a total across resumes


class AnswerStop(RuntimeError):
    """The answer run must stop (a record already exists, the setup changed, or the hosted model failed)."""


def load_chunks(root: Path = index.ROOT) -> dict[str, dict]:
    """Every frozen chunk by id."""
    with (root / index.CHUNKS_FILE).open(encoding="utf-8") as handle:
        return {c["id"]: c for c in (json.loads(line) for line in handle)}


def reference(question: dict, chunks: dict[str, dict]) -> tuple[str, str]:
    """(span, core): the key's checked reference sentence and exact answer, cut from the gold passage's body."""
    body = chunks[question["gold_main"]]["body"]
    span, core = question["span"], question["core"]
    return body[span["start"] : span["end"]], body[core["start"] : core["end"]]


def real_items(rows: list[dict], key: dict[str, dict], chunks: dict[str, dict]) -> list[RealItem]:
    """Answer rows as judge items, in question-id order (rows that are not answers are skipped)."""
    items = []
    for row in sorted((r for r in rows if r.get("kind_of_row") == "answer"), key=lambda r: r["question"]):
        question = key[row["question"]]
        span, core = reference(question, chunks)
        items.append(
            RealItem(
                item=JudgeItem(
                    row["question"],
                    question["question"],
                    tuple(load_passages(row["passages"])),
                    row["reply"],
                    span,
                    core,
                ),
                passage_ids=tuple(row["passages"]),
                passage_pmcids=tuple(chunks[i]["pmcid"] for i in row["passages"]),
                gold=frozenset(gold_of(question)),
                reply_class=row["class"],
            )
        )
    return items


def passage_pool(chunks: dict[str, dict]) -> list[PoolPassage]:
    """Every frozen chunk as a possible replacement passage or source of a foreign sentence, in id order."""
    articles = index.load_articles()
    pool = []
    for chunk_id in sorted(chunks):
        chunk = chunks[chunk_id]
        article = articles[chunk["pmcid"]]
        fields = {
            **{k: v for k, v in article.items() if k in index.ARTICLE_FIELDS},
            "year": int(article["year"]),
            **{k: chunk[k] for k in ("pmcid", "path", "start", "end")},
        }
        pool.append(PoolPassage(chunk_id, chunk["pmcid"], citation(chunk_id, fields), passage(chunk)))
    return pool


def saved_rows(root: Path = index.ROOT) -> list[dict]:
    """The earlier run's 20 saved answers (the audition's real items)."""
    return json.loads((root / SAVED_ANSWERS_RECORD).read_text(encoding="utf-8"))["rows"]


def answer_main(
    questions: dict[str, dict], chain=None, root: Path = index.ROOT, progress: Path = MAIN_PROGRESS
) -> dict:
    """Answer every main question once (resumable) and write the record once; return the record.

    Args:
        questions: The main key's questions by id.
        chain: The provider chain (injectable so the run is tested on a stand-in).
        root: The project root holding `results/`.
        progress: The git-ignored append log of this run.

    Raises:
        AnswerStop: the record exists already, the chosen setup is not the sealed one, or a call failed (answers so
            far are kept; a resume continues).
    """
    if (root / MAIN_ANSWERS_RECORD).exists():
        raise AnswerStop(f"{MAIN_ANSWERS_RECORD} already exists: the main answers are written once")
    scores = json.loads((root / SCORES_RECORD).read_text(encoding="utf-8"))
    if scores["winner"]["winner"] != CHOSEN_SETUP:
        raise AnswerStop(f"the chosen setup is {scores['winner']['winner']}, not {CHOSEN_SETUP}")
    ids_of = {qid: scores["per_question"][CHOSEN_SETUP][qid]["top_ids"][:5] for qid in questions}
    rows, cap = answer_all(questions, ids_of, chain, MAIN_CALL_CAP, progress)
    record = {
        "what": "answers to every main question from the chosen setup's five passages, hosted model only",
        "prompt": {"version": prompt.PROMPT_VERSION, "fingerprint": prompt.PROMPT_FINGERPRINT},
        "model": providers.VERTEX.model,
        "setup": CHOSEN_SETUP,
        "questions": len(questions),
        "call_cap": {"cap": MAIN_CALL_CAP, "sent": cap.sent},
        "summary": summarise_main(rows),
        "rows": [r for r in rows if r["kind_of_row"] == "answer"],
    }
    words = framing_words(json.dumps(record))
    if words:
        raise AnswerStop(f"the record holds framing words {words}: not written")
    write_once(record, root / MAIN_ANSWERS_RECORD)
    return record


def answer_all(
    questions: dict[str, dict], ids_of: dict[str, list[str]], chain, call_cap: int, progress: Path
) -> tuple[list[dict], providers.CallCap]:
    """Answer every question once from its handed-on passages, resumably; return (every progress row, the cap).

    Shared by the main run and the held-out run, so both produce an answer the same way. Each answer is appended
    to `progress` the moment it arrives; a resume skips answered questions and counts the calls already sent
    toward the same cap, so an interruption never loses a paid answer and never resets the allowance.

    Raises:
        AnswerStop: a call failed or the cap is used up (answers so far are kept; a resume continues).
    """
    done = read_progress(progress)
    cap = providers.CallCap(cap=call_cap, sent=sum(r.get("calls_sent", 0) for r in done))
    chain = chain or providers.ProviderChain(cap=cap)
    chain.cap = cap
    answered = {r["question"] for r in done if r["kind_of_row"] == "answer"}
    for qid in sorted(questions):
        if qid in answered:
            continue
        ids = ids_of[qid]
        passages = load_passages(ids)
        before = cap.sent
        try:
            generation = chain.generate(
                prompt.build_messages(questions[qid]["question"], passages), allow_fallback=False
            )
        except (providers.ProvidersExhausted, providers.CallCapExceeded) as error:
            append_progress(
                progress,
                {"kind_of_row": "failure", "question": qid, "reason": str(error), "calls_sent": cap.sent - before},
            )
            raise AnswerStop(f"{qid}: {error}; answers so far are kept, a resume continues") from error
        outcome = prompt.classify(generation.text, len(passages))
        append_progress(
            progress,
            {
                "kind_of_row": "answer",
                "question": qid,
                "passages": ids,
                "gold_in_passages": bool(set(ids) & gold_of(questions[qid])),
                "reply": generation.text,
                "class": outcome.kind,
                "cited": outcome.valid,
                "invalid_citations": outcome.invalid,
                "generation": generation.to_dict(),
                "calls_sent": cap.sent - before,
            },
        )
    return read_progress(progress), cap
