"""The held-out opening: its files, the one opening of the key, retrieval, answers, the rehearsal's replays and the pin.

Why this file exists: every choice in the project (embedding model, search setup, answer prompt, judge) was made on
the 85 main questions, so their scores flatter those choices. The 20 held-out questions were sealed before any of
them; scored once, at the very end, they check the finished system on questions no choice ever saw. This file holds
the pieces of that one run that the command line (`python -m navigator.evaluation heldout-open`) puts together:

- `RunFiles`: every file one run touches. The real opening and its rehearsal get different sets, so a rehearsal can
  never write into the opening's files (and the rehearsal's set is wiped before each rehearsal).
- `open_questions`: the ONE opening of the held-out key. The key loader writes its numbered opening record, and the
  20 full question entries are saved at once in the git-ignored working folder, so a run broken partway resumes from
  the saved file and never opens the key a second time.
- `score_retrieval`: the held-out questions scored as the sealed plan says, through the rehearsed functions of
  `navigator/retrieval/heldout.py`, imported unchanged: the embedding comparison by exact search, then the hosted
  pipeline from a live first stage. The chosen setup's top five per question are what the answer model is given.
- `answer_rows`: one answer per question on the hosted model, through the same answer loop as the main run, under
  its own call cap (the only bound on this step).
- `ReplayChain` and `ReplayGrader`: the rehearsal's stand-ins. The rehearsal runs the whole command path on the main
  questions, whose answers and gradings are already recorded: the chain replays the saved main answer for the exact
  prompt it is handed (so different passages are caught, not answered), and the grader replays the recorded main
  gradings in their order. Nothing is sent and nothing is paid.
- `build_pin` and `check_pin`: the pin record fingerprints every project file the two rehearsals ran, with the judge
  and answer settings and the rehearsals' compared numbers. The opening refuses to run unless every pinned file
  still matches, checked when it starts and again before its record is written, and its reason must name the pin.
"""

from __future__ import annotations

# json: the saved questions, the saved retrieval and the scratch records are JSON
import json

# shutil: wiping the previous rehearsal's working files before a new rehearsal
import shutil

# dataclass: the frozen set of files one run touches
from dataclasses import dataclass

# pathlib: project-relative paths (tests pass a temporary root)
from pathlib import Path

from navigator import retrieval as cfg
from navigator.answer_key import RESULTS_DIR
from navigator.answer_key.bm25 import passage
from navigator.answer_key.freeze import fingerprint
from navigator.answer_key.key_loader import load_key, openings
from navigator.embeddings import seal as embedding_seal
from navigator.evaluation import DATA_DIR, answers
from navigator.generation import providers
from navigator.records import write_record
from navigator.retrieval import heldout
from navigator.retrieval.retrieval_score import score_rows

HELDOUT_CALL_CAP = 24  # 20 answers plus spares for retried calls; a total across resumes, and the only bound on answers
# The answer step's dollar estimate (never a stop): the main run measured $0.1604 for 85 answers, about $0.0019 each,
# so even the whole cap of 24 calls costs about $0.05.
HELDOUT_ANSWER_ESTIMATE = 0.05
HELDOUT_RECORD = "results/evaluation_heldout.json"
PIN_RECORD = "results/evaluation_heldout_pin.json"
SCHEMA = "evaluation-heldout/1"  # the shape the results tab reads; a test keeps the two equal
OPENING_REHEARSAL = "results/scratch/heldout_open_rehearsal.json"  # the rehearsal's record: scratch, replaceable
REHEARSAL_DIR = "results/scratch/heldout_open_rehearsal"  # the rehearsal's working files, wiped before each one
PIN_ID_LENGTH = 12  # the first characters of the pin's SHA-256, which the opening reason must contain


class HeldOutOpenError(RuntimeError):
    """The opening must not run or continue (a second opening, a changed pinned file, a model id that differs)."""


class ReplayMismatch(HeldOutOpenError):
    """The rehearsal handed the answer model a prompt no saved main answer was made from (different passages)."""


# --- 1. The files one run touches -------------------------------------------------------------------------------


@dataclass(frozen=True)
class RunFiles:
    """Every file one held-out run writes, in one place, so a test can prove the two sets never share a file."""

    questions: Path  # the opened questions, saved the moment the key opens (unused by the rehearsal)
    retrieval: Path  # the scored retrieval, saved once, so a resume answers from exactly the same passages
    answers: Path  # the answer progress log (one row per answer, appended as it arrives)
    grades: Path  # the grading progress log
    ledger: Path  # every judge send and its cost, read by the call cap and the dollar stop

    def all(self) -> tuple[Path, ...]:
        return (self.questions, self.retrieval, self.answers, self.grades, self.ledger)


def opening_files(data_dir: Path = DATA_DIR) -> RunFiles:
    """The real opening's files, in the git-ignored working folder (kept across a resume)."""
    return RunFiles(
        questions=data_dir / "heldout_questions.json",
        retrieval=data_dir / "heldout_retrieval.json",
        answers=data_dir / "answers_heldout_progress.jsonl",
        grades=data_dir / "grades_heldout_progress.jsonl",
        ledger=data_dir / "grades_heldout_ledger.jsonl",
    )


def rehearsal_files(root: Path) -> RunFiles:
    """The rehearsal's files in the git-ignored scratch folder, wiped first: every rehearsal starts from nothing."""
    folder = root / REHEARSAL_DIR
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    return RunFiles(
        questions=folder / "questions.json",
        retrieval=folder / "retrieval.json",
        answers=folder / "answers_progress.jsonl",
        grades=folder / "grades_progress.jsonl",
        ledger=folder / "grades_ledger.jsonl",
    )


# --- 2. The one opening of the key ------------------------------------------------------------------------------


def open_questions(reason: str, files: RunFiles, results_dir: Path = RESULTS_DIR, load=load_key) -> list[dict]:
    """The held-out questions: opened once, or, on a resume, read back from the file saved at the opening.

    The saved file is checked against the fingerprint the opening record wrote, so a resume scores exactly the
    questions that were opened. With no saved file, the key is opened only if it has never been opened: an earlier
    opening with nothing saved means the run cannot continue without a second opening, which a person decides.
    """
    earlier = openings("heldout", results_dir)
    if files.questions.exists():
        if len(earlier) != 1:
            raise HeldOutOpenError(f"saved held-out questions exist, but {len(earlier)} opening records do (needs 1)")
        questions = json.loads(files.questions.read_text(encoding="utf-8"))
        opened = json.loads(earlier[0].read_text(encoding="utf-8"))
        if fingerprint(questions) != opened["key_fingerprint"]:
            raise HeldOutOpenError("the saved held-out questions do not match the fingerprint of the opening")
        return questions
    if earlier:
        raise HeldOutOpenError(
            "the held-out key was opened before but its questions were not saved: a second opening is never made "
            "by this command"
        )
    questions = load("heldout", reason=reason, results_dir=results_dir)
    files.questions.parent.mkdir(parents=True, exist_ok=True)
    write_record(questions, files.questions, False, HeldOutOpenError)
    return questions


# --- 3. Retrieval -----------------------------------------------------------------------------------------------


def score_retrieval(questions: list[dict], chunks: list[dict], services: dict, root: Path = heldout.ROOT) -> dict:
    """Score the questions as the sealed held-out plan says; return the scores and the passages each answer gets.

    Uses only `heldout.py`'s rehearsed functions (both seals verified first): the embedding comparison by exact
    search over the stored vectors (MedCPT marked not scored if a question is over its length limit), then the
    hosted pipeline from a live first stage, every setup scored by the sealed row and summary functions. The judged
    ids come from the same function that built the main questions' list.
    """
    sealed = heldout.sealed_inputs(root)
    pmcid_of = {c["id"]: c["pmcid"] for c in chunks}
    passage_of = {c["id"]: passage(c) for c in chunks}
    judged, _ = embedding_seal.judged_ids(questions, {c["id"] for c in chunks}, root)

    erules = sealed["embedding_rules"]
    scorable = heldout.medcpt_scorable(questions, services["count_tokens"])
    rankings, encoding = heldout.embedding_rankings(
        questions, chunks, sealed["embedding_runs"], erules, services["encode"], services["load_vectors"], scorable
    )
    embedding_rows = {
        name: None if ranked is None else heldout.rows_for(ranked, questions, judged, pmcid_of, erules)
        for name, ranked in rankings.items()
    }

    rrules = sealed["retrieval_rules"]
    dense_vectors, _ = services["encode"](heldout.DENSE_KEY, questions)
    live = heldout.live_lists(questions, dense_vectors, services["first_stage"])
    results, differing = heldout.pipeline_results(
        questions, live, passage_of, sealed["setups"], services["load_reranker"]
    )
    pipeline_rows = {
        setup: score_rows({q: r.ranked for q, r in by_q.items()}, questions, judged, pmcid_of, rrules)
        for setup, by_q in results.items()
    }
    pipeline = heldout.summaries_of(pipeline_rows, rrules)
    chosen = sealed["chosen"]
    return {
        "setup": chosen,
        "questions": len(questions),
        "hit_count": pipeline[chosen]["primary_hit_count"],
        "embedding_comparison": heldout.summaries_of(embedding_rows, erules),
        "pipeline": pipeline,
        "medcpt_query_lengths": scorable,
        "question_encoding": encoding,
        "reranker_second_pass_orders_differing": differing,
        "live_lists": live,
        "handed_on": {qid: list(r.chunk_ids[: cfg.ANSWER_K]) for qid, r in sorted(results[chosen].items())},
    }


def saved_or_scored(
    questions: list[dict], chunks: list[dict], services: dict | None, files: RunFiles, root: Path = heldout.ROOT
) -> dict:
    """The run's retrieval: read back if a broken run already scored it, else scored now and saved at once.

    Saving it means a resume answers from exactly the passages the first attempt handed on, never from a second
    live search that might rank a near-tie differently.
    """
    if files.retrieval.exists():
        retrieval = json.loads(files.retrieval.read_text(encoding="utf-8"))
        if sorted(retrieval["handed_on"]) != sorted(q["id"] for q in questions):
            raise HeldOutOpenError("the saved retrieval is for other questions than this run's")
        return retrieval
    if services is None:
        from navigator.retrieval.__main__ import heldout_services

        services = heldout_services(chunks)
    retrieval = score_retrieval(questions, chunks, services, root)
    write_record(retrieval, files.retrieval, False, HeldOutOpenError)
    return retrieval


# --- 4. Answers -------------------------------------------------------------------------------------------------


def answer_rows(
    questions: dict[str, dict], retrieval: dict, chain, files: RunFiles, call_cap: int = HELDOUT_CALL_CAP
) -> tuple[list[dict], providers.CallCap]:
    """One answer per question from its handed-on passages, through the main run's own answer loop; (rows, cap)."""
    rows, cap = answers.answer_all(questions, retrieval["handed_on"], chain, call_cap, files.answers)
    return [r for r in rows if r["kind_of_row"] == "answer"], cap


def model_problems(rows: list[dict], gradings: list[dict], answer_model: str, judge_model: str) -> list[str]:
    """Every reply whose reported model id differs from the pinned one (empty when all agree).

    An answer must come from the hosted tier with no fallback and report the pinned answer model. A grading must
    report the pinned judge; a blank grading with no reply at all reports nothing and is not counted as a mismatch.
    """
    problems = []
    for row in rows:
        generation = row["generation"]
        if generation.get("reported_model") != answer_model or generation.get("fell_back"):
            problems.append(f"answer {row['question']}: reported {generation.get('reported_model')!r}")
    for grading in gradings:
        reported = grading.get("reported_model")
        if reported is not None and reported != judge_model:
            problems.append(f"grading {grading['item']} repeat {grading.get('repeat')}: reported {reported!r}")
    return problems


# --- 5. The rehearsal's replays ---------------------------------------------------------------------------------


def _signature(messages) -> str:
    """The exact prompt, as text: the message kinds and contents in order."""
    return json.dumps([(type(m).__name__, m.content) for m in messages], sort_keys=True, default=str)


class _Replayed:
    """A saved answer, shaped like a live generation for the answer loop (its text and its record)."""

    def __init__(self, row: dict) -> None:
        self._row = row

    @property
    def text(self) -> str:
        return self._row["reply"]

    def to_dict(self) -> dict:
        return dict(self._row["generation"])


class ReplayChain:
    """A stand-in answer chain that replays the saved main answers and sends nothing.

    Each saved answer is filed under the exact prompt it was made from (its question and its five passages, built
    by the same prompt code). Handed a prompt, the chain returns the answer saved for it; a prompt with no saved
    answer means the rehearsal handed on other passages than the main run did, and it stops.
    """

    def __init__(self, rows: list[dict], key: dict[str, dict]) -> None:
        from navigator.generation import prompt

        self.cap: providers.CallCap | None = None
        self._by_prompt = {
            _signature(prompt.build_messages(key[r["question"]]["question"], answers.load_passages(r["passages"]))): r
            for r in rows
        }

    def generate(self, messages, *, allow_fallback: bool = True) -> _Replayed:
        if self.cap is not None:
            self.cap.take()
        row = self._by_prompt.get(_signature(messages))
        if row is None:
            raise ReplayMismatch("no saved main answer was made from this prompt: the passages handed on differ")
        return _Replayed(row)


class ReplayGrader:
    """A stand-in grader that replays the recorded main gradings, each answer's in repeat order, and sends nothing."""

    def __init__(self, gradings_by_answer: dict[str, list]) -> None:
        self._queues = {item: list(gradings) for item, gradings in gradings_by_answer.items()}

    def grade(self, item):
        queue = self._queues.get(item.item_id)
        if not queue:
            raise HeldOutOpenError(f"no recorded main grading left to replay for {item.item_id}")
        return queue.pop(0)


def compare_with_main(
    retrieval: dict, rows: list[dict], numbers: dict, flagged_count: int, root: Path = heldout.ROOT
) -> dict:
    """The rehearsal's checks: on the main questions, the opening path must reproduce main exactly.

    Retrieval: every embedding and pipeline summary equals the sealed one, and every question is handed the same
    five passages as the recorded main answers. Answers: the answer summary equals the recorded one. Grading: the
    reported numbers equal the main report's and the flagged count equals the review's. The produced numbers are
    kept beside each verdict, so the record can be re-checked on its own.
    """
    from navigator.evaluation.__main__ import GRADES_RECORD, REVIEW_RECORD, report_numbers
    from navigator.generation.__main__ import summarise_main

    def read(relative: str) -> dict:
        return json.loads((root / relative).read_text(encoding="utf-8"))

    main_answers = read(answers.MAIN_ANSWERS_RECORD)
    main_numbers = report_numbers(main_answers, read(GRADES_RECORD), root)
    main_passages = {r["question"]: r["passages"] for r in main_answers["rows"]}
    main_flagged = read(REVIEW_RECORD)["flag_counts"]["reviewable"]
    checks = {
        "embedding_comparison": heldout.compare_summaries(
            retrieval["embedding_comparison"], read(heldout.EMBEDDING_SCORES_FILE)["summaries"]
        ),
        "pipeline": heldout.compare_summaries(retrieval["pipeline"], read(heldout.RETRIEVAL_SCORES_FILE)["summaries"]),
        "passages_differ": sorted(q for q, ids in retrieval["handed_on"].items() if main_passages.get(q) != ids),
        "answer_summary_equal": summarise_main(rows) == main_answers["summary"],
        "numbers_differ": sorted(k for k in set(numbers) | set(main_numbers) if numbers.get(k) != main_numbers.get(k)),
        "flagged_count": {"produced": flagged_count, "main": main_flagged},
    }
    passed = (
        not checks["embedding_comparison"]
        and not checks["pipeline"]
        and not checks["passages_differ"]
        and checks["answer_summary_equal"]
        and not checks["numbers_differ"]
        and flagged_count == main_flagged
    )
    return {
        "checks": checks,
        "produced": {
            "retrieval": {
                k: retrieval[k] for k in ("setup", "questions", "hit_count", "embedding_comparison", "pipeline")
            },
            "numbers": numbers,
        },
        "passed": passed,
    }


# --- 6. The pin -------------------------------------------------------------------------------------------------


def current_hashes(paths: list[str], code_root: Path = heldout.ROOT) -> dict[str, str | None]:
    """Each project file's SHA-256 now, line endings made LF (None for a file that is gone)."""
    return {p: embedding_seal.sha256_file(code_root / p) if (code_root / p).exists() else None for p in paths}


def build_pin(
    retrieval_rehearsal: dict, opening_rehearsal: dict, settings: dict, code_root: Path = heldout.ROOT
) -> dict:
    """The pin record: what the opening may run, refused unless both rehearsals passed on the code as it is now.

    `settings` carries the values the opening must use (judge, answer model and prompt, setup, caps, seals). The
    pinned files are every project file either rehearsal ran; a file the two rehearsals ran in different versions,
    or one changed since, means the rehearsals no longer prove this code, so no pin is written.
    """
    if not (retrieval_rehearsal.get("passed") and opening_rehearsal.get("passed")):
        raise HeldOutOpenError("both rehearsals must have passed before the pin is written")
    files = dict(retrieval_rehearsal["modules"])
    for path, digest in opening_rehearsal["modules"].items():
        if files.setdefault(path, digest) != digest:
            raise HeldOutOpenError(f"{path} differs between the two rehearsals: rehearse again")
    changed = sorted(p for p, digest in current_hashes(sorted(files), code_root).items() if digest != files[p])
    if changed:
        raise HeldOutOpenError(f"changed since the rehearsals: {', '.join(changed)}; rehearse again")
    frozen, live = retrieval_rehearsal["check_frozen_lists"], retrieval_rehearsal["check_live_lists"]
    return {
        "what": "what the one held-out opening may run: pinned files, settings and both rehearsals' compared numbers",
        "files": dict(sorted(files.items())),
        **settings,
        "retrieval_rehearsal": {
            "passed": True,
            "produced_embedding_summaries": frozen["produced_embedding_summaries"],
            "produced_pipeline_summaries": frozen["produced_pipeline_summaries"],
            "judged_ids_equal": frozen["judged_ids_equal"],
            "dense_question_vectors_equal": frozen["dense_question_vectors_equal"],
            "questions_with_differing_lists": live["questions_with_differing_lists"],
            "unexplained": live["unexplained"],
            "untraced_hit_changes": live["untraced_hit_changes"],
            "live_summaries": live["live_summaries"],
        },
        "opening_rehearsal": {"passed": True, **{k: opening_rehearsal[k] for k in ("checks", "produced")}},
    }


def pin_id(root: Path = heldout.ROOT) -> str:
    """The pin's short id: the first characters of its SHA-256 (line endings made LF)."""
    return embedding_seal.sha256_file(root / PIN_RECORD)[:PIN_ID_LENGTH]


def check_pin(root: Path = heldout.ROOT, code_root: Path = heldout.ROOT, loaded: dict[str, str] | None = None) -> dict:
    """The pin, after checking every pinned file still matches it; refused otherwise.

    `loaded` (the project files this process has run, path to hash) adds a second check before the record is
    written: no project file outside the pin ran, and none ran in a version other than the pinned one.
    """
    path = root / PIN_RECORD
    if not path.exists():
        raise HeldOutOpenError(f"no pin: {PIN_RECORD} is written after both rehearsals pass")
    pin = json.loads(path.read_text(encoding="utf-8"))
    changed = sorted(
        p for p, digest in current_hashes(sorted(pin["files"]), code_root).items() if digest != pin["files"][p]
    )
    if changed:
        raise HeldOutOpenError(f"pinned files changed: {', '.join(changed)}")
    if loaded is not None:
        outside = sorted(p for p in loaded if p not in pin["files"] or loaded[p] != pin["files"][p])
        if outside:
            raise HeldOutOpenError(f"project files ran that the pin does not hold: {', '.join(outside)}")
    return pin


def check_reason(reason: str | None, short_id: str) -> str:
    """The opening's reason, refused unless it names the pin it runs under."""
    if not reason or short_id not in reason:
        raise HeldOutOpenError(f"the opening reason must name the pin ({short_id})")
    return reason
