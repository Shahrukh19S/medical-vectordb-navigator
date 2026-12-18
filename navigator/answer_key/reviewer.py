"""The whole-corpus reviewer runs: the fixed prompt, how items are packed into runs, and the output check.

Each run is one fresh reviewer that reads only its own few items (opaque ids; see candidates.py), so no
judgement leans on another item and no context overflows. The prompt is fixed text, word for word as approved,
and its SHA-256 is recorded before the first run: any later change gives a new hash, and the pilot runs again.

Items are packed into runs in the salted order the candidate files already have, adding items while the run
stays under RUN_TOKEN_BUDGET (estimated as characters / 4); an item larger than the budget runs alone.

A reviewer's output file is checked by code before anything is used: every item exactly once, every label one
the item really has, every quote an exact substring of the candidate it names and at most MAX_QUOTE_WORDS words,
and any flag a valid code with a note of at most MAX_NOTE_WORDS words (R9 must have one). The checker reports
counts and problem types only, never quotes or flag codes, because those flags stay unseen until the final
human review is done.
"""

# hashlib: the prompt's SHA-256
import hashlib

# json: the reviewer files and output files
import json

RUN_TOKEN_BUDGET = 60_000  # the first run plan's size (key_review_runs.json); the runs actually used ran at 90,000
CHARS_PER_TOKEN = 4  # the size estimate used to pack runs (measured sizes: median about 16.6K tokens per item)
MAX_QUOTE_WORDS = 40
MAX_NOTE_WORDS = 25
FLAG_CODES = ("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9")

# The approved prompt, verbatim. {input_files} and {output_file} are the only parts that change per run (the
# hash covers this template, so the per-run paths do not change it). Placeholders are filled with str.replace,
# not str.format, because the output example holds JSON braces.
PROMPT = """You are checking evaluation questions for a medical-literature search test. No medical expertise is needed: judge only what the texts say, never what you know about medicine.

Read ONLY these input files: {input_files}. Each holds one item: `id`, `question`, `source_passage` (the passage the question was written from), `answer_span` (the exact words in it that answer the question) and `candidates` (other passages, each with a `label` such as C07 and its `text`). Do not open any other file, do not search, and do not use the web.

**Task 1: other passages that also answer.** For each item, go through every candidate and decide whether that passage, ON ITS OWN, answers the question as fully as the answer span does: the same fact, for the same population, treatment and outcome. A passage that is only related, answers part of it, gives a different number, or is about a different group or study does NOT count. When unsure, it does not count. For each passage that does count, copy the exact words that answer the question, character for character from the candidate text, at most 40 words.

**Task 2: problems with the question.** If the question has a problem, give one code and a note of at most 25 words: R1 the answer span does not (fully) answer it; R2 it needs outside knowledge; R3 ambiguous (more than one reading or answer); R4 not standalone (you cannot tell which study or setting); R5 gives away its answer; R6 wrong form (yes/no, or two things at once); R7 the wording no longer means what the passage says; R8 unclear wording; R9 other (note required). If there is no problem, give no code. Never rewrite a question.

**Output.** Write one JSON file to {output_file} and nothing else: `{"items": [{"id": "...", "also_answers": [{"label": "C07", "quote": "..."}], "flag": {"code": "R3", "note": "..."} or null}]}`, every input id exactly once.

**Final message.** Reply with one line only: how many items you checked, how many "also answers" you marked in total, and how many items you flagged. No ids, no quotes, no codes.
"""


def prompt_sha256(template: str = PROMPT) -> str:
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


def render(input_files: list[str], output_file: str, template: str = PROMPT) -> str:
    """The prompt for one run: the template with its two placeholders filled."""
    return template.replace("{input_files}", ", ".join(input_files)).replace("{output_file}", output_file)


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN


def pack(sizes: list[tuple[str, int]], budget: int = RUN_TOKEN_BUDGET) -> list[list[str]]:
    """Runs of item ids, in the given order, each under `budget` (an oversized item runs alone)."""
    runs: list[list[str]] = []
    current: list[str] = []
    used = 0
    for item_id, size in sizes:
        if current and used + size > budget:
            runs.append(current)
            current, used = [], 0
        current.append(item_id)
        used += size
    if current:
        runs.append(current)
    return runs


def validate(output: object, items: dict[str, dict]) -> dict:
    """Problems in one run's output (types and labels only) and counts; `items` maps id -> reviewer file."""
    problems: list[str] = []
    marked = flagged = 0
    entries = output.get("items") if isinstance(output, dict) else None
    if not isinstance(entries, list):
        return {"problems": ["output has no 'items' list"], "also_answers": 0, "flagged": 0}
    seen = [e.get("id") for e in entries if isinstance(e, dict)]
    for item_id in sorted(set(items) - set(seen)):
        problems.append(f"missing item {item_id}")
    for item_id in sorted({i for i in seen if seen.count(i) > 1}):
        problems.append(f"item {item_id} given more than once")
    for item_id in sorted(set(seen) - set(items), key=str):
        problems.append(f"unknown item {item_id}")
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("id") not in items:
            continue
        item_id = entry["id"]
        texts = {c["label"]: c["text"] for c in items[item_id]["candidates"]}
        labels_used: list[str] = []
        for mark in entry.get("also_answers") or []:
            label, quote = mark.get("label"), mark.get("quote", "")
            if label not in texts:
                problems.append(f"{item_id}: unknown label {label}")
                continue
            if label in labels_used:
                problems.append(f"{item_id}: label {label} marked twice")
            labels_used.append(label)
            if not quote or quote not in texts[label]:
                problems.append(f"{item_id}: quote for {label} is not exact text of that candidate")
            if len(quote.split()) > MAX_QUOTE_WORDS:
                problems.append(f"{item_id}: quote for {label} over {MAX_QUOTE_WORDS} words")
            marked += 1
        flag = entry.get("flag")
        if flag is not None:
            flagged += 1
            code, note = (flag.get("code"), flag.get("note") or "") if isinstance(flag, dict) else (None, "")
            if code not in FLAG_CODES:
                problems.append(f"{item_id}: flag has no valid code")
            if len(note.split()) > MAX_NOTE_WORDS:
                problems.append(f"{item_id}: flag note over {MAX_NOTE_WORDS} words")
            if code == "R9" and not note.strip():
                problems.append(f"{item_id}: R9 without a note")
    return {"problems": problems, "also_answers": marked, "flagged": flagged}


def load_output(path) -> object:
    """The reviewer's output, or a marker the validator reports, if the file is missing or not JSON."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
