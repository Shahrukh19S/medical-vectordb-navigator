"""The confirm sheet: one person confirms or rejects every "also answers" a reviewer marked.

A mark becomes part of a question's gold set (the passages that count as a correct search result) only after a
person confirms it. The sheet is built by code from the validated reviewer outputs, never assembled by hand, so
the person sees exactly what the reviewers marked and nothing else: no flag, no group, no plant mark, items in
opaque-id order.

Each mark gets a block with a machine-readable heading and an inline decision line:

    ### MARK k7q2mz C14
    ...the question, answer span, source passage, the marked passage with the reviewer's quote in **bold**...
    Decision:
    Note:

The person types CONFIRM or REJECT after "Decision:" (a note is optional). `check()` reads the file back and
reports every mark that is missing, duplicated or undecided, so nothing is recorded until all are decided.

Step 7 replacement rounds pass `flags` as well: every question is then listed (marked or not), each with the
reviewer's flag beside its marks. At step 5 a flag the confirm sheet hid turned out to mean "this other passage
also answers" without a mark, so a round shows both. Without `flags` the sheet is exactly the
step 5 sheet.
"""

DECISIONS = ("CONFIRM", "REJECT")
MARK_PREFIX = "### MARK "
RULES = """How to decide each mark (the same rules the reviewers used). Some marks turn on medical terms: a synonym, an
abbreviation, or a name given only in the title. Look a term up or ask a second reader rather than guessing:
- CONFIRM only if the marked passage, ON ITS OWN, answers the question as fully as the answer span does: the
  same fact, for the same group, treatment and outcome, with the same number where there is one.
- REJECT if it answers only part, is about a different group or study, gives a different number, or you are
  unsure. Unsure means REJECT.
Type CONFIRM or REJECT on each mark's decision line, after the colon. A note is optional. Leave everything
else as it is."""


def highlight(text: str, quote: str) -> str:
    """The passage with the reviewer's quote in bold (the quote is an exact substring, checked earlier)."""
    return text.replace(quote, f"**{quote}**", 1) if quote and quote in text else text


FLAG_RULES = """Each question also shows the reviewer's flag, if it gave one. A flag is not a decision line: it is
read in the next step, when each question itself is read. A flag that names another passage that answers (R3)
with no mark beside it is a gold-set question still open, so say so in a note on the marks, or in that read."""


def flag_line(flag: dict | None) -> str:
    """The reviewer's flag as one line, or 'none'."""
    if not flag:
        return "**Reviewer's flag:** none"
    return f"**Reviewer's flag:** {flag.get('code')}: {flag.get('note') or ''}".rstrip()


def build_sheet(marks: list[dict], reviews: dict[str, dict], flags: dict[str, dict | None] | None = None) -> str:
    """The sheet text. `marks`: [{"id", "label", "quote"}] in sheet order; `reviews`: reviewer file by id.

    `flags` (step 7 rounds): the reviewer's flag by id, for EVERY reviewed id; each question is then listed,
    in id order, with its flag line, and a question without marks says so.
    """
    lines = ["# Confirm sheet: extra answers found in the whole-corpus check", "", RULES, ""]
    if flags is not None:
        lines += [FLAG_RULES, ""]
    by_item: dict[str, list[dict]] = {}
    if flags is not None:
        by_item = {item_id: [] for item_id in sorted(flags)}
    for mark in marks:
        by_item.setdefault(mark["id"], []).append(mark)
    for number, (item_id, item_marks) in enumerate(by_item.items(), start=1):
        review = reviews[item_id]
        texts = {c["label"]: c["text"] for c in review["candidates"]}
        lines += [
            f"## Question {number} of {len(by_item)} (id {item_id})",
            "",
            f"**Question:** {review['question']}",
            "",
            f"**Answer span (from the original passage):** {review['answer_span']}",
            "",
            "**Original passage (for context):**",
            "",
            review["source_passage"],
            "",
        ]
        if flags is not None:
            lines += [flag_line(flags[item_id]), ""]
            if not item_marks:
                lines += ["No passage marked for this question: nothing to decide here.", ""]
        for n, mark in enumerate(item_marks, start=1):
            lines += [
                f"{MARK_PREFIX}{item_id} {mark['label']}",
                "",
                f"Mark {n} of {len(item_marks)} for this question: passage {mark['label']}. The reviewer's quote is in bold.",
                "",
                highlight(texts[mark["label"]], mark["quote"]),
                "",
                "Decision:",
                "Note:",
                "",
            ]
    return "\n".join(lines) + "\n"


def parse(text: str) -> list[dict]:
    """Every mark block in the sheet: id, label, decision (as typed, upper-cased) and note."""
    found: list[dict] = []
    current = None
    for line in text.splitlines():
        if line.startswith(MARK_PREFIX):
            item_id, label = line[len(MARK_PREFIX) :].split()
            current = {"id": item_id, "label": label, "decision": "", "note": ""}
            found.append(current)
        elif current is not None and line.startswith("Decision:"):
            current["decision"] = line[len("Decision:") :].strip().upper()
        elif current is not None and line.startswith("Note:"):
            current["note"] = line[len("Note:") :].strip()
    return found


def check(text: str, expected: list[tuple[str, str]]) -> dict:
    """Problems with a filled-in sheet, and the decisions when there are none."""
    parsed = parse(text)
    keys = [(p["id"], p["label"]) for p in parsed]
    problems = [f"missing mark {i} {lab}" for i, lab in expected if (i, lab) not in keys]
    problems += [f"mark {i} {lab} appears more than once" for i, lab in sorted(set(keys)) if keys.count((i, lab)) > 1]
    problems += [f"unknown mark {i} {lab}" for i, lab in sorted(set(keys) - set(expected))]
    for p in parsed:
        if p["decision"] not in DECISIONS:
            problems.append(
                f"mark {p['id']} {p['label']}: decision is '{p['decision'] or 'empty'}', not CONFIRM or REJECT"
            )
    counts = {d: sum(p["decision"] == d for p in parsed) for d in DECISIONS}
    return {"problems": problems, "counts": counts, "decisions": [] if problems else parsed}
